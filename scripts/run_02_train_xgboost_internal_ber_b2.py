#!/usr/bin/env python3
"""Stage 02: grouped-CV development, benchmarks, ablation, and paired inference."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.analysis_plan import load_analysis_plan, resolve_held_out_counties
from ber_b2.config import QUALITY_CONTROL_COLUMNS, RANDOM_STATE, SUBGROUP_AUDIT_COLUMNS, TARGET_NAME
from ber_b2.data_io import BERDataLoader
from ber_b2.features import FeatureBuilder, make_ber_b2_target
from ber_b2.metrics import (
    classification_report_row,
    cluster_bootstrap_classification_intervals,
    cluster_bootstrap_paired_model_differences,
    subgroup_classification_metrics,
)
from ber_b2.models import (
    fit_baseline_models,
    fit_final_xgboost,
    predict_probability,
    save_model_bundle,
    tune_xgboost_group_cv,
)
from ber_b2.provenance import assert_no_leakage_sources, write_run_manifest
from ber_b2.quality import audit_and_prepare_ber_b2, assert_primary_existing_cohort
from ber_b2.splits import make_five_role_split
from ber_b2.utils import safe_to_csv, write_json


def read_table(path):
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, low_memory=False)


def load_data(args, out):
    if args.validated_data:
        return read_table(args.validated_data), [args.validated_data]
    loader = BERDataLoader(args.data_file, args.data_dir)
    raw = loader.load()
    result = audit_and_prepare_ber_b2(raw, output_dir=out / "data_audit_used_in_run", save_validated=False)
    return result.validated_df, [str(loader.discover_file())]


def role_frame(df, manifest, role):
    ids = set(manifest.loc[manifest["role"].eq(role), "__ber_row_id"].astype(str))
    return df[df["__ber_row_id"].astype(str).isin(ids)].copy()


def subgroup_role_profile(df, manifest):
    lookup = manifest.set_index("__ber_row_id")["role"].astype(str).to_dict()
    work = df.copy()
    work["role"] = work["__ber_row_id"].map(lookup)
    rows = []
    for role, part in work.groupby("role", dropna=False):
        for col in SUBGROUP_AUDIT_COLUMNS:
            if col not in part:
                continue
            token = part[col].astype("string").fillna("<MISSING>")
            for value, idx in token.groupby(token, dropna=False).groups.items():
                q = part.loc[idx]
                rows.append({
                    "role": role,
                    "group_column": col,
                    "group_value": str(value),
                    "n": len(q),
                    "below_B2_rate": float(pd.to_numeric(q[TARGET_NAME], errors="coerce").mean()),
                })
    return pd.DataFrame(rows)


def read_feature_whitelist(path):
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def sample_complete_groups(df: pd.DataFrame, target_n: int, *, random_state: int) -> pd.DataFrame:
    """Smoke-test sampling that never fragments SA_Code clusters."""
    if len(df) <= target_n:
        return df
    if "SA_Code" not in df or df["SA_Code"].isna().any():
        raise ValueError("--sample-size requires complete SA_Code values")
    rng = np.random.default_rng(random_state)
    profile = (
        df.groupby("SA_Code", as_index=False)
        .agg(n=("SA_Code", "size"), prevalence=(TARGET_NAME, "mean"))
    )
    profile["stratum"] = pd.cut(
        profile["prevalence"], bins=[-0.01, 0.25, 0.75, 1.01], labels=["mostly_B2", "mixed", "mostly_below"]
    )
    selected = []
    cumulative = 0
    for _, part in profile.groupby("stratum", observed=True):
        order = rng.permutation(part.index.to_numpy())
        for idx in order:
            selected.append(str(profile.loc[idx, "SA_Code"]))
            cumulative += int(profile.loc[idx, "n"])
            if cumulative >= target_n:
                break
        if cumulative >= target_n:
            break
    return df[df["SA_Code"].astype(str).isin(selected)].copy()


def main():
    p = argparse.ArgumentParser(
        description="Develop XGBoost using fold-specific preprocessing and SA_Code grouped CV"
    )
    p.add_argument("--data-file", default=None)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--validated-data", default=None)
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_02_internal")
    p.add_argument("--model-dir", default="models/ber_b2/internal")
    p.add_argument("--run-id", default="sa_code_grouped")
    p.add_argument("--split-strategy", default="sa_code", choices=["sa_code", "random"])
    p.add_argument("--analysis-plan", default="configs/final_analysis_plan.json")
    p.add_argument("--held-out-counties", default="")
    p.add_argument("--allow-analysis-plan-override", action="store_true")
    p.add_argument("--sample-size", type=int, default=None)
    p.add_argument("--ci-n-boot", type=int, default=1000)
    p.add_argument("--ci-random-state", type=int, default=42)
    p.add_argument("--write-ci-long", action="store_true")
    p.add_argument("--max-tuning-candidates", type=int, default=None)
    p.add_argument("--tuning-folds", type=int, default=None)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--max-categories", type=int, default=40)
    p.add_argument("--min-category-count", type=int, default=25)
    p.add_argument("--subgroup-min-n", type=int, default=100)
    p.add_argument(
        "--low-cost-feature-whitelist",
        default="configs/low_cost_preassessment_feature_whitelist.txt",
    )
    p.add_argument("--skip-low-cost-retuning", action="store_true")
    args = p.parse_args()

    out = Path(args.output_dir) / args.run_id
    model_out = Path(args.model_dir) / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    model_out.mkdir(parents=True, exist_ok=True)

    plan = load_analysis_plan(args.analysis_plan)
    df, inputs = load_data(args, out)
    assert_primary_existing_cohort(df)
    df[TARGET_NAME] = make_ber_b2_target(df)
    df = df[df[TARGET_NAME].notna()].copy()
    if args.sample_size:
        df = sample_complete_groups(df, args.sample_size, random_state=RANDOM_STATE)

    held = resolve_held_out_counties(
        analysis_plan=plan,
        cli_value=args.held_out_counties,
        allow_override=args.allow_analysis_plan_override,
    )
    split_seed = int(plan.get("primary_split_seed", RANDOM_STATE))
    model_seed = int(plan.get("fixed_model_seed", RANDOM_STATE))
    schema = plan.get("feature_schema", {})
    tuning_spec = plan.get("xgboost_tuning", {})
    tuning_folds = int(args.tuning_folds or tuning_spec.get("group_cv_folds", 3))

    _, split_result = make_five_role_split(
        df,
        strategy=args.split_strategy,
        held_out_counties=held,
        random_state=split_seed,
    )
    manifest = split_result["manifest"]
    safe_to_csv(manifest, out / "split_manifest.csv")
    safe_to_csv(manifest, model_out / "split_manifest.csv")
    write_json(split_result["summary"], out / "split_summary.json")
    write_json(plan, out / "analysis_plan_snapshot.json")
    safe_to_csv(subgroup_role_profile(df, manifest), out / "subgroup_profile_by_role.csv")

    fit_df = role_frame(df, manifest, "train_fit")
    hp_df = role_frame(df, manifest, "hyperparameter_validation")
    probcal_df = role_frame(df, manifest, "probability_calibration")
    confcal_df = role_frame(df, manifest, "conformal_calibration")
    test_df = role_frame(df, manifest, "internal_test")
    if min(map(len, [fit_df, hp_df, probcal_df, confcal_df, test_df])) == 0:
        raise RuntimeError("At least one required internal role is empty")

    builder_args = dict(
        max_categories=args.max_categories,
        min_category_count=args.min_category_count,
        strict_schema=bool(schema.get("strict_transform_schema", True)),
        minimum_candidate_coverage=float(schema.get("minimum_candidate_feature_coverage", 0.80)),
    )
    dev = pd.concat([fit_df, hp_df], axis=0).reset_index(drop=True)
    y_dev = make_ber_b2_target(dev).astype(int)
    if dev["SA_Code"].isna().any():
        raise ValueError("Grouped model development requires complete SA_Code values")

    full_builder_factory = lambda: FeatureBuilder(**builder_args)
    fold_search, search, best_params, best_n = tune_xgboost_group_cv(
        dev,
        y_dev,
        dev["SA_Code"],
        builder_factory=full_builder_factory,
        n_splits=tuning_folds,
        max_candidates=args.max_tuning_candidates,
        n_jobs=args.n_jobs,
        random_state=model_seed,
        n_estimators=int(tuning_spec.get("n_estimators_ceiling", 5000)),
        early_stopping_rounds=int(tuning_spec.get("early_stopping_rounds", 200)),
    )
    safe_to_csv(fold_search, out / "xgboost_grouped_cv_fold_metrics.csv")
    safe_to_csv(search, out / "xgboost_hyperparameter_search.csv")
    write_json({
        "best_parameters": best_params,
        "n_estimators": best_n,
        "tuning_method": "StratifiedGroupKFold_with_fold_specific_preprocessing",
        "grouping_unit": "SA_Code",
        "n_splits": tuning_folds,
        "candidate_seed_policy": "same fixed model seed for every candidate and fold",
        "model_seed": model_seed,
        "selection_metric": "mean_macro_pr_auc",
        "tie_breakers": ["mean_pr_auc_B2_or_better", "mean_brier_score", "mean_log_loss"],
    }, out / "xgboost_best_parameters.json")

    final_builder = FeatureBuilder(**builder_args)
    X_dev = final_builder.fit_transform(dev)
    assert_no_leakage_sources(final_builder.encoded_to_source_)
    model = fit_final_xgboost(
        X_dev,
        y_dev,
        params=best_params,
        n_estimators=best_n,
        n_jobs=args.n_jobs,
        random_state=model_seed,
    )
    baseline_final = fit_baseline_models(X_dev, y_dev, random_state=model_seed)

    audit_cols = list(dict.fromkeys(SUBGROUP_AUDIT_COLUMNS + sorted(QUALITY_CONTROL_COLUMNS)))
    prediction_files = {}
    for role, part in [
        ("probability_calibration", probcal_df),
        ("conformal_calibration", confcal_df),
        ("internal_test", test_df),
    ]:
        X = final_builder.transform(part)
        y = make_ber_b2_target(part).astype(int)
        pred = pd.DataFrame({
            "row_index": part.index,
            "__ber_row_id": part["__ber_row_id"].values,
            "UIDHex": part.get("UIDHex", pd.Series(pd.NA, index=part.index)).values,
            "SA_Code": part.get("SA_Code", pd.Series(pd.NA, index=part.index)).values,
            "County": part.get("__county", part.get("CountyName", pd.Series(pd.NA, index=part.index))).values,
            "DateOfAssessment": part.get("DateOfAssessment", pd.Series(pd.NA, index=part.index)).values,
            "y_true": y.values,
            "prob_xgboost": predict_probability(model, X),
        })
        for col in audit_cols:
            if col in part and col not in pred:
                pred[col] = part[col].values
        fn = f"{role}_predictions_raw.csv"
        safe_to_csv(pred, out / fn)
        prediction_files[role] = fn

    X_test = final_builder.transform(test_df)
    y_test = make_ber_b2_target(test_df).astype(int)
    test_probabilities = {
        "xgboost": predict_probability(model, X_test),
        **{name: predict_probability(m, X_test) for name, m in baseline_final.items()},
    }
    comparison = pd.DataFrame([
        classification_report_row(
            y_test,
            prob,
            split_name="untouched_internal_test",
            model_name=name,
        )
        for name, prob in test_probabilities.items()
    ]).sort_values("macro_pr_auc", ascending=False)
    safe_to_csv(comparison, out / "model_comparison_internal_test.csv")
    safe_to_csv(comparison.loc[comparison["model"].eq("xgboost")], out / "classification_metrics.csv")

    low_sources = read_feature_whitelist(args.low_cost_feature_whitelist)
    low_builder_factory = lambda: FeatureBuilder(**builder_args, allowed_source_columns=low_sources)
    if args.skip_low_cost_retuning:
        low_params, low_n = best_params, best_n
        low_search = pd.DataFrame()
        low_fold_search = pd.DataFrame()
    else:
        low_fold_search, low_search, low_params, low_n = tune_xgboost_group_cv(
            dev,
            y_dev,
            dev["SA_Code"],
            builder_factory=low_builder_factory,
            n_splits=tuning_folds,
            max_candidates=args.max_tuning_candidates,
            n_jobs=args.n_jobs,
            random_state=model_seed,
            n_estimators=int(tuning_spec.get("n_estimators_ceiling", 5000)),
            early_stopping_rounds=int(tuning_spec.get("early_stopping_rounds", 200)),
        )
        safe_to_csv(low_fold_search, out / "low_cost_xgboost_grouped_cv_fold_metrics.csv")
        safe_to_csv(low_search, out / "low_cost_xgboost_hyperparameter_search.csv")

    low_builder = FeatureBuilder(**builder_args, allowed_source_columns=low_sources)
    X_low_dev = low_builder.fit_transform(dev)
    X_low_test = low_builder.transform(test_df)
    assert_no_leakage_sources(low_builder.encoded_to_source_)
    low_model = fit_final_xgboost(
        X_low_dev,
        y_dev,
        params=low_params,
        n_estimators=low_n,
        n_jobs=args.n_jobs,
        random_state=model_seed,
    )
    low_prob = predict_probability(low_model, X_low_test)
    test_probabilities["xgboost_low_cost_preassessment"] = low_prob
    ablation = pd.DataFrame([
        classification_report_row(
            y_test,
            test_probabilities["xgboost"],
            split_name="untouched_internal_test",
            model_name="xgboost_full_feature_set",
        ),
        classification_report_row(
            y_test,
            low_prob,
            split_name="untouched_internal_test",
            model_name="xgboost_low_cost_preassessment",
        ),
    ])
    ablation["n_encoded_features"] = [X_test.shape[1], X_low_test.shape[1]]
    ablation["hyperparameters_retuned_separately"] = not args.skip_low_cost_retuning
    safe_to_csv(ablation, out / "low_cost_feature_ablation_internal_test.csv")

    paired_predictions = pd.DataFrame({
        "SA_Code": test_df["SA_Code"].astype(str).values,
        "y_true": y_test.values,
        **{f"prob_{name}": values for name, values in test_probabilities.items()},
    })
    safe_to_csv(paired_predictions, out / "internal_test_all_model_probabilities.csv")
    paired, paired_long = cluster_bootstrap_paired_model_differences(
        paired_predictions,
        group_col="SA_Code",
        y_col="y_true",
        primary_probability_col="prob_xgboost",
        comparator_probability_cols={
            name: f"prob_{name}" for name in baseline_final
        } | {"xgboost_low_cost_preassessment": "prob_xgboost_low_cost_preassessment"},
        split_name="untouched_internal_test",
        n_boot=args.ci_n_boot,
        random_state=args.ci_random_state,
        output_long=args.write_ci_long,
    )
    safe_to_csv(paired, out / "paired_model_comparison_sa_code_cluster_bootstrap_ci.csv")
    if paired_long is not None:
        safe_to_csv(paired_long, out / "paired_model_comparison_sa_code_cluster_bootstrap_long.csv")

    test_pred = pd.read_csv(out / prediction_files["internal_test"])
    if args.split_strategy == "sa_code":
        ci, long = cluster_bootstrap_classification_intervals(
            test_pred,
            group_col="SA_Code",
            probability_col="prob_xgboost",
            split_name="untouched_internal_test_raw",
            n_boot=args.ci_n_boot,
            random_state=args.ci_random_state,
            output_long=args.write_ci_long,
        )
        safe_to_csv(ci, out / "classification_metrics_sa_code_cluster_bootstrap_ci.csv")
        if long is not None:
            safe_to_csv(long, out / "classification_metrics_sa_code_cluster_bootstrap_long.csv")

    safe_to_csv(
        subgroup_classification_metrics(
            test_pred,
            group_columns=SUBGROUP_AUDIT_COLUMNS,
            probability_columns={"raw": "prob_xgboost"},
            min_n=args.subgroup_min_n,
        ),
        out / "internal_subgroup_metrics_raw.csv",
    )

    bundle_path = model_out / "xgboost_ber_b2_model.joblib"
    save_model_bundle(
        bundle_path,
        model=model,
        feature_builder=final_builder,
        metadata={
            "run_id": args.run_id,
            "target": TARGET_NAME,
            "primary_cohort": "TypeofRating=Existing only",
            "estimand": "eligible Existing-rating EPC records in the deposited snapshot",
            "unit_of_analysis": "EPC record",
            "property_deduplication": "not performed; no validated stable property id supplied",
            "split_strategy": args.split_strategy,
            "held_out_counties": held,
            "model_seed": model_seed,
            "best_parameters": best_params,
            "n_estimators": best_n,
            "tuning_method": "SA_Code_grouped_cross_validation_with_fold_specific_preprocessing",
            "tuning_folds": tuning_folds,
            "baseline_comparison_performed": True,
            "paired_cluster_bootstrap_comparison_performed": True,
            "low_cost_feature_ablation_performed": True,
            "low_cost_hyperparameters_retuned": not args.skip_low_cost_retuning,
            "candidate_feature_coverage": final_builder.candidate_feature_coverage_,
            "interpretation_warning": "Predictive associations only; not causal retrofit effects.",
        },
    )
    write_run_manifest(
        out / "run_manifest.json",
        run_id=args.run_id,
        stage="grouped_cv_internal_model_development_benchmarks_ablation",
        input_files=inputs + [args.analysis_plan, args.low_cost_feature_whitelist],
        feature_set=final_builder.feature_columns_,
        sizes={r: int((manifest["role"] == r).sum()) for r in manifest["role"].unique()},
        extra={
            "model": "XGBoost primary plus three baselines",
            "model_seed": model_seed,
            "model_bundle": str(bundle_path),
            "held_out_counties_pre_specified": held,
            "low_cost_ablation": True,
            "low_cost_retuned": not args.skip_low_cost_retuning,
            "grouped_cv_folds": tuning_folds,
            "unit_of_analysis": "EPC record",
        },
    )
    print(f"Internal development outputs saved to: {out.resolve()}")
    print(f"Model bundle: {bundle_path.resolve()}")


if __name__ == "__main__":
    main()
