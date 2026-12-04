#!/usr/bin/env python3
"""Optional Stage 02B: SA_Code split-seed sensitivity using frozen XGBoost settings."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.analysis_plan import load_analysis_plan
from ber_b2.features import FeatureBuilder, make_ber_b2_target
from ber_b2.metrics import classification_report_row
from ber_b2.models import fit_final_xgboost, predict_probability
from ber_b2.provenance import assert_no_leakage_sources, write_run_manifest
from ber_b2.quality import assert_primary_existing_cohort
from ber_b2.splits import make_five_role_split
from ber_b2.utils import safe_to_csv, write_json


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, low_memory=False)


def role_frame(df: pd.DataFrame, manifest: pd.DataFrame, role: str) -> pd.DataFrame:
    ids = set(manifest.loc[manifest["role"].eq(role), "__ber_row_id"].astype(str))
    return df[df["__ber_row_id"].astype(str).isin(ids)].copy()


def main() -> None:
    p = argparse.ArgumentParser(description="Repeat SA_Code grouped internal validation across frozen split seeds")
    p.add_argument("--validated-data", required=True)
    p.add_argument("--model-bundle", required=True, help="Primary model bundle supplying frozen XGBoost settings")
    p.add_argument("--analysis-plan", default="configs/final_analysis_plan.json")
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_02b_split_seed_sensitivity")
    p.add_argument("--seeds", default="", help="Optional comma-separated override")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--max-categories", type=int, default=40)
    p.add_argument("--min-category-count", type=int, default=25)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = load_analysis_plan(args.analysis_plan)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] or [int(x) for x in plan["split_seed_sensitivity"]]
    held_out = plan["external_holdout_counties"]
    model_seed = int(plan.get("fixed_model_seed", 42))
    schema = plan.get("feature_schema", {})
    df = read_table(args.validated_data)
    assert_primary_existing_cohort(df)
    df["below_B2"] = make_ber_b2_target(df)
    df = df[df["below_B2"].notna()].copy()

    primary = joblib.load(args.model_bundle)
    metadata = primary.get("metadata", {})
    best_params = metadata.get("best_parameters")
    n_estimators = metadata.get("n_estimators")
    if not best_params or not n_estimators:
        raise ValueError("Primary model bundle does not contain frozen best_parameters/n_estimators")

    rows = []
    split_profiles = []
    for seed in seeds:
        print(f"Split-seed sensitivity: seed {seed}")
        _, result = make_five_role_split(
            df,
            strategy="sa_code",
            held_out_counties=held_out,
            random_state=seed,
        )
        manifest = result["manifest"]
        train = pd.concat([
            role_frame(df, manifest, "train_fit"),
            role_frame(df, manifest, "hyperparameter_validation"),
        ], axis=0)
        test = role_frame(df, manifest, "internal_test")
        builder = FeatureBuilder(
            max_categories=args.max_categories,
            min_category_count=args.min_category_count,
            strict_schema=bool(schema.get("strict_transform_schema", True)),
            minimum_candidate_coverage=float(schema.get("minimum_candidate_feature_coverage", 0.80)),
        )
        X_train = builder.fit_transform(train)
        X_test = builder.transform(test)
        assert_no_leakage_sources(builder.encoded_to_source_)
        y_train = make_ber_b2_target(train).astype(int)
        y_test = make_ber_b2_target(test).astype(int)
        model = fit_final_xgboost(
            X_train,
            y_train,
            params=best_params,
            n_estimators=int(n_estimators),
            n_jobs=args.n_jobs,
            random_state=model_seed,
        )
        prob = predict_probability(model, X_test)
        row = classification_report_row(y_test, prob, split_name="split_seed_sensitivity_raw")
        row["split_seed"] = seed
        row["model_seed"] = model_seed
        row["n_train_development"] = len(train)
        row["n_internal_test"] = len(test)
        row["n_test_sa_codes"] = int(test["SA_Code"].nunique(dropna=True))
        rows.append(row)
        for role, profile in result["summary"]["roles"].items():
            split_profiles.append({"split_seed": seed, "role": role, **profile})

    metrics = pd.DataFrame(rows)
    safe_to_csv(metrics, out / "split_seed_sensitivity_metrics.csv")
    safe_to_csv(pd.DataFrame(split_profiles), out / "split_seed_role_profiles.csv")
    metric_cols = [
        "roc_auc", "pr_auc", "pr_auc_B2_or_better", "macro_pr_auc",
        "balanced_accuracy", "recall_below_B2",
        "specificity_B2_or_better", "brier_score", "log_loss", "ece_10bin",
    ]
    summary = []
    for metric in metric_cols:
        values = pd.to_numeric(metrics[metric], errors="coerce").dropna()
        summary.append({
            "metric": metric,
            "n_seeds": len(values),
            "mean": values.mean(),
            "sd": values.std(ddof=1),
            "minimum": values.min(),
            "maximum": values.max(),
        })
    safe_to_csv(pd.DataFrame(summary), out / "split_seed_sensitivity_summary.csv")
    write_json({
        "seeds": seeds,
        "hyperparameters_retuned_per_seed": False,
        "frozen_xgboost_parameters": best_params,
        "frozen_n_estimators": int(n_estimators),
        "external_holdout_counties": held_out,
        "purpose": "Isolate sensitivity to the SA_Code grouped split seed while holding model stochasticity fixed.",
        "fixed_model_seed": model_seed,
    }, out / "split_seed_sensitivity_manifest.json")
    write_run_manifest(
        out / "run_manifest.json",
        run_id="stage_02b_split_seed_sensitivity",
        stage="sa_code_grouped_split_seed_sensitivity",
        input_files=[args.validated_data, args.model_bundle, args.analysis_plan],
        sizes={"n_seeds": len(seeds), "n_rows": len(df)},
        extra={"seeds": seeds, "hyperparameters_retuned_per_seed": False, "fixed_model_seed": model_seed},
    )
    print(f"Split-seed sensitivity outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
