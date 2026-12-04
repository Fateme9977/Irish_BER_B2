#!/usr/bin/env python3
"""Stage 04C: repeated leave-one-county-out geographic sensitivity.

The default strict_nested mode tunes XGBoost only within the counties retained
for each iteration. This prevents the held-out county from influencing feature
preprocessing, hyperparameter selection, early stopping, or model fitting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.analysis_plan import load_analysis_plan
from ber_b2.config import DEFAULT_XGBOOST_GRID
from ber_b2.features import FeatureBuilder, make_ber_b2_target
from ber_b2.metrics import classification_report_row
from ber_b2.models import fit_final_xgboost, predict_probability, tune_xgboost_group_cv
from ber_b2.provenance import assert_no_leakage_sources, write_run_manifest
from ber_b2.quality import assert_primary_existing_cohort
from ber_b2.splits import county_series
from ber_b2.utils import safe_to_csv, write_json


def read_table(path):
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, low_memory=False)


def make_builder(plan: dict) -> FeatureBuilder:
    schema = plan.get("feature_schema", {})
    return FeatureBuilder(
        strict_schema=bool(schema.get("strict_transform_schema", True)),
        minimum_candidate_coverage=float(schema.get("minimum_candidate_feature_coverage", 0.80)),
    )


def main():
    p = argparse.ArgumentParser(description="Repeated leave-one-county-out validation")
    p.add_argument("--validated-data", required=True)
    p.add_argument("--model-bundle", default="", help="Required only in frozen_primary mode")
    p.add_argument("--analysis-plan", default="configs/final_analysis_plan.json")
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_04c_leave_one_county_out")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--counties", default="", help="Optional comma-separated subset for smoke tests")
    p.add_argument("--minimum-rows", type=int, default=None)
    p.add_argument("--minimum-class-count", type=int, default=None)
    p.add_argument("--mode", choices=["strict_nested", "frozen_primary"], default=None)
    p.add_argument("--tuning-folds", type=int, default=None)
    p.add_argument("--max-tuning-candidates", type=int, default=None)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = load_analysis_plan(args.analysis_plan)
    spec = plan.get("leave_one_county_out_sensitivity", {})
    mode = args.mode or str(spec.get("mode", "strict_nested"))
    if mode not in {"strict_nested", "frozen_primary"}:
        raise ValueError(f"Unsupported LOCO mode: {mode}")

    df = read_table(args.validated_data)
    assert_primary_existing_cohort(df)
    df["below_B2"] = make_ber_b2_target(df)
    df["__county_eval"] = county_series(df)
    df["SA_Code"] = df["SA_Code"].astype("string").str.strip().replace("", pd.NA)
    df = df.loc[df["below_B2"].notna() & df["__county_eval"].notna() & df["SA_Code"].notna()].copy()

    min_rows = int(args.minimum_rows if args.minimum_rows is not None else spec.get("minimum_rows", 500))
    min_class = int(
        args.minimum_class_count if args.minimum_class_count is not None else spec.get("minimum_class_count", 50)
    )
    eligible: list[str] = []
    for county, part in df.groupby("__county_eval"):
        counts = part["below_B2"].value_counts()
        if (
            len(part) >= min_rows
            and all(int(counts.get(c, 0)) >= min_class for c in [0, 1])
            and part["SA_Code"].nunique() >= 10
        ):
            eligible.append(str(county))
    if args.counties:
        wanted = {x.strip() for x in args.counties.split(",") if x.strip()}
        eligible = [c for c in eligible if c in wanted]
    if not eligible:
        raise ValueError("No counties meet the pre-specified LOCO eligibility rules")

    seed = int(spec.get("model_seed", plan.get("fixed_model_seed", 42)))
    folds = int(args.tuning_folds or spec.get("group_cv_folds", plan.get("xgboost_tuning", {}).get("group_cv_folds", 3)))
    frozen_params = None
    frozen_n_estimators = None
    if mode == "frozen_primary":
        if not args.model_bundle:
            raise ValueError("--model-bundle is required in frozen_primary mode")
        primary = joblib.load(args.model_bundle)
        meta = primary.get("metadata", {})
        frozen_params = meta.get("best_parameters")
        frozen_n_estimators = int(meta.get("n_estimators", 0))
        if not frozen_params or frozen_n_estimators <= 0:
            raise ValueError("Primary model bundle lacks frozen settings")

    rows: list[dict] = []
    profiles: list[dict] = []
    tuning_folds_all: list[pd.DataFrame] = []
    tuning_summary_all: list[pd.DataFrame] = []
    selected_rows: list[dict] = []

    for i, county in enumerate(sorted(eligible), start=1):
        print(f"LOCO county {i}/{len(eligible)}: {county} [{mode}]")
        train = df.loc[~df["__county_eval"].eq(county)].copy()
        test = df.loc[df["__county_eval"].eq(county)].copy()
        if train["below_B2"].nunique() < 2 or train["SA_Code"].nunique() < folds:
            raise ValueError(f"Insufficient training diversity for held-out county {county}")

        if mode == "strict_nested":
            fold_table, summary, params, n_estimators = tune_xgboost_group_cv(
                train,
                train["below_B2"].astype(int),
                train["SA_Code"],
                builder_factory=lambda: make_builder(plan),
                grid=DEFAULT_XGBOOST_GRID,
                n_splits=folds,
                max_candidates=args.max_tuning_candidates,
                n_jobs=args.n_jobs,
                random_state=seed,
            )
            fold_table.insert(0, "held_out_county", county)
            summary.insert(0, "held_out_county", county)
            tuning_folds_all.append(fold_table)
            tuning_summary_all.append(summary)
        else:
            params = dict(frozen_params)
            n_estimators = int(frozen_n_estimators)

        builder = make_builder(plan)
        X_train = builder.fit_transform(train)
        X_test = builder.transform(test)
        assert_no_leakage_sources(builder.encoded_to_source_)
        model = fit_final_xgboost(
            X_train,
            train["below_B2"].astype(int),
            params=params,
            n_estimators=n_estimators,
            n_jobs=args.n_jobs,
            random_state=seed,
        )
        prob = predict_probability(model, X_test)
        row = classification_report_row(
            test["below_B2"].astype(int),
            prob,
            split_name="leave_one_county_out",
            model_name="xgboost_nested_county" if mode == "strict_nested" else "xgboost_frozen_primary",
        )
        row.update({
            "held_out_county": county,
            "loco_mode": mode,
            "n_train": int(len(train)),
            "n_test_sa_codes": int(test["SA_Code"].nunique()),
            "n_estimators": int(n_estimators),
            "held_out_county_used_for_tuning": False if mode == "strict_nested" else True,
        })
        rows.append(row)
        profiles.append({
            "held_out_county": county,
            "n_test": int(len(test)),
            "below_B2_rate": float(test["below_B2"].mean()),
            "n_sa_codes": int(test["SA_Code"].nunique()),
        })
        selected_rows.append({
            "held_out_county": county,
            "loco_mode": mode,
            "n_estimators": int(n_estimators),
            "best_parameters_json": json.dumps(params, sort_keys=True),
        })

    metrics = pd.DataFrame(rows)
    safe_to_csv(metrics, out / "leave_one_county_out_metrics.csv")
    safe_to_csv(pd.DataFrame(profiles), out / "leave_one_county_out_population_profile.csv")
    safe_to_csv(pd.DataFrame(selected_rows), out / "leave_one_county_out_selected_models.csv")
    if tuning_folds_all:
        safe_to_csv(pd.concat(tuning_folds_all, ignore_index=True), out / "leave_one_county_out_tuning_fold_metrics.csv")
        safe_to_csv(pd.concat(tuning_summary_all, ignore_index=True), out / "leave_one_county_out_tuning_summary.csv")

    numeric = [
        "roc_auc",
        "pr_auc",
        "pr_auc_B2_or_better",
        "macro_pr_auc",
        "balanced_accuracy",
        "brier_score",
        "log_loss",
        "ece_10bin",
        "ece_adaptive_10bin",
    ]
    summary_rows = []
    for col in numeric:
        values = pd.to_numeric(metrics[col], errors="coerce").dropna()
        summary_rows.append({
            "metric": col,
            "n_counties": int(len(values)),
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
            "median": float(values.median()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        })
    safe_to_csv(pd.DataFrame(summary_rows), out / "leave_one_county_out_summary.csv")

    write_json({
        "eligible_counties": sorted(eligible),
        "eligibility": {"minimum_rows": min_rows, "minimum_class_count_each": min_class},
        "mode": mode,
        "held_out_county_used_for_tuning": False if mode == "strict_nested" else True,
        "group_cv_folds": folds if mode == "strict_nested" else None,
        "maximum_tuning_candidates": args.max_tuning_candidates,
        "fixed_model_seed": seed,
        "interpretation": (
            "Strict nested repeated geographic validation; each held-out county is absent from preprocessing, tuning, and fitting."
            if mode == "strict_nested"
            else "Faster descriptive sensitivity using primary hyperparameters that may have been informed by the held-out county."
        ),
    }, out / "leave_one_county_out_manifest.json")
    inputs = [args.validated_data, args.analysis_plan]
    if args.model_bundle:
        inputs.append(args.model_bundle)
    write_run_manifest(
        out / "run_manifest.json",
        run_id="stage_04c_leave_one_county_out",
        stage="repeated_county_transportability_sensitivity",
        input_files=inputs,
        sizes={"n_rows": len(df), "n_counties": len(eligible)},
        extra={
            "mode": mode,
            "held_out_county_used_for_tuning": False if mode == "strict_nested" else True,
            "model_seed": seed,
        },
    )
    print(f"LOCO outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
