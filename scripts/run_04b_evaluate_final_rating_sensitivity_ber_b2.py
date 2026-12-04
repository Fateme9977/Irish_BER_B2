#!/usr/bin/env python3
"""Stage 04B: evaluate the Existing-trained model on Final ratings as OOD sensitivity.

Final ratings are deliberately excluded from the primary retrofit cohort. This
stage applies the frozen Existing-rating model, calibrator, and conformal
thresholds without refitting. Results are descriptive transportability checks,
not part of the primary estimand.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.analysis_plan import load_analysis_plan
from ber_b2.config import QUALITY_CONTROL_COLUMNS, SUBGROUP_AUDIT_COLUMNS
from ber_b2.decision_support import add_decision_categories, decision_summary
from ber_b2.features import make_ber_b2_target
from ber_b2.metrics import classification_report_row, cluster_bootstrap_classification_intervals
from ber_b2.models import predict_probability
from ber_b2.provenance import write_run_manifest
from ber_b2.splits import county_series
from ber_b2.uncertainty import (
    cluster_bootstrap_conformal_intervals,
    cluster_simultaneous_coverage_table,
    conformal_coverage_table,
    subgroup_conformal_coverage,
)
from ber_b2.utils import normalise_token, safe_to_csv, write_json


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, low_memory=False)


def sa_complete_mask(df: pd.DataFrame) -> pd.Series:
    if "SA_Code" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["SA_Code"].astype("string").str.strip().replace("", pd.NA).notna()


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate frozen Existing-rating XGBoost on Final ratings")
    p.add_argument("--final-sensitivity-data", required=True)
    p.add_argument("--model-bundle", required=True)
    p.add_argument("--uncertainty-bundle", required=True)
    p.add_argument("--analysis-plan", default="configs/final_analysis_plan.json")
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_04b_final_rating_sensitivity")
    p.add_argument("--ci-n-boot", type=int, default=1000)
    p.add_argument("--ci-random-state", type=int, default=42)
    p.add_argument("--subgroup-min-n", type=int, default=100)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = load_analysis_plan(args.analysis_plan)
    holdouts = set(plan["external_holdout_counties"])

    df = read_table(args.final_sensitivity_data)
    if "TypeofRating" not in df.columns:
        raise ValueError("Final sensitivity data must contain TypeofRating")
    observed_types = set(df["TypeofRating"].map(normalise_token).dropna().astype(str).unique())
    if observed_types != {"FINAL"}:
        raise ValueError(f"Final sensitivity dataset must contain only TypeofRating=Final; observed={sorted(observed_types)}")
    if df.empty:
        raise ValueError("Final sensitivity dataset is empty")

    model_bundle = joblib.load(args.model_bundle)
    uncertainty = joblib.load(args.uncertainty_bundle)
    model = model_bundle["model"]
    builder = model_bundle["feature_builder"]
    calibrator = uncertainty["calibrator"]
    conformal = uncertainty["conformal"]
    thresholds = uncertainty.get("decision_thresholds", {"low": 0.35, "high": 0.65})

    X = builder.transform(df)
    y = make_ber_b2_target(df).astype(int)
    raw = predict_probability(model, X)
    calibrated = calibrator.transform(raw)
    sets = conformal.predict_sets(calibrated)

    pred = pd.DataFrame({
        "__ber_row_id": df["__ber_row_id"].values,
        "UIDHex": df.get("UIDHex", pd.Series(pd.NA, index=df.index)).values,
        "SA_Code": df.get("SA_Code", pd.Series(pd.NA, index=df.index)).values,
        "County": county_series(df).values,
        "y_true": y.values,
        "raw_prob_below_B2": raw,
        "prob_below_B2": calibrated,
        "sensitivity_population": "TypeofRating_Final",
    })
    for col in list(dict.fromkeys(SUBGROUP_AUDIT_COLUMNS + sorted(QUALITY_CONTROL_COLUMNS))):
        if col in df.columns and col not in pred.columns:
            pred[col] = df[col].values
    pred = pd.concat([pred.reset_index(drop=True), sets.reset_index(drop=True)], axis=1)
    pred = add_decision_categories(pred, low=thresholds["low"], high=thresholds["high"])
    pred["geographic_scope"] = pred["County"].map(
        lambda c: "pre_specified_external_counties" if c in holdouts else "development_counties"
    )
    safe_to_csv(pred, out / "final_rating_sensitivity_predictions.csv")

    population_rows = []
    metric_rows = []
    metric_ci_frames = []
    coverage_op_frames = []
    coverage_exact_frames = []
    coverage_op_ci_frames = []
    coverage_exact_ci_frames = []
    cluster_coverage_op_frames = []
    cluster_coverage_exact_frames = []
    decision_frames = []

    scopes: list[tuple[str, pd.Series]] = [
        ("all_final_ratings", pd.Series(True, index=pred.index)),
        ("development_counties_final", pred["geographic_scope"].eq("development_counties")),
        ("external_counties_final", pred["geographic_scope"].eq("pre_specified_external_counties")),
    ]
    for county in sorted(pred["County"].dropna().astype(str).unique()):
        scopes.append((f"county::{county}", pred["County"].eq(county)))

    for scope, mask in scopes:
        part_all = pred.loc[mask].copy()
        complete = sa_complete_mask(part_all)
        part = part_all.loc[complete].copy()
        population_rows.append({
            "scope": scope,
            "all_final_n": int(len(part_all)),
            "sa_complete_n": int(len(part)),
            "missing_sa_n": int((~complete).sum()),
            "below_B2_rate_all": float(part_all["y_true"].mean()) if len(part_all) else float("nan"),
            "n_unique_sa_codes": int(part["SA_Code"].nunique(dropna=True)) if len(part) else 0,
        })
        if len(part) < 100 or part["y_true"].nunique() < 2:
            continue
        for version, prob_col in [("raw", "raw_prob_below_B2"), ("calibrated", "prob_below_B2")]:
            row = classification_report_row(part["y_true"], part[prob_col], split_name=f"final_sensitivity_{version}")
            row.update({"scope": scope, "population": "SA_Code_complete_Final_ratings"})
            metric_rows.append(row)
            if part["SA_Code"].nunique(dropna=True) >= 10:
                ci, _ = cluster_bootstrap_classification_intervals(
                    part,
                    group_col="SA_Code",
                    probability_col=prob_col,
                    split_name=f"final_sensitivity_{scope}_{version}",
                    n_boot=args.ci_n_boot,
                    random_state=args.ci_random_state,
                )
                ci["scope"] = scope
                ci["probability_version"] = version
                metric_ci_frames.append(ci)
        cov_op = conformal_coverage_table(part["y_true"], part, view="operational")
        cov_op["scope"] = scope
        coverage_op_frames.append(cov_op)
        cov_exact = conformal_coverage_table(part["y_true"], part, view="exact")
        cov_exact["scope"] = scope
        coverage_exact_frames.append(cov_exact)
        cluster_cov_op = cluster_simultaneous_coverage_table(
            part["y_true"], part, part["SA_Code"], view="operational", nominal_coverage=None
        )
        cluster_cov_op["scope"] = scope
        cluster_cov_op["inferential_status"] = "out_of_population_empirical_only"
        cluster_coverage_op_frames.append(cluster_cov_op)
        cluster_cov_exact = cluster_simultaneous_coverage_table(
            part["y_true"], part, part["SA_Code"], view="exact", nominal_coverage=None
        )
        cluster_cov_exact["scope"] = scope
        cluster_cov_exact["inferential_status"] = "out_of_population_empirical_only"
        cluster_coverage_exact_frames.append(cluster_cov_exact)
        if part["SA_Code"].nunique(dropna=True) >= 10:
            for view, target in [("operational", coverage_op_ci_frames), ("exact", coverage_exact_ci_frames)]:
                ci, _ = cluster_bootstrap_conformal_intervals(
                    part,
                    group_col="SA_Code",
                    n_boot=args.ci_n_boot,
                    random_state=args.ci_random_state,
                    view=view,
                )
                ci["scope"] = scope
                target.append(ci)
        dec = decision_summary(part)
        dec["scope"] = scope
        decision_frames.append(dec)

    safe_to_csv(pd.DataFrame(population_rows), out / "final_rating_sensitivity_population_profile.csv")
    safe_to_csv(pd.DataFrame(metric_rows), out / "final_rating_sensitivity_metrics.csv")
    if metric_ci_frames:
        safe_to_csv(pd.concat(metric_ci_frames, ignore_index=True), out / "final_rating_sensitivity_metrics_sa_code_cluster_bootstrap_ci.csv")
    if coverage_op_frames:
        safe_to_csv(pd.concat(coverage_op_frames, ignore_index=True), out / "final_rating_sensitivity_conformal_coverage_operational.csv")
    if coverage_exact_frames:
        safe_to_csv(pd.concat(coverage_exact_frames, ignore_index=True), out / "final_rating_sensitivity_conformal_coverage_exact.csv")
    if cluster_coverage_op_frames:
        safe_to_csv(pd.concat(cluster_coverage_op_frames, ignore_index=True), out / "final_rating_sensitivity_cluster_simultaneous_coverage_operational.csv")
    if cluster_coverage_exact_frames:
        safe_to_csv(pd.concat(cluster_coverage_exact_frames, ignore_index=True), out / "final_rating_sensitivity_cluster_simultaneous_coverage_exact.csv")
    if coverage_op_ci_frames:
        safe_to_csv(pd.concat(coverage_op_ci_frames, ignore_index=True), out / "final_rating_sensitivity_conformal_coverage_operational_ci.csv")
    if coverage_exact_ci_frames:
        safe_to_csv(pd.concat(coverage_exact_ci_frames, ignore_index=True), out / "final_rating_sensitivity_conformal_coverage_exact_ci.csv")
    if decision_frames:
        safe_to_csv(pd.concat(decision_frames, ignore_index=True), out / "final_rating_sensitivity_decision_summary.csv")

    subgroup_op = subgroup_conformal_coverage(
        pred.loc[sa_complete_mask(pred)].copy(),
        group_columns=SUBGROUP_AUDIT_COLUMNS + ["County", "geographic_scope"],
        min_n=args.subgroup_min_n,
        view="operational",
    )
    subgroup_exact = subgroup_conformal_coverage(
        pred.loc[sa_complete_mask(pred)].copy(),
        group_columns=SUBGROUP_AUDIT_COLUMNS + ["County", "geographic_scope"],
        min_n=args.subgroup_min_n,
        view="exact",
    )
    safe_to_csv(subgroup_op, out / "final_rating_sensitivity_subgroup_conformal_operational.csv")
    safe_to_csv(subgroup_exact, out / "final_rating_sensitivity_subgroup_conformal_exact.csv")

    write_json({
        "primary_model_training_cohort": "TypeofRating=Existing",
        "sensitivity_cohort": "TypeofRating=Final",
        "model_refit": False,
        "calibrator_refit": False,
        "conformal_refit": False,
        "interpretation": "Out-of-population transportability sensitivity; not part of the primary retrofit estimand.",
        "exact_conformal_used_for_nominal_coverage_claims": False,
        "conformal_coverage_interpretation": "empirical out-of-population sensitivity only; no nominal guarantee",
        "operational_nonempty_policy": "least_nonconforming_singleton",
    }, out / "final_rating_sensitivity_manifest.json")
    write_run_manifest(
        out / "run_manifest.json",
        run_id="stage_04b_final_rating_sensitivity",
        stage="frozen_model_out_of_population_final_rating_sensitivity",
        input_files=[args.final_sensitivity_data, args.model_bundle, args.uncertainty_bundle, args.analysis_plan],
        sizes={"final_rating_rows": len(df), "sa_complete_rows": int(sa_complete_mask(df).sum())},
        extra={
            "primary_cohort": "Existing ratings",
            "sensitivity_cohort": "Final ratings",
            "model_refit": False,
            "cluster_bootstrap_unit": "SA_Code",
            "cluster_bootstrap_repetitions": args.ci_n_boot,
            "nominal_conformal_coverage_claim_permitted": False,
        },
    )
    print(f"Final-rating sensitivity outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
