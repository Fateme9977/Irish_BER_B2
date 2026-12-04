#!/usr/bin/env python3
"""Stage 04: evaluate frozen XGBoost on complete canonical county holdouts.

Primary external estimates and SA_Code cluster-bootstrap confidence intervals
use the identical SA_Code-complete population. External rows without SA_Code
are evaluated separately as a sensitivity cohort and are never mixed into the
primary point estimates.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.analysis_plan import load_analysis_plan, normalise_county_name
from ber_b2.config import QUALITY_CONTROL_COLUMNS, SUBGROUP_AUDIT_COLUMNS
from ber_b2.decision_support import (
    add_decision_categories,
    decision_summary,
    decision_threshold_sensitivity,
)
from ber_b2.features import make_ber_b2_target
from ber_b2.metrics import (
    classification_report_row,
    cluster_bootstrap_classification_intervals,
    subgroup_classification_metrics,
)
from ber_b2.models import predict_probability
from ber_b2.provenance import write_run_manifest
from ber_b2.quality import assert_primary_existing_cohort
from ber_b2.splits import county_series
from ber_b2.uncertainty import (
    cluster_bootstrap_conformal_intervals,
    cluster_simultaneous_coverage_table,
    conformal_coverage_table,
    subgroup_conformal_coverage,
)
from ber_b2.utils import safe_to_csv, write_json


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, low_memory=False)


def sa_complete_mask(df: pd.DataFrame) -> pd.Series:
    if "SA_Code" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["SA_Code"].astype("string").str.strip().replace("", pd.NA).notna()


def build_predictions(part: pd.DataFrame, *, county: str, model, builder, uncertainty, audit_copy_columns: list[str]) -> pd.DataFrame:
    X = builder.transform(part)
    y = make_ber_b2_target(part).astype(int)
    raw = predict_probability(model, X)
    pred = pd.DataFrame({
        "__ber_row_id": part["__ber_row_id"].values,
        "UIDHex": part.get("UIDHex", pd.Series(pd.NA, index=part.index)).values,
        "SA_Code": part.get("SA_Code", pd.Series(pd.NA, index=part.index)).values,
        "County": county,
        "y_true": y.values,
        "raw_prob_below_B2": raw,
    })
    for col in audit_copy_columns:
        if col in part.columns and col not in pred.columns:
            pred[col] = part[col].values

    if uncertainty:
        calibrator = uncertainty["calibrator"]
        conformal = uncertainty["conformal"]
        calibrated = calibrator.transform(raw)
        sets = conformal.predict_sets(calibrated)
        if (sets["prediction_set_size"] == 0).any():
            raise AssertionError("Non-empty external conformal prediction produced an empty set")
        pred["prob_below_B2"] = calibrated
        pred = pd.concat([pred.reset_index(drop=True), sets.reset_index(drop=True)], axis=1)
        thresholds = uncertainty.get("decision_thresholds", {"low": 0.35, "high": 0.65})
        pred = add_decision_categories(pred, low=thresholds["low"], high=thresholds["high"])
    return pred


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate frozen XGBoost on pre-specified canonical Irish county holdouts")
    p.add_argument("--validated-data", required=True)
    p.add_argument("--model-bundle", required=True)
    p.add_argument("--split-manifest", default=None, help="Preferred: infer external_holdout rows from frozen split")
    p.add_argument("--held-out-counties", default="", help="Only for documented protocol overrides")
    p.add_argument("--analysis-plan", default="configs/final_analysis_plan.json")
    p.add_argument("--allow-analysis-plan-override", action="store_true")
    p.add_argument("--uncertainty-bundle", default=None, help="Stage 03 calibrated_conformal_bundle.joblib")
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_04_external_counties")
    p.add_argument("--ci-n-boot", type=int, default=1000)
    p.add_argument("--ci-random-state", type=int, default=42)
    p.add_argument("--write-ci-long", action="store_true")
    p.add_argument("--subgroup-min-n", type=int, default=100)
    args = p.parse_args()

    plan = load_analysis_plan(args.analysis_plan)
    planned_counties = set(plan["external_holdout_counties"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = read_table(args.validated_data)
    assert_primary_existing_cohort(df)
    bundle = joblib.load(args.model_bundle)
    model = bundle["model"]
    builder = bundle["feature_builder"]

    if args.split_manifest:
        manifest = pd.read_csv(args.split_manifest)
        ids = set(manifest.loc[manifest["role"].eq("external_holdout"), "__ber_row_id"].astype(str))
        external = df[df["__ber_row_id"].astype(str).isin(ids)].copy()
    else:
        counties = {normalise_county_name(x) for x in args.held_out_counties.split(",") if x.strip()}
        if not counties:
            counties = planned_counties
        if counties != planned_counties and not args.allow_analysis_plan_override:
            raise ValueError("External counties differ from the frozen analysis plan")
        external = df[county_series(df).isin(counties)].copy()
    if external.empty:
        raise RuntimeError("No external county rows were found. Use the frozen Stage 02 split manifest.")

    ext_counties = county_series(external)
    observed_counties = set(ext_counties.dropna().astype(str).unique())
    if observed_counties != planned_counties and not args.allow_analysis_plan_override:
        raise ValueError(
            f"External rows do not match frozen canonical county plan. Planned={sorted(planned_counties)}, "
            f"observed={sorted(observed_counties)}"
        )

    # Definitive leakage check against the complete validated dataset.
    all_counties = county_series(df)
    expected_ids = set(df.loc[all_counties.isin(planned_counties), "__ber_row_id"].astype(str))
    observed_ids = set(external["__ber_row_id"].astype(str))
    if expected_ids != observed_ids and not args.allow_analysis_plan_override:
        missing = len(expected_ids - observed_ids)
        extra = len(observed_ids - expected_ids)
        raise AssertionError(
            f"Canonical external holdout is incomplete or contaminated: missing={missing}, extra={extra}. "
            "Rerun Stage 02 using the corrected canonical county split."
        )

    uncertainty = joblib.load(args.uncertainty_bundle) if args.uncertainty_bundle else None
    audit_copy_columns = list(dict.fromkeys(SUBGROUP_AUDIT_COLUMNS + sorted(QUALITY_CONTROL_COLUMNS)))

    metric_rows: list[dict] = []
    metric_ci_frames: list[pd.DataFrame] = []
    coverage_frames: list[pd.DataFrame] = []
    coverage_exact_frames: list[pd.DataFrame] = []
    coverage_ci_frames: list[pd.DataFrame] = []
    coverage_exact_ci_frames: list[pd.DataFrame] = []
    cluster_coverage_frames: list[pd.DataFrame] = []
    cluster_coverage_exact_frames: list[pd.DataFrame] = []
    decision_frames: list[pd.DataFrame] = []
    decision_sensitivity_frames: list[pd.DataFrame] = []
    primary_predictions: list[pd.DataFrame] = []

    missing_metric_rows: list[dict] = []
    missing_coverage_frames: list[pd.DataFrame] = []
    missing_coverage_exact_frames: list[pd.DataFrame] = []
    missing_decision_frames: list[pd.DataFrame] = []
    missing_predictions: list[pd.DataFrame] = []
    population_rows: list[dict] = []

    for county in sorted(planned_counties):
        county_part = external.loc[ext_counties.eq(county)].copy()
        complete = sa_complete_mask(county_part)
        primary_part = county_part.loc[complete].copy()
        missing_part = county_part.loc[~complete].copy()
        population_rows.append({
            "eval_county": county,
            "external_total_n": int(len(county_part)),
            "primary_sa_complete_n": int(len(primary_part)),
            "missing_sa_sensitivity_n": int(len(missing_part)),
            "missing_sa_pct": float(100 * len(missing_part) / max(len(county_part), 1)),
            "primary_n_unique_sa_codes": int(primary_part["SA_Code"].nunique(dropna=True)) if len(primary_part) else 0,
        })
        if len(primary_part) < 100 or make_ber_b2_target(primary_part).nunique() < 2:
            raise ValueError(f"Primary external population for {county} is too small or contains one class")

        pred = build_predictions(
            primary_part, county=county, model=model, builder=builder,
            uncertainty=uncertainty, audit_copy_columns=audit_copy_columns,
        )
        pred["external_population"] = "primary_SA_Code_complete"
        y = pred["y_true"].to_numpy(int)

        raw_row = classification_report_row(y, pred["raw_prob_below_B2"], split_name="external_county_raw")
        raw_row.update({"eval_county": county, "external_population": "primary_SA_Code_complete"})
        metric_rows.append(raw_row)
        ci, long = cluster_bootstrap_classification_intervals(
            pred,
            group_col="SA_Code",
            probability_col="raw_prob_below_B2",
            split_name=f"external_{county}_raw",
            n_boot=args.ci_n_boot,
            random_state=args.ci_random_state,
            output_long=args.write_ci_long,
        )
        if set(ci["n_observations"].astype(int)) != {len(pred)}:
            raise AssertionError(f"Raw point estimate and CI populations differ for {county}")
        ci["eval_county"] = county
        ci["external_population"] = "primary_SA_Code_complete"
        metric_ci_frames.append(ci)
        if long is not None:
            safe_to_csv(long, out / f"external_{county}_raw_cluster_bootstrap_long.csv")

        if uncertainty:
            cal_row = classification_report_row(y, pred["prob_below_B2"], split_name="external_county_calibrated")
            cal_row.update({"eval_county": county, "external_population": "primary_SA_Code_complete"})
            metric_rows.append(cal_row)
            ci, long = cluster_bootstrap_classification_intervals(
                pred,
                group_col="SA_Code",
                probability_col="prob_below_B2",
                split_name=f"external_{county}_calibrated",
                n_boot=args.ci_n_boot,
                random_state=args.ci_random_state,
                output_long=args.write_ci_long,
            )
            if set(ci["n_observations"].astype(int)) != {len(pred)}:
                raise AssertionError(f"Calibrated point estimate and CI populations differ for {county}")
            ci["eval_county"] = county
            ci["external_population"] = "primary_SA_Code_complete"
            metric_ci_frames.append(ci)
            if long is not None:
                safe_to_csv(long, out / f"external_{county}_calibrated_cluster_bootstrap_long.csv")

            coverage = conformal_coverage_table(y, pred, view="operational")
            coverage["eval_county"] = county
            coverage["external_population"] = "primary_SA_Code_complete"
            coverage_frames.append(coverage)
            coverage_exact = conformal_coverage_table(y, pred, view="exact")
            coverage_exact["eval_county"] = county
            coverage_exact["external_population"] = "primary_SA_Code_complete"
            coverage_exact_frames.append(coverage_exact)
            cluster_coverage = cluster_simultaneous_coverage_table(
                y, pred, pred["SA_Code"], view="operational", nominal_coverage=None
            )
            cluster_coverage["eval_county"] = county
            cluster_coverage["external_population"] = "primary_SA_Code_complete"
            cluster_coverage["inferential_status"] = "empirical_transportability_only_no_nominal_guarantee"
            cluster_coverage_frames.append(cluster_coverage)
            cluster_coverage_exact = cluster_simultaneous_coverage_table(
                y, pred, pred["SA_Code"], view="exact", nominal_coverage=None
            )
            cluster_coverage_exact["eval_county"] = county
            cluster_coverage_exact["external_population"] = "primary_SA_Code_complete"
            cluster_coverage_exact["inferential_status"] = "empirical_transportability_only_no_nominal_guarantee"
            cluster_coverage_exact_frames.append(cluster_coverage_exact)
            for view, target_frames in [
                ("operational", coverage_ci_frames),
                ("exact", coverage_exact_ci_frames),
            ]:
                cov_ci, cov_long = cluster_bootstrap_conformal_intervals(
                    pred,
                    group_col="SA_Code",
                    n_boot=args.ci_n_boot,
                    random_state=args.ci_random_state,
                    output_long=args.write_ci_long,
                    view=view,
                )
                if set(cov_ci["n_observations"].astype(int)) != {len(pred)}:
                    raise AssertionError(f"{view} conformal point estimate and CI populations differ for {county}")
                cov_ci["eval_county"] = county
                cov_ci["external_population"] = "primary_SA_Code_complete"
                target_frames.append(cov_ci)
                if cov_long is not None:
                    safe_to_csv(cov_long, out / f"external_{county}_conformal_{view}_cluster_bootstrap_long.csv")

            decisions = decision_summary(pred)
            decisions["eval_county"] = county
            decisions["external_population"] = "primary_SA_Code_complete"
            decision_frames.append(decisions)
            threshold_pairs = [tuple(pair) for pair in uncertainty.get("decision_threshold_sensitivity", [])]
            if threshold_pairs:
                ds = decision_threshold_sensitivity(pred, threshold_pairs=threshold_pairs)
                ds["eval_county"] = county
                ds["external_population"] = "primary_SA_Code_complete"
                decision_sensitivity_frames.append(ds)
        primary_predictions.append(pred)

        # Missing-SA external records are retained as a separate point-estimate
        # sensitivity cohort. No SA_Code cluster CI is claimed for this group.
        if len(missing_part):
            miss_pred = build_predictions(
                missing_part, county=county, model=model, builder=builder,
                uncertainty=uncertainty, audit_copy_columns=audit_copy_columns,
            )
            miss_pred["external_population"] = "missing_SA_Code_sensitivity"
            miss_y = miss_pred["y_true"].to_numpy(int)
            if pd.Series(miss_y).nunique() >= 2:
                row = classification_report_row(miss_y, miss_pred["raw_prob_below_B2"], split_name="external_missing_sa_raw")
                row.update({"eval_county": county, "external_population": "missing_SA_Code_sensitivity", "confidence_interval": "not_available_no_SA_Code"})
                missing_metric_rows.append(row)
                if uncertainty:
                    row = classification_report_row(miss_y, miss_pred["prob_below_B2"], split_name="external_missing_sa_calibrated")
                    row.update({"eval_county": county, "external_population": "missing_SA_Code_sensitivity", "confidence_interval": "not_available_no_SA_Code"})
                    missing_metric_rows.append(row)
                    cov = conformal_coverage_table(miss_y, miss_pred, view="operational")
                    cov["eval_county"] = county
                    cov["external_population"] = "missing_SA_Code_sensitivity"
                    missing_coverage_frames.append(cov)
                    cov_exact = conformal_coverage_table(miss_y, miss_pred, view="exact")
                    cov_exact["eval_county"] = county
                    cov_exact["external_population"] = "missing_SA_Code_sensitivity"
                    missing_coverage_exact_frames.append(cov_exact)
                    dec = decision_summary(miss_pred)
                    dec["eval_county"] = county
                    dec["external_population"] = "missing_SA_Code_sensitivity"
                    missing_decision_frames.append(dec)
            missing_predictions.append(miss_pred)

    predictions = pd.concat(primary_predictions, ignore_index=True)
    safe_to_csv(pd.DataFrame(population_rows), out / "external_population_profile.csv")
    safe_to_csv(pd.DataFrame(metric_rows), out / "external_county_metrics.csv")
    safe_to_csv(pd.concat(metric_ci_frames, ignore_index=True), out / "external_county_metrics_sa_code_cluster_bootstrap_ci.csv")
    safe_to_csv(predictions, out / "external_county_predictions.csv")
    if coverage_frames:
        safe_to_csv(pd.concat(coverage_frames, ignore_index=True), out / "external_county_conformal_coverage.csv")
        safe_to_csv(pd.concat(coverage_frames, ignore_index=True), out / "external_county_conformal_coverage_operational.csv")
    if coverage_exact_frames:
        safe_to_csv(pd.concat(coverage_exact_frames, ignore_index=True), out / "external_county_conformal_coverage_exact.csv")
    if cluster_coverage_frames:
        safe_to_csv(pd.concat(cluster_coverage_frames, ignore_index=True), out / "external_county_cluster_simultaneous_coverage_operational.csv")
    if cluster_coverage_exact_frames:
        safe_to_csv(pd.concat(cluster_coverage_exact_frames, ignore_index=True), out / "external_county_cluster_simultaneous_coverage_exact.csv")
    if coverage_ci_frames:
        safe_to_csv(pd.concat(coverage_ci_frames, ignore_index=True), out / "external_county_conformal_coverage_cluster_bootstrap_ci.csv")
        safe_to_csv(pd.concat(coverage_ci_frames, ignore_index=True), out / "external_county_conformal_coverage_operational_cluster_bootstrap_ci.csv")
    if coverage_exact_ci_frames:
        safe_to_csv(pd.concat(coverage_exact_ci_frames, ignore_index=True), out / "external_county_conformal_coverage_exact_cluster_bootstrap_ci.csv")
    if decision_frames:
        safe_to_csv(pd.concat(decision_frames, ignore_index=True), out / "external_county_decision_summary.csv")
    if decision_sensitivity_frames:
        safe_to_csv(pd.concat(decision_sensitivity_frames, ignore_index=True), out / "external_county_decision_threshold_sensitivity.csv")

    if missing_predictions:
        missing_all = pd.concat(missing_predictions, ignore_index=True)
        safe_to_csv(missing_all, out / "external_missing_sa_sensitivity_predictions.csv")
        safe_to_csv(pd.DataFrame(missing_metric_rows), out / "external_missing_sa_sensitivity_metrics.csv")
        if missing_coverage_frames:
            safe_to_csv(pd.concat(missing_coverage_frames, ignore_index=True), out / "external_missing_sa_sensitivity_conformal_coverage.csv")
            safe_to_csv(pd.concat(missing_coverage_frames, ignore_index=True), out / "external_missing_sa_sensitivity_conformal_coverage_operational.csv")
        if missing_coverage_exact_frames:
            safe_to_csv(pd.concat(missing_coverage_exact_frames, ignore_index=True), out / "external_missing_sa_sensitivity_conformal_coverage_exact.csv")
        if missing_decision_frames:
            safe_to_csv(pd.concat(missing_decision_frames, ignore_index=True), out / "external_missing_sa_sensitivity_decision_summary.csv")

    probability_columns = {"raw": "raw_prob_below_B2"}
    if "prob_below_B2" in predictions.columns:
        probability_columns["calibrated"] = "prob_below_B2"
    safe_to_csv(
        subgroup_classification_metrics(
            predictions,
            group_columns=SUBGROUP_AUDIT_COLUMNS + ["County"],
            probability_columns=probability_columns,
            min_n=args.subgroup_min_n,
        ),
        out / "external_subgroup_performance_and_calibration.csv",
    )
    if "prediction_set_size" in predictions.columns:
        subgroup_op = subgroup_conformal_coverage(
            predictions,
            group_columns=SUBGROUP_AUDIT_COLUMNS + ["County"],
            min_n=args.subgroup_min_n,
            view="operational",
        )
        subgroup_exact = subgroup_conformal_coverage(
            predictions,
            group_columns=SUBGROUP_AUDIT_COLUMNS + ["County"],
            min_n=args.subgroup_min_n,
            view="exact",
        )
        safe_to_csv(subgroup_op, out / "external_subgroup_conformal_coverage.csv")
        safe_to_csv(subgroup_op, out / "external_subgroup_conformal_coverage_operational.csv")
        safe_to_csv(subgroup_exact, out / "external_subgroup_conformal_coverage_exact.csv")

    pooled_rows = [classification_report_row(
        predictions["y_true"], predictions["raw_prob_below_B2"], split_name="external_pooled_raw_primary_sa_complete"
    )]
    if "prob_below_B2" in predictions.columns:
        pooled_rows.append(classification_report_row(
            predictions["y_true"], predictions["prob_below_B2"], split_name="external_pooled_calibrated_primary_sa_complete"
        ))
    safe_to_csv(pd.DataFrame(pooled_rows), out / "external_pooled_metrics_supplementary.csv")

    write_json({
        "analysis_plan": str(Path(args.analysis_plan)),
        "planned_external_counties": sorted(planned_counties),
        "observed_external_counties": sorted(observed_counties),
        "canonical_county_source_priority": "County then canonicalised CountyName fallback",
        "all_rows_from_planned_counties_held_out": True,
        "primary_external_population": "SA_Code-complete rows only",
        "point_estimates_and_CI_same_population": True,
        "missing_SA_Code_external_rows": "reported separately as sensitivity without SA_Code cluster CI",
        "county_selection_based_on_model_results": False,
        "protocol_override": bool(args.allow_analysis_plan_override),
        "conformal_coverage_interpretation": "empirical transportability coverage only; no nominal guarantee under geographic shift",
        "nominal_conformal_coverage_claim_permitted": False,
    }, out / "external_validation_plan_manifest.json")
    write_run_manifest(
        out / "run_manifest.json",
        run_id="external_counties",
        stage="external_county_evaluation",
        input_files=[args.validated_data, args.model_bundle, args.split_manifest, args.uncertainty_bundle, args.analysis_plan],
        sizes={
            "external_total_rows": len(external),
            "primary_sa_complete_rows": len(predictions),
            "missing_sa_sensitivity_rows": int((~sa_complete_mask(external)).sum()),
            "counties": int(ext_counties.nunique()),
        },
        extra={
            "model_refit_on_external_data": False,
            "uncertainty_bundle_used": bool(uncertainty),
            "county_specific_reporting_primary": True,
            "external_counties_pre_specified": sorted(planned_counties),
            "canonical_county_leakage_check_passed": True,
            "publisher_outlier_filters_reapplied": False,
            "primary_point_estimate_and_ci_population": "identical SA_Code-complete records",
            "primary_cohort": "TypeofRating=Existing",
            "conformal_reporting": "exact and operational empirical transportability views; no external nominal guarantee",
            "nominal_conformal_coverage_claim_permitted": False,
            "ci_bootstrap_unit": "SA_Code",
            "ci_bootstrap_repetitions": args.ci_n_boot,
        },
    )
    print(f"External county outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
