#!/usr/bin/env python3
"""Stage 02C: leakage-safe temporal reliability analysis for Irish BER B2 prediction.

This stage implements two complementary temporal pathways that answer different
questions and must not be conflated:

1) ``frozen_anchor``
   A model is developed using data available no later than two years before the
   first test year, a probability calibrator is fitted on the immediately
   preceding year, and that *same frozen model + calibrator* is evaluated on
   every requested future test year.  This pathway directly measures temporal
   deterioration/transport of one fixed pipeline.

2) ``rolling_pretest``
   For each test year t, model development uses only years <= t-2, probability
   calibration uses year t-1, and evaluation uses year t exactly once.  This
   pathway measures the reliability of a realistic annually updated deployment
   strategy without any test-year reuse.

For both pathways:
- external geographic holdout counties remain excluded when specified by the
  frozen analysis plan;
- hyperparameter tuning is SA-Code-grouped and uses fold-specific preprocessing;
- the probability calibrator is fitted only on the pre-test calibration year;
- by default, SA-Code clusters present in the calibration year are excluded
  from model development, keeping model fitting and calibration cluster-disjoint;
- test-year records are never used for preprocessing, tuning, fitting, or
  calibration;
- uncertainty intervals are obtained by SA-Code cluster bootstrap.

The default requested test years are 2021, 2022, and 2023 because those are the
pre-specified matched temporal extensions described in the manuscript.  They
can be overridden explicitly with ``--test-years`` or via a
``matched_temporal_validation.test_years`` field in the analysis plan.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.analysis_plan import load_analysis_plan
from ber_b2.config import DEFAULT_XGBOOST_GRID
from ber_b2.features import FeatureBuilder, make_ber_b2_target
from ber_b2.metrics import (
    classification_report_row,
    cluster_bootstrap_classification_intervals,
)
from ber_b2.models import (
    fit_final_xgboost,
    predict_probability,
    tune_xgboost_group_cv,
)
from ber_b2.provenance import assert_no_leakage_sources, write_run_manifest
from ber_b2.quality import assert_primary_existing_cohort
from ber_b2.splits import county_series
from ber_b2.uncertainty import select_probability_calibrator
from ber_b2.utils import safe_to_csv, write_json


# ----------------------------- helpers ------------------------------------

def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, low_memory=False)


def parse_dates(s: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(s, format="mixed", errors="coerce", dayfirst=True)
    except (TypeError, ValueError):
        return pd.to_datetime(s, errors="coerce", dayfirst=True)


def make_builder(plan: dict) -> FeatureBuilder:
    schema = plan.get("feature_schema", {})
    return FeatureBuilder(
        strict_schema=bool(schema.get("strict_transform_schema", True)),
        minimum_candidate_coverage=float(schema.get("minimum_candidate_feature_coverage", 0.80)),
    )


def parse_year_list(value: str | None, spec: dict) -> list[int]:
    if value:
        years = [int(x.strip()) for x in value.split(",") if x.strip()]
    else:
        planned = spec.get("test_years")
        if planned:
            years = [int(x) for x in planned]
        else:
            # Backward-compatible fallback for the manuscript's pre-specified
            # matched extension when the older plan only contained test_year.
            legacy = spec.get("test_year")
            years = [int(legacy)] if legacy is not None else [2021, 2022, 2023]
            if years == [2021]:
                years = [2021, 2022, 2023]
    years = sorted(set(years))
    if not years:
        raise ValueError("At least one temporal test year is required")
    return years


def validate_partition(name: str, frame: pd.DataFrame, *, min_rows: int = 100, min_groups: int = 10) -> None:
    if len(frame) < min_rows:
        raise ValueError(f"{name} is too small: n={len(frame)}")
    if frame["below_B2"].nunique() < 2:
        raise ValueError(f"{name} contains only one target class")
    if frame["SA_Code"].nunique() < min_groups:
        raise ValueError(f"{name} has fewer than {min_groups} SA_Code clusters")


def cohort_row(frame: pd.DataFrame, *, pathway: str, role: str, test_year: int, cutoff_year: int | None = None) -> dict:
    return {
        "pathway": pathway,
        "role": role,
        "test_year": int(test_year),
        "cutoff_year": cutoff_year,
        "n": int(len(frame)),
        "n_sa_code": int(frame["SA_Code"].nunique()),
        "below_B2_rate": float(frame["below_B2"].mean()),
        "B2_or_better_rate": float(1.0 - frame["below_B2"].mean()),
        "min_year": int(frame["assessment_year"].min()) if len(frame) else None,
        "max_year": int(frame["assessment_year"].max()) if len(frame) else None,
    }


def overlap_row(
    *,
    pathway: str,
    test_year: int,
    development: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    development_before_exclusion: pd.DataFrame,
) -> dict:
    dev = set(development["SA_Code"].astype(str))
    cal = set(calibration["SA_Code"].astype(str))
    tst = set(test["SA_Code"].astype(str))
    dev_before = set(development_before_exclusion["SA_Code"].astype(str))
    return {
        "pathway": pathway,
        "test_year": int(test_year),
        "development_calibration_overlap_after_exclusion": int(len(dev & cal)),
        "development_test_overlap": int(len(dev & tst)),
        "calibration_test_overlap": int(len(cal & tst)),
        "development_calibration_overlap_before_exclusion": int(len(dev_before & cal)),
        "n_development_groups": int(len(dev)),
        "n_calibration_groups": int(len(cal)),
        "n_test_groups": int(len(tst)),
    }


def calibrator_parameter_summary(selection) -> dict:
    cal = selection.calibrator
    obj = getattr(cal, "calibrator_", None)
    out = {
        "selected_method": selection.selected_method,
        "selection_rule": selection.selection_rule,
    }
    # Record compact fitted parameters when they are finite-dimensional.
    if hasattr(obj, "intercept_"):
        out["intercept"] = [float(x) for x in np.ravel(obj.intercept_)]
    if hasattr(obj, "coef_"):
        out["coefficients"] = [float(x) for x in np.ravel(obj.coef_)]
    return out


@dataclass
class TemporalPipeline:
    model: object
    builder: FeatureBuilder
    calibrator: object
    selected_calibration_method: str
    model_cutoff_year: int
    calibration_year: int
    best_params: dict
    n_estimators: int
    tuning_fold_table: pd.DataFrame
    tuning_summary_table: pd.DataFrame
    calibration_fold_table: pd.DataFrame
    calibration_summary_table: pd.DataFrame
    calibration_parameter_summary: dict
    development: pd.DataFrame
    development_before_group_exclusion: pd.DataFrame
    calibration: pd.DataFrame


def fit_pretest_pipeline(
    df: pd.DataFrame,
    *,
    test_year: int,
    plan: dict,
    calibration_method: str,
    calibration_candidate_methods: list[str],
    model_cv_folds: int,
    calibration_cv_folds: int,
    exclude_calibration_groups_from_model_fit: bool,
    max_tuning_candidates: int | None,
    boosting_ceiling: int,
    early_stopping_rounds: int,
    n_jobs: int,
    model_seed: int,
    calibration_seed: int,
) -> TemporalPipeline:
    """Fit a complete model+calibrator using no data from ``test_year`` or later."""
    calibration_year = int(test_year) - 1
    model_cutoff_year = int(test_year) - 2

    development_before = df.loc[df["assessment_year"] <= model_cutoff_year].copy()
    calibration = df.loc[df["assessment_year"].eq(calibration_year)].copy()
    validate_partition(f"development <= {model_cutoff_year}", development_before)
    validate_partition(f"calibration year {calibration_year}", calibration)

    development = development_before.copy()
    if exclude_calibration_groups_from_model_fit:
        calibration_groups = set(calibration["SA_Code"].astype(str))
        development = development.loc[~development["SA_Code"].astype(str).isin(calibration_groups)].copy()
        validate_partition(
            f"development <= {model_cutoff_year} after calibration-group exclusion",
            development,
        )
        if set(development["SA_Code"].astype(str)) & calibration_groups:
            raise AssertionError("Calibration SA_Code overlap remains in model development after exclusion")

    # Hyperparameters are selected only within the historical development pool.
    # Grouped CV refits preprocessing in every fold, preventing validation-fold
    # category/imputation leakage.
    fold_table, tuning_summary, best_params, best_n_estimators = tune_xgboost_group_cv(
        development,
        development["below_B2"].astype(int),
        development["SA_Code"],
        builder_factory=lambda: make_builder(plan),
        grid=DEFAULT_XGBOOST_GRID,
        n_splits=int(model_cv_folds),
        max_candidates=max_tuning_candidates,
        n_jobs=n_jobs,
        random_state=int(model_seed),
        n_estimators=int(boosting_ceiling),
        early_stopping_rounds=int(early_stopping_rounds),
    )

    final_builder = make_builder(plan)
    X_development = final_builder.fit_transform(development)
    X_calibration = final_builder.transform(calibration)
    assert_no_leakage_sources(final_builder.encoded_to_source_)

    model = fit_final_xgboost(
        X_development,
        development["below_B2"].astype(int),
        params=best_params,
        n_estimators=best_n_estimators,
        n_jobs=n_jobs,
        random_state=int(model_seed),
    )
    calibration_raw_prob = predict_probability(model, X_calibration)

    forced_method = None if calibration_method == "auto" else calibration_method
    candidate_methods = calibration_candidate_methods if forced_method is None else [forced_method]
    selection = select_probability_calibrator(
        calibration_raw_prob,
        calibration["below_B2"].astype(int),
        calibration["SA_Code"],
        methods=candidate_methods,
        n_splits=int(calibration_cv_folds),
        random_state=int(calibration_seed),
        forced_method=forced_method,
        min_isotonic_rows=int(plan.get("probability_calibration", {}).get("min_isotonic_rows", 1000)),
        min_isotonic_groups=int(plan.get("probability_calibration", {}).get("min_isotonic_groups", 100)),
    )

    return TemporalPipeline(
        model=model,
        builder=final_builder,
        calibrator=selection.calibrator,
        selected_calibration_method=selection.selected_method,
        model_cutoff_year=model_cutoff_year,
        calibration_year=calibration_year,
        best_params=best_params,
        n_estimators=int(best_n_estimators),
        tuning_fold_table=fold_table,
        tuning_summary_table=tuning_summary,
        calibration_fold_table=selection.fold_metrics,
        calibration_summary_table=selection.method_summary,
        calibration_parameter_summary=calibrator_parameter_summary(selection),
        development=development,
        development_before_group_exclusion=development_before,
        calibration=calibration,
    )


def evaluate_pipeline(
    pipeline: TemporalPipeline,
    test: pd.DataFrame,
    *,
    pathway: str,
    test_year: int,
    ci_n_boot: int,
    ci_seed: int,
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    """Evaluate raw and calibrated probabilities on one untouched test year."""
    validate_partition(f"{pathway} test year {test_year}", test)
    X_test = pipeline.builder.transform(test)
    raw_prob = predict_probability(pipeline.model, X_test)
    calibrated_prob = pipeline.calibrator.transform(raw_prob)
    y = test["below_B2"].astype(int).to_numpy()

    metric_rows: list[dict] = []
    for representation, prob in [("raw", raw_prob), ("pretest_calibrated", calibrated_prob)]:
        row = classification_report_row(
            y,
            prob,
            split_name=f"temporal_test_{test_year}_{representation}",
            model_name=f"xgboost_{pathway}",
        )
        row.update({
            "pathway": pathway,
            "test_year": int(test_year),
            "model_cutoff_year": int(pipeline.model_cutoff_year),
            "calibration_year": int(pipeline.calibration_year),
            "probability_representation": representation,
            "selected_calibration_method": pipeline.selected_calibration_method,
            "inferential_status": "untouched_future_year_test",
        })
        metric_rows.append(row)

    pred = pd.DataFrame({
        "__ber_row_id": test["__ber_row_id"].values,
        "SA_Code": test["SA_Code"].astype(str).values,
        "County": county_series(test).values,
        "assessment_year": test["assessment_year"].values,
        "y_true": y,
        "raw_prob_below_B2": raw_prob,
        "prob_below_B2": calibrated_prob,
        "pathway": pathway,
        "test_year": int(test_year),
        "model_cutoff_year": int(pipeline.model_cutoff_year),
        "calibration_year": int(pipeline.calibration_year),
        "selected_calibration_method": pipeline.selected_calibration_method,
    })

    ci_frames = []
    for representation, col in [("raw", "raw_prob_below_B2"), ("pretest_calibrated", "prob_below_B2")]:
        ci, _ = cluster_bootstrap_classification_intervals(
            pred,
            group_col="SA_Code",
            probability_col=col,
            split_name=f"{pathway}_temporal_test_{test_year}_{representation}",
            n_boot=int(ci_n_boot),
            random_state=int(ci_seed),
            output_long=False,
        )
        ci["pathway"] = pathway
        ci["test_year"] = int(test_year)
        ci["model_cutoff_year"] = int(pipeline.model_cutoff_year)
        ci["calibration_year"] = int(pipeline.calibration_year)
        ci["probability_representation"] = representation
        ci["selected_calibration_method"] = pipeline.selected_calibration_method
        ci_frames.append(ci)

    return metric_rows, pred, pd.concat(ci_frames, ignore_index=True)


def calibration_fit_metrics(pipeline: TemporalPipeline, *, pathway: str, test_year: int) -> list[dict]:
    """Descriptive diagnostics on the calibration year; never treated as test performance."""
    cal = pipeline.calibration
    X = pipeline.builder.transform(cal)
    raw = predict_probability(pipeline.model, X)
    calibrated = pipeline.calibrator.transform(raw)
    y = cal["below_B2"].astype(int).to_numpy()
    rows = []
    for representation, prob in [("raw", raw), ("pretest_calibrated", calibrated)]:
        row = classification_report_row(
            y,
            prob,
            split_name=f"calibration_year_{pipeline.calibration_year}_{representation}",
            model_name=f"xgboost_{pathway}",
        )
        row.update({
            "pathway": pathway,
            "test_year": int(test_year),
            "model_cutoff_year": int(pipeline.model_cutoff_year),
            "calibration_year": int(pipeline.calibration_year),
            "probability_representation": representation,
            "selected_calibration_method": pipeline.selected_calibration_method,
            "inferential_status": "calibration_fit_diagnostic_not_test_performance",
        })
        rows.append(row)
    return rows


def append_pipeline_audit(
    pipeline: TemporalPipeline,
    *,
    pathway: str,
    test_year: int,
    tuning_folds: list[pd.DataFrame],
    tuning_summaries: list[pd.DataFrame],
    calibration_folds: list[pd.DataFrame],
    calibration_summaries: list[pd.DataFrame],
) -> None:
    tf = pipeline.tuning_fold_table.copy()
    ts = pipeline.tuning_summary_table.copy()
    cf = pipeline.calibration_fold_table.copy()
    cs = pipeline.calibration_summary_table.copy()
    for table in (tf, ts, cf, cs):
        table["pathway"] = pathway
        table["test_year"] = int(test_year)
        table["model_cutoff_year"] = int(pipeline.model_cutoff_year)
        table["calibration_year"] = int(pipeline.calibration_year)
    tuning_folds.append(tf)
    tuning_summaries.append(ts)
    calibration_folds.append(cf)
    calibration_summaries.append(cs)


# ------------------------------ main --------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Leakage-safe temporal reliability analysis with a frozen-anchor pathway "
            "and rolling pre-test calibration"
        )
    )
    p.add_argument("--validated-data", required=True)
    p.add_argument("--analysis-plan", default="configs/final_analysis_plan.json")
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_02c_temporal_validation")
    p.add_argument("--test-years", default="", help="Comma-separated future test years, e.g. 2021,2022,2023")
    p.add_argument(
        "--pathways",
        default="frozen_anchor,rolling_pretest",
        help="Comma-separated subset of: frozen_anchor,rolling_pretest",
    )
    p.add_argument(
        "--calibration-method",
        default=None,
        choices=["auto", "identity", "platt", "beta", "isotonic"],
        help="Default is matched_temporal_validation.calibration_method or 'platt'.",
    )
    p.add_argument("--model-cv-folds", type=int, default=None)
    p.add_argument("--calibration-cv-folds", type=int, default=None)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--ci-n-boot", type=int, default=1000)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--max-tuning-candidates", type=int, default=None)
    p.add_argument(
        "--boosting-ceiling",
        type=int,
        default=10000,
        help="Maximum XGBoost boosting rounds during grouped-CV tuning (default: 10000).",
    )
    p.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=200,
        help="Early-stopping patience during grouped-CV tuning (default: 200).",
    )
    p.add_argument(
        "--allow-model-calibration-group-overlap",
        action="store_true",
        help=(
            "Allow SA_Code clusters in the calibration year to remain in model development. "
            "Default is strict cluster-disjoint model fitting vs calibration."
        ),
    )
    args = p.parse_args()
    if int(args.boosting_ceiling) < 1:
        raise ValueError("--boosting-ceiling must be >= 1")
    if int(args.early_stopping_rounds) < 1:
        raise ValueError("--early-stopping-rounds must be >= 1")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = load_analysis_plan(args.analysis_plan)

    # New plan block takes precedence; older temporal_validation remains a fallback.
    matched_spec = plan.get("matched_temporal_validation", {})
    legacy_spec = plan.get("temporal_validation", {})
    spec = {**legacy_spec, **matched_spec}
    if spec.get("enabled", True) is False:
        raise RuntimeError("Temporal validation is disabled in the analysis plan")

    requested_pathways = [x.strip() for x in args.pathways.split(",") if x.strip()]
    allowed_pathways = {"frozen_anchor", "rolling_pretest"}
    unknown_pathways = set(requested_pathways) - allowed_pathways
    if unknown_pathways:
        raise ValueError(f"Unknown temporal pathways: {sorted(unknown_pathways)}")
    if not requested_pathways:
        raise ValueError("At least one temporal pathway must be requested")

    test_years = parse_year_list(args.test_years, spec)
    calibration_method = (
        args.calibration_method
        or spec.get("calibration_method")
        or "platt"
    ).lower()
    candidate_methods = list(
        plan.get("probability_calibration", {}).get(
            "candidate_methods", ["identity", "platt", "beta", "isotonic"]
        )
    )
    model_cv_folds = int(
        args.model_cv_folds
        or spec.get("model_group_cv_folds")
        or plan.get("grouped_tuning_folds", 3)
    )
    calibration_cv_folds = int(
        args.calibration_cv_folds
        or spec.get("calibration_group_cv_folds")
        or plan.get("probability_calibration", {}).get("group_cv_folds", 5)
    )
    model_seed = int(spec.get("model_seed", plan.get("fixed_model_seed", args.random_state)))
    calibration_seed = int(
        spec.get(
            "calibration_seed",
            plan.get("probability_calibration", {}).get("cv_random_state", args.random_state),
        )
    )
    exclude_cal_groups = not bool(args.allow_model_calibration_group_overlap)
    if "exclude_calibration_groups_from_model_fit" in spec:
        exclude_cal_groups = bool(spec["exclude_calibration_groups_from_model_fit"])
        if args.allow_model_calibration_group_overlap:
            exclude_cal_groups = False

    df = read_table(args.validated_data)
    assert_primary_existing_cohort(df)
    df["below_B2"] = make_ber_b2_target(df)
    date_col = spec.get("date_column", "DateOfAssessment")
    if date_col not in df.columns:
        raise ValueError(f"Temporal date column is missing: {date_col}")
    if "SA_Code" not in df.columns:
        raise ValueError("Temporal analysis requires SA_Code")
    if "__ber_row_id" not in df.columns:
        # Stable within this run; preserved in exported predictions.
        df["__ber_row_id"] = np.arange(len(df), dtype=np.int64)

    df["__assessment_date"] = parse_dates(df[date_col])
    df = df.loc[df["below_B2"].notna() & df["__assessment_date"].notna()].copy()
    df["SA_Code"] = df["SA_Code"].astype("string").str.strip().replace("", pd.NA)
    df = df.dropna(subset=["SA_Code"]).copy()
    df["assessment_year"] = df["__assessment_date"].dt.year.astype(int)

    external_counties_excluded = bool(spec.get("external_counties_excluded", True))
    if external_counties_excluded:
        df = df.loc[~county_series(df).isin(set(plan["external_holdout_counties"]))].copy()

    available_years = set(df["assessment_year"].unique().tolist())
    for year in test_years:
        if year not in available_years:
            raise ValueError(f"Requested temporal test year {year} is not present after cohort filtering")
        if year - 1 not in available_years:
            raise ValueError(f"Calibration year {year - 1} required for test year {year} is not present")

    # Global descriptive cohort profile.
    annual_profile = (
        df.groupby("assessment_year")["below_B2"]
        .agg(n="size", below_B2_rate="mean")
        .reset_index()
    )
    annual_profile["B2_or_better_rate"] = 1.0 - annual_profile["below_B2_rate"]
    annual_profile["n_sa_code"] = (
        df.groupby("assessment_year")["SA_Code"].nunique().reindex(annual_profile["assessment_year"]).to_numpy()
    )
    safe_to_csv(annual_profile, out / "temporal_cohort_profile.csv")

    metric_rows: list[dict] = []
    calibration_metric_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    ci_frames: list[pd.DataFrame] = []
    cohort_rows: list[dict] = []
    overlap_rows: list[dict] = []
    tuning_fold_frames: list[pd.DataFrame] = []
    tuning_summary_frames: list[pd.DataFrame] = []
    calibration_fold_frames: list[pd.DataFrame] = []
    calibration_summary_frames: list[pd.DataFrame] = []
    pipeline_manifest: list[dict] = []

    # Cache pipelines by their pre-test design so frozen 2021 and rolling 2021
    # do not require duplicate model fitting.
    pipeline_cache: dict[tuple[int, str, bool], TemporalPipeline] = {}

    def get_pipeline(test_year: int) -> TemporalPipeline:
        key = (int(test_year), calibration_method, exclude_cal_groups)
        if key not in pipeline_cache:
            pipeline_cache[key] = fit_pretest_pipeline(
                df,
                test_year=int(test_year),
                plan=plan,
                calibration_method=calibration_method,
                calibration_candidate_methods=candidate_methods,
                model_cv_folds=model_cv_folds,
                calibration_cv_folds=calibration_cv_folds,
                exclude_calibration_groups_from_model_fit=exclude_cal_groups,
                max_tuning_candidates=args.max_tuning_candidates,
                boosting_ceiling=args.boosting_ceiling,
                early_stopping_rounds=args.early_stopping_rounds,
                n_jobs=args.n_jobs,
                model_seed=model_seed,
                calibration_seed=calibration_seed,
            )
        return pipeline_cache[key]

    # ------------------------------------------------------------------
    # A) Frozen anchor: fit once using first test year's pre-test data and
    #    apply unchanged to every future test year.
    # ------------------------------------------------------------------
    if "frozen_anchor" in requested_pathways:
        anchor_first_test_year = int(min(test_years))
        anchor = get_pipeline(anchor_first_test_year)
        append_pipeline_audit(
            anchor,
            pathway="frozen_anchor",
            test_year=anchor_first_test_year,
            tuning_folds=tuning_fold_frames,
            tuning_summaries=tuning_summary_frames,
            calibration_folds=calibration_fold_frames,
            calibration_summaries=calibration_summary_frames,
        )
        calibration_metric_rows.extend(
            calibration_fit_metrics(anchor, pathway="frozen_anchor", test_year=anchor_first_test_year)
        )

        for test_year in test_years:
            test = df.loc[df["assessment_year"].eq(test_year)].copy()
            rows, pred, ci = evaluate_pipeline(
                anchor,
                test,
                pathway="frozen_anchor",
                test_year=int(test_year),
                ci_n_boot=args.ci_n_boot,
                ci_seed=args.random_state,
            )
            metric_rows.extend(rows)
            prediction_frames.append(pred)
            ci_frames.append(ci)
            cohort_rows.extend([
                cohort_row(
                    anchor.development,
                    pathway="frozen_anchor",
                    role="model_development",
                    test_year=int(test_year),
                    cutoff_year=anchor.model_cutoff_year,
                ),
                cohort_row(
                    anchor.calibration,
                    pathway="frozen_anchor",
                    role="probability_calibration",
                    test_year=int(test_year),
                    cutoff_year=anchor.calibration_year,
                ),
                cohort_row(
                    test,
                    pathway="frozen_anchor",
                    role="future_test",
                    test_year=int(test_year),
                    cutoff_year=int(test_year),
                ),
            ])
            overlap_rows.append(
                overlap_row(
                    pathway="frozen_anchor",
                    test_year=int(test_year),
                    development=anchor.development,
                    calibration=anchor.calibration,
                    test=test,
                    development_before_exclusion=anchor.development_before_group_exclusion,
                )
            )

        pipeline_manifest.append({
            "pathway": "frozen_anchor",
            "model_cutoff_year": int(anchor.model_cutoff_year),
            "calibration_year": int(anchor.calibration_year),
            "test_years": [int(x) for x in test_years],
            "model_and_calibrator_refit_between_test_years": False,
            "selected_calibration_method": anchor.selected_calibration_method,
            "calibrator": anchor.calibration_parameter_summary,
            "best_parameters": anchor.best_params,
            "n_estimators": int(anchor.n_estimators),
        })

    # ------------------------------------------------------------------
    # B) Rolling pre-test: each year gets a model using <=t-2 and a
    #    calibrator using t-1.  The test year is untouched.
    # ------------------------------------------------------------------
    if "rolling_pretest" in requested_pathways:
        for test_year in test_years:
            pipeline = get_pipeline(int(test_year))
            append_pipeline_audit(
                pipeline,
                pathway="rolling_pretest",
                test_year=int(test_year),
                tuning_folds=tuning_fold_frames,
                tuning_summaries=tuning_summary_frames,
                calibration_folds=calibration_fold_frames,
                calibration_summaries=calibration_summary_frames,
            )
            calibration_metric_rows.extend(
                calibration_fit_metrics(pipeline, pathway="rolling_pretest", test_year=int(test_year))
            )

            test = df.loc[df["assessment_year"].eq(test_year)].copy()
            rows, pred, ci = evaluate_pipeline(
                pipeline,
                test,
                pathway="rolling_pretest",
                test_year=int(test_year),
                ci_n_boot=args.ci_n_boot,
                ci_seed=args.random_state,
            )
            metric_rows.extend(rows)
            prediction_frames.append(pred)
            ci_frames.append(ci)
            cohort_rows.extend([
                cohort_row(
                    pipeline.development,
                    pathway="rolling_pretest",
                    role="model_development",
                    test_year=int(test_year),
                    cutoff_year=pipeline.model_cutoff_year,
                ),
                cohort_row(
                    pipeline.calibration,
                    pathway="rolling_pretest",
                    role="probability_calibration",
                    test_year=int(test_year),
                    cutoff_year=pipeline.calibration_year,
                ),
                cohort_row(
                    test,
                    pathway="rolling_pretest",
                    role="future_test",
                    test_year=int(test_year),
                    cutoff_year=int(test_year),
                ),
            ])
            overlap_rows.append(
                overlap_row(
                    pathway="rolling_pretest",
                    test_year=int(test_year),
                    development=pipeline.development,
                    calibration=pipeline.calibration,
                    test=test,
                    development_before_exclusion=pipeline.development_before_group_exclusion,
                )
            )
            pipeline_manifest.append({
                "pathway": "rolling_pretest",
                "test_year": int(test_year),
                "model_cutoff_year": int(pipeline.model_cutoff_year),
                "calibration_year": int(pipeline.calibration_year),
                "model_and_calibrator_refit_for_this_test_year": True,
                "selected_calibration_method": pipeline.selected_calibration_method,
                "calibrator": pipeline.calibration_parameter_summary,
                "best_parameters": pipeline.best_params,
                "n_estimators": int(pipeline.n_estimators),
            })

    # ----------------------------- outputs --------------------------------
    safe_to_csv(pd.DataFrame(metric_rows), out / "temporal_validation_metrics.csv")
    safe_to_csv(pd.DataFrame(calibration_metric_rows), out / "temporal_calibration_fit_metrics.csv")
    safe_to_csv(pd.concat(prediction_frames, ignore_index=True), out / "temporal_test_predictions.csv")
    safe_to_csv(pd.concat(ci_frames, ignore_index=True), out / "temporal_test_sa_code_cluster_bootstrap_ci.csv")
    safe_to_csv(pd.DataFrame(cohort_rows), out / "temporal_role_cohort_summary.csv")
    safe_to_csv(pd.DataFrame(overlap_rows), out / "temporal_sa_code_overlap_audit.csv")

    # Keep the historic collector-compatible summary filename while also
    # exporting fold-level tuning for auditability.
    if tuning_summary_frames:
        safe_to_csv(pd.concat(tuning_summary_frames, ignore_index=True), out / "temporal_hyperparameter_tuning.csv")
    if tuning_fold_frames:
        safe_to_csv(pd.concat(tuning_fold_frames, ignore_index=True), out / "temporal_hyperparameter_tuning_folds.csv")
    if calibration_summary_frames:
        safe_to_csv(
            pd.concat(calibration_summary_frames, ignore_index=True),
            out / "temporal_probability_calibration_method_summary.csv",
        )
    if calibration_fold_frames:
        safe_to_csv(
            pd.concat(calibration_fold_frames, ignore_index=True),
            out / "temporal_probability_calibration_group_cv_folds.csv",
        )

    manifest = {
        "analysis": "matched_pretest_temporal_reliability",
        "pathways": requested_pathways,
        "test_years": [int(x) for x in test_years],
        "external_counties_excluded": external_counties_excluded,
        "external_holdout_counties": plan.get("external_holdout_counties", []) if external_counties_excluded else [],
        "test_year_used_for_preprocessing": False,
        "test_year_used_for_hyperparameter_tuning": False,
        "test_year_used_for_model_fitting": False,
        "test_year_used_for_probability_calibration": False,
        "model_development_rule": "assessment_year <= test_year - 2",
        "probability_calibration_rule": "assessment_year == test_year - 1",
        "frozen_anchor_rule": (
            "fit once using the first test year's development/calibration windows and apply unchanged "
            "to all requested future test years"
        ),
        "rolling_rule": "refit model and pre-test calibrator independently for each test year",
        "model_tuning": "SA_Code-grouped CV with fold-specific preprocessing within historical development data",
        "calibration_method_requested": calibration_method,
        "calibration_candidate_methods": candidate_methods,
        "model_group_cv_folds": model_cv_folds,
        "boosting_ceiling": int(args.boosting_ceiling),
        "early_stopping_rounds": int(args.early_stopping_rounds),
        "calibration_group_cv_folds": calibration_cv_folds,
        "exclude_calibration_groups_from_model_fit": exclude_cal_groups,
        "model_seed": model_seed,
        "calibration_seed": calibration_seed,
        "ci_bootstrap_unit": "SA_Code",
        "ci_bootstrap_repetitions": int(args.ci_n_boot),
        "pipelines": pipeline_manifest,
        "interpretation": {
            "frozen_anchor": (
                "Direct temporal transport/deterioration of one fixed model+calibrator. "
                "Differences across future years are not confounded by model refitting."
            ),
            "rolling_pretest": (
                "Year-ahead reliability of an annually updated strategy. Results should not be described "
                "as deterioration of one frozen model."
            ),
            "spatial_overlap": (
                "SA_Code overlap between calibration and future test years is retained and audited; "
                "this is temporal forecasting in potentially previously represented areas, not simultaneous "
                "new-area/new-time transportability."
            ),
        },
    }
    write_json(manifest, out / "temporal_validation_manifest.json")

    write_run_manifest(
        out / "run_manifest.json",
        run_id="stage_02c_temporal_validation",
        stage="matched_pretest_and_frozen_temporal_reliability",
        input_files=[args.validated_data, args.analysis_plan],
        sizes={
            "eligible_temporal_rows": int(len(df)),
            **{f"test_{year}": int((df["assessment_year"] == year).sum()) for year in test_years},
        },
        extra={
            "pathways": requested_pathways,
            "test_years": [int(x) for x in test_years],
            "future_informed_hyperparameters": False,
            "future_informed_probability_calibration": False,
            "temporal_test_touched_only_for_final_evaluation": True,
            "model_group_cv_folds": model_cv_folds,
            "calibration_group_cv_folds": calibration_cv_folds,
            "calibration_method_requested": calibration_method,
            "exclude_calibration_groups_from_model_fit": exclude_cal_groups,
            "ci_bootstrap_unit": "SA_Code",
            "ci_bootstrap_repetitions": int(args.ci_n_boot),
        },
    )

    print(f"Temporal reliability outputs saved to: {out.resolve()}")
    print(f"Pathways: {', '.join(requested_pathways)}")
    print(f"Test years: {', '.join(map(str, test_years))}")


if __name__ == "__main__":
    main()
