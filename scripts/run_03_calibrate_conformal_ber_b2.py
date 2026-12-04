#!/usr/bin/env python3
"""Stage 03: selected probability calibration and joint cluster-max conformal sets."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.analysis_plan import load_analysis_plan, parse_threshold_pairs
from ber_b2.config import SUBGROUP_AUDIT_COLUMNS
from ber_b2.decision_support import (
    add_decision_categories,
    decision_summary,
    decision_threshold_sensitivity,
    threshold_utility_analysis,
)
from ber_b2.metrics import (
    classification_report_row,
    cluster_bootstrap_classification_intervals,
    cluster_bootstrap_paired_model_differences,
    reliability_curve_table,
    subgroup_classification_metrics,
)
from ber_b2.plotting import save_decision_matrix, save_reliability_plot
from ber_b2.provenance import write_run_manifest
from ber_b2.uncertainty import (
    ProbabilityCalibrator,
    SplitConformalClassifier,
    cluster_bootstrap_conformal_intervals,
    cluster_simultaneous_coverage_table,
    conformal_coverage_table,
    select_probability_calibrator,
    subgroup_conformal_coverage,
)
from ber_b2.utils import safe_to_csv, write_json


def main():
    p = argparse.ArgumentParser(
        description="Select probability calibration and fit joint SA_Code-cluster conformal sets"
    )
    p.add_argument("--probability-calibration-predictions", required=True)
    p.add_argument("--conformal-calibration-predictions", required=True)
    p.add_argument("--test-predictions", required=True)
    p.add_argument("--model-bundle", default=None)
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_03_uncertainty")
    p.add_argument("--analysis-plan", default="configs/final_analysis_plan.json")
    p.add_argument(
        "--calibration-method",
        default=None,
        choices=["auto", "identity", "platt", "beta", "isotonic"],
    )
    p.add_argument("--calibration-cv-folds", type=int, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--decision-low", type=float, default=None)
    p.add_argument("--decision-high", type=float, default=None)
    p.add_argument("--decision-threshold-grid", default=None)
    p.add_argument("--allow-analysis-plan-override", action="store_true")
    p.add_argument("--ci-n-boot", type=int, default=1000)
    p.add_argument("--ci-random-state", type=int, default=42)
    p.add_argument("--write-ci-long", action="store_true")
    p.add_argument("--subgroup-min-n", type=int, default=100)
    args = p.parse_args()

    plan = load_analysis_plan(args.analysis_plan)
    calibration_spec = plan.get("probability_calibration", {})
    requested_method = args.calibration_method or calibration_spec.get(
        "selection_mode", plan.get("probability_calibration_method", "auto")
    )
    alpha = float(args.alpha if args.alpha is not None else plan.get("conformal_alpha", 0.10))
    if not 0 < alpha < 1:
        raise ValueError("Conformal alpha must be strictly between 0 and 1")

    planned = tuple(map(float, plan.get("primary_decision_thresholds", [0.35, 0.65])))
    primary = (
        float(args.decision_low if args.decision_low is not None else planned[0]),
        float(args.decision_high if args.decision_high is not None else planned[1]),
    )
    if primary != planned and not args.allow_analysis_plan_override:
        raise ValueError("Primary thresholds differ from the frozen plan")
    pairs = parse_threshold_pairs(args.decision_threshold_grid, plan)
    pairs = list(dict.fromkeys(pairs + [primary]))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    probcal = pd.read_csv(args.probability_calibration_predictions)
    confcal = pd.read_csv(args.conformal_calibration_predictions)
    test = pd.read_csv(args.test_predictions)
    required = {"y_true", "prob_xgboost", "SA_Code"}
    for name, table in [
        ("probability calibration", probcal),
        ("conformal calibration", confcal),
        ("test", test),
    ]:
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"{name} file is missing columns: {sorted(missing)}")
        if table["y_true"].nunique() < 2:
            raise ValueError(f"{name} has one target class")
        if table["SA_Code"].astype("string").str.strip().replace("", pd.NA).isna().any():
            raise ValueError(f"{name} contains missing SA_Code; cluster-valid inference requires complete groups")

    group_sets = [set(t["SA_Code"].astype(str)) for t in (probcal, confcal, test)]
    if group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]:
        raise AssertionError("SA_Code overlap detected across calibration/test roles")

    candidate_methods = calibration_spec.get(
        "candidate_methods", ["identity", "platt", "beta", "isotonic"]
    )
    cv_folds = int(args.calibration_cv_folds or calibration_spec.get("group_cv_folds", 5))
    forced_method = None if requested_method == "auto" else requested_method
    selection = select_probability_calibrator(
        probcal["prob_xgboost"],
        probcal["y_true"],
        probcal["SA_Code"],
        methods=candidate_methods,
        n_splits=cv_folds,
        random_state=int(calibration_spec.get("cv_random_state", 42)),
        forced_method=forced_method,
        min_isotonic_rows=int(calibration_spec.get("min_isotonic_rows", 1000)),
        min_isotonic_groups=int(calibration_spec.get("min_isotonic_groups", 100)),
    )
    calibrator = selection.calibrator
    method = selection.selected_method
    safe_to_csv(selection.fold_metrics, out / "probability_calibration_grouped_cv_fold_metrics.csv")
    safe_to_csv(selection.method_summary, out / "probability_calibration_method_selection.csv")

    conf_prob = calibrator.transform(confcal["prob_xgboost"])
    conformal = SplitConformalClassifier(alpha=alpha, force_nonempty=True).fit(
        conf_prob,
        confcal["y_true"],
        groups=confcal["SA_Code"],
    )

    raw = test["prob_xgboost"].to_numpy(float)
    y = test["y_true"].to_numpy(int)
    calibrated = calibrator.transform(raw)
    sets = conformal.predict_sets(calibrated)
    base = test.copy().rename(columns={"prob_xgboost": "raw_prob_below_B2"})
    base["prob_below_B2"] = calibrated
    base = pd.concat([base.reset_index(drop=True), sets.reset_index(drop=True)], axis=1)
    pred = add_decision_categories(base, low=primary[0], high=primary[1])
    safe_to_csv(pred, out / "calibrated_conformal_predictions.csv")

    # Evaluation is conducted once on the untouched internal test. Selection of
    # the calibrator used only group-disjoint folds within the probability-
    # calibration role.
    rows = [
        classification_report_row(
            y,
            raw,
            split_name="untouched_internal_test_raw",
            model_name="xgboost_raw",
        ),
        classification_report_row(
            y,
            calibrated,
            split_name="untouched_internal_test_calibrated",
            model_name=f"xgboost_{method}",
        ),
    ]
    sensitivity_methods = [m for m in candidate_methods if m != method]
    sensitivity_probabilities: dict[str, np.ndarray] = {}
    for sensitivity_method in sensitivity_methods:
        try:
            sensitivity_calibrator = ProbabilityCalibrator(sensitivity_method).fit(
                probcal["prob_xgboost"], probcal["y_true"]
            )
            sensitivity_prob = sensitivity_calibrator.transform(raw)
            sensitivity_probabilities[sensitivity_method] = sensitivity_prob
            rows.append(
                classification_report_row(
                    y,
                    sensitivity_prob,
                    split_name="untouched_internal_test_calibration_sensitivity",
                    model_name=f"xgboost_{sensitivity_method}",
                )
            )
        except Exception as exc:
            rows.append({
                "model": f"xgboost_{sensitivity_method}",
                "split": "untouched_internal_test_calibration_sensitivity",
                "calibration_fit_failed": f"{type(exc).__name__}:{exc}",
            })
    metrics = pd.DataFrame(rows)
    safe_to_csv(metrics, out / "calibration_metrics.csv")

    ci_frames = []
    for label, col in [
        ("untouched_internal_test_raw", "raw_prob_below_B2"),
        ("untouched_internal_test_calibrated", "prob_below_B2"),
    ]:
        ci, long = cluster_bootstrap_classification_intervals(
            base,
            group_col="SA_Code",
            probability_col=col,
            split_name=label,
            n_boot=args.ci_n_boot,
            random_state=args.ci_random_state,
            output_long=args.write_ci_long,
        )
        ci_frames.append(ci)
        if long is not None:
            safe_to_csv(long, out / f"{label}_sa_code_cluster_bootstrap_long.csv")
    safe_to_csv(
        pd.concat(ci_frames, ignore_index=True),
        out / "calibration_metrics_sa_code_cluster_bootstrap_ci.csv",
    )

    paired_calibration = pd.DataFrame({
        "SA_Code": test["SA_Code"].astype(str),
        "y_true": y,
        "prob_selected_calibrated": calibrated,
        "prob_raw": raw,
        **{f"prob_{name}": values for name, values in sensitivity_probabilities.items()},
    })
    paired_ci, paired_long = cluster_bootstrap_paired_model_differences(
        paired_calibration,
        group_col="SA_Code",
        y_col="y_true",
        primary_probability_col="prob_selected_calibrated",
        comparator_probability_cols={
            "raw": "prob_raw",
            **{name: f"prob_{name}" for name in sensitivity_probabilities},
        },
        split_name="untouched_internal_test_calibration_comparison",
        n_boot=args.ci_n_boot,
        random_state=args.ci_random_state,
        output_long=args.write_ci_long,
    )
    safe_to_csv(paired_ci, out / "paired_calibration_comparison_sa_code_cluster_bootstrap_ci.csv")
    if paired_long is not None:
        safe_to_csv(paired_long, out / "paired_calibration_comparison_sa_code_cluster_bootstrap_long.csv")

    reliability = reliability_curve_table(y, calibrated)
    safe_to_csv(reliability, out / "reliability_curve_table.csv")
    save_reliability_plot(reliability, out / "figure_reliability_curve.png")

    exact = conformal_coverage_table(y, sets, view="exact")
    operational = conformal_coverage_table(y, sets, view="operational")
    safe_to_csv(exact, out / "conformal_coverage_summary_exact.csv")
    safe_to_csv(operational, out / "conformal_coverage_summary_operational.csv")
    safe_to_csv(operational, out / "conformal_coverage_summary.csv")
    nominal = 1 - alpha
    safe_to_csv(
        cluster_simultaneous_coverage_table(
            y, sets, test["SA_Code"], view="exact", nominal_coverage=nominal
        ),
        out / "conformal_cluster_simultaneous_coverage_exact.csv",
    )
    safe_to_csv(
        cluster_simultaneous_coverage_table(
            y, sets, test["SA_Code"], view="operational", nominal_coverage=nominal
        ),
        out / "conformal_cluster_simultaneous_coverage_operational.csv",
    )
    for view in ["exact", "operational"]:
        ci, long = cluster_bootstrap_conformal_intervals(
            base,
            group_col="SA_Code",
            n_boot=args.ci_n_boot,
            random_state=args.ci_random_state,
            output_long=args.write_ci_long,
            view=view,
        )
        safe_to_csv(ci, out / f"conformal_coverage_{view}_sa_code_cluster_bootstrap_ci.csv")
        if view == "operational":
            safe_to_csv(ci, out / "conformal_coverage_sa_code_cluster_bootstrap_ci.csv")
        if long is not None:
            safe_to_csv(long, out / f"conformal_coverage_{view}_sa_code_cluster_bootstrap_long.csv")

    cluster_scores = np.asarray(conformal.cluster_scores_, dtype=float)
    score_diagnostics = pd.DataFrame([{
        "n_calibration_rows": conformal.n_calibration_rows_,
        "n_calibration_clusters": conformal.n_calibration_clusters_,
        "alpha": alpha,
        "nominal_cluster_coverage": nominal,
        "qhat_global": conformal.qhat_,
        "qhat_is_trivial_full_set_threshold": bool(np.isclose(conformal.qhat_, 1.0)),
        "cluster_score_min": float(cluster_scores.min()),
        "cluster_score_q25": float(np.quantile(cluster_scores, 0.25)),
        "cluster_score_median": float(np.quantile(cluster_scores, 0.50)),
        "cluster_score_q75": float(np.quantile(cluster_scores, 0.75)),
        "cluster_score_max": float(cluster_scores.max()),
    }])
    safe_to_csv(score_diagnostics, out / "conformal_calibration_score_diagnostics.csv")

    decisions = decision_summary(pred)
    safe_to_csv(decisions, out / "risk_uncertainty_decision_summary.csv")
    save_decision_matrix(decisions, out / "figure_risk_uncertainty_matrix.png")
    sensitivity = decision_threshold_sensitivity(base, threshold_pairs=pairs)
    sensitivity["is_primary_threshold_pair"] = sensitivity["threshold_pair"].eq(
        f"{primary[0]:.2f}_{primary[1]:.2f}"
    )
    safe_to_csv(sensitivity, out / "risk_uncertainty_decision_threshold_sensitivity.csv")
    utility = plan.get("decision_utility", {})
    safe_to_csv(
        threshold_utility_analysis(
            base,
            false_negative_cost_ratios=utility.get("false_negative_cost_ratios", [1, 2, 5, 10]),
            audit_capacity_fractions=utility.get("audit_capacity_fractions", [0.1, 0.2, 0.3]),
        ),
        out / "screening_utility_cost_capacity_sensitivity.csv",
    )

    safe_to_csv(
        subgroup_classification_metrics(
            pred,
            group_columns=SUBGROUP_AUDIT_COLUMNS + ["County"],
            probability_columns={"raw": "raw_prob_below_B2", "calibrated": "prob_below_B2"},
            min_n=args.subgroup_min_n,
        ),
        out / "subgroup_performance_and_calibration.csv",
    )
    subgroup_operational = subgroup_conformal_coverage(
        pred,
        group_columns=SUBGROUP_AUDIT_COLUMNS + ["County"],
        min_n=args.subgroup_min_n,
        view="operational",
    )
    subgroup_exact = subgroup_conformal_coverage(
        pred,
        group_columns=SUBGROUP_AUDIT_COLUMNS + ["County"],
        min_n=args.subgroup_min_n,
        view="exact",
    )
    safe_to_csv(subgroup_operational, out / "subgroup_conformal_coverage_operational.csv")
    safe_to_csv(subgroup_operational, out / "subgroup_conformal_coverage.csv")
    safe_to_csv(subgroup_exact, out / "subgroup_conformal_coverage_exact.csv")

    bundle = {
        "calibrator": calibrator,
        "calibration_selection_method": selection.selection_rule,
        "selected_calibration_method": method,
        "conformal": conformal,
        "model_bundle_path": args.model_bundle,
        "decision_thresholds": {"low": primary[0], "high": primary[1]},
        "decision_threshold_sensitivity": pairs,
        "analysis_plan_path": args.analysis_plan,
        "conformal_method": "joint_SA_Code_cluster_max_split_conformal",
        "internal_nominal_scope": "simultaneous_all_rows_in_new_exchangeable_SA_Code_cluster",
        "external_nominal_guarantee": False,
        "conformal_qhat_global": float(conformal.qhat_),
        "conformal_calibration_rows": int(conformal.n_calibration_rows_),
        "conformal_calibration_clusters": int(conformal.n_calibration_clusters_),
    }
    joblib.dump(bundle, out / "calibrated_conformal_bundle.joblib")
    write_json({
        "primary_thresholds": {"low": primary[0], "high": primary[1]},
        "sensitivity_threshold_pairs": [{"low": a, "high": b} for a, b in pairs],
        "rationale": plan.get("decision_threshold_rationale"),
        "untouched_test_used_to_choose_thresholds": False,
        "utility_analysis_performed": True,
    }, out / "decision_rule_manifest.json")
    write_json({
        "probability_calibration_selection_mode": requested_method,
        "selected_probability_calibration_method": method,
        "candidate_methods": candidate_methods,
        "selection_rule": selection.selection_rule,
        "selection_cv_grouping_unit": "SA_Code",
        "selection_cv_folds": cv_folds,
        "conformal_method": "joint SA_Code cluster-maximum split conformal",
        "calibration_unit": "SA_Code",
        "cluster_score": "maximum true-label nonconformity across all rows in each SA_Code",
        "internal_guarantee_scope": "simultaneous inclusion of every true row label in a new exchangeable SA_Code cluster",
        "external_and_final_reporting": "empirical coverage only, no nominal guarantee",
        "subgroup_reporting": "descriptive diagnostics only, no conditional coverage guarantee",
        "alpha": alpha,
        "nominal_cluster_coverage": nominal,
        "qhat_global": float(conformal.qhat_),
        "conformal_calibration_clusters": int(conformal.n_calibration_clusters_),
    }, out / "uncertainty_method_manifest.json")
    write_run_manifest(
        out / "run_manifest.json",
        run_id="stage_03_uncertainty",
        stage="selected_probability_calibration_joint_cluster_conformal",
        input_files=[
            args.probability_calibration_predictions,
            args.conformal_calibration_predictions,
            args.test_predictions,
            args.analysis_plan,
        ],
        sizes={
            "probability_calibration": len(probcal),
            "conformal_calibration": len(confcal),
            "test": len(test),
        },
        extra={
            "alpha": alpha,
            "calibration_method": method,
            "calibration_selection_rule": selection.selection_rule,
            "conformal_calibration_unit": "SA_Code joint cluster maximum",
            "external_nominal_guarantee": False,
            "utility_analysis": True,
        },
    )
    print(f"Calibration and joint cluster-conformal outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
