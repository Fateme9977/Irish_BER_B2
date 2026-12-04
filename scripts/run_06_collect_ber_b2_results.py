#!/usr/bin/env python3
"""Stage 06: collect staged BER B2 outputs into manuscript tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def collect(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        try:
            d = pd.read_csv(path)
            d["source_file"] = str(path)
            frames.append(d)
        except Exception as exc:
            print(f"Warning: could not read {path}: {exc}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    p = argparse.ArgumentParser(description="Collect Irish BER B2 manuscript outputs")
    p.add_argument("--base-output-dir", default="outputs/ber_b2")
    p.add_argument("--output-dir", default="outputs/ber_b2/manuscript_tables")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument(
        "--allow-multiple-matches",
        action="store_true",
        help="Combine multiple run directories. Disabled by default to prevent accidental mixing of analyses.",
    )
    args = p.parse_args()
    base = Path(args.base_output_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    patterns = {
        "dataset_summary.csv": "stage_01_data_audit/dataset_size_summary.csv",
        "dataset_schema_audit.csv": "stage_01_data_audit/dataset_schema_audit.csv",
        "publisher_filter_provenance.csv": "stage_01_data_audit/publisher_filter_provenance.csv",
        "target_summary.csv": "stage_01_data_audit/ber_b2_target_summary.csv",
        "target_summary_all_rating_types.csv": "stage_01_data_audit/ber_b2_target_summary_all_rating_types.csv",
        "target_summary_final_sensitivity.csv": "stage_01_data_audit/ber_b2_target_summary_final_sensitivity.csv",
        "cohort_definition_audit.csv": "stage_01_data_audit/cohort_definition_audit.csv",
        "county_target_profile.csv": "stage_01_data_audit/county_target_profile.csv",
        "county_canonicalization_audit.csv": "stage_01_data_audit/county_canonicalization_audit.csv",
        "internal_classification_metrics.csv": "stage_02_internal/**/classification_metrics.csv",
        "internal_model_comparison.csv": "stage_02_internal/**/model_comparison_internal_test.csv",
        "low_cost_feature_ablation.csv": "stage_02_internal/**/low_cost_feature_ablation_internal_test.csv",
        "baseline_validation_metrics.csv": "stage_02_internal/**/baseline_hyperparameter_validation_metrics.csv",
        "internal_classification_metrics_ci.csv": "stage_02_internal/**/classification_metrics_sa_code_cluster_bootstrap_ci.csv",
        "internal_subgroup_metrics_raw.csv": "stage_02_internal/**/internal_subgroup_metrics_raw.csv",
        "xgboost_hyperparameter_search.csv": "stage_02_internal/**/xgboost_hyperparameter_search.csv",
        "xgboost_grouped_cv_fold_metrics.csv": "stage_02_internal/**/xgboost_grouped_cv_fold_metrics.csv",
        "paired_model_comparison_ci.csv": "stage_02_internal/**/paired_model_comparison_sa_code_cluster_bootstrap_ci.csv",
        "split_seed_sensitivity_metrics.csv": "stage_02b_split_seed_sensitivity/**/split_seed_sensitivity_metrics.csv",
        "split_seed_sensitivity_summary.csv": "stage_02b_split_seed_sensitivity/**/split_seed_sensitivity_summary.csv",
        "temporal_validation_metrics.csv": "stage_02c_temporal_validation/**/temporal_validation_metrics.csv",
        "temporal_hyperparameter_tuning.csv": "stage_02c_temporal_validation/**/temporal_hyperparameter_tuning.csv",
        "temporal_validation_ci.csv": "stage_02c_temporal_validation/**/temporal_test_sa_code_cluster_bootstrap_ci.csv",
        "calibration_metrics.csv": "stage_03_uncertainty/**/calibration_metrics.csv",
        "probability_calibration_grouped_cv_fold_metrics.csv": "stage_03_uncertainty/**/probability_calibration_grouped_cv_fold_metrics.csv",
        "probability_calibration_method_selection.csv": "stage_03_uncertainty/**/probability_calibration_method_selection.csv",
        "paired_calibration_comparison_ci.csv": "stage_03_uncertainty/**/paired_calibration_comparison_sa_code_cluster_bootstrap_ci.csv",
        "calibration_metrics_ci.csv": "stage_03_uncertainty/**/calibration_metrics_sa_code_cluster_bootstrap_ci.csv",
        "conformal_coverage_summary.csv": "stage_03_uncertainty/**/conformal_coverage_summary.csv",
        "conformal_coverage_exact.csv": "stage_03_uncertainty/**/conformal_coverage_summary_exact.csv",
        "conformal_coverage_operational.csv": "stage_03_uncertainty/**/conformal_coverage_summary_operational.csv",
        "conformal_coverage_ci.csv": "stage_03_uncertainty/**/conformal_coverage_sa_code_cluster_bootstrap_ci.csv",
        "conformal_coverage_exact_ci.csv": "stage_03_uncertainty/**/conformal_coverage_exact_sa_code_cluster_bootstrap_ci.csv",
        "conformal_coverage_operational_ci.csv": "stage_03_uncertainty/**/conformal_coverage_operational_sa_code_cluster_bootstrap_ci.csv",
        "conformal_cluster_simultaneous_exact.csv": "stage_03_uncertainty/**/conformal_cluster_simultaneous_coverage_exact.csv",
        "conformal_cluster_simultaneous_operational.csv": "stage_03_uncertainty/**/conformal_cluster_simultaneous_coverage_operational.csv",
        "screening_utility_sensitivity.csv": "stage_03_uncertainty/**/screening_utility_cost_capacity_sensitivity.csv",
        "decision_summary.csv": "stage_03_uncertainty/**/risk_uncertainty_decision_summary.csv",
        "decision_threshold_sensitivity.csv": "stage_03_uncertainty/**/risk_uncertainty_decision_threshold_sensitivity.csv",
        "subgroup_performance_and_calibration.csv": "stage_03_uncertainty/**/subgroup_performance_and_calibration.csv",
        "subgroup_conformal_coverage.csv": "stage_03_uncertainty/**/subgroup_conformal_coverage.csv",
        "subgroup_conformal_coverage_exact.csv": "stage_03_uncertainty/**/subgroup_conformal_coverage_exact.csv",
        "subgroup_conformal_coverage_operational.csv": "stage_03_uncertainty/**/subgroup_conformal_coverage_operational.csv",
        "external_population_profile.csv": "stage_04_external_counties/**/external_population_profile.csv",
        "external_county_metrics.csv": "stage_04_external_counties/**/external_county_metrics.csv",
        "external_county_metrics_ci.csv": "stage_04_external_counties/**/external_county_metrics_sa_code_cluster_bootstrap_ci.csv",
        "external_county_conformal_coverage.csv": "stage_04_external_counties/**/external_county_conformal_coverage.csv",
        "external_county_conformal_coverage_exact.csv": "stage_04_external_counties/**/external_county_conformal_coverage_exact.csv",
        "external_county_conformal_coverage_operational.csv": "stage_04_external_counties/**/external_county_conformal_coverage_operational.csv",
        "external_cluster_simultaneous_exact.csv": "stage_04_external_counties/**/external_county_cluster_simultaneous_coverage_exact.csv",
        "external_cluster_simultaneous_operational.csv": "stage_04_external_counties/**/external_county_cluster_simultaneous_coverage_operational.csv",
        "external_county_conformal_coverage_ci.csv": "stage_04_external_counties/**/external_county_conformal_coverage_cluster_bootstrap_ci.csv",
        "external_county_conformal_coverage_exact_ci.csv": "stage_04_external_counties/**/external_county_conformal_coverage_exact_cluster_bootstrap_ci.csv",
        "external_county_conformal_coverage_operational_ci.csv": "stage_04_external_counties/**/external_county_conformal_coverage_operational_cluster_bootstrap_ci.csv",
        "external_decision_threshold_sensitivity.csv": "stage_04_external_counties/**/external_county_decision_threshold_sensitivity.csv",
        "external_subgroup_performance_and_calibration.csv": "stage_04_external_counties/**/external_subgroup_performance_and_calibration.csv",
        "external_subgroup_conformal_coverage.csv": "stage_04_external_counties/**/external_subgroup_conformal_coverage.csv",
        "external_missing_sa_sensitivity_metrics.csv": "stage_04_external_counties/**/external_missing_sa_sensitivity_metrics.csv",
        "external_missing_sa_sensitivity_conformal_coverage.csv": "stage_04_external_counties/**/external_missing_sa_sensitivity_conformal_coverage.csv",
        "external_missing_sa_sensitivity_decision_summary.csv": "stage_04_external_counties/**/external_missing_sa_sensitivity_decision_summary.csv",
        "final_rating_sensitivity_population.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_population_profile.csv",
        "final_rating_sensitivity_metrics.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_metrics.csv",
        "final_rating_sensitivity_metrics_ci.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_metrics_sa_code_cluster_bootstrap_ci.csv",
        "final_rating_sensitivity_conformal_exact.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_conformal_coverage_exact.csv",
        "final_rating_sensitivity_conformal_operational.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_conformal_coverage_operational.csv",
        "final_rating_sensitivity_conformal_exact_ci.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_conformal_coverage_exact_ci.csv",
        "final_rating_sensitivity_conformal_operational_ci.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_conformal_coverage_operational_ci.csv",
        "final_rating_sensitivity_cluster_simultaneous_exact.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_cluster_simultaneous_coverage_exact.csv",
        "final_rating_sensitivity_cluster_simultaneous_operational.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_cluster_simultaneous_coverage_operational.csv",
        "final_rating_sensitivity_decision_summary.csv": "stage_04b_final_rating_sensitivity/**/final_rating_sensitivity_decision_summary.csv",
        "shap_barrier_stability.csv": "stage_05_*/**/xgboost_shap_bootstrap_summary.csv",
        "shap_barrier_taxonomy.csv": "stage_05_*/**/xgboost_shap_barrier_taxonomy_summary.csv",
        "shap_complete_cluster_sampling.csv": "stage_05_*/**/shap_complete_sa_code_sampling_manifest.csv",
        "shap_grouped_permutation_importance.csv": "stage_05_*/**/xgboost_grouped_permutation_importance.csv",
        "leave_one_county_out_metrics.csv": "stage_04c_leave_one_county_out/**/leave_one_county_out_metrics.csv",
        "leave_one_county_out_summary.csv": "stage_04c_leave_one_county_out/**/leave_one_county_out_summary.csv",
        "leave_one_county_out_selected_models.csv": "stage_04c_leave_one_county_out/**/leave_one_county_out_selected_models.csv",
        "leave_one_county_out_tuning_fold_metrics.csv": "stage_04c_leave_one_county_out/**/leave_one_county_out_tuning_fold_metrics.csv",
        "leave_one_county_out_tuning_summary.csv": "stage_04c_leave_one_county_out/**/leave_one_county_out_tuning_summary.csv",
    }
    core = {
        "dataset_summary.csv", "dataset_schema_audit.csv", "target_summary.csv", "cohort_definition_audit.csv",
        "internal_classification_metrics.csv", "internal_classification_metrics_ci.csv",
        "calibration_metrics.csv", "calibration_metrics_ci.csv",
        "conformal_coverage_summary.csv", "conformal_coverage_ci.csv", "conformal_coverage_exact.csv",
        "decision_threshold_sensitivity.csv", "external_county_metrics.csv",
        "shap_barrier_stability.csv",
    }
    status = []
    missing = []
    multiple = []
    for name, pattern in patterns.items():
        matches = sorted(base.glob(pattern))
        if len(matches) > 1 and not args.allow_multiple_matches:
            multiple.append({"output": name, "matches": [str(x) for x in matches]})
        status.append({"output": name, "pattern": pattern, "n_files_found": len(matches)})
        if not matches and name in core:
            missing.append(name)
        table = collect(matches)
        if not table.empty:
            table.to_csv(out / name, index=False)
            print(f"Wrote {out / name}: {len(table):,} rows")
    pd.DataFrame(status).to_csv(out / "collection_status.csv", index=False)
    if multiple and not args.allow_multiple_matches:
        details = "; ".join(f"{item['output']}: {item['matches']}" for item in multiple)
        raise SystemExit(
            "Multiple run outputs matched. Clean old runs, narrow the base directory, or explicitly use "
            "--allow-multiple-matches: " + details
        )
    if missing and not args.allow_missing:
        raise SystemExit("Missing core outputs: " + ", ".join(missing))
    print(f"Collected manuscript tables saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
