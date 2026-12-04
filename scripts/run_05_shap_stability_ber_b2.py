#!/usr/bin/env python3
"""Stage 05: final XGBoost SHAP analysis and SA_Code-cluster bootstrap stability."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.explainability import (
    aggregate_encoded_importance,
    cluster_bootstrap_shap,
    compute_shap_values,
    grouped_permutation_importance,
    select_complete_group_sample,
    SHAP_EXPLAINER_SETTINGS,
)
from ber_b2.features import barrier_taxonomy
from ber_b2.plotting import save_importance_plot
from ber_b2.provenance import write_run_manifest
from ber_b2.quality import assert_primary_existing_cohort
from ber_b2.splits import sa_groups
from ber_b2.utils import safe_to_csv, write_json


def read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p, low_memory=False)


def main() -> None:
    p = argparse.ArgumentParser(description="XGBoost SHAP barrier stability for the untouched internal test set")
    p.add_argument("--validated-data", required=True)
    p.add_argument("--model-bundle", required=True)
    p.add_argument("--split-manifest", required=True)
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_05_explainability")
    p.add_argument("--role", default="internal_test", choices=["internal_test", "external_holdout"])
    p.add_argument("--shap-max-rows", type=int, default=20000)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--permutation-repeats", type=int, default=10)
    p.add_argument("--random-state", type=int, default=42)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = read_table(args.validated_data)
    assert_primary_existing_cohort(df)
    manifest = pd.read_csv(args.split_manifest)
    ids = set(manifest.loc[manifest["role"].eq(args.role), "__ber_row_id"].astype(str))
    work = df[df["__ber_row_id"].astype(str).isin(ids)].copy()
    if work.empty:
        raise RuntimeError(f"No rows found for role {args.role!r}")
    n_missing_sa = int(sa_groups(work).isna().sum())
    if n_missing_sa:
        work = work.loc[sa_groups(work).notna()].copy()
    if work.empty:
        raise RuntimeError("No rows with non-missing SA_Code are available for SHAP")
    work, sampling_manifest = select_complete_group_sample(
        work,
        group_col="SA_Code",
        max_rows=args.shap_max_rows,
        random_state=args.random_state,
    )
    safe_to_csv(sampling_manifest, out / "shap_complete_sa_code_sampling_manifest.csv")

    bundle = joblib.load(args.model_bundle)
    model = bundle["model"]
    builder = bundle["feature_builder"]
    encoded_to_source = bundle.get("encoded_to_source", builder.encoded_to_source_)
    X = builder.transform(work)
    shap_values = compute_shap_values(model, X)
    encoded, grouped = aggregate_encoded_importance(shap_values, list(X.columns), encoded_to_source)
    encoded["barrier_taxonomy"] = encoded["feature_group"].map(barrier_taxonomy)
    grouped["barrier_taxonomy"] = grouped["feature_group"].map(barrier_taxonomy)
    safe_to_csv(encoded, out / "xgboost_shap_importance_encoded.csv")
    safe_to_csv(grouped, out / "xgboost_shap_importance_grouped.csv")
    permutation = grouped_permutation_importance(
        model, X, work["below_B2"].astype(int), encoded_to_source,
        n_repeats=args.permutation_repeats, random_state=args.random_state,
    )
    permutation["barrier_taxonomy"] = permutation["feature_group"].map(barrier_taxonomy)
    safe_to_csv(permutation, out / "xgboost_grouped_permutation_importance.csv")

    groups = sa_groups(work).reset_index(drop=True)
    summary = cluster_bootstrap_shap(
        shap_values,
        list(X.columns),
        groups,
        encoded_to_source,
        n_boot=args.n_boot,
        random_state=args.random_state,
        output_dir=out,
    )
    summary["barrier_taxonomy"] = summary["feature_group"].map(barrier_taxonomy)
    safe_to_csv(summary, out / "xgboost_shap_bootstrap_summary.csv")
    taxonomy = (
        summary.groupby("barrier_taxonomy", dropna=False)
        .agg(n_feature_groups=("feature_group", "size"), total_mean_abs_shap=("mean_abs_shap", "sum"))
        .reset_index()
        .sort_values("total_mean_abs_shap", ascending=False)
    )
    safe_to_csv(taxonomy, out / "xgboost_shap_barrier_taxonomy_summary.csv")
    save_importance_plot(summary, out / "figure_xgboost_predictive_barrier_stability.png")

    # Store a manageable row-level sample for audit/replotting.
    shap_sample = pd.DataFrame(shap_values, columns=X.columns)
    shap_sample.insert(0, "__ber_row_id", work["__ber_row_id"].to_numpy())
    shap_sample.insert(1, "SA_Code", work.get("SA_Code", pd.Series(pd.NA, index=work.index)).to_numpy())
    try:
        shap_sample.to_parquet(out / "xgboost_shap_values_sample.parquet", index=False)
    except Exception:
        safe_to_csv(shap_sample, out / "xgboost_shap_values_sample.csv")

    write_json({
        "model": "Primary explanation model: frozen XGBoost; transparent baselines are benchmarked in Stage 02",
        "explanation_set_role": args.role,
        "n_rows_explained": len(work),
        "bootstrap_unit": "SA_Code",
        "bootstrap_repetitions": args.n_boot,
        "shap_sampling_unit": "complete SA_Code clusters",
        "individual_row_sampling_used": False,
        "rows_excluded_missing_SA_Code": n_missing_sa,
        "bootstrap_interpretation": "Sampling uncertainty in final-model grouped SHAP importance; the fitted model is held fixed",
        "grouped_shap_rule": "sum signed encoded contributions within source feature before absolute aggregation",
        "shap_explainer_settings": SHAP_EXPLAINER_SETTINGS,
        "grouped_permutation_repeats": args.permutation_repeats,
        "causal_warning": "SHAP identifies model-based predictive associations, not causal retrofit effects",
        "source_dataset_status": "publisher-filtered and validated; source outlier fences were not re-applied",
    }, out / "explainability_method_manifest.json")
    write_run_manifest(
        out / "run_manifest.json",
        run_id="stage_05_shap_stability",
        stage="xgboost_shap_sa_code_cluster_bootstrap",
        input_files=[args.validated_data, args.model_bundle, args.split_manifest],
        feature_set=list(X.columns),
        sizes={"explained_rows": len(work), "n_boot": args.n_boot, "n_sa_codes": int(groups.nunique())},
        extra={
            "role": args.role,
            "fixed_model_bootstrap": True,
            "shap_sampling_unit": "complete SA_Code clusters",
            "individual_row_sampling_used": False,
            "rows_excluded_missing_SA_Code": n_missing_sa,
            "grouped_shap_cardinality_correction": True,
            "grouped_permutation_importance": True,
        },
    )
    print(f"SHAP outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
