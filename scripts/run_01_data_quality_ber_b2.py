#!/usr/bin/env python3
"""Stage 01: source provenance, study eligibility, target, and leakage audit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ber_b2.config import DATASET_PROVENANCE
from ber_b2.data_io import BERDataLoader
from ber_b2.features import make_feature_dictionary, target_summary
from ber_b2.provenance import write_run_manifest
from ber_b2.quality import audit_and_prepare_ber_b2
from ber_b2.utils import safe_to_csv


def main() -> None:
    p = argparse.ArgumentParser(
        description="Audit the publisher-filtered Irish BER dataset for below-B2 modelling"
    )
    p.add_argument(
        "--data-file", default=None,
        help="CSV path; otherwise auto-discovers Cleaded/Cleaned and validated EPC dataset*.csv in --data-dir",
    )
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="outputs/ber_b2/stage_01_data_audit")
    p.add_argument("--keep-exact-duplicates", action="store_true")
    p.add_argument(
        "--allow-provisional", action="store_true",
        help="Retain unexpected provisional ratings. Not recommended because the source article states they were filtered.",
    )
    p.add_argument("--nrows", type=int, default=None, help="Development smoke-test only")
    p.add_argument("--allow-critical-integrity-flags", action="store_true", help="Protocol deviation: do not stop on impossible dates/negative physical values")
    args = p.parse_args()

    out = Path(args.output_dir)
    loader = BERDataLoader(args.data_file, args.data_dir)
    df = loader.load(nrows=args.nrows)
    result = audit_and_prepare_ber_b2(
        df,
        output_dir=out,
        save_validated=True,
        remove_exact_duplicates=not args.keep_exact_duplicates,
        remove_unexpected_provisional=not args.allow_provisional,
        fail_on_critical_integrity=not args.allow_critical_integrity_flags,
    )
    safe_to_csv(target_summary(result.validated_df), out / "ber_b2_target_summary.csv")
    safe_to_csv(target_summary(result.eligible_all_df), out / "ber_b2_target_summary_all_rating_types.csv")
    safe_to_csv(target_summary(result.final_sensitivity_df), out / "ber_b2_target_summary_final_sensitivity.csv")

    dictionary = make_feature_dictionary()
    missing_lookup = result.missingness.set_index("column")["missing_or_placeholder_pct"].to_dict()

    def source_missing_rate(text: str):
        fields = [c.strip() for c in str(text).split(";")]
        values = [missing_lookup[c] for c in fields if c in missing_lookup]
        return max(values) if values else None

    dictionary["missing_rate_pct"] = dictionary["source_field"].map(source_missing_rate)
    safe_to_csv(dictionary, out / "feature_dictionary_ber_b2.csv")

    source = loader.discover_file()
    write_run_manifest(
        out / "run_manifest.json",
        run_id="stage_01_data_audit",
        stage="published_dataset_provenance_integrity_target_leakage_audit",
        input_files=[source],
        sizes={
            "raw_rows": len(result.raw_df),
            "target_eligible_rows_all_rating_types": len(result.eligible_all_df),
            "primary_existing_rows": len(result.validated_df),
            "final_rating_sensitivity_rows": len(result.final_sensitivity_df),
            "current_file_columns": len(df.columns),
            "paper_reported_variables": DATASET_PROVENANCE["published_variable_count"],
        },
        extra={
            "publisher_distributional_filters_reapplied": False,
            "UIDHex_used_for_property_deduplication": False,
            "exact_duplicates_removed": not args.keep_exact_duplicates,
            "unexpected_provisional_removed": not args.allow_provisional,
            "target_source": "EnergyRating only",
            "BerRating_role": "numeric kWh/m2/year leakage-excluded score",
            "primary_cohort": "TypeofRating=Existing",
            "final_rating_role": "out-of-population sensitivity only",
            "unit_of_analysis": "EPC record",
            "property_level_deduplication": "not performed; no validated stable property identifier supplied",
            "critical_integrity_guard_enabled": not args.allow_critical_integrity_flags,
        },
    )
    print(f"Primary Existing-rating modelling rows: {len(result.validated_df):,}")
    print(f"Final-rating sensitivity rows: {len(result.final_sensitivity_df):,}")
    print(f"Outputs saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
