"""Study-specific integrity and eligibility audit for the published Irish BER dataset.

The source publication already applied its distribution-based filters. This module
therefore performs provenance, schema, target, duplication, and modelling-eligibility
audits only. It does not re-apply the publishers' outlier fences.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis_plan import normalise_county_name
from .config import (
    DATASET_PROVENANCE,
    DATASET_REFERENCE_YEAR,
    DERIVED_SOURCE_COLUMNS,
    IDENTIFIER_OR_SPLIT_COLUMNS,
    LEAKAGE_EXCLUSION_COLUMNS,
    NUMERIC_BER_SCORE_COLUMN,
    PRIMARY_CATEGORICAL_COLUMNS,
    PRIMARY_NUMERIC_COLUMNS,
    PUBLISHER_FILTERED_COLUMNS,
    PUBLISHER_INFORMATIONAL_CHECK_COLUMNS,
    QUALITY_CONTROL_COLUMNS,
    RATING_SOURCE_COLUMN,
    TARGET_NAME,
    VALID_BER_RATINGS,
)
from .utils import ensure_dir, normalise_token, safe_to_csv, write_json


@dataclass
class AuditResult:
    raw_df: pd.DataFrame
    eligible_all_df: pd.DataFrame
    validated_df: pd.DataFrame
    final_sensitivity_df: pd.DataFrame
    other_rating_df: pd.DataFrame
    missingness: pd.DataFrame
    duplicate_report: pd.DataFrame
    filter_impact: pd.DataFrame
    energy_ber_numeric_summary: pd.DataFrame
    schema_audit: pd.DataFrame
    typeofrating_audit: pd.DataFrame
    uidhex_audit: pd.DataFrame
    uidhex_repeated_details: pd.DataFrame
    integrity_checks: pd.DataFrame
    publisher_filter_provenance: pd.DataFrame


def _pct(n: int | float, d: int | float) -> float:
    return float(100.0 * n / d) if d else 0.0


def normalised_energy_rating(df: pd.DataFrame) -> pd.Series:
    if RATING_SOURCE_COLUMN not in df.columns:
        return pd.Series(pd.NA, index=df.index, dtype="string", name=RATING_SOURCE_COLUMN)
    return df[RATING_SOURCE_COLUMN].map(normalise_token).astype("string")


def make_target_from_energy_rating(rating: pd.Series) -> pd.Series:
    from .config import B2_OR_BETTER

    rating = rating.astype("string")
    y = pd.Series(pd.NA, index=rating.index, dtype="Int64", name=TARGET_NAME)
    valid = rating.isin(VALID_BER_RATINGS)
    y.loc[valid] = (~rating.loc[valid].isin(B2_OR_BETTER)).astype(int)
    return y


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    rows = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            miss = s.isna()
        else:
            miss = s.isna() | s.map(normalise_token).isna()
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "n_rows": n,
            "missing_or_placeholder_n": int(miss.sum()),
            "missing_or_placeholder_pct": _pct(int(miss.sum()), n),
            "n_unique_nonmissing": int(s.nunique(dropna=True)),
        })
    return pd.DataFrame(rows).sort_values(
        ["missing_or_placeholder_pct", "column"], ascending=[False, True]
    )


def duplicate_audit(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    comparison_cols = [c for c in df.columns if c != "__ber_row_id"]
    exact_n = int(df.duplicated(subset=comparison_cols, keep="first").sum())
    rows = [{
        "duplicate_type": "exact_full_row_excluding_internal_row_id",
        "duplicate_n": exact_n,
        "duplicate_pct": _pct(exact_n, n),
        "action": "remove_first-order duplicates only",
    }]
    for col in ["UIDHex", "MultiDwellingMPRN", "SA_Code"]:
        if col in df.columns:
            token = df[col].astype("string").str.strip()
            valid = token.notna() & token.ne("")
            repeated_rows = int((valid & token.duplicated(keep=False)).sum())
            repeated_after_first = int((valid & token.duplicated(keep="first")).sum())
            rows.append({
                "duplicate_type": f"repeated_{col}",
                "duplicate_n": repeated_after_first,
                "duplicate_pct": _pct(repeated_after_first, n),
                "rows_in_repeated_groups": repeated_rows,
                "action": "audit only; never interpreted as property duplication",
            })
    return pd.DataFrame(rows)


def uidhex_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "UIDHex" not in df.columns:
        return pd.DataFrame([{
            "metric": "UIDHex_present", "value": False,
            "interpretation": "UIDHex unavailable; internal row id provides traceability",
        }]), pd.DataFrame()

    uid = df["UIDHex"].astype("string").str.strip().replace("", pd.NA)
    counts = uid.dropna().value_counts()
    repeated_ids = counts[counts > 1]
    summary = pd.DataFrame([
        {"metric": "UIDHex_present", "value": True, "interpretation": "Publisher-created entry identifier, not a dwelling/property identifier"},
        {"metric": "missing_UIDHex_rows", "value": int(uid.isna().sum()), "interpretation": "Retained; internal row id is used for traceability"},
        {"metric": "unique_nonmissing_UIDHex", "value": int(uid.nunique(dropna=True)), "interpretation": "Expected to be entry-level unique"},
        {"metric": "repeated_UIDHex_values", "value": int(len(repeated_ids)), "interpretation": "Audited but not deduplicated as properties"},
        {"metric": "rows_in_repeated_UIDHex_groups", "value": int(repeated_ids.sum()) if len(repeated_ids) else 0, "interpretation": "Preserved unless rows are exact duplicates"},
    ])
    if repeated_ids.empty:
        details = pd.DataFrame(columns=["UIDHex", "group_size", "n_distinct_rows"])
    else:
        work = df.loc[uid.isin(repeated_ids.index)].copy()
        work["__uid_token"] = uid.loc[work.index]
        comparison_cols = [c for c in work.columns if c not in {"__ber_row_id", "__uid_token"}]
        rows = []
        for key, group in work.groupby("__uid_token", dropna=False):
            rows.append({
                "UIDHex": key,
                "group_size": len(group),
                "n_distinct_rows": int(group[comparison_cols].drop_duplicates().shape[0]),
            })
        details = pd.DataFrame(rows).sort_values(["group_size", "UIDHex"], ascending=[False, True])
    return summary, details


def energy_ber_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Describe numerical BerRating within each EnergyRating class.

    BerRating is a numeric kWh/m²/year score. It is never used as a fallback
    categorical target and is excluded from predictors as direct target leakage.
    """
    if RATING_SOURCE_COLUMN not in df.columns:
        return pd.DataFrame()
    rating = normalised_energy_rating(df)
    score = (
        pd.to_numeric(df[NUMERIC_BER_SCORE_COLUMN], errors="coerce")
        if NUMERIC_BER_SCORE_COLUMN in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    order = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "D1", "D2", "E1", "E2", "F", "G"]
    rows = []
    for label in order + ["INVALID_OR_MISSING"]:
        mask = rating.eq(label) if label != "INVALID_OR_MISSING" else ~rating.isin(VALID_BER_RATINGS)
        values = score.loc[mask]
        valid = values.dropna()
        rows.append({
            "EnergyRating": label,
            "n_rows": int(mask.sum()),
            "BerRating_numeric_nonmissing_n": int(valid.size),
            "BerRating_missing_pct": _pct(int(values.isna().sum()), int(mask.sum())),
            "BerRating_min": float(valid.min()) if len(valid) else np.nan,
            "BerRating_q05": float(valid.quantile(0.05)) if len(valid) else np.nan,
            "BerRating_q25": float(valid.quantile(0.25)) if len(valid) else np.nan,
            "BerRating_median": float(valid.median()) if len(valid) else np.nan,
            "BerRating_q75": float(valid.quantile(0.75)) if len(valid) else np.nan,
            "BerRating_q95": float(valid.quantile(0.95)) if len(valid) else np.nan,
            "BerRating_max": float(valid.max()) if len(valid) else np.nan,
        })
    return pd.DataFrame(rows)


def typeofrating_report(df: pd.DataFrame) -> pd.DataFrame:
    if "TypeofRating" not in df.columns:
        return pd.DataFrame()
    values = df["TypeofRating"].map(normalise_token).fillna("<MISSING>")
    out = values.value_counts(dropna=False).rename_axis("TypeofRating_normalised").reset_index(name="n")
    out["pct"] = out["n"] / max(len(df), 1) * 100
    out["publisher_expected_status"] = out["TypeofRating_normalised"].map(
        lambda x: "unexpected_provisional" if x == "PROVISIONAL" else "retained_or_missing"
    )
    return out


def _column_role(col: str) -> tuple[str, str, str]:
    primary_sources = set(PRIMARY_NUMERIC_COLUMNS) | set(PRIMARY_CATEGORICAL_COLUMNS) | set(DERIVED_SOURCE_COLUMNS)
    if col == RATING_SOURCE_COLUMN:
        return "target_source", "target", "Historical BER letter grade used only to construct below_B2"
    if col in QUALITY_CONTROL_COLUMNS:
        return "quality_control", "high", "Publisher quality-control output; audit only"
    if col in LEAKAGE_EXCLUSION_COLUMNS:
        return "leakage_excluded", "high", "Direct/near-direct BER, energy, carbon, or DEAP-derived output"
    if col in IDENTIFIER_OR_SPLIT_COLUMNS:
        return "identifier_or_grouping", "medium", "Audit, grouping, temporal, or traceability use only"
    if col in primary_sources:
        return "primary_feature_source", "low", "Physical/system descriptor or source for a derived physical feature"
    return "not_used_primary", "unresolved", "Present in source dataset but not used by the primary feature whitelist"


def schema_provenance_audit(df: pd.DataFrame, missingness: pd.DataFrame | None = None) -> pd.DataFrame:
    miss_lookup = {}
    unique_lookup = {}
    if missingness is not None and not missingness.empty:
        miss_lookup = missingness.set_index("column")["missing_or_placeholder_pct"].to_dict()
        unique_lookup = missingness.set_index("column")["n_unique_nonmissing"].to_dict()
    rows = []
    for i, col in enumerate(df.columns, start=1):
        if col == "__ber_row_id":
            continue
        role, leakage, notes = _column_role(col)
        rows.append({
            "column_number_current_file": i,
            "column_name": col,
            "dtype": str(df[col].dtype),
            "missing_pct": miss_lookup.get(col, np.nan),
            "n_unique_nonmissing": unique_lookup.get(col, int(df[col].nunique(dropna=True))),
            "model_role": role,
            "leakage_risk": leakage,
            "publisher_filter_or_check": (
                "publisher_filtered" if col in PUBLISHER_FILTERED_COLUMNS
                else "publisher_informational_check" if col in PUBLISHER_INFORMATIONAL_CHECK_COLUMNS
                else "not_specifically_listed_in_data_article_filter_table"
            ),
            "paper_reported_total_variables": DATASET_PROVENANCE["published_variable_count"],
            "current_file_total_variables": len([c for c in df.columns if c != "__ber_row_id"]),
            "notes": notes,
        })
    return pd.DataFrame(rows)


def publisher_filter_provenance_table(df: pd.DataFrame) -> pd.DataFrame:
    method = {
        "TypeofRating": "Provisional records removed",
        "UValueWall": "Age-segmented lower/upper fences",
        "UValueRoof": "Age-segmented lower/upper fences",
        "UValueFloor": "Age-segmented lower/upper fences",
        "UValueWindow": "Age-segmented lower/upper fences",
        "UvalueDoor": "Age-segmented lower/upper fences",
        "WallArea": "Dwelling-type segmented fences",
        "RoofArea": "Dwelling-type segmented fences",
        "FloorArea": "Dwelling-type segmented fences",
        "WindowArea": "Dwelling-type segmented fences",
        "GroundFloorArea(sq m)": "Dwelling-type segmented fences",
        "DoorArea": "Dwelling-type segmented fences",
        "LivingAreaPercent": "Dwelling-type segmented fences",
        "GroundFloorHeight": "Global lower/upper fence",
        "HSMainSystemEfficiency": "Heating-system-type segmented fences",
        "WHMainSystemEff": "Heating-system-type segmented fences",
        "CountyName": "Non-existent locations removed / names standardised",
    }
    rows = []
    for col in sorted(PUBLISHER_FILTERED_COLUMNS):
        rows.append({
            "column_name": col,
            "present_in_current_file": col in df.columns,
            "publisher_method_summary": method.get(col, "Filtered/checked in source publication"),
            "current_pipeline_action": "audit only; published distributional fences are not re-applied",
            "source_data_article_doi": DATASET_PROVENANCE["data_article_doi"],
            "source_validation_article_doi": DATASET_PROVENANCE["validation_article_doi"],
        })
    return pd.DataFrame(rows)


def integrity_check_report(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    def add(check: str, n: int, severity: str, action: str) -> None:
        rows.append({"check": check, "n_flagged": int(n), "flagged_pct": _pct(int(n), len(df)), "severity": severity, "pipeline_action": action})

    rating = normalised_energy_rating(df)
    add("missing_or_invalid_EnergyRating", int((~rating.isin(VALID_BER_RATINGS)).sum()), "eligibility", "removed before target construction")

    if "TypeofRating" in df.columns:
        t = df["TypeofRating"].map(normalise_token)
        add("unexpected_provisional_TypeofRating", int(t.eq("PROVISIONAL").sum()), "provenance", "removed if present; source article states provisional records were filtered")

    if "Year_of_Construction" in df.columns:
        year = pd.to_numeric(df["Year_of_Construction"], errors="coerce")
        add("construction_year_after_2023", int((year > DATASET_REFERENCE_YEAR).sum()), "audit", "reported only; no repeat distributional filtering")
        add("construction_year_before_1600", int((year < 1600).sum()), "audit", "reported only; no repeat distributional filtering")

    if "DateOfAssessment" in df.columns:
        try:
            dates = pd.to_datetime(df["DateOfAssessment"], format="mixed", errors="coerce", dayfirst=True)
        except (TypeError, ValueError):
            dates = pd.to_datetime(df["DateOfAssessment"], errors="coerce", dayfirst=True)
        nonmissing_raw = df["DateOfAssessment"].notna()
        add("unparseable_nonmissing_assessment_date", int((nonmissing_raw & dates.isna()).sum()), "audit", "reported only")
        add("assessment_date_after_2023", int((dates > pd.Timestamp("2023-12-31")).sum()), "audit", "reported only; verify dataset version")

    numeric_check_cols = sorted(PUBLISHER_FILTERED_COLUMNS.intersection(df.columns) - {"TypeofRating", "CountyName"})
    for col in numeric_check_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        add(f"negative_value::{col}", int((values < 0).sum()), "audit", "reported only; source dataset already filtered")
    return pd.DataFrame(rows)




def assert_no_critical_integrity_violations(integrity: pd.DataFrame) -> None:
    """Fail on physically impossible values in the purported validated snapshot."""
    if integrity.empty:
        return
    check = integrity["check"].astype(str)
    critical = (
        check.isin({
            "construction_year_after_2023",
            "construction_year_before_1600",
            "assessment_date_after_2023",
        })
        | check.str.startswith("negative_value::")
    )
    failed = integrity.loc[critical & pd.to_numeric(integrity["n_flagged"], errors="coerce").fillna(0).gt(0)]
    if not failed.empty:
        details = "; ".join(f"{r.check}={int(r.n_flagged)}" for r in failed.itertuples())
        raise ValueError(
            "Critical physical/date integrity violations were found in the input dataset: " + details
            + ". Verify the dataset snapshot or explicitly disable the guard and document the protocol deviation."
        )

def county_canonicalization_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Audit how detailed source labels collapse to canonical counties."""
    if "__county" not in df.columns:
        return pd.DataFrame()
    county_raw = (
        df["County"].astype("string")
        if "County" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    county_name_raw = (
        df["CountyName"].astype("string")
        if "CountyName" in df.columns
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    work = pd.DataFrame({
        "County_raw": county_raw.fillna("<MISSING>"),
        "CountyName_raw": county_name_raw.fillna("<MISSING>"),
        "County_canonical": df["__county"].astype("string").fillna("UNKNOWN_COUNTY"),
    })
    out = (
        work.groupby(["County_raw", "CountyName_raw", "County_canonical"], dropna=False)
        .size().reset_index(name="n_records")
        .sort_values(["County_canonical", "n_records"], ascending=[True, False])
    )
    return out

def county_target_profile(df: pd.DataFrame) -> pd.DataFrame:
    if "__county" not in df.columns or TARGET_NAME not in df.columns:
        return pd.DataFrame()
    out = (
        df.groupby("__county", dropna=False)[TARGET_NAME]
        .agg(n_records="size", below_B2_n="sum", below_B2_rate="mean")
        .reset_index()
        .rename(columns={"__county": "County"})
        .sort_values("n_records", ascending=False)
    )
    if "SA_Code" in df.columns:
        n_sa = df.groupby("__county", dropna=False)["SA_Code"].nunique(dropna=True)
        out["n_unique_SA_Code"] = out["County"].map(n_sa)
    return out


def sa_code_target_profile(df: pd.DataFrame) -> pd.DataFrame:
    if "SA_Code" not in df.columns or TARGET_NAME not in df.columns:
        return pd.DataFrame()
    token = df["SA_Code"].astype("string").str.strip().replace("", pd.NA)
    work = df.loc[token.notna(), [TARGET_NAME]].copy()
    work["SA_Code"] = token.loc[token.notna()]
    if "__county" in df.columns:
        work["County"] = df.loc[token.notna(), "__county"].values
    agg = {"n_records": (TARGET_NAME, "size"), "below_B2_n": (TARGET_NAME, "sum"), "below_B2_rate": (TARGET_NAME, "mean")}
    out = work.groupby("SA_Code", dropna=False).agg(**agg).reset_index().sort_values("n_records", ascending=False)
    if "County" in work.columns:
        county = work.groupby("SA_Code")["County"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
        out.insert(1, "County", out["SA_Code"].map(county))
    return out


def assert_primary_existing_cohort(df: pd.DataFrame) -> None:
    """Fail fast if a primary modelling table contains non-Existing ratings."""
    if "TypeofRating" not in df.columns:
        raise ValueError("Primary modelling data must contain TypeofRating")
    values = set(df["TypeofRating"].map(normalise_token).dropna().astype(str).unique())
    if values != {"EXISTING"}:
        raise ValueError(
            f"Primary modelling data must contain only TypeofRating=Existing; observed={sorted(values)}"
        )


def audit_and_prepare_ber_b2(
    df: pd.DataFrame,
    *,
    output_dir: str | Path | None = None,
    save_validated: bool = True,
    remove_exact_duplicates: bool = True,
    remove_unexpected_provisional: bool = True,
    fail_on_critical_integrity: bool = True,
) -> AuditResult:
    """Apply study-specific eligibility rules to the already filtered dataset.

    No publisher outlier fences are re-applied. UIDHex is treated as an entry
    identifier and is never used for property deduplication.
    """
    raw = df.copy()
    raw["__ber_row_id"] = np.arange(len(raw), dtype=np.int64)
    miss = missingness_report(raw.drop(columns="__ber_row_id"))
    dup = duplicate_audit(raw)
    numeric_summary = energy_ber_numeric_summary(raw)
    type_audit = typeofrating_report(raw)
    uid_summary, uid_details = uidhex_audit(raw)
    integrity = integrity_check_report(raw)
    if fail_on_critical_integrity:
        assert_no_critical_integrity_violations(integrity)
    schema = schema_provenance_audit(raw, miss)
    publisher_provenance = publisher_filter_provenance_table(raw)

    work = raw.copy()
    impact_rows: list[dict] = []
    original_n = len(work)

    def apply(rule_id: str, description: str, mask: pd.Series, rule_type: str) -> None:
        nonlocal work
        mask = mask.reindex(work.index).fillna(False)
        before = len(work)
        removed = int(mask.sum())
        work = work.loc[~mask].copy()
        impact_rows.append({
            "rule_id": rule_id,
            "rule_type": rule_type,
            "description": description,
            "n_before": before,
            "n_removed": removed,
            "n_after": len(work),
            "removed_pct_step": _pct(removed, before),
            "cumulative_removed_n": original_n - len(work),
            "cumulative_removed_pct": _pct(original_n - len(work), original_n),
        })

    comparison_cols = [c for c in work.columns if c != "__ber_row_id"]
    exact_mask = work.duplicated(subset=comparison_cols, keep="first")
    if remove_exact_duplicates:
        apply("E0", "Remove exact duplicated rows only", exact_mask, "study_eligibility")
    else:
        impact_rows.append({
            "rule_id": "E0", "rule_type": "audit_only", "description": "Exact duplicate rows retained by request",
            "n_before": len(work), "n_removed": 0, "n_after": len(work), "removed_pct_step": 0.0,
            "cumulative_removed_n": original_n - len(work), "cumulative_removed_pct": _pct(original_n - len(work), original_n),
        })

    if remove_unexpected_provisional and "TypeofRating" in work.columns:
        provisional = work["TypeofRating"].map(normalise_token).eq("PROVISIONAL")
        apply(
            "E1", "Exclude unexpected provisional ratings; source publication states these were filtered",
            provisional, "provenance_consistency",
        )

    rating = normalised_energy_rating(work)
    invalid = ~rating.isin(VALID_BER_RATINGS)
    apply("E2", "Remove rows without a valid historical EnergyRating A1-G", invalid, "target_eligibility")

    rating = normalised_energy_rating(work)
    work["__energy_rating_normalised"] = rating
    work[TARGET_NAME] = make_target_from_energy_rating(rating).astype("int8")

    # Prefer the deposited canonical County field. CountyName contains detailed
    # labels such as Dublin postal districts and separate city labels, which
    # are unsuitable for county-level external holdout assignment.
    county_canonical_raw = work["County"].astype("string") if "County" in work else pd.Series(pd.NA, index=work.index, dtype="string")
    county_detailed_raw = work["CountyName"].astype("string") if "CountyName" in work else pd.Series(pd.NA, index=work.index, dtype="string")
    work["__county"] = (
        county_canonical_raw.str.strip().replace("", pd.NA)
        .fillna(county_detailed_raw.str.strip().replace("", pd.NA))
        .map(normalise_county_name)
        .astype("string")
    )

    # Freeze the primary record-level estimand before modelling. Existing ratings
    # represent eligible EPC records in the deposited snapshot. Without a validated
    # stable property identifier, they must not be described as unique dwellings. Final
    # ratings are a distinct post-completion/new-build population and are kept
    # only as an out-of-population sensitivity cohort.
    if "TypeofRating" not in work.columns:
        raise ValueError("TypeofRating is required to define the Existing primary cohort")
    work["__rating_type_normalised"] = work["TypeofRating"].map(normalise_token).astype("string")
    eligible_all = work.copy()
    final_sensitivity = eligible_all.loc[eligible_all["__rating_type_normalised"].eq("FINAL")].copy()
    other_rating = eligible_all.loc[~eligible_all["__rating_type_normalised"].isin(["EXISTING", "FINAL"])].copy()
    non_existing = ~work["__rating_type_normalised"].eq("EXISTING")
    apply(
        "E3",
        "Restrict primary retrofit cohort to TypeofRating=Existing; retain Final separately for sensitivity",
        non_existing,
        "primary_cohort_definition",
    )
    if work.empty:
        raise ValueError("No TypeofRating=Existing records remain for the primary cohort")
    work["__analysis_cohort"] = "primary_existing"
    final_sensitivity["__analysis_cohort"] = "final_rating_sensitivity"
    other_rating["__analysis_cohort"] = "other_rating_excluded"

    impact = pd.DataFrame(impact_rows)
    result = AuditResult(
        raw, eligible_all, work, final_sensitivity, other_rating, miss, dup, impact, numeric_summary, schema, type_audit,
        uid_summary, uid_details, integrity, publisher_provenance,
    )

    if output_dir is not None:
        out = ensure_dir(output_dir)
        safe_to_csv(miss, out / "missingness_report.csv")
        safe_to_csv(dup, out / "duplicate_report.csv")
        safe_to_csv(impact, out / "eligibility_filter_impact.csv")
        safe_to_csv(numeric_summary, out / "energy_rating_ber_numeric_summary.csv")
        safe_to_csv(schema, out / "dataset_schema_audit.csv")
        safe_to_csv(type_audit, out / "typeofrating_audit.csv")
        safe_to_csv(uid_summary, out / "uidhex_audit.csv")
        safe_to_csv(uid_details, out / "uidhex_repeated_details.csv")
        safe_to_csv(integrity, out / "integrity_checks.csv")
        safe_to_csv(publisher_provenance, out / "publisher_filter_provenance.csv")
        cohort_rows = []
        for cohort_name, frame in [
            ("all_target_eligible", eligible_all),
            ("primary_existing", work),
            ("final_rating_sensitivity", final_sensitivity),
            ("other_rating_excluded", other_rating),
        ]:
            cohort_rows.append({
                "cohort": cohort_name,
                "n_records": int(len(frame)),
                "pct_of_target_eligible": _pct(len(frame), len(eligible_all)),
                "below_B2_n": int(frame[TARGET_NAME].sum()) if len(frame) else 0,
                "below_B2_rate": float(frame[TARGET_NAME].mean()) if len(frame) else np.nan,
                "TypeofRating_values": ";".join(sorted(frame["__rating_type_normalised"].dropna().astype(str).unique())) if len(frame) else "",
                "role": {
                    "all_target_eligible": "audit_only",
                    "primary_existing": "primary_model_development_and_inference",
                    "final_rating_sensitivity": "out_of_population_sensitivity_only",
                    "other_rating_excluded": "excluded_from_all_modelling",
                }[cohort_name],
            })
        safe_to_csv(pd.DataFrame(cohort_rows), out / "cohort_definition_audit.csv")
        safe_to_csv(county_target_profile(work), out / "county_target_profile.csv")
        safe_to_csv(county_target_profile(final_sensitivity), out / "final_rating_county_target_profile.csv")
        safe_to_csv(county_canonicalization_audit(eligible_all), out / "county_canonicalization_audit.csv")
        safe_to_csv(sa_code_target_profile(work), out / "sa_code_target_profile.csv")
        safe_to_csv(pd.DataFrame([{
            "raw_records_current_file": len(raw),
            "target_eligible_records_all_rating_types": len(eligible_all),
            "primary_existing_records": len(work),
            "final_rating_sensitivity_records": len(final_sensitivity),
            "other_rating_excluded_records": len(other_rating),
            "primary_existing_pct_of_target_eligible": _pct(len(work), len(eligible_all)),
            "primary_existing_below_B2_rate": float(work[TARGET_NAME].mean()),
            "final_rating_below_B2_rate": float(final_sensitivity[TARGET_NAME].mean()) if len(final_sensitivity) else np.nan,
            "current_file_columns": len(df.columns),
            "paper_reported_variables": DATASET_PROVENANCE["published_variable_count"],
            "column_count_difference": len(df.columns) - int(DATASET_PROVENANCE["published_variable_count"]),
            "distribution_based_outlier_filtering_reapplied": False,
            "UIDHex_used_for_property_deduplication": False,
            "primary_cohort_definition": "TypeofRating=Existing",
            "final_rating_role": "sensitivity_only",
        }]), out / "dataset_size_summary.csv")
        write_json({
            **DATASET_PROVENANCE,
            "current_file_rows": len(raw),
            "current_file_columns": len(df.columns),
            "column_count_difference_from_data_article": len(df.columns) - int(DATASET_PROVENANCE["published_variable_count"]),
            "analysis_statement": "The deposited publisher-filtered dataset is used as the modelling source. Only study-specific eligibility, target construction, leakage control, and split preparation are applied.",
        }, out / "dataset_provenance.json")
        if save_validated:
            # Backwards-compatible primary path now contains Existing ratings only.
            safe_to_csv(work, out / "validated_ber_b2_dataset.csv")
            safe_to_csv(final_sensitivity, out / "final_rating_sensitivity_dataset.csv")
            try:
                work.to_parquet(out / "validated_ber_b2_dataset.parquet", index=False)
                final_sensitivity.to_parquet(out / "final_rating_sensitivity_dataset.parquet", index=False)
            except Exception as exc:
                (out / "parquet_write_warning.txt").write_text(str(exc), encoding="utf-8")
    return result
