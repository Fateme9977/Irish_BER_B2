"""Leakage-controlled physical feature engineering for below-B2 XGBoost."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import (
    DATASET_REFERENCE_YEAR,
    DERIVED_SOURCE_COLUMNS,
    IDENTIFIER_OR_SPLIT_COLUMNS,
    LEAKAGE_EXCLUSION_COLUMNS,
    PRIMARY_CATEGORICAL_COLUMNS,
    PRIMARY_NUMERIC_COLUMNS,
    PUBLISHER_FILTERED_COLUMNS,
    RATING_SOURCE_COLUMN,
    TARGET_NAME,
)
from .quality import make_target_from_energy_rating, normalised_energy_rating
from .utils import normalise_token, to_numeric


def make_ber_b2_target(df: pd.DataFrame) -> pd.Series:
    if TARGET_NAME in df.columns:
        return pd.to_numeric(df[TARGET_NAME], errors="coerce").astype("Int64")
    return make_target_from_energy_rating(normalised_energy_rating(df))


def target_summary(df: pd.DataFrame) -> pd.DataFrame:
    y = make_ber_b2_target(df)
    label = y.map({0: "B2_or_better", 1: "below_B2"}).fillna("invalid_or_missing")
    out = label.value_counts(dropna=False).rename_axis("target_class").reset_index(name="n")
    out["pct"] = out["n"] / max(len(y), 1) * 100
    return out


def _safe(df: pd.DataFrame, col: str, default=np.nan) -> pd.Series:
    return df[col] if col in df.columns else pd.Series(default, index=df.index)


def _normalised_category(s: pd.Series) -> pd.Series:
    return s.map(normalise_token).astype("string")


def _clean_numeric_name(col: str) -> str:
    return (
        col.replace("(sq m)", "m2")
        .replace("(", "_")
        .replace(")", "")
        .replace(" ", "_")
        .replace("/", "_")
        .lower()
    )


def build_physical_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return primary physical/system features and their original source fields.

    The source dataset has already been filtered by its publishers. This function
    performs feature construction only and never re-applies outlier fences.
    """
    out = pd.DataFrame(index=df.index)
    sources: dict[str, str] = {}

    year = to_numeric(_safe(df, "Year_of_Construction"))
    valid_year = year.between(1600, DATASET_REFERENCE_YEAR)
    out["building_age_years_2023"] = (DATASET_REFERENCE_YEAR - year).where(valid_year)
    sources["building_age_years_2023"] = "Year_of_Construction"

    # The source article uses 1977/1978 as the pre/post thermal-regulation split.
    out["construction_pre_1978"] = (year <= 1977).where(valid_year).astype("float32")
    sources["construction_pre_1978"] = "Year_of_Construction"

    # Preserve the legacy published floor-area field without pretending it is a
    # property identifier or recomputing the publishers' geometry filters.
    reported_area = to_numeric(_safe(df, "GroundFloorArea(sq m)"))
    out["reported_floor_area_m2"] = reported_area.where(reported_area > 0)
    out["log_reported_floor_area_m2"] = np.log1p(out["reported_floor_area_m2"].clip(lower=0))
    sources["reported_floor_area_m2"] = "GroundFloorArea(sq m)"
    sources["log_reported_floor_area_m2"] = "GroundFloorArea(sq m)"

    for col in PRIMARY_NUMERIC_COLUMNS:
        if col in df.columns:
            clean = _clean_numeric_name(col)
            # Avoid overwriting engineered names if a future source column collides.
            if clean in out.columns:
                clean = f"source_{clean}"
            out[clean] = to_numeric(df[col])
            sources[clean] = col

    wall_area = to_numeric(_safe(df, "WallArea"))
    window_area = to_numeric(_safe(df, "WindowArea"))
    door_area = to_numeric(_safe(df, "DoorArea"))
    valid_wall = wall_area.where(wall_area > 0)
    out["window_to_wall_ratio"] = (window_area / valid_wall).clip(lower=0, upper=2)
    out["opening_to_wall_ratio"] = ((window_area + door_area) / valid_wall).clip(lower=0, upper=2)
    sources["window_to_wall_ratio"] = "WallArea; WindowArea"
    sources["opening_to_wall_ratio"] = "WallArea; WindowArea; DoorArea"

    for col in PRIMARY_CATEGORICAL_COLUMNS:
        if col in df.columns:
            out[col] = _normalised_category(df[col])
            sources[col] = col

    return out, sources


@dataclass
class FeatureBuilder:
    max_categories: int = 40
    min_category_count: int = 25
    strict_schema: bool = True
    minimum_candidate_coverage: float = 0.80
    allowed_source_columns: List[str] | None = None
    categorical_columns_: List[str] = field(default_factory=list)
    numeric_columns_: List[str] = field(default_factory=list)
    medians_: Dict[str, float] = field(default_factory=dict)
    category_levels_: Dict[str, List[str]] = field(default_factory=dict)
    feature_columns_: List[str] = field(default_factory=list)
    base_feature_to_source_: Dict[str, str] = field(default_factory=dict)
    encoded_to_source_: Dict[str, str] = field(default_factory=dict)
    expected_source_columns_: List[str] = field(default_factory=list)
    candidate_feature_coverage_: float = 0.0

    def _validate_input_schema(self, df: pd.DataFrame, *, fitting: bool) -> None:
        required = {"EnergyRating", "TypeofRating", "SA_Code", "DateOfAssessment"}
        missing_required = sorted(required - set(df.columns))
        if missing_required:
            raise ValueError(f"Required BER columns are missing: {missing_required}")
        candidates = set(PRIMARY_NUMERIC_COLUMNS + PRIMARY_CATEGORICAL_COLUMNS + DERIVED_SOURCE_COLUMNS)
        present = candidates.intersection(df.columns)
        coverage = len(present) / max(len(candidates), 1)
        if fitting:
            self.candidate_feature_coverage_ = float(coverage)
        if coverage < self.minimum_candidate_coverage:
            raise ValueError(
                f"Candidate feature coverage is {coverage:.1%}, below the required "
                f"{self.minimum_candidate_coverage:.1%}. Check dataset version/schema."
            )
        if not fitting and self.strict_schema:
            missing_expected = sorted(set(self.expected_source_columns_) - set(df.columns))
            if missing_expected:
                raise ValueError(
                    "Prediction data are missing source columns used during fitting: "
                    + ", ".join(missing_expected[:30])
                )

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self._validate_input_schema(df, fitting=True)
        frame, sources = build_physical_feature_frame(df)
        if self.allowed_source_columns is not None:
            allowed = set(self.allowed_source_columns)
            keep = [name for name, src in sources.items() if all(part.strip() in allowed for part in str(src).split(";") if part.strip())]
            if not keep:
                raise ValueError("The restricted feature set produced no model features")
            frame = frame[keep].copy()
            sources = {k: v for k, v in sources.items() if k in keep}
        self.expected_source_columns_ = sorted({part.strip() for src in sources.values() for part in str(src).split(";") if part.strip()})
        self.base_feature_to_source_ = dict(sources)
        self.categorical_columns_ = [
            c for c in frame
            if pd.api.types.is_string_dtype(frame[c]) or frame[c].dtype == "object"
        ]
        self.numeric_columns_ = [c for c in frame if c not in self.categorical_columns_]
        self.medians_ = {}
        for col in self.numeric_columns_:
            s = pd.to_numeric(frame[col], errors="coerce")
            self.medians_[col] = float(s.median()) if s.notna().any() else 0.0
        self.category_levels_ = {}
        for col in self.categorical_columns_:
            s = frame[col].fillna("__MISSING__").astype(str)
            vc = s.value_counts()
            keep = list(vc[vc >= self.min_category_count].head(self.max_categories).index)
            levels = list(dict.fromkeys(keep + ["__OTHER__", "__MISSING__"]))
            self.category_levels_[col] = levels
        X = self._encode(frame)
        self.feature_columns_ = list(X.columns)
        self.encoded_to_source_ = {}
        for encoded in self.feature_columns_:
            base = encoded
            for cat in self.categorical_columns_:
                prefix = f"{cat}="
                if encoded.startswith(prefix):
                    base = cat
                    break
            self.encoded_to_source_[encoded] = self.base_feature_to_source_.get(base, base)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_columns_:
            raise RuntimeError("FeatureBuilder must be fitted before transform")
        self._validate_input_schema(df, fitting=False)
        frame, sources = build_physical_feature_frame(df)
        if self.allowed_source_columns is not None:
            allowed = set(self.allowed_source_columns)
            keep = [name for name, src in sources.items() if all(part.strip() in allowed for part in str(src).split(";") if part.strip())]
            frame = frame[keep].copy()
        X = self._encode(frame)
        return X.reindex(columns=self.feature_columns_, fill_value=0.0).astype("float32")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def _encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        pieces: list[pd.DataFrame | pd.Series] = []
        numeric = self.numeric_columns_ or [
            c for c in frame
            if not (pd.api.types.is_string_dtype(frame[c]) or frame[c].dtype == "object")
        ]
        for col in numeric:
            s = pd.to_numeric(frame[col], errors="coerce") if col in frame else pd.Series(np.nan, index=frame.index)
            pieces.append(s.fillna(self.medians_.get(col, 0.0)).astype("float32").rename(col))

        cats = self.categorical_columns_ or [
            c for c in frame
            if pd.api.types.is_string_dtype(frame[c]) or frame[c].dtype == "object"
        ]
        for col in cats:
            s = frame[col].fillna("__MISSING__").astype(str) if col in frame else pd.Series("__MISSING__", index=frame.index)
            levels = self.category_levels_.get(col)
            if levels is None:
                vc = s.value_counts()
                levels = list(vc.head(self.max_categories).index) + ["__OTHER__", "__MISSING__"]
            keep = set(levels) - {"__OTHER__", "__MISSING__"}
            s = s.where(s.isin(keep) | s.eq("__MISSING__"), "__OTHER__")
            for level in levels:
                pieces.append(s.eq(level).astype("float32").rename(f"{col}={level}"))
        return pd.concat(pieces, axis=1) if pieces else pd.DataFrame(index=frame.index)


def barrier_taxonomy(source_field: str) -> str:
    """Policy-facing taxonomy for model-based predictive associations."""
    source = str(source_field).split(";")[0].strip()
    contextual = {
        "Year_of_Construction", "DwellingTypeDescr", "StructureType",
        "NoStoreys", "GroundFloorArea(sq m)", "WallArea", "RoofArea",
        "FloorArea", "WindowArea", "DoorArea", "NoOfSidesSheltered",
        "ThermalMassCategory", "PredominantRoofType", "PredominantRoofTypeArea",
        "LivingAreaPercent", "RoomInRoofArea",
    }
    modifiable = {
        "UValueWall", "UValueRoof", "UValueFloor", "UValueWindow", "UvalueDoor",
        "PercentageDraughtStripped", "PermeabilityTestResult", "InsulationType",
        "InsulationThickness", "ThermalBridgingFactor", "LowEnergyLightingPercent",
        "HeatSystemControlCat", "HeatSystemResponseCat", "CHBoilerThermostatControlled",
        "OBBoilerThermostatControlled", "CylinderStat", "DraftLobby",
        "VentilationMethod", "FanPowerManuDeclaredValue", "HeatExchangerEff",
        "NoOfChimneys", "NoOfOpenFlues", "NoOfFansAndVents",
    }
    partly = {
        "MainSpaceHeatingFuel", "MainWaterHeatingFuel", "SupplSHFuel", "SupplWHFuel",
        "HSMainSystemEfficiency", "HSSupplSystemEff", "WHMainSystemEff",
        "WarmAirHeatingSystem", "UndergroundHeating", "SolarHotWaterHeating",
        "CombiBoiler", "WaterStorageVolume", "DeclaredLossFactor",
        "SHRenewableResources", "WHRenewableResources", "SolarSpaceHeatingSystem",
        "CHPSystemType", "CHPFuelType", "CHPElecEff", "CHPHeatEff",
    }
    if source in modifiable:
        return "modifiable_or_upgradeable"
    if source in partly:
        return "partly_modifiable_system_choice"
    if source in contextual:
        return "contextual_or_nonmodifiable"
    return "context_dependent"


def make_feature_dictionary() -> pd.DataFrame:
    rows: list[dict] = [{
        "feature_name": TARGET_NAME,
        "source_field": RATING_SOURCE_COLUMN,
        "data_type": "binary outcome",
        "included_primary": False,
        "exclusion_reason": "Target construction only",
        "leakage_risk": "target",
        "barrier_taxonomy": "not_applicable",
        "publisher_filtered_or_checked": True,
        "notes": "below_B2=1 for B3-G; 0 for A1-B2 on the historical Irish BER scale",
    }]
    rows.extend([
        {
            "feature_name": "building_age_years_2023; construction_pre_1978",
            "source_field": "Year_of_Construction",
            "data_type": "numeric/binary",
            "included_primary": True,
            "exclusion_reason": "",
            "leakage_risk": "low",
            "barrier_taxonomy": "contextual_or_nonmodifiable",
            "publisher_filtered_or_checked": True,
            "notes": "Reference year 2023; 1977/1978 split follows the source article's thermal-regulation segmentation",
        },
        {
            "feature_name": "reported_floor_area_m2; log_reported_floor_area_m2",
            "source_field": "GroundFloorArea(sq m)",
            "data_type": "numeric",
            "included_primary": True,
            "exclusion_reason": "",
            "leakage_risk": "low",
            "barrier_taxonomy": "contextual_or_nonmodifiable",
            "publisher_filtered_or_checked": True,
            "notes": "Legacy published floor-area field; publisher fences are not re-applied",
        },
        {
            "feature_name": "window_to_wall_ratio; opening_to_wall_ratio",
            "source_field": "WallArea; WindowArea; DoorArea",
            "data_type": "numeric",
            "included_primary": True,
            "exclusion_reason": "",
            "leakage_risk": "low",
            "barrier_taxonomy": "contextual_or_nonmodifiable",
            "publisher_filtered_or_checked": True,
            "notes": "Derived geometry ratios",
        },
    ])
    for col in PRIMARY_NUMERIC_COLUMNS:
        rows.append({
            "feature_name": col, "source_field": col, "data_type": "numeric",
            "included_primary": True, "exclusion_reason": "", "leakage_risk": "low",
            "barrier_taxonomy": barrier_taxonomy(col),
            "publisher_filtered_or_checked": col in PUBLISHER_FILTERED_COLUMNS,
            "notes": "Physical or system input",
        })
    for col in PRIMARY_CATEGORICAL_COLUMNS:
        rows.append({
            "feature_name": col, "source_field": col, "data_type": "categorical",
            "included_primary": True, "exclusion_reason": "", "leakage_risk": "low",
            "barrier_taxonomy": barrier_taxonomy(col),
            "publisher_filtered_or_checked": col in PUBLISHER_FILTERED_COLUMNS,
            "notes": "Low/medium-cardinality physical or system descriptor",
        })
    for col in sorted(LEAKAGE_EXCLUSION_COLUMNS):
        rows.append({
            "feature_name": col, "source_field": col, "data_type": "excluded",
            "included_primary": False,
            "exclusion_reason": "Direct/near-direct BER, energy, carbon, DEAP-derived, or quality-control output",
            "leakage_risk": "high", "barrier_taxonomy": "not_applicable",
            "publisher_filtered_or_checked": col in PUBLISHER_FILTERED_COLUMNS,
            "notes": "Never enters the primary feature matrix",
        })
    for col in sorted(IDENTIFIER_OR_SPLIT_COLUMNS):
        rows.append({
            "feature_name": col, "source_field": col, "data_type": "excluded/admin",
            "included_primary": False,
            "exclusion_reason": "Identifier, grouping, temporal, or administrative field",
            "leakage_risk": "medium", "barrier_taxonomy": "not_applicable",
            "publisher_filtered_or_checked": col in PUBLISHER_FILTERED_COLUMNS,
            "notes": "May be retained for audit/splitting only; UIDHex is entry-level, not a property id",
        })
    return pd.DataFrame(rows).drop_duplicates(subset=["feature_name", "source_field"], keep="first")
