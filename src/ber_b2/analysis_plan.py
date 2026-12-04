"""Frozen analysis-plan helpers for the final Irish BER B2 workflow."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


# Counties are canonicalised for geographic holdout purposes. The source file
# contains a canonical ``County`` column as well as detailed ``CountyName``
# labels such as Dublin postal districts and separate city labels. These must
# not be treated as independent counties during external validation.
_IRISH_COUNTY_NAMES = {
    "Carlow", "Cavan", "Clare", "Cork", "Donegal", "Dublin", "Galway",
    "Kerry", "Kildare", "Kilkenny", "Laois", "Leitrim", "Limerick",
    "Longford", "Louth", "Mayo", "Meath", "Monaghan", "Offaly",
    "Roscommon", "Sligo", "Tipperary", "Waterford", "Westmeath",
    "Wexford", "Wicklow",
}


def _basic_county_token(value: object) -> str:
    if value is None:
        return "UNKNOWN_COUNTY"
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return "UNKNOWN_COUNTY"
    text = re.sub(r"^CO\.?\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^COUNTY\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+COUNTY$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text.title()


def normalise_county_name(value: object) -> str:
    """Return a canonical county used for holdout assignment.

    This deliberately collapses detailed source labels into the county-level
    geography required by the frozen analysis plan. Examples include Dublin
    postal districts, ``Cork City`` and ``Galway City``. The canonical
    ``County`` column is preferred elsewhere, but these aliases make the
    fallback robust and prevent geographic leakage when only ``CountyName`` is
    available.
    """
    text = _basic_county_token(value)
    if text == "UNKNOWN_COUNTY":
        return text

    compact = re.sub(r"[^A-Z0-9]+", " ", text.upper()).strip()

    # Dublin postal districts and local-authority labels all belong to the
    # pre-specified Dublin county holdout for this study.
    if re.match(r"^DUBLIN(?:\s|$)", compact):
        return "Dublin"
    if compact in {
        "FINGAL", "SOUTH DUBLIN", "DUN LAOGHAIRE RATHDOWN",
        "DÚN LAOGHAIRE RATHDOWN", "DUNLAOGHAIRE RATHDOWN",
    }:
        return "Dublin"

    # City/county duplicates appearing in the deposited dataset.
    city_aliases = {
        "CORK CITY": "Cork",
        "GALWAY CITY": "Galway",
        "LIMERICK CITY": "Limerick",
        "WATERFORD CITY": "Waterford",
    }
    if compact in city_aliases:
        return city_aliases[compact]

    # General defensive handling for '<county> City'.
    if text.endswith(" City"):
        base = text[:-5].strip().title()
        if base in _IRISH_COUNTY_NAMES:
            return base

    return text


def load_analysis_plan(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Analysis plan not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        plan = json.load(f)
    if not plan.get("frozen_before_model_fitting", False):
        raise ValueError("The final analysis plan must declare frozen_before_model_fitting=true")
    counties = plan.get("external_holdout_counties", [])
    if len(counties) < 3:
        raise ValueError("Final analysis plan must pre-specify at least three external holdout counties")
    plan["external_holdout_counties"] = [normalise_county_name(x) for x in counties]
    return plan


def resolve_held_out_counties(
    *,
    analysis_plan: dict,
    cli_value: str = "",
    allow_override: bool = False,
) -> list[str]:
    planned = [normalise_county_name(x) for x in analysis_plan.get("external_holdout_counties", [])]
    supplied = [normalise_county_name(x) for x in cli_value.split(",") if x.strip()]
    if supplied and supplied != planned and not allow_override:
        raise ValueError(
            "--held-out-counties differs from the frozen analysis plan. "
            "Use the plan values or pass --allow-analysis-plan-override and document the protocol deviation."
        )
    return supplied if supplied else planned


def parse_threshold_pairs(value: str | None, analysis_plan: dict) -> list[tuple[float, float]]:
    if value:
        pairs = []
        for token in value.split(","):
            low_text, high_text = token.strip().split(":", 1)
            pairs.append((float(low_text), float(high_text)))
    else:
        pairs = [tuple(map(float, pair)) for pair in analysis_plan["decision_threshold_sensitivity"]]
    for low, high in pairs:
        if not (0 <= low < high <= 1):
            raise ValueError(f"Invalid decision-threshold pair: {low}, {high}")
    return pairs
