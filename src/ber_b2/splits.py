"""Independent five-role splitting with SA_Code grouping and optional held-out counties."""
from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .analysis_plan import normalise_county_name
from .config import DEFAULT_ROLE_FRACTIONS, RANDOM_STATE, TARGET_NAME
from .features import make_ber_b2_target


def sa_groups(df: pd.DataFrame) -> pd.Series:
    """Return normalised Small Area codes.

    Missing SA codes remain missing. UIDHex is deliberately not used as a group
    fallback because the source publication defines it as an entry identifier,
    not a property or geographic grouping key.
    """
    if "SA_Code" not in df.columns:
        return pd.Series(pd.NA, index=df.index, dtype="string", name="SA_Code")
    return df["SA_Code"].astype("string").str.strip().replace("", pd.NA)


def county_series(df: pd.DataFrame) -> pd.Series:
    """Return canonical county labels for split assignment.

    The deposited dataset's ``County`` field is the preferred county-level
    geography. ``CountyName`` can contain Dublin postal districts and city
    labels, so it is used only as a fallback and then canonicalised.
    """
    canonical = (
        df["County"].astype("string")
        if "County" in df
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    prepared = (
        df["__county"].astype("string")
        if "__county" in df
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    detailed = (
        df["CountyName"].astype("string")
        if "CountyName" in df
        else pd.Series(pd.NA, index=df.index, dtype="string")
    )
    # Re-canonicalise even previously validated files. This protects against
    # older Stage 01 outputs where __county was derived from CountyName first.
    raw = (
        canonical.str.strip().replace("", pd.NA)
        .fillna(prepared.str.strip().replace("", pd.NA))
        .fillna(detailed.str.strip().replace("", pd.NA))
    )
    return raw.map(normalise_county_name).astype("string")


def _group_split_balanced(
    index: pd.Index,
    y: pd.Series,
    groups: pd.Series,
    test_fraction: float,
    seed: int,
    n_candidates: int = 64,
) -> tuple[pd.Index, pd.Index]:
    """Choose a group-disjoint candidate close to requested size/prevalence."""
    splitter = GroupShuffleSplit(n_splits=n_candidates, test_size=test_fraction, random_state=seed)
    global_rate = float(y.loc[index].mean())
    best = None
    best_score = float("inf")
    for train_pos, test_pos in splitter.split(np.zeros(len(index)), y.loc[index], groups.loc[index]):
        train_idx = index[train_pos]
        test_idx = index[test_pos]
        if y.loc[train_idx].nunique() < 2 or y.loc[test_idx].nunique() < 2:
            continue
        size_error = abs(len(test_idx) / len(index) - test_fraction)
        prevalence_error = abs(float(y.loc[test_idx].mean()) - global_rate)
        group_error = abs(groups.loc[test_idx].nunique() / max(groups.loc[index].nunique(), 1) - test_fraction)
        score = size_error + prevalence_error + 0.25 * group_error
        if score < best_score:
            best = (train_idx, test_idx)
            best_score = score
    if best is None:
        raise ValueError("Could not create a group-disjoint split containing both target classes")
    return best


def _random_split(index: pd.Index, y: pd.Series, groups: pd.Series, test_fraction: float, seed: int) -> tuple[pd.Index, pd.Index]:
    train_idx, test_idx = train_test_split(
        index, test_size=test_fraction, random_state=seed, stratify=y.loc[index]
    )
    return pd.Index(train_idx), pd.Index(test_idx)


def make_five_role_split(
    df: pd.DataFrame,
    *,
    strategy: str = "sa_code",
    role_fractions: Mapping[str, float] = DEFAULT_ROLE_FRACTIONS,
    held_out_counties: list[str] | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[Dict[str, pd.Index], dict]:
    y_all = make_ber_b2_target(df)
    valid_target = y_all.notna()
    work = df.loc[valid_target].copy()
    y = y_all.loc[valid_target].astype(int)
    counties = county_series(work)
    groups = sa_groups(work)

    held_norm = {normalise_county_name(x) for x in (held_out_counties or []) if str(x).strip()}
    available_counties = set(counties.dropna().astype(str).unique())
    missing_counties = sorted(held_norm - available_counties)
    if missing_counties:
        preview = ", ".join(sorted(available_counties)[:30])
        raise ValueError(
            f"Pre-specified external counties were not found after county-name normalisation: {missing_counties}. "
            f"Available examples: {preview}"
        )
    external_mask = counties.isin(held_norm)
    external_idx = work.index[external_mask]
    for county in sorted(held_norm):
        county_idx = work.index[counties.eq(county)]
        if len(county_idx) < 100 or y.loc[county_idx].nunique() < 2:
            raise ValueError(
                f"External holdout county {county!r} has too few eligible rows or only one target class "
                f"(n={len(county_idx)}, classes={y.loc[county_idx].nunique()})."
            )

    candidate_dev = work.index[~external_mask]
    missing_group_idx = pd.Index([])
    if strategy == "sa_code":
        missing_group_mask = groups.loc[candidate_dev].isna()
        missing_group_idx = candidate_dev[missing_group_mask.to_numpy()]
        dev_idx = candidate_dev[~missing_group_mask.to_numpy()]
    elif strategy == "random":
        dev_idx = candidate_dev
    else:
        raise ValueError("strategy must be 'sa_code' or 'random'")

    if len(dev_idx) < 100:
        raise ValueError("Too few development rows after held-out counties and split eligibility checks")
    if y.loc[dev_idx].nunique() < 2:
        raise ValueError("Development cohort contains only one target class")

    fractions = dict(role_fractions)
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError("Role fractions must sum to 1")

    split_fn = _group_split_balanced if strategy == "sa_code" else _random_split
    remaining = pd.Index(dev_idx)
    roles: Dict[str, pd.Index] = {}
    allocated = 0.0
    peel_order = [
        "internal_test", "conformal_calibration",
        "probability_calibration", "hyperparameter_validation",
    ]
    for i, role in enumerate(peel_order):
        desired = fractions[role]
        remaining_share = 1.0 - allocated
        conditional = desired / remaining_share
        remaining, selected = split_fn(
            remaining, y, groups, conditional, random_state + i
        )
        roles[role] = selected
        allocated += desired
    roles["train_fit"] = remaining
    roles["external_holdout"] = external_idx
    roles["excluded_missing_SA_Code"] = missing_group_idx

    for role in ["train_fit", "hyperparameter_validation", "probability_calibration", "conformal_calibration", "internal_test"]:
        if len(roles[role]) == 0 or y.loc[roles[role]].nunique() < 2:
            raise ValueError(f"Required role {role!r} is empty or contains only one target class")

    # Hard geographic leakage guard: every row from a planned canonical
    # external county must be external, and no development role may contain
    # one of those counties.
    internal_idx = pd.Index(np.concatenate([
        np.asarray(roles[role])
        for role in ["train_fit", "hyperparameter_validation", "probability_calibration", "conformal_calibration", "internal_test"]
    ]))
    internal_counties = set(counties.loc[internal_idx].dropna().astype(str).unique())
    leaked_counties = sorted(internal_counties.intersection(held_norm))
    if leaked_counties:
        raise AssertionError(f"Canonical county leakage into development roles: {leaked_counties}")
    expected_external = set(work.index[counties.isin(held_norm)])
    observed_external = set(external_idx)
    if expected_external != observed_external:
        raise AssertionError(
            "External holdout assignment does not include every row from the "
            "pre-specified canonical counties"
        )

    # Vectorised manifest construction. The previous row-by-row loop was
    # unnecessarily slow on the 709k-record deposited dataset.
    role_series = pd.Series("unassigned", index=work.index, dtype="string")
    for role, idxs in roles.items():
        role_series.loc[idxs] = role
    manifest = pd.DataFrame({
        "row_index": work.index,
        "__ber_row_id": work["__ber_row_id"].to_numpy() if "__ber_row_id" in work else work.index.to_numpy(),
        "role": role_series.to_numpy(),
        TARGET_NAME: y.loc[work.index].astype(int).to_numpy(),
        "SA_Code": groups.loc[work.index].to_numpy(),
        "County": counties.loc[work.index].to_numpy(),
        "UIDHex": work["UIDHex"].to_numpy() if "UIDHex" in work else None,
    })


    info = {
        "split_strategy": strategy,
        "held_out_counties": sorted(held_norm),
        "n_target_eligible": int(len(work)),
        "n_development_split_eligible": int(len(dev_idx)),
        "n_external_holdout": int(len(external_idx)),
        "n_external_holdout_with_SA_Code": int(groups.loc[external_idx].notna().sum()),
        "n_external_holdout_missing_SA_Code": int(groups.loc[external_idx].isna().sum()),
        "n_excluded_missing_SA_Code": int(len(missing_group_idx)),
        "canonical_county_source_priority": "County then CountyName fallback",
        "canonical_county_leakage_check_passed": True,
        "n_unique_sa_codes_development": int(groups.loc[dev_idx].nunique(dropna=True)),
        "roles": {},
        "uidhex_used_for_grouping": False,
    }
    for role, idxs in roles.items():
        info["roles"][role] = {
            "n": int(len(idxs)),
            "below_B2_rate": float(y.loc[idxs].mean()) if len(idxs) else np.nan,
            "n_sa_codes": int(groups.loc[idxs].nunique(dropna=True)) if len(idxs) else 0,
            "n_counties": int(counties.loc[idxs].nunique()) if len(idxs) else 0,
        }
    return roles, {"summary": info, "manifest": manifest}
