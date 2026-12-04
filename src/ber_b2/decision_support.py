"""Risk × conformal-uncertainty decision categories and threshold sensitivity."""
from __future__ import annotations

import pandas as pd

from .config import RISK_BINS


def add_decision_categories(
    df: pd.DataFrame,
    *,
    prob_col: str = "prob_below_B2",
    low: float = RISK_BINS[0],
    high: float = RISK_BINS[1],
) -> pd.DataFrame:
    if not (0 <= low < high <= 1):
        raise ValueError("Decision thresholds must satisfy 0 <= low < high <= 1")
    out = df.copy()
    p = pd.to_numeric(out[prob_col], errors="coerce")
    out["risk_band"] = pd.cut(
        p,
        bins=[-float("inf"), low, high, float("inf")],
        labels=["low_risk", "medium_risk", "high_risk"],
        right=False,
    ).astype(str)
    if "prediction_set_size" in out:
        size = pd.to_numeric(out["prediction_set_size"], errors="coerce")
        forced = (
            pd.to_numeric(out["forced_nonempty"], errors="coerce").fillna(0).eq(1)
            if "forced_nonempty" in out.columns
            else pd.Series(False, index=out.index)
        )
        out["uncertainty_reason"] = "singleton_exact_or_operational_set"
        out.loc[size.eq(2), "uncertainty_reason"] = "natural_ambiguous_two_label_set"
        out.loc[forced, "uncertainty_reason"] = "minimal_singleton_augmentation_after_exact_abstention"
        out.loc[size.eq(0), "uncertainty_reason"] = "invalid_empty_operational_set"
        out["uncertainty_band"] = size.map({
            0: "invalid_or_empty_set",
            1: "low_uncertainty",
            2: "high_uncertainty",
        }).fillna("unknown_uncertainty")
        # A forced singleton is operationally non-empty but remains an abstention
        # signal and therefore must not be presented as low uncertainty.
        out.loc[forced, "uncertainty_band"] = "high_uncertainty"
    else:
        out["uncertainty_band"] = "not_conformalised"
        out["uncertainty_reason"] = "not_conformalised"
    mapping = {
        ("high_risk", "low_uncertainty"): "priority_retrofit_screening",
        ("high_risk", "high_uncertainty"): "audit_before_retrofit_decision",
        ("medium_risk", "low_uncertainty"): "targeted_cost_benefit_assessment",
        ("medium_risk", "high_uncertainty"): "collect_additional_building_data",
        ("low_risk", "low_uncertainty"): "low_immediate_priority",
        ("low_risk", "high_uncertainty"): "verify_before_deprioritising",
    }
    out["decision_category"] = [
        mapping.get((r, u), "manual_review")
        for r, u in zip(out["risk_band"], out["uncertainty_band"])
    ]
    out["decision_low_threshold"] = float(low)
    out["decision_high_threshold"] = float(high)
    return out


def decision_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    group_cols = ["risk_band", "uncertainty_band"]
    if "uncertainty_reason" in df.columns:
        group_cols.append("uncertainty_reason")
    group_cols.append("decision_category")
    for optional in ["decision_low_threshold", "decision_high_threshold"]:
        if optional in df.columns:
            group_cols.append(optional)
    out = df.groupby(group_cols, dropna=False).size().reset_index(name="n")
    out["pct"] = out["n"] / len(df) * 100
    return out.sort_values(group_cols)


def decision_threshold_sensitivity(
    predictions: pd.DataFrame,
    *,
    threshold_pairs: list[tuple[float, float]],
    prob_col: str = "prob_below_B2",
) -> pd.DataFrame:
    rows = []
    for low, high in threshold_pairs:
        labelled = add_decision_categories(predictions, prob_col=prob_col, low=low, high=high)
        summary = decision_summary(labelled)
        summary["threshold_pair"] = f"{low:.2f}_{high:.2f}"
        rows.append(summary)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def threshold_utility_analysis(predictions: pd.DataFrame, *, prob_col: str="prob_below_B2", y_col: str="y_true", false_negative_cost_ratios=(1,2,5,10), audit_capacity_fractions=(0.1,0.2,0.3)) -> pd.DataFrame:
    """Pre-specified screening utility across cost and audit-capacity scenarios."""
    import numpy as np
    work=predictions[[prob_col,y_col]].dropna().copy(); work=work.sort_values(prob_col,ascending=False).reset_index(drop=True)
    rows=[]; n=len(work)
    for capacity in audit_capacity_fractions:
        k=max(1,int(np.ceil(float(capacity)*n))); selected=np.zeros(n,dtype=bool); selected[:k]=True; y=work[y_col].to_numpy(int)
        tp=int(((y==1)&selected).sum()); fp=int(((y==0)&selected).sum()); fn=int(((y==1)&~selected).sum()); tn=int(((y==0)&~selected).sum())
        for ratio in false_negative_cost_ratios:
            cost=float(fp+float(ratio)*fn); max_cost=float((y==0).sum()+float(ratio)*(y==1).sum())
            rows.append({"audit_capacity_fraction":float(capacity),"n_selected":k,"false_negative_cost_ratio":float(ratio),"tp":tp,"fp":fp,"fn":fn,"tn":tn,"weighted_error_cost":cost,"normalised_weighted_error_cost":cost/max(max_cost,1.0),"recall_below_B2":tp/max(tp+fn,1),"precision_below_B2":tp/max(tp+fp,1)})
    return pd.DataFrame(rows)
