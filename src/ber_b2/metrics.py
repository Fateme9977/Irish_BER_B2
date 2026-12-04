"""Discrimination, threshold, probability, calibration, and grouped-bootstrap metrics."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_CI_METRICS = (
    "roc_auc",
    "pr_auc",
    "pr_auc_B2_or_better",
    "macro_pr_auc",
    "balanced_accuracy",
    "precision_below_B2",
    "recall_below_B2",
    "specificity_B2_or_better",
    "f1_below_B2",
    "mcc",
    "brier_score",
    "log_loss",
    "ece_10bin",
    "ece_adaptive_10bin",
    "calibration_intercept",
    "calibration_slope",
)


def _as_weight(sample_weight, n: int) -> np.ndarray:
    if sample_weight is None:
        return np.ones(n, dtype=float)
    w = np.asarray(sample_weight, dtype=float)
    if w.shape != (n,):
        raise ValueError("sample_weight must have one value per observation")
    if np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError("sample_weight must be finite and non-negative")
    return w


def expected_calibration_error(y_true, prob, n_bins: int = 10, sample_weight=None) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    w = _as_weight(sample_weight, len(y))
    total = float(w.sum())
    if total <= 0:
        return np.nan
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi) & (w > 0)
        if mask.any():
            bin_weight = float(w[mask].sum())
            observed = float(np.average(y[mask], weights=w[mask]))
            predicted = float(np.average(p[mask], weights=w[mask]))
            ece += (bin_weight / total) * abs(observed - predicted)
    return float(ece)



def adaptive_expected_calibration_error(y_true, prob, n_bins: int = 10, sample_weight=None) -> float:
    """Equal-frequency ECE, less sensitive to sparse fixed-width bins."""
    y=np.asarray(y_true,dtype=int); p=np.asarray(prob,dtype=float); w=_as_weight(sample_weight,len(y))
    valid=np.isfinite(p)&np.isfinite(y)&(w>0); y,p,w=y[valid],p[valid],w[valid]
    if len(y)==0: return np.nan
    order=np.argsort(p); chunks=np.array_split(order,min(n_bins,len(order))); total=float(w.sum()); ece=0.0
    for idx in chunks:
        if len(idx)==0: continue
        bw=float(w[idx].sum()); ece += (bw/total)*abs(float(np.average(y[idx],weights=w[idx]))-float(np.average(p[idx],weights=w[idx])))
    return float(ece)

def calibration_intercept_slope(y_true, prob, sample_weight=None) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    w = _as_weight(sample_weight, len(y))
    valid = np.isfinite(p) & np.isfinite(y) & (w > 0)
    y, p, w = y[valid], p[valid], w[valid]
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    try:
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000).fit(
            logit, y, sample_weight=w
        )
        return float(model.intercept_[0]), float(model.coef_[0, 0])
    except Exception:
        return np.nan, np.nan


def _weighted_mcc(tn: float, fp: float, fn: float, tp: float) -> float:
    numerator = tp * tn - fp * fn
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float(numerator / denominator) if denominator > 0 else np.nan


def classification_report_row(
    y_true,
    prob,
    *,
    split_name: str,
    threshold: float = 0.5,
    model_name: str = "xgboost",
    sample_weight=None,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    w = _as_weight(sample_weight, len(y))
    valid = np.isfinite(p) & np.isfinite(y) & (w > 0)
    y, p, w = y[valid], p[valid], w[valid]
    if len(y) == 0:
        raise ValueError("No valid observations available for metric calculation")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1], sample_weight=w).ravel()
    intercept, slope = calibration_intercept_slope(y, p, sample_weight=w)
    weighted_n = float(w.sum())
    out = {
        "model": model_name,
        "split": split_name,
        "threshold": float(threshold),
        "n": int(len(y)),
        "weighted_n": weighted_n,
        "prevalence_below_B2": float(np.average(y, weights=w)),
        "accuracy": float(accuracy_score(y, pred, sample_weight=w)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred, sample_weight=w)),
        "precision_below_B2": float(precision_score(y, pred, zero_division=0, sample_weight=w)),
        "recall_below_B2": float(recall_score(y, pred, zero_division=0, sample_weight=w)),
        "specificity_B2_or_better": float(tn / max(tn + fp, 1e-15)),
        "negative_predictive_value": float(tn / max(tn + fn, 1e-15)),
        "f1_below_B2": float(f1_score(y, pred, zero_division=0, sample_weight=w)),
        "mcc": _weighted_mcc(float(tn), float(fp), float(fn), float(tp)),
        "brier_score": float(brier_score_loss(y, p, sample_weight=w)),
        "log_loss": float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1], sample_weight=w)),
        "ece_10bin": expected_calibration_error(y, p, 10, sample_weight=w),
        "ece_adaptive_10bin": adaptive_expected_calibration_error(y, p, 10, sample_weight=w),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y, p, sample_weight=w))
    except ValueError:
        out["roc_auc"] = np.nan
    try:
        out["pr_auc"] = float(average_precision_score(y, p, sample_weight=w))
    except ValueError:
        out["pr_auc"] = np.nan
    try:
        # Minority-aware precision-recall performance. In this study, class 0
        # (B2 or better) is the minority class, so its event probability is 1-p.
        out["pr_auc_B2_or_better"] = float(
            average_precision_score(1 - y, 1 - p, sample_weight=w)
        )
    except ValueError:
        out["pr_auc_B2_or_better"] = np.nan
    if np.isfinite(out.get("pr_auc", np.nan)) and np.isfinite(out.get("pr_auc_B2_or_better", np.nan)):
        out["macro_pr_auc"] = float((out["pr_auc"] + out["pr_auc_B2_or_better"]) / 2)
    else:
        out["macro_pr_auc"] = np.nan
    out["pr_auc_no_skill_below_B2"] = out["prevalence_below_B2"]
    out["pr_auc_no_skill_B2_or_better"] = 1.0 - out["prevalence_below_B2"]
    return out


def cluster_bootstrap_classification_intervals(
    predictions: pd.DataFrame,
    *,
    group_col: str = "SA_Code",
    probability_col: str,
    y_col: str = "y_true",
    split_name: str,
    threshold: float = 0.5,
    n_boot: int = 500,
    random_state: int = 42,
    metrics: Iterable[str] = DEFAULT_CI_METRICS,
    output_long: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Calculate cluster-bootstrap percentile CIs by resampling complete SA_Code groups.

    Group multiplicities are represented with observation weights, avoiding the
    memory cost of physically duplicating all records in each bootstrap replicate.
    """
    required = {group_col, probability_col, y_col}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing columns for grouped bootstrap: {sorted(missing)}")
    data = predictions[[group_col, probability_col, y_col]].copy()
    data[group_col] = data[group_col].astype("string").str.strip().replace("", pd.NA)
    data[probability_col] = pd.to_numeric(data[probability_col], errors="coerce")
    data[y_col] = pd.to_numeric(data[y_col], errors="coerce")
    data = data.dropna(subset=[group_col, probability_col, y_col]).reset_index(drop=True)
    if data.empty:
        raise ValueError("No complete grouped observations are available for bootstrap CIs")
    if data[y_col].nunique() < 2:
        raise ValueError("Grouped bootstrap requires both target classes")

    groups = data[group_col].astype(str).to_numpy()
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 10:
        raise ValueError("At least 10 unique SA_Code groups are required for grouped bootstrap CIs")
    y = data[y_col].to_numpy(dtype=int)
    p = data[probability_col].to_numpy(dtype=float)
    estimate = classification_report_row(y, p, split_name=split_name, threshold=threshold)
    metric_names = [m for m in metrics if m in estimate]

    rng = np.random.default_rng(random_state)
    records: list[dict] = []
    for b in range(int(n_boot)):
        multiplicity = rng.multinomial(len(unique_groups), np.full(len(unique_groups), 1 / len(unique_groups)))
        row_weight = multiplicity[inverse].astype(float)
        if row_weight[y == 0].sum() <= 0 or row_weight[y == 1].sum() <= 0:
            continue
        row = classification_report_row(
            y,
            p,
            split_name=split_name,
            threshold=threshold,
            sample_weight=row_weight,
        )
        records.append({"bootstrap_id": b + 1, **{m: row.get(m, np.nan) for m in metric_names}})
    long = pd.DataFrame(records)
    if long.empty:
        raise RuntimeError("All grouped bootstrap replicates failed")

    rows = []
    for metric in metric_names:
        values = pd.to_numeric(long[metric], errors="coerce").dropna()
        rows.append({
            "split": split_name,
            "grouping_unit": group_col,
            "metric": metric,
            "estimate": estimate.get(metric, np.nan),
            "ci_lower_95": float(values.quantile(0.025)) if len(values) else np.nan,
            "ci_upper_95": float(values.quantile(0.975)) if len(values) else np.nan,
            "bootstrap_mean": float(values.mean()) if len(values) else np.nan,
            "bootstrap_sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            "n_boot_requested": int(n_boot),
            "n_boot_valid": int(len(values)),
            "n_observations": int(len(data)),
            "n_groups": int(len(unique_groups)),
            "random_state": int(random_state),
        })
    return pd.DataFrame(rows), long if output_long else None


def reliability_curve_table(y_true, prob, n_bins: int = 10) -> pd.DataFrame:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        rows.append({
            "bin": i,
            "prob_low": lo,
            "prob_high": hi,
            "n": int(mask.sum()),
            "mean_predicted_probability": float(p[mask].mean()) if mask.any() else np.nan,
            "observed_below_B2_rate": float(y[mask].mean()) if mask.any() else np.nan,
        })
    return pd.DataFrame(rows)


def subgroup_classification_metrics(
    predictions: pd.DataFrame,
    *,
    group_columns: list[str],
    probability_columns: dict[str, str],
    y_col: str = "y_true",
    min_n: int = 100,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute discrimination/calibration metrics by non-predictor subgroups."""
    rows: list[dict] = []
    if y_col not in predictions.columns:
        return pd.DataFrame()
    for group_col in group_columns:
        if group_col not in predictions.columns:
            continue
        token = predictions[group_col].astype("string").fillna("<MISSING>")
        for group_value, idx in token.groupby(token, dropna=False).groups.items():
            part = predictions.loc[idx]
            if len(part) < min_n or pd.Series(part[y_col]).nunique(dropna=True) < 2:
                continue
            for probability_label, probability_col in probability_columns.items():
                if probability_col not in part.columns:
                    continue
                row = classification_report_row(
                    part[y_col],
                    part[probability_col],
                    split_name=f"subgroup_{probability_label}",
                    threshold=threshold,
                )
                row.update({
                    "group_column": group_col,
                    "group_value": str(group_value),
                    "probability_version": probability_label,
                })
                rows.append(row)
    return pd.DataFrame(rows)


def cluster_bootstrap_paired_model_differences(
    predictions: pd.DataFrame,
    *,
    group_col: str,
    y_col: str,
    primary_probability_col: str,
    comparator_probability_cols: dict[str, str],
    split_name: str,
    threshold: float = 0.5,
    n_boot: int = 500,
    random_state: int = 42,
    metrics: Iterable[str] = (
        "roc_auc",
        "macro_pr_auc",
        "pr_auc",
        "pr_auc_B2_or_better",
        "balanced_accuracy",
        "mcc",
        "brier_score",
        "log_loss",
    ),
    output_long: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Paired SA_Code-cluster bootstrap differences between probability models.

    Positive ``improvement`` always favours the primary model.  For metrics
    where larger is better, improvement is primary minus comparator.  For
    Brier score and log loss, improvement is comparator minus primary.
    Resampling is paired because every model is evaluated under the same
    cluster multiplicities in every bootstrap replicate.
    """

    required = {group_col, y_col, primary_probability_col, *comparator_probability_cols.values()}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing columns for paired model bootstrap: {sorted(missing)}")
    data = predictions[list(required)].copy()
    data[group_col] = data[group_col].astype("string").str.strip().replace("", pd.NA)
    for col in [y_col, primary_probability_col, *comparator_probability_cols.values()]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna().reset_index(drop=True)
    if data.empty or data[y_col].nunique() < 2:
        raise ValueError("Paired model bootstrap requires complete rows and both classes")
    groups = data[group_col].astype(str).to_numpy()
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 10:
        raise ValueError("At least 10 unique groups are required for paired model bootstrap")
    y = data[y_col].to_numpy(int)
    primary_p = data[primary_probability_col].to_numpy(float)
    metric_names = list(metrics)
    lower_is_better = {"brier_score", "log_loss", "ece_10bin", "ece_adaptive_10bin"}

    primary_est = classification_report_row(
        y, primary_p, split_name=split_name, threshold=threshold, model_name="primary"
    )
    point_rows: list[dict] = []
    comparator_arrays: dict[str, np.ndarray] = {}
    for comparator_name, comparator_col in comparator_probability_cols.items():
        comparator_p = data[comparator_col].to_numpy(float)
        comparator_arrays[comparator_name] = comparator_p
        comparator_est = classification_report_row(
            y, comparator_p, split_name=split_name, threshold=threshold, model_name=comparator_name
        )
        for metric in metric_names:
            if metric not in primary_est or metric not in comparator_est:
                continue
            raw_difference = float(primary_est[metric] - comparator_est[metric])
            improvement = -raw_difference if metric in lower_is_better else raw_difference
            point_rows.append({
                "comparison": f"primary_vs_{comparator_name}",
                "comparator": comparator_name,
                "metric": metric,
                "primary_estimate": primary_est[metric],
                "comparator_estimate": comparator_est[metric],
                "raw_primary_minus_comparator": raw_difference,
                "improvement_positive_favours_primary": improvement,
                "direction": "comparator_minus_primary" if metric in lower_is_better else "primary_minus_comparator",
            })

    rng = np.random.default_rng(random_state)
    records: list[dict] = []
    for b in range(int(n_boot)):
        multiplicity = rng.multinomial(len(unique_groups), np.full(len(unique_groups), 1 / len(unique_groups)))
        weights = multiplicity[inverse].astype(float)
        if weights[y == 0].sum() <= 0 or weights[y == 1].sum() <= 0:
            continue
        primary_row = classification_report_row(
            y, primary_p, split_name=split_name, threshold=threshold, sample_weight=weights
        )
        for comparator_name, comparator_p in comparator_arrays.items():
            comparator_row = classification_report_row(
                y, comparator_p, split_name=split_name, threshold=threshold, sample_weight=weights
            )
            for metric in metric_names:
                if metric not in primary_row or metric not in comparator_row:
                    continue
                raw_difference = float(primary_row[metric] - comparator_row[metric])
                improvement = -raw_difference if metric in lower_is_better else raw_difference
                records.append({
                    "bootstrap_id": b + 1,
                    "comparison": f"primary_vs_{comparator_name}",
                    "comparator": comparator_name,
                    "metric": metric,
                    "improvement": improvement,
                })
    long = pd.DataFrame(records)
    if long.empty:
        raise RuntimeError("All paired cluster-bootstrap replicates failed")

    point = pd.DataFrame(point_rows)
    rows: list[dict] = []
    for _, estimate in point.iterrows():
        values = pd.to_numeric(
            long.loc[
                long["comparison"].eq(estimate["comparison"]) & long["metric"].eq(estimate["metric"]),
                "improvement",
            ],
            errors="coerce",
        ).dropna()
        p_lower = float((values <= 0).mean())
        p_upper = float((values >= 0).mean())
        rows.append({
            **estimate.to_dict(),
            "ci_lower_95": float(values.quantile(0.025)),
            "ci_upper_95": float(values.quantile(0.975)),
            "bootstrap_mean_improvement": float(values.mean()),
            "bootstrap_sd_improvement": float(values.std(ddof=1)),
            "bootstrap_two_sided_p": float(min(1.0, 2 * min(p_lower, p_upper))),
            "n_boot_requested": int(n_boot),
            "n_boot_valid": int(len(values)),
            "n_observations": int(len(data)),
            "n_groups": int(len(unique_groups)),
            "random_state": int(random_state),
            "split": split_name,
            "grouping_unit": group_col,
        })
    return pd.DataFrame(rows), long if output_long else None
