"""Probability calibration and cluster-valid split conformal classification.

Primary inferential construction
--------------------------------
Rows sharing ``SA_Code`` are treated as one exchangeability unit.  For each
calibration cluster, the nonconformity score is the maximum true-label error
across *all* rows in that cluster.  A single finite-sample conformal quantile is
then calculated across clusters.  Under exchangeability of calibration and
future SA_Code clusters, the exact prediction sets satisfy marginal
finite-sample coverage for the event that every eligible row in the future
cluster contains its true label.

The optional operational non-empty set is a transparent superset of the exact
set.  It cannot reduce empirical coverage, but the exact set remains the
primary inferential output.  Geographic and Final-rating evaluations are
transportability analyses only and carry no distribution-free guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from .metrics import (
    adaptive_expected_calibration_error,
    calibration_intercept_slope,
)

_EPS = 1e-6


def _validate_probability_target(raw_prob, y_true) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(raw_prob, dtype=float)
    y = np.asarray(y_true, dtype=int)
    if p.ndim != 1 or y.ndim != 1 or len(p) != len(y):
        raise ValueError("raw_prob and y_true must be one-dimensional and equal length")
    if len(p) == 0 or np.any(~np.isfinite(p)):
        raise ValueError("Probabilities must be finite and non-empty")
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) < 2:
        raise ValueError("Probability calibration requires both binary target classes")
    return np.clip(p, _EPS, 1 - _EPS), y


@dataclass
class ProbabilityCalibrator:
    """Post-hoc binary probability calibrator.

    ``platt`` fits logistic regression to the logit of the raw probability,
    rather than to the probability itself. ``beta`` uses the two-feature beta
    calibration parameterisation ``log(p)`` and ``-log(1-p)``. ``identity`` is
    included so cross-validation can conclude that no recalibration is better.
    """

    method: str = "platt"
    calibrator_: object | None = None

    def _design(self, p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
        if self.method == "platt":
            return np.log(p / (1 - p)).reshape(-1, 1)
        if self.method == "beta":
            return np.column_stack([np.log(p), -np.log1p(-p)])
        raise ValueError("Design matrix is only defined for platt and beta calibration")

    def fit(self, raw_prob, y_true) -> "ProbabilityCalibrator":
        p, y = _validate_probability_target(raw_prob, y_true)
        if self.method == "identity":
            self.calibrator_ = "identity"
        elif self.method == "isotonic":
            if np.unique(p).size < 10:
                raise ValueError("Isotonic calibration requires at least 10 unique probabilities")
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        elif self.method in {"platt", "beta"}:
            self.calibrator_ = LogisticRegression(
                C=1e6,
                solver="lbfgs",
                max_iter=5000,
            ).fit(self._design(p), y)
        else:
            raise ValueError("method must be identity, platt, beta, or isotonic")
        return self

    def transform(self, raw_prob) -> np.ndarray:
        if self.calibrator_ is None:
            raise RuntimeError("ProbabilityCalibrator is not fitted")
        p = np.clip(np.asarray(raw_prob, dtype=float), _EPS, 1 - _EPS)
        if np.any(~np.isfinite(p)):
            raise ValueError("Probabilities must be finite")
        if self.method == "identity":
            out = p
        elif self.method == "isotonic":
            out = np.asarray(self.calibrator_.predict(p), dtype=float)
        else:
            out = np.asarray(self.calibrator_.predict_proba(self._design(p))[:, 1], dtype=float)
        return np.clip(out, _EPS, 1 - _EPS)


@dataclass
class CalibrationSelectionResult:
    calibrator: ProbabilityCalibrator
    selected_method: str
    fold_metrics: pd.DataFrame
    method_summary: pd.DataFrame
    selection_rule: str


def select_probability_calibrator(
    raw_prob,
    y_true,
    groups,
    *,
    methods: Iterable[str] = ("identity", "platt", "beta", "isotonic"),
    n_splits: int = 5,
    random_state: int = 42,
    forced_method: str | None = None,
    min_isotonic_rows: int = 1000,
    min_isotonic_groups: int = 100,
) -> CalibrationSelectionResult:
    """Select calibration by group-disjoint cross-validation and refit on all rows.

    The primary proper scoring rule is log loss; Brier score is the secondary
    criterion.  In automatic mode, a one-standard-error rule chooses the
    simplest method whose mean log loss is within one standard error of the
    best method.  This guards against selecting a needlessly flexible
    calibrator because of calibration-set noise.
    """

    p, y = _validate_probability_target(raw_prob, y_true)
    g = pd.Series(groups, dtype="string").str.strip().replace("", pd.NA)
    if len(g) != len(y) or g.isna().any():
        raise ValueError("Every probability-calibration row must have a non-missing group")
    n_groups = int(g.nunique())
    folds = min(int(n_splits), n_groups)
    if folds < 2:
        raise ValueError("At least two calibration groups are required")

    requested = list(dict.fromkeys(str(m).lower() for m in methods))
    allowed = {"identity", "platt", "beta", "isotonic"}
    unknown = set(requested) - allowed
    if unknown:
        raise ValueError(f"Unknown calibration methods: {sorted(unknown)}")
    if forced_method is not None:
        forced_method = forced_method.lower()
        if forced_method not in allowed:
            raise ValueError(f"Unknown forced calibration method: {forced_method}")
        if forced_method not in requested:
            requested.append(forced_method)

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=random_state)
    records: list[dict] = []
    for fold_id, (train_idx, val_idx) in enumerate(splitter.split(p, y, groups=g.astype(str)), start=1):
        y_train, y_val = y[train_idx], y[val_idx]
        if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
            continue
        train_groups = int(g.iloc[train_idx].nunique())
        for method in requested:
            eligible = True
            reason = ""
            if method == "isotonic" and (
                len(train_idx) < min_isotonic_rows or train_groups < min_isotonic_groups
            ):
                eligible = False
                reason = "insufficient_rows_or_groups_for_isotonic"
            if eligible:
                try:
                    calibrator = ProbabilityCalibrator(method).fit(p[train_idx], y_train)
                    pred = calibrator.transform(p[val_idx])
                    intercept, slope = calibration_intercept_slope(y_val, pred)
                    records.append({
                        "method": method,
                        "fold": fold_id,
                        "eligible": True,
                        "exclusion_reason": "",
                        "n_train": int(len(train_idx)),
                        "n_validation": int(len(val_idx)),
                        "n_train_groups": train_groups,
                        "n_validation_groups": int(g.iloc[val_idx].nunique()),
                        "log_loss": float(log_loss(y_val, np.column_stack([1 - pred, pred]), labels=[0, 1])),
                        "brier_score": float(brier_score_loss(y_val, pred)),
                        "ece_adaptive_10bin": float(adaptive_expected_calibration_error(y_val, pred, 10)),
                        "calibration_intercept": intercept,
                        "calibration_slope": slope,
                    })
                except Exception as exc:  # retained in audit output rather than silently dropped
                    records.append({
                        "method": method,
                        "fold": fold_id,
                        "eligible": False,
                        "exclusion_reason": f"fit_failed:{type(exc).__name__}:{exc}",
                        "n_train": int(len(train_idx)),
                        "n_validation": int(len(val_idx)),
                        "n_train_groups": train_groups,
                        "n_validation_groups": int(g.iloc[val_idx].nunique()),
                    })
            else:
                records.append({
                    "method": method,
                    "fold": fold_id,
                    "eligible": False,
                    "exclusion_reason": reason,
                    "n_train": int(len(train_idx)),
                    "n_validation": int(len(val_idx)),
                    "n_train_groups": train_groups,
                    "n_validation_groups": int(g.iloc[val_idx].nunique()),
                })

    fold_table = pd.DataFrame(records)
    valid = fold_table.loc[fold_table["eligible"].eq(True)].copy()
    if valid.empty:
        raise RuntimeError("No probability calibrator completed group-disjoint cross-validation")

    completed_fold_count = int(fold_table["fold"].nunique())
    summary = (
        valid.groupby("method", as_index=False)
        .agg(
            n_valid_folds=("fold", "nunique"),
            mean_log_loss=("log_loss", "mean"),
            sd_log_loss=("log_loss", "std"),
            mean_brier_score=("brier_score", "mean"),
            sd_brier_score=("brier_score", "std"),
            mean_ece_adaptive_10bin=("ece_adaptive_10bin", "mean"),
            mean_calibration_intercept=("calibration_intercept", "mean"),
            mean_calibration_slope=("calibration_slope", "mean"),
        )
    )
    summary["complete_group_cv"] = summary["n_valid_folds"].eq(completed_fold_count)
    summary["se_log_loss"] = summary["sd_log_loss"] / np.sqrt(summary["n_valid_folds"].clip(lower=1))
    summary["complexity_rank"] = summary["method"].map(
        {"identity": 0, "platt": 1, "beta": 2, "isotonic": 3}
    )
    summary = summary.sort_values(
        ["mean_log_loss", "mean_brier_score", "complexity_rank"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    complete_summary = summary.loc[summary["complete_group_cv"]].copy()
    if complete_summary.empty:
        raise RuntimeError("No probability calibrator completed every valid group-CV fold")

    if forced_method is not None:
        if forced_method not in set(complete_summary["method"]):
            raise ValueError(
                f"Forced calibration method {forced_method!r} did not complete every group-CV fold"
            )
        selected = forced_method
        rule = "forced_pre_specified_method"
    else:
        best = complete_summary.iloc[0]
        tolerance = float(best["mean_log_loss"] + (best["se_log_loss"] if np.isfinite(best["se_log_loss"]) else 0.0))
        candidates = complete_summary.loc[complete_summary["mean_log_loss"] <= tolerance + 1e-15].copy()
        selected = str(
            candidates.sort_values(
                ["complexity_rank", "mean_brier_score", "mean_log_loss"],
                ascending=[True, True, True],
            ).iloc[0]["method"]
        )
        rule = "group_cv_log_loss_one_standard_error_then_simplest"

    summary["selected"] = summary["method"].eq(selected)
    final_calibrator = ProbabilityCalibrator(selected).fit(p, y)
    return CalibrationSelectionResult(
        calibrator=final_calibrator,
        selected_method=selected,
        fold_metrics=fold_table,
        method_summary=summary,
        selection_rule=rule,
    )


@dataclass
class ClusterMaxConformalClassifier:
    """Joint SA_Code-cluster split conformal classifier.

    A calibration cluster contributes one score: the maximum true-label
    nonconformity across every row in that SA_Code.  The same single threshold
    is used for both candidate labels.  Therefore the event represented by the
    calibration score is exactly the event reported as the primary estimand:
    every row in a new exchangeable cluster contains its true label.
    """

    alpha: float = 0.10
    force_nonempty: bool = True
    nonempty_policy: str = "least_nonconforming_singleton"
    qhat_: float | None = None
    n_calibration_rows_: int | None = None
    n_calibration_clusters_: int | None = None
    cluster_scores_: np.ndarray | None = None
    calibration_unit_: str = "SA_Code_joint_cluster_max"
    guarantee_scope_: str = "simultaneous_all_rows_in_new_exchangeable_SA_Code_cluster"

    @staticmethod
    def _finite_sample_qhat(scores: np.ndarray, alpha: float) -> float:
        scores = np.asarray(scores, dtype=float)
        if not 0 < float(alpha) < 1:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if scores.ndim != 1 or len(scores) == 0 or np.any(~np.isfinite(scores)):
            raise ValueError("Conformal scores must be a finite non-empty vector")
        if np.any((scores < 0) | (scores > 1)):
            raise ValueError("This classifier expects nonconformity scores in [0, 1]")
        n = len(scores)
        rank = int(np.ceil((n + 1) * (1 - alpha)))
        # If rank=n+1, the mathematically valid bounded-score threshold is 1,
        # not the observed maximum. This small-sample edge case is easy to miss.
        if rank > n:
            return 1.0
        return float(np.partition(scores, rank - 1)[rank - 1])

    def fit(self, calibrated_prob, y_true, groups=None) -> "ClusterMaxConformalClassifier":
        p, y = _validate_probability_target(calibrated_prob, y_true)
        if groups is None:
            raise ValueError("Cluster-valid conformal calibration requires SA_Code groups")
        g = pd.Series(groups, dtype="string").str.strip().replace("", pd.NA)
        if len(g) != len(y) or g.isna().any():
            raise ValueError("Every conformal-calibration row must have a non-missing SA_Code")
        if self.nonempty_policy not in {"least_nonconforming_singleton", "none"}:
            raise ValueError("Unsupported nonempty_policy")

        true_label_score = np.where(y == 0, p, 1 - p)
        work = pd.DataFrame({"group": g.astype(str), "score": true_label_score})
        cluster_scores = work.groupby("group", sort=False)["score"].max().to_numpy(float)
        self.qhat_ = self._finite_sample_qhat(cluster_scores, self.alpha)
        self.n_calibration_rows_ = int(len(work))
        self.n_calibration_clusters_ = int(len(cluster_scores))
        self.cluster_scores_ = np.sort(cluster_scores)
        return self

    def predict_sets(self, calibrated_prob) -> pd.DataFrame:
        if self.qhat_ is None:
            raise RuntimeError("ClusterMaxConformalClassifier is not fitted")
        p = np.clip(np.asarray(calibrated_prob, dtype=float), _EPS, 1 - _EPS)
        q = float(self.qhat_)
        exact_b2 = p <= q
        exact_below = (1 - p) <= q
        exact_size = exact_b2.astype(int) + exact_below.astype(int)
        exact_empty = exact_size == 0
        exact_ambiguous = exact_size == 2
        exact_labels = np.select(
            [exact_b2 & ~exact_below, exact_below & ~exact_b2, exact_b2 & exact_below],
            ["{B2_or_better}", "{below_B2}", "{B2_or_better,below_B2}"],
            default="{}",
        )

        include_b2 = exact_b2.copy()
        include_below = exact_below.copy()
        forced = np.zeros(len(p), dtype=bool)
        forced_label = np.full(len(p), "", dtype=object)
        if self.force_nonempty and exact_empty.any() and self.nonempty_policy == "least_nonconforming_singleton":
            # With a shared qhat this is equivalent to selecting the larger class probability.
            choose_b2 = exact_empty & (p <= 0.5)
            choose_below = exact_empty & ~choose_b2
            include_b2[choose_b2] = True
            include_below[choose_below] = True
            forced[exact_empty] = True
            forced_label[choose_b2] = "B2_or_better"
            forced_label[choose_below] = "below_B2"

        size = include_b2.astype(int) + include_below.astype(int)
        labels = np.select(
            [include_b2 & ~include_below, include_below & ~include_b2, include_b2 & include_below],
            ["{B2_or_better}", "{below_B2}", "{B2_or_better,below_B2}"],
            default="{}",
        )
        return pd.DataFrame({
            "include_B2_or_better": include_b2.astype(int),
            "include_below_B2": include_below.astype(int),
            "prediction_set_size": size,
            "prediction_set_label": labels,
            "forced_nonempty": forced.astype(int),
            "forced_nonempty_label": forced_label,
            "nonempty_policy": self.nonempty_policy,
            "exact_include_B2_or_better": exact_b2.astype(int),
            "exact_include_below_B2": exact_below.astype(int),
            "exact_prediction_set_size": exact_size,
            "exact_prediction_set_label": exact_labels,
            "exact_empty_set": exact_empty.astype(int),
            "exact_ambiguous_set": exact_ambiguous.astype(int),
            "empty_before_nonempty_fallback": exact_empty.astype(int),
            "conformal_qhat_global": q,
            "conformal_alpha": float(self.alpha),
            "conformal_calibration_unit": self.calibration_unit_,
            "conformal_guarantee_scope": self.guarantee_scope_,
        })


# Backwards-compatible import name used by the stage scripts.  The primary
# method is deliberately no longer class-conditional/Mondrian.
SplitConformalClassifier = ClusterMaxConformalClassifier


def _view_columns(view: str) -> dict[str, str]:
    if view == "operational":
        return {
            "include0": "include_B2_or_better",
            "include1": "include_below_B2",
            "size": "prediction_set_size",
            "forced": "forced_nonempty",
        }
    if view == "exact":
        return {
            "include0": "exact_include_B2_or_better",
            "include1": "exact_include_below_B2",
            "size": "exact_prediction_set_size",
            "forced": "forced_nonempty",
        }
    raise ValueError("view must be 'exact' or 'operational'")


def _coverage_metrics(
    y: np.ndarray,
    sets: pd.DataFrame,
    weights: np.ndarray | None = None,
    *,
    view: str = "operational",
) -> list[dict]:
    cols = _view_columns(view)
    if weights is None:
        weights = np.ones(len(y), dtype=float)
    weights = np.asarray(weights, dtype=float)
    include_true = np.where(
        y == 1,
        sets[cols["include1"]].to_numpy() == 1,
        sets[cols["include0"]].to_numpy() == 1,
    )
    size = pd.to_numeric(sets[cols["size"]], errors="coerce").to_numpy(float)
    forced = (
        pd.to_numeric(sets[cols["forced"]], errors="coerce").fillna(0).to_numpy(float)
        if cols["forced"] in sets.columns
        else np.zeros(len(y), dtype=float)
    )
    rows = []
    for cls, name in [(None, "overall"), (0, "B2_or_better"), (1, "below_B2")]:
        mask = np.ones(len(y), dtype=bool) if cls is None else y == cls
        mask &= weights > 0
        if not mask.any():
            continue
        w = weights[mask]
        rows.append({
            "set_view": view,
            "group": name,
            "n": int(mask.sum()),
            "weighted_n": float(w.sum()),
            "empirical_coverage": float(np.average(include_true[mask].astype(float), weights=w)),
            "mean_prediction_set_size": float(np.average(size[mask], weights=w)),
            "ambiguous_set_rate": float(np.average((size[mask] == 2).astype(float), weights=w)),
            "empty_set_rate": float(np.average((size[mask] == 0).astype(float), weights=w)),
            "forced_nonempty_rate": float(np.average(forced[mask], weights=w)),
        })
    return rows


def conformal_coverage_table(y_true, sets: pd.DataFrame, *, view: str = "operational") -> pd.DataFrame:
    y = np.asarray(y_true, dtype=int)
    return pd.DataFrame(_coverage_metrics(y, sets, view=view))


def _wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion without external dependencies."""
    if total <= 0:
        return np.nan, np.nan
    phat = successes / total
    denom = 1.0 + (z * z) / total
    centre = (phat + (z * z) / (2 * total)) / denom
    half = z * np.sqrt((phat * (1 - phat) / total) + (z * z) / (4 * total * total)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def cluster_simultaneous_coverage_table(
    y_true,
    sets: pd.DataFrame,
    groups,
    *,
    view: str = "exact",
    nominal_coverage: float | None = None,
) -> pd.DataFrame:
    """Coverage where a cluster is covered only if every row's true label is included."""
    cols = _view_columns(view)
    y = np.asarray(y_true, dtype=int)
    g = pd.Series(groups, dtype="string").str.strip().replace("", pd.NA).reset_index(drop=True)
    if len(g) != len(y) or g.isna().any():
        raise ValueError("Non-missing groups are required")
    include = np.where(
        y == 1,
        sets[cols["include1"]].to_numpy() == 1,
        sets[cols["include0"]].to_numpy() == 1,
    )
    work = pd.DataFrame({"group": g.astype(str), "covered": include, "y": y})
    cluster = (
        work.groupby("group", sort=False)
        .agg(
            all_rows_covered=("covered", "all"),
            n_rows=("covered", "size"),
            contains_class0=("y", lambda x: bool((x == 0).any())),
            contains_class1=("y", lambda x: bool((x == 1).any())),
        )
        .reset_index()
    )
    successes = int(cluster["all_rows_covered"].sum())
    estimate = float(cluster["all_rows_covered"].mean())
    wilson_low, wilson_high = _wilson_interval(successes, len(cluster))
    return pd.DataFrame([{
        "set_view": view,
        "estimand": "simultaneous_all_rows_within_SA_Code",
        "n_clusters": int(len(cluster)),
        "cluster_simultaneous_coverage": estimate,
        "covered_clusters": successes,
        "wilson_ci_lower_95": wilson_low,
        "wilson_ci_upper_95": wilson_high,
        "nominal_coverage": nominal_coverage,
        "coverage_minus_nominal": estimate - nominal_coverage if nominal_coverage is not None else np.nan,
        "mean_rows_per_cluster": float(cluster["n_rows"].mean()),
        "min_rows_per_cluster": int(cluster["n_rows"].min()),
        "max_rows_per_cluster": int(cluster["n_rows"].max()),
        "clusters_with_both_classes": int((cluster["contains_class0"] & cluster["contains_class1"]).sum()),
    }])


def cluster_bootstrap_conformal_intervals(
    predictions: pd.DataFrame,
    *,
    group_col: str = "SA_Code",
    y_col: str = "y_true",
    n_boot: int = 500,
    random_state: int = 42,
    output_long: bool = False,
    view: str = "operational",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Percentile CIs for row and simultaneous-cluster conformal performance."""
    cols = _view_columns(view)
    required = {group_col, y_col, cols["include0"], cols["include1"], cols["size"]}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing columns for {view} conformal bootstrap: {sorted(missing)}")
    keep_cols = list(required) + ([cols["forced"]] if cols["forced"] in predictions.columns else [])
    data = predictions[keep_cols].copy()
    data[group_col] = data[group_col].astype("string").str.strip().replace("", pd.NA)
    data[y_col] = pd.to_numeric(data[y_col], errors="coerce")
    data = data.dropna(subset=[group_col, y_col]).reset_index(drop=True)
    if data.empty:
        raise ValueError("No complete SA_Code observations are available for conformal bootstrap")
    groups = data[group_col].astype(str).to_numpy()
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 10:
        raise ValueError("At least 10 unique SA_Code groups are required for conformal CIs")
    y = data[y_col].to_numpy(dtype=int)
    estimate = conformal_coverage_table(y, data, view=view)

    include_true = np.where(
        y == 1,
        data[cols["include1"]].to_numpy() == 1,
        data[cols["include0"]].to_numpy() == 1,
    )
    cluster_all_covered = np.array([
        bool(include_true[inverse == i].all()) for i in range(len(unique_groups))
    ])
    cluster_estimate = float(cluster_all_covered.mean())

    rng = np.random.default_rng(random_state)
    records: list[dict] = []
    cluster_records: list[dict] = []
    for b in range(int(n_boot)):
        multiplicity = rng.multinomial(
            len(unique_groups), np.full(len(unique_groups), 1 / len(unique_groups))
        )
        row_weight = multiplicity[inverse].astype(float)
        for row in _coverage_metrics(y, data, row_weight, view=view):
            records.append({"bootstrap_id": b + 1, **row})
        cluster_records.append({
            "bootstrap_id": b + 1,
            "set_view": view,
            "cluster_simultaneous_coverage": float(
                np.average(cluster_all_covered.astype(float), weights=multiplicity)
            ),
        })

    long_rows = pd.DataFrame(records)
    long_cluster = pd.DataFrame(cluster_records)
    metrics = [
        "empirical_coverage",
        "mean_prediction_set_size",
        "ambiguous_set_rate",
        "empty_set_rate",
        "forced_nonempty_rate",
    ]
    rows = []
    for group_name in estimate["group"]:
        est_row = estimate.loc[estimate["group"].eq(group_name)].iloc[0]
        part = long_rows.loc[long_rows["group"].eq(group_name)]
        for metric in metrics:
            values = pd.to_numeric(part[metric], errors="coerce").dropna()
            rows.append({
                "set_view": view,
                "coverage_group": group_name,
                "grouping_unit": group_col,
                "metric": metric,
                "estimate": est_row[metric],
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
    values = long_cluster["cluster_simultaneous_coverage"]
    cluster_successes = int(cluster_all_covered.sum())
    wilson_low, wilson_high = _wilson_interval(cluster_successes, len(unique_groups))
    rows.append({
        "set_view": view,
        "coverage_group": "cluster_all_rows",
        "grouping_unit": group_col,
        "metric": "cluster_simultaneous_coverage",
        "estimate": cluster_estimate,
        "ci_lower_95": float(values.quantile(0.025)),
        "ci_upper_95": float(values.quantile(0.975)),
        "wilson_ci_lower_95": wilson_low,
        "wilson_ci_upper_95": wilson_high,
        "bootstrap_mean": float(values.mean()),
        "bootstrap_sd": float(values.std(ddof=1)),
        "n_boot_requested": int(n_boot),
        "n_boot_valid": int(len(values)),
        "n_observations": int(len(data)),
        "n_groups": int(len(unique_groups)),
        "random_state": int(random_state),
    })
    long = pd.concat(
        [long_rows.assign(metric_family="row_level"), long_cluster.assign(metric_family="cluster_level")],
        ignore_index=True,
        sort=False,
    )
    return pd.DataFrame(rows), long if output_long else None


def subgroup_conformal_coverage(
    predictions: pd.DataFrame,
    *,
    group_columns: list[str],
    y_col: str = "y_true",
    min_n: int = 100,
    view: str = "operational",
) -> pd.DataFrame:
    cols = _view_columns(view)
    required = {y_col, cols["include0"], cols["include1"], cols["size"]}
    if not required.issubset(predictions.columns):
        return pd.DataFrame()
    rows: list[pd.DataFrame] = []
    for group_col in group_columns:
        if group_col not in predictions.columns:
            continue
        token = predictions[group_col].astype("string").fillna("<MISSING>")
        for group_value, idx in token.groupby(token, dropna=False).groups.items():
            part = predictions.loc[idx]
            if len(part) < min_n:
                continue
            table = conformal_coverage_table(part[y_col].to_numpy(int), part, view=view)
            table["group_column"] = group_col
            table["group_value"] = str(group_value)
            table["inferential_status"] = "descriptive_subgroup_diagnostic_no_conditional_guarantee"
            rows.append(table)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
