"""XGBoost development, grouped cross-validation, and transparent benchmarks."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import DEFAULT_XGBOOST_GRID, RANDOM_STATE
from .metrics import classification_report_row


def positive_class_weight(y: pd.Series) -> float:
    y = pd.Series(y).astype(int)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return float(neg / max(pos, 1))


def make_xgboost(
    params: dict,
    *,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
    n_estimators: int = 5000,
    early_stopping_rounds: int | None = 200,
) -> XGBClassifier:
    kwargs = dict(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=int(n_estimators),
        max_bin=256,
        random_state=int(random_state),
        n_jobs=n_jobs,
        scale_pos_weight=positive_class_weight(y_train),
    )
    kwargs.update(params)
    if early_stopping_rounds is not None:
        kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
    return XGBClassifier(**kwargs)


def predict_probability(model, X) -> np.ndarray:
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def _candidate_sort(table: pd.DataFrame) -> pd.DataFrame:
    return table.sort_values(
        ["mean_macro_pr_auc", "mean_pr_auc_B2_or_better", "mean_brier_score", "mean_log_loss"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)


def tune_xgboost_group_cv(
    raw_df: pd.DataFrame,
    y,
    groups,
    *,
    builder_factory: Callable[[], Any],
    grid: Iterable[dict] = DEFAULT_XGBOOST_GRID,
    n_splits: int = 3,
    max_candidates: int | None = None,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 5000,
    early_stopping_rounds: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, int]:
    """Tune XGBoost with group-disjoint CV and fold-specific preprocessing.

    Feature engineering is refitted within every CV training fold, preventing
    category-vocabulary and imputation leakage from validation folds.  The same
    model seed is used for every candidate and fold so candidate comparisons do
    not mix hyperparameter effects with stochastic-seed effects.
    """

    data = raw_df.reset_index(drop=True)
    target = pd.Series(y).astype(int).reset_index(drop=True)
    group = pd.Series(groups, dtype="string").str.strip().replace("", pd.NA).reset_index(drop=True)
    if len(data) != len(target) or len(data) != len(group):
        raise ValueError("raw_df, y, and groups must have equal length")
    if group.isna().any():
        raise ValueError("Grouped tuning requires complete SA_Code groups")
    if target.nunique() < 2:
        raise ValueError("Grouped tuning requires both target classes")
    folds = min(int(n_splits), int(group.nunique()))
    if folds < 2:
        raise ValueError("At least two unique groups are required for grouped tuning")

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=random_state)
    prepared: list[dict] = []
    for fold_id, (train_idx, val_idx) in enumerate(
        splitter.split(data, target, groups=group.astype(str)), start=1
    ):
        train_groups = set(group.iloc[train_idx].astype(str))
        val_groups = set(group.iloc[val_idx].astype(str))
        if train_groups & val_groups:
            raise AssertionError("SA_Code overlap detected within grouped tuning fold")
        if target.iloc[train_idx].nunique() < 2 or target.iloc[val_idx].nunique() < 2:
            raise ValueError(f"Grouped tuning fold {fold_id} does not contain both classes")
        builder = builder_factory()
        X_train = builder.fit_transform(data.iloc[train_idx].copy())
        X_val = builder.transform(data.iloc[val_idx].copy())
        prepared.append({
            "fold": fold_id,
            "X_train": X_train,
            "X_val": X_val,
            "y_train": target.iloc[train_idx].reset_index(drop=True),
            "y_val": target.iloc[val_idx].reset_index(drop=True),
            "n_train": int(len(train_idx)),
            "n_validation": int(len(val_idx)),
            "n_train_groups": int(len(train_groups)),
            "n_validation_groups": int(len(val_groups)),
            "n_encoded_features": int(X_train.shape[1]),
        })

    candidates = list(grid)
    if max_candidates is not None:
        candidates = candidates[: int(max_candidates)]
    if not candidates:
        raise ValueError("XGBoost tuning grid is empty")

    fold_rows: list[dict] = []
    for candidate_id, params in enumerate(candidates, start=1):
        print(f"Grouped-CV XGBoost candidate {candidate_id}/{len(candidates)}: {params}")
        for fold in prepared:
            model = make_xgboost(
                params,
                y_train=fold["y_train"],
                random_state=random_state,
                n_jobs=n_jobs,
                n_estimators=n_estimators,
                early_stopping_rounds=early_stopping_rounds,
            )
            model.fit(
                fold["X_train"],
                fold["y_train"],
                eval_set=[(fold["X_val"], fold["y_val"])],
                verbose=False,
            )
            prob = predict_probability(model, fold["X_val"])
            row = classification_report_row(
                fold["y_val"],
                prob,
                split_name="grouped_hyperparameter_cv",
                model_name="xgboost",
            )
            best_iteration = int(
                getattr(model, "best_iteration", int(model.get_params().get("n_estimators", n_estimators)) - 1)
            )
            row.update({
                "candidate_id": candidate_id,
                "fold": fold["fold"],
                "model_seed": int(random_state),
                "best_iteration": best_iteration,
                "best_n_estimators": best_iteration + 1,
                "reached_boosting_ceiling": bool(best_iteration >= n_estimators - 1),
                "n_train": fold["n_train"],
                "n_validation": fold["n_validation"],
                "n_train_groups": fold["n_train_groups"],
                "n_validation_groups": fold["n_validation_groups"],
                "n_encoded_features": fold["n_encoded_features"],
                **params,
            })
            fold_rows.append(row)

    fold_table = pd.DataFrame(fold_rows)
    parameter_keys = list(candidates[0].keys())
    aggregations = {
        "n_folds": ("fold", "nunique"),
        "mean_macro_pr_auc": ("macro_pr_auc", "mean"),
        "sd_macro_pr_auc": ("macro_pr_auc", "std"),
        "mean_pr_auc": ("pr_auc", "mean"),
        "mean_pr_auc_B2_or_better": ("pr_auc_B2_or_better", "mean"),
        "mean_roc_auc": ("roc_auc", "mean"),
        "mean_brier_score": ("brier_score", "mean"),
        "mean_log_loss": ("log_loss", "mean"),
        "mean_ece_adaptive_10bin": ("ece_adaptive_10bin", "mean"),
        "median_best_n_estimators": ("best_n_estimators", "median"),
        "minimum_best_n_estimators": ("best_n_estimators", "min"),
        "maximum_best_n_estimators": ("best_n_estimators", "max"),
        "any_reached_boosting_ceiling": ("reached_boosting_ceiling", "max"),
    }
    summary = fold_table.groupby("candidate_id", as_index=False).agg(**aggregations)
    parameter_table = fold_table[["candidate_id", *parameter_keys]].drop_duplicates("candidate_id")
    summary = _candidate_sort(summary.merge(parameter_table, on="candidate_id", how="left"))
    best = summary.iloc[0]
    best_params = {
        key: (best[key].item() if hasattr(best[key], "item") else best[key])
        for key in parameter_keys
    }
    best_n = max(1, int(round(float(best["median_best_n_estimators"]))))
    return fold_table, summary, best_params, best_n


def tune_xgboost(
    X_fit,
    y_fit,
    X_val,
    y_val,
    *,
    grid: Iterable[dict] = DEFAULT_XGBOOST_GRID,
    max_candidates: int | None = None,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict, int]:
    """Legacy one-holdout tuner retained only for backwards compatibility."""
    rows = []
    candidates = list(grid)[:max_candidates] if max_candidates else list(grid)
    for i, params in enumerate(candidates, start=1):
        model = make_xgboost(params, y_train=y_fit, random_state=random_state, n_jobs=n_jobs)
        model.fit(X_fit, pd.Series(y_fit).astype(int), eval_set=[(X_val, pd.Series(y_val).astype(int))], verbose=False)
        prob = predict_probability(model, X_val)
        row = classification_report_row(y_val, prob, split_name="hyperparameter_validation", model_name="xgboost")
        best_iteration = int(getattr(model, "best_iteration", int(model.get_params().get("n_estimators", 5000)) - 1))
        row["reached_boosting_ceiling"] = bool(best_iteration >= int(model.get_params().get("n_estimators", 5000)) - 1)
        row.update({"candidate_id": i, "model_seed": int(random_state), "best_iteration": best_iteration, **params})
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(
        ["macro_pr_auc", "pr_auc_B2_or_better", "brier_score", "log_loss"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)
    best = table.iloc[0]
    keys = set(DEFAULT_XGBOOST_GRID[0])
    params = {k: (best[k].item() if hasattr(best[k], "item") else best[k]) for k in keys}
    return table, params, max(1, int(best["best_iteration"]) + 1)


def fit_final_xgboost(
    X,
    y,
    *,
    params: dict,
    n_estimators: int,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> XGBClassifier:
    model = make_xgboost(
        params,
        y_train=y,
        random_state=random_state,
        n_jobs=n_jobs,
        n_estimators=n_estimators,
        early_stopping_rounds=None,
    )
    model.fit(X, pd.Series(y).astype(int), verbose=False)
    return model


def make_baseline_models(*, random_state: int = RANDOM_STATE) -> dict[str, object]:
    return {
        "prevalence_dummy": DummyClassifier(strategy="prior"),
        "regularised_logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=3000,
                random_state=random_state,
            ),
        ),
        "shallow_decision_tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=100,
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def fit_baseline_models(X, y, *, random_state: int = RANDOM_STATE) -> dict[str, object]:
    models = make_baseline_models(random_state=random_state)
    for model in models.values():
        model.fit(X, pd.Series(y).astype(int))
    return models


def evaluate_models(models: dict[str, object], X, y, *, split_name: str) -> pd.DataFrame:
    return pd.DataFrame([
        classification_report_row(y, predict_probability(model, X), split_name=split_name, model_name=name)
        for name, model in models.items()
    ])


def save_model_bundle(path, *, model, feature_builder, metadata: dict) -> None:
    joblib.dump({
        "model": model,
        "feature_builder": feature_builder,
        "feature_columns": list(feature_builder.feature_columns_),
        "encoded_to_source": dict(feature_builder.encoded_to_source_),
        "metadata": metadata,
    }, path)
