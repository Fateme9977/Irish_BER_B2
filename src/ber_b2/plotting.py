"""Simple manuscript-oriented plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_reliability_plot(table: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    d = table.dropna(subset=["mean_predicted_probability", "observed_below_B2_rate"])
    ax.plot(d["mean_predicted_probability"], d["observed_below_B2_rate"], marker="o")
    ax.set(xlabel="Mean predicted probability of below B2", ylabel="Observed below-B2 rate", title="Probability calibration")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def save_decision_matrix(summary: pd.DataFrame, path: str | Path) -> None:
    pivot = summary.pivot_table(index="risk_band", columns="uncertainty_band", values="n", aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(pivot.values)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]): ax.text(j, i, f"{int(pivot.iloc[i, j]):,}", ha="center", va="center")
    ax.set_title("Below-B2 risk × conformal uncertainty")
    fig.colorbar(im, ax=ax, label="Number of dwellings")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def save_importance_plot(summary: pd.DataFrame, path: str | Path, top_n: int = 20) -> None:
    d = summary.sort_values("mean_abs_shap", ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(7.5, max(4.5, 0.30 * len(d))))
    xerr = None
    if {"q025_abs_shap", "q975_abs_shap"}.issubset(d.columns):
        xerr = [d["mean_abs_shap"] - d["q025_abs_shap"], d["q975_abs_shap"] - d["mean_abs_shap"]]
    ax.barh(d["feature_group"], d["mean_abs_shap"], xerr=xerr)
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title("Stable predictive barriers to BER B2")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
