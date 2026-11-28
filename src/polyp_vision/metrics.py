"""Evaluation metrics aligned with FragSize / ImageJ / CPCe scientific validation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate_predictions(
    df: pd.DataFrame,
    pred_col: str,
    gt_col: str = "gt_area_cm2",
    label: str = "model",
) -> dict[str, float | int | str]:
    """Compute regression, relative error, and Bland-Altman agreement metrics."""
    valid = df.dropna(subset=[pred_col, gt_col]).copy()
    n_total = len(df)
    n_valid = len(valid)
    if n_valid == 0:
        return {"model": label, "n_valid": 0, "n_total": n_total}

    y_true = valid[gt_col].to_numpy(dtype=float)
    y_pred = valid[pred_col].to_numpy(dtype=float)
    diff = y_pred - y_true
    abs_err = np.abs(diff)
    ape = abs_err / np.maximum(y_true, 1e-9) * 100.0

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if n_valid > 1 else float("nan")

    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if n_valid > 1 else 0.0
    loa_low = bias - 1.96 * sd_diff
    loa_high = bias + 1.96 * sd_diff

    return {
        "model": label,
        "n_valid": int(n_valid),
        "n_total": int(n_total),
        "mae_cm2": round(float(np.mean(abs_err)), 3),
        "rmse_cm2": round(float(np.sqrt(np.mean(diff**2))), 3),
        "mape_pct": round(float(np.mean(ape)), 2),
        "median_ape_pct": round(float(np.median(ape)), 2),
        "within_10pct": round(float(np.mean(ape <= 10.0) * 100.0), 1),
        "within_15pct": round(float(np.mean(ape <= 15.0) * 100.0), 1),
        "r2": round(r2, 4),
        "pearson_r": round(corr, 4),
        "ba_bias_cm2": round(bias, 3),
        "ba_loa_low_cm2": round(loa_low, 3),
        "ba_loa_high_cm2": round(loa_high, 3),
    }


def evaluate_by_group(
    df: pd.DataFrame,
    pred_col: str,
    group_col: str = "expected_ruler_type",
    gt_col: str = "gt_area_cm2",
) -> pd.DataFrame:
    """Breakdown evaluation metrics per ruler type or monitoring date."""
    rows = []
    for grp, sub in df.groupby(group_col, sort=True):
        m = evaluate_predictions(sub, pred_col=pred_col, gt_col=gt_col, label=str(grp))
        m[group_col] = grp
        rows.append(m)
    return pd.DataFrame(rows)
