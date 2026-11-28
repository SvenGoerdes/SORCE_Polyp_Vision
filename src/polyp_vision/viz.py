"""Visualization helpers for SORCE Polyp Vision notebooks and diagnostic reports."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_scatter_and_bland_altman(
    df: pd.DataFrame,
    pred_col: str,
    model_label: str,
    gt_col: str = "gt_area_cm2",
    group_col: str = "expected_ruler_type",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 2-panel scientific validation figure (Predicted vs GT + Bland-Altman)."""
    valid = df.dropna(subset=[pred_col, gt_col]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=120)

    colors = {
        "blue_slate": "#1f77b4",
        "tank_banger": "#ff7f0e",
        "grid_slate": "#2ca02c",
    }

    # Panel 1: Predicted vs GT scatter
    ax = axes[0]
    mx = max(valid[gt_col].max(), valid[pred_col].max()) * 1.08
    xs = np.linspace(0, mx, 100)
    ax.plot(xs, xs, "k--", lw=1.2, alpha=0.7, label="Identity (y = x)")
    ax.fill_between(xs, xs * 0.9, xs * 1.1, color="gray", alpha=0.12, label="±10% band")
    for grp, sub in valid.groupby(group_col):
        ax.scatter(
            sub[gt_col],
            sub[pred_col],
            s=48,
            alpha=0.85,
            color=colors.get(str(grp), "#555555"),
            label=f"{grp} (n={len(sub)})",
            edgecolors="white",
            linewidth=0.5,
        )
    ax.set_xlabel("CPCe Manual Ground Truth Area (cm²)")
    ax.set_ylabel("Predicted Area (cm²)")
    ax.set_title(f"{model_label}\nPredicted vs. CPCe Ground Truth", fontsize=11)
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 2: Bland-Altman plot (matching FragSize validation methodology)
    ax2 = axes[1]
    mean_vals = 0.5 * (valid[gt_col] + valid[pred_col])
    diff_vals = valid[pred_col] - valid[gt_col]
    bias = float(diff_vals.mean())
    sd = float(diff_vals.std(ddof=1))
    loa_hi = bias + 1.96 * sd
    loa_lo = bias - 1.96 * sd

    for grp, sub in valid.groupby(group_col):
        m = 0.5 * (sub[gt_col] + sub[pred_col])
        d = sub[pred_col] - sub[gt_col]
        ax2.scatter(
            m,
            d,
            s=48,
            alpha=0.85,
            color=colors.get(str(grp), "#555555"),
            label=str(grp),
            edgecolors="white",
            linewidth=0.5,
        )
    ax2.axhline(0, color="black", lw=0.8, alpha=0.4)
    ax2.axhline(bias, color="#d62728", lw=1.4, label=f"Bias = {bias:+.2f} cm²")
    ax2.axhline(loa_hi, color="#d62728", ls="--", lw=1.1, label=f"+1.96 SD = {loa_hi:+.2f} cm²")
    ax2.axhline(loa_lo, color="#d62728", ls="--", lw=1.1, label=f"-1.96 SD = {loa_lo:+.2f} cm²")
    ax2.set_xlabel("Mean of Predicted & Ground Truth Area (cm²)")
    ax2.set_ylabel("Difference: Predicted − Ground Truth (cm²)")
    ax2.set_title(f"{model_label}\nBland–Altman Agreement", fontsize=11)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_growth_trajectories(
    df: pd.DataFrame,
    pred_col: str,
    model_label: str,
    coral_ids: list[str] | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot individual coral fragment growth over time (GT vs Predicted)."""
    ids = coral_ids or sorted(df["coral_id"].unique())[:6]
    cols = 3
    rows = int(np.ceil(len(ids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 3.6 * rows), dpi=120)
    axes = np.atleast_1d(axes).ravel()

    for ax, cid in zip(axes, ids):
        sub = df[df["coral_id"] == cid].sort_values("date")
        ax.plot(sub["date"], sub["gt_area_cm2"], "o-", color="#1f77b4", lw=2, label="CPCe Ground Truth")
        ax.plot(sub["date"], sub[pred_col], "s--", color="#e6550d", lw=2, label=model_label)
        ax.set_title(f"Coral {cid}")
        ax.set_ylabel("Area (cm²)")
        ax.tick_params(axis="x", rotation=28, labelsize=8)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    for ax in axes[len(ids) :]:
        ax.axis("off")

    fig.suptitle(f"Coral Growth Curves Over Time — {model_label} vs. CPCe Ground Truth", fontsize=13)
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def render_mask_overlay(
    bgr: np.ndarray,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int] | None = None,
    title: str = "",
    max_width: int = 800,
) -> np.ndarray:
    """Return an RGB image with translucent mask fill, crisp contour, and optional bbox."""
    H, W = bgr.shape[:2]
    scale = min(1.0, max_width / float(W))
    if scale < 1.0:
        img = cv2.resize(bgr, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    else:
        img = bgr.copy()
        m = mask.astype(bool)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    overlay = rgb.copy()
    overlay[m] = (overlay[m] * 0.55 + np.array([30, 230, 140]) * 0.45).astype(np.uint8)

    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 160), 2)

    if bbox is not None:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in bbox]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 200, 0), 2)

    if title:
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 34), (15, 20, 30), -1)
        cv2.putText(overlay, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return overlay
