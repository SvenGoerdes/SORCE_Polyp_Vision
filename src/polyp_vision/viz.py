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


def plot_model_comparison_dashboard(
    summary_df: pd.DataFrame,
    title_suffix: str = "47 Clean-Calibrated Coral Photos",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 3-panel executive comparison across all local, MPS, and cloud models."""
    df = summary_df.sort_values("median_ape_pct", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=120)

    palette = [
        "#1b9e77",
        "#2ca25f",
        "#386cb0",
        "#7570b3",
        "#e7298a",
        "#d95f02",
        "#e6ab02",
        "#666666",
    ]
    colors = [palette[i % len(palette)] for i in range(len(df))]
    y_pos = np.arange(len(df))

    # Panel 1: Median Absolute Percentage Error (lower is better)
    ax = axes[0]
    bars = ax.barh(y_pos, df["median_ape_pct"], color=colors, alpha=0.9, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["model"], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Median Absolute % Error (lower = better)")
    ax.set_title(f"Accuracy (Median APE %)\n{title_suffix}", fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    for bar, val in zip(bars, df["median_ape_pct"]):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)

    # Panel 2: Within ±10% and ±15% of Manual CPCe (higher is better)
    ax2 = axes[1]
    h = 0.36
    ax2.barh(y_pos - h / 2, df["within_10pct"], height=h, color="#1f77b4", alpha=0.9, label="Within ±10%")
    ax2.barh(y_pos + h / 2, df["within_15pct"], height=h, color="#9ecae1", alpha=0.95, label="Within ±15%")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("% of Corals Matching Manual CPCe")
    ax2.set_title("Reliability (% Within Tolerance)\nHigher = Better", fontsize=11)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8.5, loc="lower right")
    for idx_r, row in df.iterrows():
        ax2.text(row["within_10pct"] + 1.2, idx_r - h / 2, f"{row['within_10pct']:.0f}%", va="center", fontsize=8)

    # Panel 3: Speed vs. Accuracy Trade-off (bubble size = model weight MB)
    ax3 = axes[2]
    label_offsets = {
        "Gemini 4 Carbon (E2E ruler)": (-145, 10),
        "Gemini 4 Carbon + CV ruler": (-145, 12),
        "isnet_general_use": (-95, 14),
        "SAM 3 (mps)": (12, -14),
        "birefnet_general_lite": (-110, 14),
        "sam21_tiny_cpu": (8, 8),
        "fastsam_s_cpu": (-35, 11),
    }
    for i, row in df.iterrows():
        w_mb = float(row.get("weights_mb", 50.0) or 50.0)
        ms = max(float(row.get("avg_ms", 50.0) or 50.0), 10.0)
        size = np.clip(60 + np.sqrt(w_mb) * 18, 70, 650)
        ax3.scatter(ms, row["median_ape_pct"], s=size, color=colors[i], alpha=0.82, edgecolors="black", linewidth=0.7)
        dx, dy = label_offsets.get(str(row["model"]), (7, 5))
        ax3.annotate(
            row["model"],
            (ms, row["median_ape_pct"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.0,
            fontweight="bold" if row["median_ape_pct"] < 6.0 else "normal",
        )
    ax3.set_xscale("log")
    ax3.set_xlim(30, max(25000, float(df["avg_ms"].max()) * 1.9))
    ax3.set_ylim(max(2.5, float(df["median_ape_pct"].min()) - 1.1), max(19.5, float(df["median_ape_pct"].max()) + 1.8))
    ax3.set_xlabel("Avg Inference Time per Image (ms, log scale)")
    ax3.set_ylabel("Median APE (%)")
    ax3.set_title("Speed vs. Accuracy Trade-off\n(Bubble size = Model size MB)", fontsize=11)
    ax3.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig

