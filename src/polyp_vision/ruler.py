"""Automatic scale-bar detection and px/cm calibration for SORCE coral photos.

Handles all 3 real-world field setups observed in SORCE's Lombok nursery dataset:
1. ``blue_slate``  : White underwater slate with blue printed 0.5 cm / 1.0 cm ticks
                     (top or bottom edge, upright or upside down).
2. ``tank_banger`` : Black cylindrical dive pointer with white 1 mm / 5 mm / 10 mm
                     engraved ticks held at any angle over a white gloved hand.
3. ``grid_slate``  : White slate with a printed 15 cm / 6 inch grid ruler
                     (0.5 cm vertical grid squares + 1 mm fine ticks).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.signal import find_peaks


@dataclass
class RulerCalibration:
    ruler_type: str  # "blue_slate" | "tank_banger" | "grid_slate" | "failed"
    px_per_cm: float | None
    confidence: float  # 0.0 - 1.0
    method_notes: str = ""
    ruler_mask: np.ndarray | None = None
    debug_info: dict[str, Any] = field(default_factory=dict)


def _autocorr_period(
    signal_1d: np.ndarray,
    min_period: float,
    max_period: float,
) -> tuple[float | None, float]:
    """Find dominant periodic spacing (in samples) via normalized autocorrelation + parabolic refinement."""
    s = np.asarray(signal_1d, dtype=np.float64)
    if len(s) < int(max_period * 2) + 4:
        return None, 0.0
    s = s - np.mean(s)
    std = np.std(s)
    if std < 1e-6:
        return None, 0.0
    s = s / std

    n = len(s)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(s, n=nfft)
    ac = np.fft.irfft(f * np.conj(f), n=nfft)[:n]
    counts = np.arange(n, 0, -1, dtype=np.float64)
    ac = ac / np.maximum(counts, 1.0)
    ac = ac / max(ac[0], 1e-9)

    lo = max(2, int(np.floor(min_period)))
    hi = min(n - 2, int(np.ceil(max_period)))
    if hi <= lo + 2:
        return None, 0.0

    window = ac[lo : hi + 1]
    peaks, _ = find_peaks(window, distance=max(2, lo // 2), prominence=0.05)
    if len(peaks) == 0:
        best_idx = int(np.argmax(window))
        peak_val = float(window[best_idx])
        lag = lo + best_idx
    else:
        heights = window[peaks]
        best_p = int(peaks[np.argmax(heights)])
        peak_val = float(window[best_p])
        lag = lo + best_p

    # Fundamental-period guard: prevent locking onto 2x or 3x harmonics!
    for div in (3, 2):
        sub_lag = lag / float(div)
        if sub_lag >= min_period:
            s_lo = max(lo, int(round(sub_lag)) - 2)
            s_hi = min(hi, int(round(sub_lag)) + 2)
            if s_hi >= s_lo:
                sub_best = s_lo + int(np.argmax(ac[s_lo : s_hi + 1]))
                if ac[sub_best] >= 0.62 * peak_val and ac[sub_best] >= 0.18:
                    lag = sub_best
                    peak_val = float(ac[sub_best])
                    break

    if 1 <= lag < n - 1:
        y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) < 1.0:
                return float(lag + delta), float(np.clip(peak_val, 0.0, 1.0))

    return float(lag), float(np.clip(peak_val, 0.0, 1.0))


def _fit_line_angle_deg(xs: np.ndarray, ys: np.ndarray) -> float:
    """Return robust line angle in degrees using median pairwise slope."""
    if len(xs) < 2:
        return 0.0
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    dx = xs[-1] - xs[0]
    if abs(dx) < 1e-3:
        return 0.0
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(xs[j] - xs[i]) > 150:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    slope = float(np.median(slopes)) if slopes else float((ys[-1] - ys[0]) / dx)
    return float(np.degrees(np.arctan(slope)))


def detect_blue_slate_ruler(bgr: np.ndarray) -> RulerCalibration:
    """Detect blue 0.5 cm / 1.0 cm printed ticks on white underwater slates using local red-drop."""
    H, W = bgr.shape[:2]
    scale = 2000.0 / float(W) if W > 2000 else 1.0
    img = cv2.resize(bgr, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr
    h, w = img.shape[:2]

    b, g, r = cv2.split(img.astype(np.float32))
    # Local red-drop isolates crisp blue ink relative to local slate lighting/cyan cast
    blur_r = cv2.blur(r, (35, 1))
    blur_b = cv2.blur(b, (35, 1))
    ink = (blur_r - r) - 0.45 * np.maximum(blur_b - b, 0.0)

    candidates: list[tuple[str, float, float, dict[str, Any]]] = []
    for band_name, y0, y1 in [("top", 0, int(0.30 * h)), ("bottom", int(0.68 * h), h)]:
        roi_ink = ink[y0:y1, :]
        roi_b = b[y0:y1, :]
        roi_r = r[y0:y1, :]
        # Blue ink: sharp local red drop AND overall bluer than red (rejects grey grid lines & brown coral)
        mask = (roi_ink > 11.0) & ((roi_b - roi_r) > 14.0) & (roi_b > 55.0)
        mask_u8 = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        ticks: list[tuple[float, float, float, float]] = []
        for lbl in range(1, num_labels):
            x, y, bw, bh, area = stats[lbl]
            if bh < 14 or bh > int(0.55 * (y1 - y0)):
                continue
            if bw < 2 or bw > 60:
                continue
            if bh / max(bw, 1) < 1.9:
                continue
            if area / max(bw * bh, 1) < 0.28:
                continue
            cx, cy = centroids[lbl]
            ticks.append((float(cx), float(cy + y0), float(bh), float(bw)))

        if len(ticks) < 5:
            continue

        arr = np.array(ticks)
        # Find the densest horizontal band of tick centroids (ignores blue logos elsewhere)
        # Use sliding vertical window of height 0.14*h to pick the ruler row with most ticks
        best_subset = None
        for y_cand in arr[:, 1]:
            sub = arr[np.abs(arr[:, 1] - y_cand) < 0.08 * h]
            if best_subset is None or len(sub) > len(best_subset):
                best_subset = sub
        arr = best_subset
        if arr is None or len(arr) < 5:
            continue

        # Fit straight line along the tick centroids
        angle_deg = _fit_line_angle_deg(arr[:, 0], arr[:, 1])
        if abs(angle_deg) > 25.0:
            continue
        rad = np.radians(angle_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        u = arr[:, 0] * cos_a + arr[:, 1] * sin_a
        v = -arr[:, 0] * sin_a + arr[:, 1] * cos_a
        v_med = float(np.median(v))
        inliers = np.abs(v - v_med) < 0.045 * h
        arr = arr[inliers]
        u = u[inliers]
        if len(arr) < 5:
            continue

        # Sort along ruler axis and deduplicate split fragments of the same tick
        order = np.argsort(u)
        u = u[order]
        heights = arr[order, 2]
        dedup_u: list[float] = []
        dedup_h: list[float] = []
        for ui, hi_val in zip(u, heights):
            if dedup_u and (ui - dedup_u[-1]) < 26.0:
                if hi_val > dedup_h[-1]:
                    dedup_u[-1] = float(ui)
                    dedup_h[-1] = float(hi_val)
            else:
                dedup_u.append(float(ui))
                dedup_h.append(float(hi_val))

        u_arr = np.array(dedup_u)
        h_arr = np.array(dedup_h)
        if len(u_arr) < 5:
            continue

        diffs = np.diff(u_arr)
        # 0.5 cm spacing at 2000px width is typically 45..320 px (180..1280 px/cm full res)
        valid_diffs = diffs[(diffs >= 40.0) & (diffs <= 340.0)]
        if len(valid_diffs) < 4:
            continue

        # Fundamental spacing (0.5 cm): mode of lower cluster in case coral occluded some short ticks
        # Check histogram / median near 30th percentile
        d_low = float(np.percentile(valid_diffs, 30))
        near_fund = valid_diffs[np.abs(valid_diffs - d_low) < 0.22 * d_low]
        if len(near_fund) < 3:
            d_low = float(np.median(valid_diffs))
            near_fund = valid_diffs[np.abs(valid_diffs - d_low) < 0.22 * d_low]
        spacing_half_cm = float(np.median(near_fund)) if len(near_fund) >= 2 else float(np.median(valid_diffs))

        # Snap ticks to linear lattice u_i = u0 + k_i * d_half and run RANSAC-like anchor selection
        best_inliers = np.zeros(len(u_arr), dtype=bool)
        best_slope = spacing_half_cm
        for anchor_idx in range(min(len(u_arr), 8)):
            u0 = u_arr[anchor_idx]
            k_est = np.round((u_arr - u0) / spacing_half_cm)
            res = np.abs(u_arr - (u0 + k_est * spacing_half_cm))
            good = res < 0.16 * spacing_half_cm
            if int(np.sum(good)) > int(np.sum(best_inliers)):
                best_inliers = good
                if int(np.sum(good)) >= 5 and np.ptp(k_est[good]) >= 4:
                    slope_fit, _ = np.polyfit(k_est[good], u_arr[good], 1)
                    if 0.85 * spacing_half_cm <= slope_fit <= 1.15 * spacing_half_cm:
                        best_slope = float(slope_fit)

        spacing_half_cm = best_slope
        n_inliers = int(np.sum(best_inliers))
        if n_inliers < 5:
            continue

        # Check alternating long (1 cm) / short (0.5 cm) tick height signature
        u0_best = u_arr[np.where(best_inliers)[0][0]]
        k_good = np.round((u_arr[best_inliers] - u0_best) / spacing_half_cm).astype(int)
        h_good = h_arr[best_inliers]
        even_h = h_good[(k_good % 2) == 0]
        odd_h = h_good[(k_good % 2) == 1]
        has_alternating = False
        if len(even_h) >= 2 and len(odd_h) >= 2:
            ratio = max(np.median(even_h), np.median(odd_h)) / max(min(np.median(even_h), np.median(odd_h)), 1.0)
            has_alternating = ratio >= 1.20

        px_per_cm_full = (2.0 * spacing_half_cm) / scale
        inlier_ratio = n_inliers / float(len(u_arr))
        conf = float(
            np.clip(
                0.35
                + 0.25 * inlier_ratio
                + 0.25 * min(n_inliers / 12.0, 1.0)
                + (0.15 if has_alternating else 0.0),
                0.0,
                1.0,
            )
        )
        candidates.append(
            (
                band_name,
                px_per_cm_full,
                conf,
                {
                    "band": band_name,
                    "n_ticks": int(len(u_arr)),
                    "n_inliers": n_inliers,
                    "angle_deg": round(angle_deg, 2),
                    "has_alternating_half_cm": bool(has_alternating),
                },
            )
        )

    if not candidates:
        return RulerCalibration("blue_slate", None, 0.0, "No blue ticks detected")

    band_name, px_cm, conf, dbg = max(candidates, key=lambda c: (c[2], c[3]["n_inliers"]))
    return RulerCalibration(
        ruler_type="blue_slate",
        px_per_cm=float(px_cm),
        confidence=float(conf),
        method_notes=f"Blue slate ({band_name} band, {dbg['n_inliers']}/{dbg['n_ticks']} ticks, alt={dbg['has_alternating_half_cm']})",
        debug_info=dbg,
    )


def detect_tank_banger_ruler(bgr: np.ndarray) -> RulerCalibration:
    """Detect black cylindrical tank banger via straight-edge Hough detection + 1 mm tick comb.

    Works at any rotation angle AND even when the coral rests directly on top of the black cylinder.
    """
    H, W = bgr.shape[:2]
    scale = 2000.0 / float(W) if W > 2000 else 1.0
    img = cv2.resize(bgr, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(img.astype(np.float32))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    # Cool dark mask for the black anodized metal rod (excludes warm brown/olive coral!)
    cool_dark = ((r < 95) & (gray < 115) & (lab[:, :, 2] <= 136)).astype(np.uint8) * 255
    # Close thin white ticks engraved across the black barrel
    cool_dark_closed = cv2.morphologyEx(cool_dark, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))

    # Detect crisp straight edges of the black rod using HoughLinesP on its boundary
    edges = cv2.Canny(cool_dark_closed, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=int(0.12 * w),
        maxLineGap=65,
    )
    if lines is None or len(lines) == 0:
        return RulerCalibration("tank_banger", None, 0.0, "No straight dark rod edge found")

    # Rank candidate straight edges by length & dark-vs-bright contrast across the edge
    candidates: list[tuple[float, float, float, float, float, float]] = []
    # (score, mx, my, length, angle_deg, dark_side_sign)
    for x1, y1, x2, y2 in lines[:, 0, :]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 0.16 * w:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        # Normal unit vector perpendicular to the line
        nx, ny = -dy / length, dx / length

        # Sample pixels along the line at +35px and -35px perpendicular to see which side is the black rod
        ts = np.linspace(0.1, 0.9, 25)
        xs_line = x1 + ts * dx
        ys_line = y1 + ts * dy

        def _sample_side(sign: float) -> tuple[float, float]:
            g_vals, d_vals = [], []
            for off in (22.0, 42.0, 62.0):
                sx = np.clip((xs_line + sign * off * nx).astype(int), 0, w - 1)
                sy = np.clip((ys_line + sign * off * ny).astype(int), 0, h - 1)
                g_vals.append(float(np.mean(gray[sy, sx])))
                d_vals.append(float(np.mean(cool_dark_closed[sy, sx] > 0)))
            return float(np.mean(g_vals)), float(np.max(d_vals))

        g_pos, d_pos = _sample_side(+1.0)
        g_neg, d_neg = _sample_side(-1.0)
        # One side should be strongly cool-dark rod, the other side brighter (white glove / water)
        if d_pos > d_neg and d_pos > 0.42 and (g_neg - g_pos) > 25.0:
            score = length * d_pos * min((g_neg - g_pos) / 100.0, 1.5)
            candidates.append((score, mx, my, length, ang, +1.0))
        elif d_neg > d_pos and d_neg > 0.42 and (g_pos - g_neg) > 25.0:
            score = length * d_neg * min((g_pos - g_neg) / 100.0, 1.5)
            candidates.append((score, mx, my, length, ang, -1.0))

    if not candidates:
        return RulerCalibration("tank_banger", None, 0.0, "No dark-to-bright cylinder edge found")

    # Test top 5 distinct candidate edges (deduplicated by angle/position) for strong 1 mm white tick periodicity
    candidates.sort(key=lambda c: c[0], reverse=True)
    best_res: RulerCalibration | None = None
    tested_angles: list[tuple[float, float, float]] = []

    for score, mx, my, length, ang, dark_sign in candidates[:12]:
        # Skip nearly duplicate edges
        if any(
            abs(((ang - a0 + 90) % 180) - 90) < 6.0 and np.hypot(mx - x0, my - y0) < 120
            for a0, x0, y0 in tested_angles
        ):
            continue
        tested_angles.append((ang, mx, my))
        if len(tested_angles) > 5:
            break

        # Rotate the whole image around (mx, my) so this edge lies horizontally along y = strip_edge_y
        # Orient so dark rod is BELOW the edge (+y direction in rotated strip)
        rot_ang = ang if dark_sign > 0 else ang + 180.0
        strip_w = int(min(w * 1.15, max(length * 1.45, 900)))
        strip_h = 240  # covers the full cylinder width (~100-220 px at 2000px image width)
        M = cv2.getRotationMatrix2D((mx, my), rot_ang, 1.0)
        M[0, 2] += strip_w / 2.0 - mx
        M[1, 2] += 25.0 - my  # put edge at y=25, rod extends into y=25..235

        strip_gray = cv2.warpAffine(gray, M, (strip_w, strip_h), flags=cv2.INTER_LINEAR, borderValue=0)
        strip_dark = cv2.warpAffine(cool_dark_closed, M, (strip_w, strip_h), flags=cv2.INTER_NEAREST, borderValue=0) > 0

        # Estimate actual rod width in the rotated strip (rows where >35% of columns are cool_dark)
        row_dark_frac = np.mean(strip_dark, axis=1)
        rod_rows = np.where(row_dark_frac > 0.30)[0]
        if len(rod_rows) < 25:
            continue
        ry0, ry1 = int(rod_rows[0]), int(rod_rows[-1])
        rod_thick = ry1 - ry0 + 1
        if rod_thick < 35 or rod_thick > 230:
            continue

        # Find column span where the rod is present
        col_dark_frac = np.mean(strip_dark[ry0 : ry1 + 1, :], axis=0)
        rod_cols = np.where(col_dark_frac > 0.35)[0]
        if len(rod_cols) < 280:
            continue
        cx0, cx1 = int(rod_cols[0]), int(rod_cols[-1])

        # Scan narrow horizontal bands across the cylinder thickness for the white 1 mm tick comb!
        # White ticks on black barrel have STRONG positive local contrast (hp amplitude > 12 gray levels)
        best_p1 = None
        best_ac = 0.0
        best_amp = 0.0
        best_yband = (ry0, ry1)
        band_h = max(8, rod_thick // 7)
        for y0 in range(ry0 + 2, max(ry0 + 3, ry1 - band_h), max(3, band_h // 2)):
            y1 = min(ry1, y0 + band_h)
            prof = np.mean(strip_gray[y0:y1, cx0:cx1], axis=0).astype(np.float64)
            # Only look at columns that are inside the black barrel (avoid coral overlapping one end!)
            valid = col_dark_frac[cx0:cx1] > 0.45
            if np.mean(valid) < 0.35:
                continue
            prof_s = cv2.blur(prof.reshape(1, -1).astype(np.float32), (3, 1)).ravel()
            bg = cv2.blur(prof_s.reshape(1, -1), (25, 1)).ravel()
            hp = np.maximum(prof_s - bg, 0.0)
            amp = float(np.percentile(hp[valid], 95))
            if amp < 12.0:
                continue
            hp_masked = np.where(valid, hp - float(np.mean(hp[valid])), 0.0)
            # At 2000px width, 1 mm on the tank banger is 12..48 px (240..960 px/cm full res)
            p1, ac1 = _autocorr_period(hp_masked, min_period=12.0, max_period=48.0)
            if p1 is not None and ac1 > best_ac:
                best_ac = ac1
                best_p1 = p1
                best_amp = amp
                best_yband = (y0, y1)

        if best_p1 is None or best_ac < 0.25:
            continue

        # Cross-check 5 mm or 10 mm harmonic across the middle band of the rod
        prof_full = np.mean(strip_gray[best_yband[0] : best_yband[1], cx0:cx1], axis=0)
        p10, ac10 = _autocorr_period(prof_full, min_period=best_p1 * 8.8, max_period=best_p1 * 11.2)
        px_per_cm_scaled = best_p1 * 10.0
        if p10 is not None and ac10 > 0.22 and abs(p10 - 10.0 * best_p1) < 0.05 * (10.0 * best_p1):
            px_per_cm_scaled = 0.5 * px_per_cm_scaled + 0.5 * p10

        # Map the detected rod rectangle back to full image coordinates as ruler_mask
        M_inv = cv2.invertAffineTransform(M)
        corners_strip = np.array(
            [[cx0, ry0, 1.0], [cx1, ry0, 1.0], [cx1, ry1, 1.0], [cx0, ry1, 1.0]], dtype=np.float64
        )
        corners_img = (corners_strip @ M_inv.T) / scale
        ruler_mask_full = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(ruler_mask_full, [np.int32(np.round(corners_img))], 255)

        conf = float(
            np.clip(
                0.35
                + 0.65 * best_ac
                + (0.10 if best_amp > 25.0 else 0.0)
                + (0.10 if (p10 is not None and ac10 > 0.22) else 0.0),
                0.0,
                1.0,
            )
        )
        cand_res = RulerCalibration(
            ruler_type="tank_banger",
            px_per_cm=float(px_per_cm_scaled / scale),
            confidence=conf,
            method_notes=f"Tank banger (len={cx1-cx0}px, thick={rod_thick}px, 1mm={best_p1/scale:.2f}px, ac={best_ac:.2f}, amp={best_amp:.0f})",
            ruler_mask=ruler_mask_full > 0,
            debug_info={
                "angle_deg": round(rot_ang, 2),
                "rod_len_scaled": int(cx1 - cx0),
                "rod_thick_scaled": int(rod_thick),
                "p1mm_full": round(float(best_p1 / scale), 3),
                "ac_1mm": round(float(best_ac), 3),
                "ac_10mm": round(float(ac10), 3),
                "tick_amp": round(best_amp, 1),
            },
        )
        if best_res is None or cand_res.confidence > best_res.confidence:
            best_res = cand_res

    if best_res is None:
        return RulerCalibration("tank_banger", None, 0.0, "Rod edges found but no 1 mm white tick comb")
    return best_res


def detect_grid_slate_ruler(bgr: np.ndarray) -> RulerCalibration:
    """Detect printed 15 cm / 6 inch grid ruler (0.5 cm grid + 1 mm ticks) on March 2026 slates."""
    H, W = bgr.shape[:2]
    scale = 2000.0 / float(W) if W > 2000 else 1.0
    img = cv2.resize(bgr, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr
    h, w = img.shape[:2]

    y_end = int(0.32 * h)
    roi_bgr = img[:y_end, :]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(roi_bgr.astype(np.float32))

    slate_px = (roi_gray > 135) & ((r - b) < 12) & (roi_hsv[:, :, 1] < 95)
    if np.mean(slate_px) < 0.28:
        return RulerCalibration("grid_slate", None, 0.0, "Top band is not a bright white slate")

    # Enhance faint horizontal grid lines via vertical black-hat (works even in soft underwater focus!)
    blur_y = cv2.blur(roi_gray.astype(np.float32), (1, 15))
    h_stroke = ((blur_y - roi_gray.astype(np.float32)) > 4.5) & slate_px
    h_stroke_u8 = (h_stroke.astype(np.uint8)) * 255
    lines = cv2.HoughLinesP(
        h_stroke_u8, 1, np.pi / 360.0, threshold=90, minLineLength=int(0.11 * w), maxLineGap=45
    )
    angles = []
    horiz_ys = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0, :]:
            ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if abs(ang) < 10.0:
                angles.append(ang)
                horiz_ys.append(0.5 * (y1 + y2))

    # Must have at least 3 distinct horizontal grid lines (prevents firing on blank white slates / gloves!)
    if len(angles) < 3:
        return RulerCalibration("grid_slate", None, 0.0, f"Too few horizontal grid lines ({len(angles)})")

    # Check horizontal line vertical spread (grid has 4+ parallel rows spanning >= 45 px)
    if (max(horiz_ys) - min(horiz_ys)) < 35.0:
        return RulerCalibration("grid_slate", None, 0.0, "Horizontal lines do not form a multi-row grid")

    tilt_deg = float(np.median(angles))
    M = cv2.getRotationMatrix2D((w / 2.0, y_end / 2.0), tilt_deg, 1.0)
    rot_gray = cv2.warpAffine(roi_gray, M, (w, y_end), flags=cv2.INTER_LINEAR, borderValue=255)
    rot_slate = cv2.warpAffine(slate_px.astype(np.uint8) * 255, M, (w, y_end), flags=cv2.INTER_NEAREST) > 0

    blur_x = cv2.blur(rot_gray.astype(np.float32), (25, 1))
    dark_stroke = np.maximum(blur_x - rot_gray.astype(np.float32), 0.0)
    dark_stroke[~rot_slate] = 0.0

    best_1mm: tuple[float, float, int, float] = (0.0, 0.0, 0, 0.0)
    best_grid: tuple[float, float, int, float] = (0.0, 0.0, 0, 0.0)

    win_h = max(14, int(0.045 * y_end))
    step_y = max(6, win_h // 2)
    for y0 in range(0, y_end - win_h, step_y):
        y1 = y0 + win_h
        valid_cols = np.mean(rot_slate[y0:y1, :], axis=0) > 0.60
        if np.mean(valid_cols) < 0.25:
            continue
        prof = np.mean(dark_stroke[y0:y1, :], axis=0).astype(np.float64)
        amp = float(np.percentile(prof[valid_cols], 95) - np.percentile(prof[valid_cols], 50))
        if amp < 3.5:
            # Smooth blank slate has amp < 1.5; printed grid lines have amp >= 5
            continue
        prof_valid_mean = float(np.mean(prof[valid_cols]))
        prof_z = np.where(valid_cols, prof - prof_valid_mean, 0.0)

        p1, ac1 = _autocorr_period(prof_z, min_period=7.5, max_period=24.0)
        if p1 is not None and ac1 > best_1mm[0]:
            best_1mm = (ac1, p1, (y0 + y1) // 2, amp)

        p5, ac5 = _autocorr_period(prof_z, min_period=38.0, max_period=135.0)
        if p5 is not None and ac5 > best_grid[0]:
            best_grid = (ac5, p5, (y0 + y1) // 2, amp)

    ac1, p1, y1mm, amp1 = best_1mm
    ac5, p5, y5mm, amp5 = best_grid

    if ac5 < 0.30 or p5 <= 0:
        return RulerCalibration("grid_slate", None, 0.0, f"Weak vertical grid periodicity (ac5={ac5:.2f}, amp={amp5:.1f})")

    # Look BELOW the grid band for the 1 mm cm ticks (inch ticks are above; cm ticks are below)
    best_cm_1mm = (0.0, 0.0)
    for y0 in range(max(0, y5mm), min(y_end - win_h, y5mm + int(0.45 * y_end)), step_y):
        y1 = y0 + win_h
        valid_cols = np.mean(rot_slate[y0:y1, :], axis=0) > 0.60
        if np.mean(valid_cols) < 0.20:
            continue
        prof = np.mean(dark_stroke[y0:y1, :], axis=0).astype(np.float64)
        if float(np.percentile(prof[valid_cols], 95)) < 3.0:
            continue
        prof_z = np.where(valid_cols, prof - float(np.mean(prof[valid_cols])), 0.0)
        p_sub, ac_sub = _autocorr_period(prof_z, min_period=p5 / 5.5, max_period=p5 / 4.5)
        if p_sub is not None and ac_sub > best_cm_1mm[0]:
            best_cm_1mm = (ac_sub, p_sub)

    if best_cm_1mm[0] > 0.25:
        px_per_cm_scaled = 0.5 * (2.0 * p5) + 0.5 * (10.0 * best_cm_1mm[1])
        conf = float(np.clip(0.45 + 0.30 * ac5 + 0.30 * best_cm_1mm[0], 0.0, 1.0))
        notes = f"Grid slate (0.5cm={p5/scale:.2f}px ac={ac5:.2f}, 1mm={best_cm_1mm[1]/scale:.2f}px ac={best_cm_1mm[0]:.2f}, tilt={tilt_deg:.1f}°)"
    else:
        px_per_cm_scaled = 2.0 * p5
        conf = float(np.clip(0.28 + 0.62 * ac5, 0.0, 0.88))
        notes = f"Grid slate (0.5cm={p5/scale:.2f}px ac={ac5:.2f}, amp={amp5:.1f}, tilt={tilt_deg:.1f}°)"

    return RulerCalibration(
        ruler_type="grid_slate",
        px_per_cm=float(px_per_cm_scaled / scale),
        confidence=conf,
        method_notes=notes,
        debug_info={
            "tilt_deg": round(tilt_deg, 2),
            "n_horiz_lines": len(angles),
            "grid_05cm_full": round(float(p5 / scale), 2),
            "ac_grid": round(float(ac5), 3),
            "amp_grid": round(float(amp5), 1),
        },
    )


def _calibrate_single_orientation(bgr: np.ndarray, hint_ruler_type: str | None = None) -> RulerCalibration:
    if hint_ruler_type == "blue_slate":
        return detect_blue_slate_ruler(bgr)
    if hint_ruler_type == "tank_banger":
        return detect_tank_banger_ruler(bgr)
    if hint_ruler_type == "grid_slate":
        return detect_grid_slate_ruler(bgr)

    # Check multi-row grid ruler FIRST: a printed 4-row grid NEVER occurs on blue_slate or tank_banger,
    # whereas faint bluish grid lines can falsely trigger blue_slate!
    grid_res = detect_grid_slate_ruler(bgr)
    if grid_res.px_per_cm is not None and grid_res.confidence >= 0.45 and 130.0 <= grid_res.px_per_cm <= 500.0:
        return grid_res

    tb_res = detect_tank_banger_ruler(bgr)
    blue_res = detect_blue_slate_ruler(bgr)

    valid = [r for r in (blue_res, tb_res, grid_res) if r.px_per_cm is not None and 120.0 <= r.px_per_cm <= 900.0]
    if not valid:
        return RulerCalibration("failed", None, 0.0, "All ruler detectors failed")
    return max(valid, key=lambda r: r.confidence)


def calibrate_ruler_auto(bgr: np.ndarray, hint_ruler_type: str | None = None) -> RulerCalibration:
    """Automatically classify the scale bar type and measure px/cm (orientation-aware)."""
    res = _calibrate_single_orientation(bgr, hint_ruler_type=hint_ruler_type)
    if res.px_per_cm is not None and res.confidence >= 0.65:
        return res

    # Fallback: try 90° clockwise rotation in case a diver held the slate vertically
    rot = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    res_rot = _calibrate_single_orientation(rot, hint_ruler_type=hint_ruler_type)
    if res_rot.px_per_cm is not None and res_rot.confidence > res.confidence:
        if res_rot.ruler_mask is not None:
            res_rot.ruler_mask = cv2.rotate(res_rot.ruler_mask.astype(np.uint8), cv2.ROTATE_90_COUNTERCLOCKWISE) > 0
        res_rot.method_notes += " [rot90]"
        return res_rot
    return res
