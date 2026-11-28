"""Dataset loader and ground-truth manifest builder for SORCE coral monitoring data."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openpyxl
import pandas as pd


def load_image_bgr(path: Path | str) -> np.ndarray:
    """Load an underwater coral photo ignoring unreliable top-down EXIF orientation tags.

    Underwater cameras (e.g. Olympus TG-7 pointed straight down at a flat slate) frequently
    trigger spurious EXIF orientation=8 tags that rotate horizontal slates 90 degrees.
    """
    img = cv2.imread(str(path), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img

FOLDER_DATE_MAP: dict[str, str] = {
    "1. May 2025": "2025-05-01",
    "2. July 2025": "2025-07-01",
    "3. September 2025": "2025-09-01",
    "4. November 2025": "2025-11-01",
    "5. March 2026": "2026-03-01",
}

EXPECTED_RULER_TYPE_BY_DATE: dict[str, str] = {
    "2025-05-01": "blue_slate",
    "2025-07-01": "tank_banger",
    "2025-09-01": "blue_slate",
    "2025-11-01": "blue_slate",
    "2026-03-01": "grid_slate",
}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_coral_id(filename: str) -> str:
    stem = Path(filename).stem.strip()
    # e.g., "B1 2026" -> "B1", "B1" -> "B1"
    return stem.split()[0].upper()


def load_ground_truth_excel(excel_path: Path) -> pd.DataFrame:
    """Parse Data/CPCE Result Growth Rate.xlsx into tidy long format."""
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    # Row 0: Code | Projected Planar Area (cm²) | None ...
    # Row 1: None | datetime/date cols ...
    raw_dates = rows[1][1:]
    date_strs: list[str] = []
    for d in raw_dates:
        if isinstance(d, dt.datetime):
            date_strs.append(d.strftime("%Y-%m-%d"))
        elif isinstance(d, dt.date):
            date_strs.append(d.strftime("%Y-%m-%d"))
        elif isinstance(d, (int, float)):
            date_strs.append(
                (dt.date(1899, 12, 30) + dt.timedelta(days=int(d))).strftime("%Y-%m-%d")
            )
        else:
            date_strs.append(str(d))

    records: list[dict[str, Any]] = []
    for r in rows[2:]:
        code = r[0]
        if not code:
            continue
        coral_id = str(code).strip().upper()
        for date_str, val in zip(date_strs, r[1:]):
            if val is not None:
                records.append(
                    {
                        "coral_id": coral_id,
                        "date": date_str,
                        "gt_area_cm2": float(val),
                    }
                )
    return pd.DataFrame(records)


def build_manifest(data_dir: Path | str = "Data") -> pd.DataFrame:
    """Build a complete manifest joining images with CPCe Excel ground truth.

    Flags missing photos and byte-identical duplicate images across dates
    (e.g. Nov 2025 B1/B2/C3/C6 duplicating Sep 2025).
    """
    data_dir = Path(data_dir)
    excel_path = data_dir / "CPCE Result Growth Rate.xlsx"
    gt_df = load_ground_truth_excel(excel_path)

    # Index all available images
    image_rows: list[dict[str, Any]] = []
    for folder_name, date_str in FOLDER_DATE_MAP.items():
        folder = data_dir / folder_name
        if not folder.exists():
            continue
        for img_path in sorted(folder.glob("*.JPG")) + sorted(folder.glob("*.jpg")):
            coral_id = _parse_coral_id(img_path.name)
            image_rows.append(
                {
                    "coral_id": coral_id,
                    "date": date_str,
                    "folder": folder_name,
                    "filename": img_path.name,
                    "image_path": str(img_path),
                    "file_size_bytes": img_path.stat().st_size,
                    "md5": _md5_file(img_path),
                }
            )

    img_df = pd.DataFrame(image_rows).sort_values(["date", "coral_id"]).reset_index(drop=True)

    # Detect byte-identical duplicates (keep the earliest date as original)
    seen_md5: dict[str, tuple[str, str]] = {}
    dup_flags: list[bool] = []
    dup_sources: list[str | None] = []
    for row in img_df.itertuples():
        if row.md5 in seen_md5:
            orig_date, orig_path = seen_md5[row.md5]
            dup_flags.append(True)
            dup_sources.append(f"{orig_date} ({Path(orig_path).name})")
        else:
            seen_md5[row.md5] = (row.date, row.image_path)
            dup_flags.append(False)
            dup_sources.append(None)

    img_df["is_duplicate_of_earlier"] = dup_flags
    img_df["duplicate_source"] = dup_sources

    # Left join from Excel GT so missing images are explicitly visible
    manifest = gt_df.merge(img_df, on=["coral_id", "date"], how="outer")
    manifest["expected_ruler_type"] = manifest["date"].map(EXPECTED_RULER_TYPE_BY_DATE)
    manifest["is_missing_image"] = manifest["image_path"].isna()
    manifest["is_duplicate_of_earlier"] = manifest["is_duplicate_of_earlier"].fillna(False)

    def _status(row: pd.Series) -> str:
        if row["is_missing_image"]:
            return "missing_image"
        if row["is_duplicate_of_earlier"]:
            return "duplicate_of_earlier_date"
        if pd.isna(row["gt_area_cm2"]):
            return "missing_gt"
        return "clean_gt"

    manifest["status"] = manifest.apply(_status, axis=1)
    manifest["is_clean_gt"] = manifest["status"] == "clean_gt"
    return manifest.sort_values(["date", "coral_id"]).reset_index(drop=True)
