#!/usr/bin/env python3
"""ROI sharpness helper to distinguish background focus jumps from global motion blur.

Computes Laplacian variance and Sobel/Tenengrad gradient energy inside normalized ROIs
[x1, y1, x2, y2] in [0, 1]. Used only as an aid for human F0 frame scoring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def _to_gray(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def _crop_norm(gray: np.ndarray, roi: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = gray.shape
    x1 = max(0, min(w - 1, int(round(roi[0] * w))))
    y1 = max(0, min(h - 1, int(round(roi[1] * h))))
    x2 = max(x1 + 2, min(w, int(round(roi[2] * w))))
    y2 = max(y1 + 2, min(h, int(round(roi[3] * h))))
    return gray[y1:y2, x1:x2]


def compute_sharpness_metrics(patch: np.ndarray) -> Dict[str, float]:
    """Pure NumPy Laplacian variance and Tenengrad energy (no OpenCV dependency required)."""
    if patch.shape[0] < 3 or patch.shape[1] < 3:
        return {"laplacian_var": 0.0, "tenengrad": 0.0}
    c = patch[1:-1, 1:-1]
    lap = (
        patch[:-2, 1:-1]
        + patch[2:, 1:-1]
        + patch[1:-1, :-2]
        + patch[1:-1, 2:]
        - 4.0 * c
    )
    lap_var = float(np.var(lap))

    gx = (
        -patch[:-2, :-2] + patch[:-2, 2:]
        - 2.0 * patch[1:-1, :-2] + 2.0 * patch[1:-1, 2:]
        - patch[2:, :-2] + patch[2:, 2:]
    )
    gy = (
        -patch[:-2, :-2] - 2.0 * patch[:-2, 1:-1] - patch[:-2, 2:]
        + patch[2:, :-2] + 2.0 * patch[2:, 1:-1] + patch[2:, 2:]
    )
    tenengrad = float(np.mean(gx * gx + gy * gy))
    return {"laplacian_var": lap_var, "tenengrad": tenengrad}


def analyze_sequence_focus_planes(
    image_paths: List[Path],
    subject_roi: Tuple[float, float, float, float],
    background_roi: Tuple[float, float, float, float],
) -> List[Dict[str, float | str]]:
    """Measure subject vs background sharpness across a burst sequence."""
    rows: List[Dict[str, float | str]] = []
    for path in image_paths:
        gray = _to_gray(path)
        subj = compute_sharpness_metrics(_crop_norm(gray, subject_roi))
        bg = compute_sharpness_metrics(_crop_norm(gray, background_roi))
        ratio = subj["tenengrad"] / max(bg["tenengrad"], 1e-6)
        rows.append(
            {
                "file": path.name,
                "subject_lap_var": round(subj["laplacian_var"], 2),
                "subject_tenengrad": round(subj["tenengrad"], 2),
                "background_lap_var": round(bg["laplacian_var"], 2),
                "background_tenengrad": round(bg["tenengrad"], 2),
                "subj_to_bg_ratio": round(ratio, 3),
            }
        )
    return rows


def parse_roi(spec: str) -> Tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI 必须是 x1,y1,x2,y2 四个 0~1 归一化坐标，当前: {spec!r}")
    x1, y1, x2, y2 = parts
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"ROI 坐标越界或无效: {parts}")
    return (x1, y1, x2, y2)
