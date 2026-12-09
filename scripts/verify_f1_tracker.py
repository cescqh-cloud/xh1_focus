#!/usr/bin/env python3
"""Offline unit-test verification for F1 trackers across the 4 required RESEARCH.md scenarios.

Uses deterministic synthetic unit-test fixtures only (not camera benchmark data).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.f0_schema import load_config  # noqa: E402
from tools.f1_tracker import (  # noqa: E402
    ConservativeReacquireTracker,
    NaiveTopScoreTracker,
    SimpleHoldTracker,
    evaluate_sequence,
)


def _make_short_occlusion_fixture() -> Dict[str, Any]:
    """Person walks right, briefly occluded by pillar (3 frames / 300ms) while background distractor has high score."""
    bg = {"det_id": "bg_person", "bbox": [0.78, 0.18, 0.85, 0.46], "score": 0.90}
    frames = []
    # Frames 0..2: visible moving right (x=0.10 -> 0.20 -> 0.30)
    for i, x in enumerate([0.10, 0.20, 0.30]):
        frames.append(
            {
                "frame_idx": i,
                "timestamp_ms": i * 100,
                "gt_target_id": "subj",
                "occluded": False,
                "detections": [
                    {"det_id": "subj", "bbox": [x, 0.30, x + 0.12, 0.70], "score": 0.85},
                    bg,
                ],
            }
        )
    # Frames 3..5: occluded behind pillar (only bg distractor visible)
    for i in (3, 4, 5):
        frames.append(
            {
                "frame_idx": i,
                "timestamp_ms": i * 100,
                "gt_target_id": "subj",
                "occluded": True,
                "detections": [bg],
            }
        )
    # Frame 6: reappears slightly weak (score 0.40) at predicted x=0.55; Frame 7..8 strong
    for i, (x, sc) in enumerate([(0.55, 0.40), (0.60, 0.82), (0.65, 0.86)], start=6):
        frames.append(
            {
                "frame_idx": i,
                "timestamp_ms": i * 100,
                "gt_target_id": "subj",
                "occluded": False,
                "detections": [
                    {"det_id": "subj", "bbox": [x, 0.30, x + 0.12, 0.70], "score": sc},
                    bg,
                ],
            }
        )
    return {"scenario": "synthetic_short_occlusion", "init_bbox": [0.10, 0.30, 0.22, 0.70], "frames": frames}


def _make_long_occlusion_exit_fixture() -> Dict[str, Any]:
    """Target leaves frame permanently; tracker must exit after hold window."""
    frames = [
        {
            "frame_idx": 0,
            "timestamp_ms": 0,
            "gt_target_id": "subj",
            "occluded": False,
            "target_exited": False,
            "detections": [{"det_id": "subj", "bbox": [0.20, 0.30, 0.32, 0.70], "score": 0.88}],
        }
    ]
    for i in range(1, 13):
        frames.append(
            {
                "frame_idx": i,
                "timestamp_ms": i * 100,
                "gt_target_id": None,
                "occluded": False,
                "target_exited": True,
                "detections": [],
            }
        )
    return {"scenario": "synthetic_long_exit", "init_bbox": [0.20, 0.30, 0.32, 0.70], "frames": frames}


def _make_dual_cross_fixture() -> Dict[str, Any]:
    """Two people cross paths; subject moves right, distractor moves left with slightly higher score."""
    frames = []
    subj_xs = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    other_xs = [0.60, 0.50, 0.40, 0.30, 0.20, 0.10]
    for i, (sx, ox) in enumerate(zip(subj_xs, other_xs)):
        frames.append(
            {
                "frame_idx": i,
                "timestamp_ms": i * 100,
                "gt_target_id": "subj",
                "occluded": False,
                "detections": [
                    {"det_id": "subj", "bbox": [sx, 0.30, sx + 0.12, 0.70], "score": 0.80},
                    {"det_id": "other", "bbox": [ox, 0.30, ox + 0.12, 0.70], "score": 0.88},
                ],
            }
        )
    return {"scenario": "synthetic_dual_cross", "init_bbox": [0.10, 0.30, 0.22, 0.70], "frames": frames}


def main() -> int:
    cfg = load_config(ROOT / "xh1_focus_config.json")
    f1 = cfg["f1_offline_defaults"]

    # 1. Short occlusion: conservative reacquire should beat naive (0 occlusion false jumps, fast reacquire)
    seq_occ = _make_short_occlusion_fixture()
    r_naive = evaluate_sequence(NaiveTopScoreTracker(f1["low_score_threshold"]), seq_occ)
    r_simple = evaluate_sequence(SimpleHoldTracker(f1["high_score_threshold"], f1["min_iou_high"], f1["max_occlusion_hold_ms"]), seq_occ)
    r_cons = evaluate_sequence(
        ConservativeReacquireTracker(
            high_score_threshold=f1["high_score_threshold"],
            low_score_threshold=f1["low_score_threshold"],
            min_iou_high=f1["min_iou_high"],
            min_iou_low=f1["min_iou_low"],
            max_center_dist_norm=f1["max_center_dist_norm"],
            max_occlusion_hold_ms=f1["max_occlusion_hold_ms"],
            reacquire_min_confirm_frames=f1["reacquire_min_confirm_frames"],
            velocity_alpha=f1["velocity_alpha"],
        ),
        seq_occ,
    )
    assert r_naive["occlusion_false_emit_frames"] == 3
    assert r_cons["occlusion_false_emit_frames"] == 0
    assert r_cons["wrong_target_frames"] == 0
    assert r_cons["reacquire_frames"] == 0, f"expected immediate weak-gated reacquire, got {r_cons}"
    assert r_cons["tracking_hit_rate"] == 1.0
    assert r_simple["tracking_hit_rate"] < r_cons["tracking_hit_rate"]

    # 2. Long exit: must exit after max_occlusion_hold_ms (600ms -> <= 6 hold frames)
    seq_exit = _make_long_occlusion_exit_fixture()
    r_exit = evaluate_sequence(
        ConservativeReacquireTracker(max_occlusion_hold_ms=f1["max_occlusion_hold_ms"]),
        seq_exit,
    )
    assert r_exit["post_exit_false_hold_frames"] == 6, r_exit

    # 3. Dual cross: kinematic prediction keeps subj instead of jumping to higher-score other
    seq_cross = _make_dual_cross_fixture()
    r_cross_naive = evaluate_sequence(NaiveTopScoreTracker(), seq_cross)
    r_cross_cons = evaluate_sequence(ConservativeReacquireTracker(), seq_cross)
    assert r_cross_naive["wrong_target_frames"] > 0
    assert r_cross_cons["wrong_target_frames"] == 0

    print("[PASS] verify_f1_tracker.py: short_occlusion, long_exit, dual_cross all passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
