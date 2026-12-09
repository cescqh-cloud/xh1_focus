#!/usr/bin/env python3
"""F1 offline tracking comparison prototypes aligned with docs/RESEARCH.md.

Implements three policies over the exact same frame-by-frame detection stream:
1. NaiveTopScoreTracker: picks highest-score candidate each frame.
2. SimpleHoldTracker: matches active target by IoU, holds state briefly when lost.
3. ConservativeReacquireTracker: ByteTrack-style strong/weak gating + OC-SORT-style
   observation-centric reacquire + strict finite hold window (never emits predicted
   box as a real detection or AF command).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

BBox = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class Detection:
    bbox: BBox
    score: float
    det_id: str = ""
    cls: str = "person"


@dataclass(frozen=True)
class FrameResult:
    frame_idx: int
    timestamp_ms: float
    state: str  # "TRACKING" | "LOST_HOLDING" | "EXITED"
    selected_det_id: Optional[str]
    selected_bbox: Optional[BBox]  # Real observed bbox only; None when lost
    selected_score: Optional[float]
    is_real_observation: bool


def bbox_iou(a: BBox, b: BBox) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def bbox_center(b: BBox) -> Tuple[float, float]:
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def bbox_diag(b: BBox) -> float:
    return math.hypot(max(1e-6, b[2] - b[0]), max(1e-6, b[3] - b[1]))


def shift_bbox(b: BBox, dx: float, dy: float) -> BBox:
    return (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)


def center_distance_norm(a: BBox, b: BBox) -> float:
    ax, ay = bbox_center(a)
    bx, by = bbox_center(b)
    scale = max(bbox_diag(a), bbox_diag(b), 1e-6)
    return math.hypot(ax - bx, ay - by) / scale


class BaseTracker:
    name: str = "base"

    def reset(self, init_bbox: BBox, init_timestamp_ms: float) -> None:
        raise NotImplementedError

    def step(self, frame_idx: int, timestamp_ms: float, detections: List[Detection]) -> FrameResult:
        raise NotImplementedError


class NaiveTopScoreTracker(BaseTracker):
    """Baseline 0: pick highest-score detection above low threshold every frame."""

    name = "naive_top_score"

    def __init__(self, min_score: float = 0.25) -> None:
        self.min_score = min_score

    def reset(self, init_bbox: BBox, init_timestamp_ms: float) -> None:
        pass

    def step(self, frame_idx: int, timestamp_ms: float, detections: List[Detection]) -> FrameResult:
        valid = [d for d in detections if d.score >= self.min_score]
        if not valid:
            return FrameResult(frame_idx, timestamp_ms, "EXITED", None, None, None, False)
        best = max(valid, key=lambda d: d.score)
        return FrameResult(frame_idx, timestamp_ms, "TRACKING", best.det_id, best.bbox, best.score, True)


class SimpleHoldTracker(BaseTracker):
    """Baseline 1: IoU match against last observed box; hold briefly on loss."""

    name = "simple_hold"

    def __init__(
        self,
        high_score_threshold: float = 0.60,
        min_iou: float = 0.25,
        max_occlusion_hold_ms: float = 600.0,
    ) -> None:
        self.high_score_threshold = high_score_threshold
        self.min_iou = min_iou
        self.max_occlusion_hold_ms = max_occlusion_hold_ms
        self.last_bbox: Optional[BBox] = None
        self.last_seen_ms: float = 0.0
        self.exited: bool = False

    def reset(self, init_bbox: BBox, init_timestamp_ms: float) -> None:
        self.last_bbox = init_bbox
        self.last_seen_ms = init_timestamp_ms
        self.exited = False

    def step(self, frame_idx: int, timestamp_ms: float, detections: List[Detection]) -> FrameResult:
        if self.exited or self.last_bbox is None:
            return FrameResult(frame_idx, timestamp_ms, "EXITED", None, None, None, False)

        strong = [d for d in detections if d.score >= self.high_score_threshold]
        best: Optional[Detection] = None
        best_iou = self.min_iou
        for d in strong:
            iou = bbox_iou(self.last_bbox, d.bbox)
            if iou >= best_iou:
                best_iou = iou
                best = d

        if best is not None:
            self.last_bbox = best.bbox
            self.last_seen_ms = timestamp_ms
            return FrameResult(frame_idx, timestamp_ms, "TRACKING", best.det_id, best.bbox, best.score, True)

        if timestamp_ms - self.last_seen_ms <= self.max_occlusion_hold_ms:
            return FrameResult(frame_idx, timestamp_ms, "LOST_HOLDING", None, None, None, False)

        self.exited = True
        return FrameResult(frame_idx, timestamp_ms, "EXITED", None, None, None, False)


class ConservativeReacquireTracker(BaseTracker):
    """F1 candidate: strong-first, motion-gated weak reacquire, strict finite hold window.

    Follows docs/RESEARCH.md:
    - Strong candidates matched first.
    - Weak candidates only accepted when spatially and kinematically consistent.
    - Missing candidate -> mark LOST_HOLDING immediately (never emit predicted bbox).
    - Exceeding max_occlusion_hold_ms -> EXITED (no indefinite false hold).
    - Reacquire resets state directly to new reliable observation (no long-term drift).
    """

    name = "conservative_reacquire"

    def __init__(
        self,
        high_score_threshold: float = 0.60,
        low_score_threshold: float = 0.25,
        min_iou_high: float = 0.25,
        min_iou_low: float = 0.15,
        max_center_dist_norm: float = 0.55,
        min_area_ratio: float = 0.55,
        max_occlusion_hold_ms: float = 600.0,
        reacquire_min_confirm_frames: int = 1,
        velocity_alpha: float = 0.5,
    ) -> None:
        self.high_score_threshold = high_score_threshold
        self.low_score_threshold = low_score_threshold
        self.min_iou_high = min_iou_high
        self.min_iou_low = min_iou_low
        self.max_center_dist_norm = max_center_dist_norm
        self.min_area_ratio = min_area_ratio
        self.max_occlusion_hold_ms = max_occlusion_hold_ms
        self.reacquire_min_confirm_frames = max(1, int(reacquire_min_confirm_frames))
        self.velocity_alpha = velocity_alpha

        self.last_bbox: Optional[BBox] = None
        self.last_seen_ms: float = 0.0
        self.vx_per_ms: float = 0.0
        self.vy_per_ms: float = 0.0
        self.was_lost: bool = False
        self.pending_confirm: int = 0
        self.exited: bool = False

    def reset(self, init_bbox: BBox, init_timestamp_ms: float) -> None:
        self.last_bbox = init_bbox
        self.last_seen_ms = init_timestamp_ms
        self.vx_per_ms = 0.0
        self.vy_per_ms = 0.0
        self.was_lost = False
        self.pending_confirm = 0
        self.exited = False

    def _predict_bbox(self, timestamp_ms: float) -> BBox:
        assert self.last_bbox is not None
        dt = max(0.0, min(timestamp_ms - self.last_seen_ms, self.max_occlusion_hold_ms))
        return shift_bbox(self.last_bbox, self.vx_per_ms * dt, self.vy_per_ms * dt)

    def _match(self, pred_bbox: BBox, candidates: List[Detection], min_iou: float, max_dist: float) -> Optional[Detection]:
        best: Optional[Detection] = None
        best_cost = float("inf")
        area_p = max(1e-6, (pred_bbox[2] - pred_bbox[0]) * (pred_bbox[3] - pred_bbox[1]))
        for d in candidates:
            area_d = max(1e-6, (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
            area_ratio = min(area_p, area_d) / max(area_p, area_d)
            if area_ratio < self.min_area_ratio:
                continue
            iou = bbox_iou(pred_bbox, d.bbox)
            dist = center_distance_norm(pred_bbox, d.bbox)
            if iou >= min_iou or dist <= max_dist:
                # Prefer high IoU, small center distance, and higher score
                cost = (1.0 - iou) + 0.5 * dist - 0.1 * d.score
                if cost < best_cost:
                    best_cost = cost
                    best = d
        return best

    def _update_velocity(self, new_bbox: BBox, timestamp_ms: float) -> None:
        assert self.last_bbox is not None
        dt = timestamp_ms - self.last_seen_ms
        if dt <= 0.0:
            return
        ox, oy = bbox_center(self.last_bbox)
        nx, ny = bbox_center(new_bbox)
        inst_vx = (nx - ox) / dt
        inst_vy = (ny - oy) / dt
        a = self.velocity_alpha
        self.vx_per_ms = a * inst_vx + (1.0 - a) * self.vx_per_ms
        self.vy_per_ms = a * inst_vy + (1.0 - a) * self.vy_per_ms

    def step(self, frame_idx: int, timestamp_ms: float, detections: List[Detection]) -> FrameResult:
        if self.exited or self.last_bbox is None:
            return FrameResult(frame_idx, timestamp_ms, "EXITED", None, None, None, False)

        elapsed_ms = timestamp_ms - self.last_seen_ms
        if self.was_lost and elapsed_ms > self.max_occlusion_hold_ms:
            self.exited = True
            return FrameResult(frame_idx, timestamp_ms, "EXITED", None, None, None, False)

        pred_bbox = self._predict_bbox(timestamp_ms)
        strong = [d for d in detections if d.score >= self.high_score_threshold]
        weak = [d for d in detections if self.low_score_threshold <= d.score < self.high_score_threshold]

        # Tighter spatial gate when actively tracking; slightly wider when reacquiring after short occlusion
        dist_gate = self.max_center_dist_norm if self.was_lost else min(1.0, self.max_center_dist_norm)
        matched = self._match(pred_bbox, strong, self.min_iou_high, dist_gate)
        if matched is None:
            # Weak candidates require stricter spatial agreement to avoid jumping to background distractors
            matched = self._match(pred_bbox, weak, self.min_iou_low, dist_gate * 0.75)

        if matched is not None:
            if self.was_lost and self.reacquire_min_confirm_frames > 1:
                self.pending_confirm += 1
                if self.pending_confirm < self.reacquire_min_confirm_frames:
                    # Wait for confirmation frame before declaring full reacquire
                    self._update_velocity(matched.bbox, timestamp_ms)
                    self.last_bbox = matched.bbox
                    self.last_seen_ms = timestamp_ms
                    return FrameResult(frame_idx, timestamp_ms, "LOST_HOLDING", None, None, None, False)
            self._update_velocity(matched.bbox, timestamp_ms)
            self.last_bbox = matched.bbox
            self.last_seen_ms = timestamp_ms
            self.was_lost = False
            self.pending_confirm = 0
            return FrameResult(frame_idx, timestamp_ms, "TRACKING", matched.det_id, matched.bbox, matched.score, True)

        # Missing candidate: mark LOST_HOLDING immediately without faking an observation
        self.was_lost = True
        self.pending_confirm = 0
        if elapsed_ms <= self.max_occlusion_hold_ms:
            return FrameResult(frame_idx, timestamp_ms, "LOST_HOLDING", None, None, None, False)

        self.exited = True
        return FrameResult(frame_idx, timestamp_ms, "EXITED", None, None, None, False)


def evaluate_sequence(tracker: BaseTracker, sequence: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a tracker on a labeled offline sequence (separating detection vs tracking)."""
    frames = sequence["frames"]
    init_bbox = tuple(sequence["init_bbox"])
    init_ts = float(frames[0]["timestamp_ms"])
    tracker.reset(init_bbox, init_ts)

    visible_frames = 0
    detected_gt_frames = 0
    correct_track_frames = 0
    missed_track_frames = 0
    wrong_target_frames = 0
    occlusion_false_emit_frames = 0
    post_exit_false_hold_frames = 0

    in_occlusion = False
    reappear_ts: Optional[float] = None
    reappear_idx: Optional[int] = None
    reacquire_ms: Optional[float] = None
    reacquire_frames: Optional[int] = None

    for f in frames:
        idx = int(f["frame_idx"])
        ts = float(f["timestamp_ms"])
        gt_id = f.get("gt_target_id")
        occluded = bool(f.get("occluded", False))
        exited_scene = bool(f.get("target_exited", False))
        dets = [
            Detection(
                bbox=tuple(d["bbox"]),
                score=float(d["score"]),
                det_id=str(d["det_id"]),
                cls=str(d.get("cls", "person")),
            )
            for d in f.get("detections", [])
        ]

        res = tracker.step(idx, ts, dets)

        # Detection layer: did detector even see GT?
        gt_present_in_dets = any(d.det_id == gt_id for d in dets) if gt_id else False
        if not occluded and not exited_scene and gt_id:
            visible_frames += 1
            if gt_present_in_dets:
                detected_gt_frames += 1

            if in_occlusion and reappear_ts is None:
                reappear_ts = ts
                reappear_idx = idx
                in_occlusion = False

            if res.is_real_observation and res.selected_det_id == gt_id:
                correct_track_frames += 1
                if reappear_ts is not None and reacquire_ms is None:
                    reacquire_ms = ts - reappear_ts
                    reacquire_frames = idx - (reappear_idx or idx)
            elif res.is_real_observation and res.selected_det_id != gt_id:
                wrong_target_frames += 1
            else:
                missed_track_frames += 1
        elif occluded:
            in_occlusion = True
            if res.is_real_observation and res.selected_det_id != gt_id:
                wrong_target_frames += 1
                occlusion_false_emit_frames += 1
        elif exited_scene:
            if res.state == "LOST_HOLDING":
                post_exit_false_hold_frames += 1
            elif res.is_real_observation:
                wrong_target_frames += 1

    return {
        "tracker": tracker.name,
        "scenario": sequence.get("scenario", "unnamed"),
        "visible_frames": visible_frames,
        "detection_recall": round(detected_gt_frames / visible_frames, 4) if visible_frames else None,
        "tracking_hit_rate": round(correct_track_frames / visible_frames, 4) if visible_frames else None,
        "missed_track_frames": missed_track_frames,
        "wrong_target_frames": wrong_target_frames,
        "occlusion_false_emit_frames": occlusion_false_emit_frames,
        "post_exit_false_hold_frames": post_exit_false_hold_frames,
        "reacquire_frames": reacquire_frames,
        "reacquire_ms": reacquire_ms,
    }
