#!/usr/bin/env python3
"""CLI runner to compare F1 offline tracking strategies on labeled JSON sequences."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.f0_schema import load_config  # noqa: E402
from tools.f1_tracker import (  # noqa: E402
    ConservativeReacquireTracker,
    NaiveTopScoreTracker,
    SimpleHoldTracker,
    evaluate_sequence,
)


def build_trackers(cfg: Dict[str, Any]):
    f1 = cfg.get("f1_offline_defaults", {})
    return [
        NaiveTopScoreTracker(min_score=float(f1.get("low_score_threshold", 0.25))),
        SimpleHoldTracker(
            high_score_threshold=float(f1.get("high_score_threshold", 0.60)),
            min_iou=float(f1.get("min_iou_high", 0.25)),
            max_occlusion_hold_ms=float(f1.get("max_occlusion_hold_ms", 600.0)),
        ),
        ConservativeReacquireTracker(
            high_score_threshold=float(f1.get("high_score_threshold", 0.60)),
            low_score_threshold=float(f1.get("low_score_threshold", 0.25)),
            min_iou_high=float(f1.get("min_iou_high", 0.25)),
            min_iou_low=float(f1.get("min_iou_low", 0.15)),
            max_center_dist_norm=float(f1.get("max_center_dist_norm", 1.6)),
            max_occlusion_hold_ms=float(f1.get("max_occlusion_hold_ms", 600.0)),
            reacquire_min_confirm_frames=int(f1.get("reacquire_min_confirm_frames", 1)),
            velocity_alpha=float(f1.get("velocity_alpha", 0.5)),
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="X-H1 Focus F1 离线追踪策略对比评测")
    parser.add_argument("sequence_json", help="标注离线序列 JSON 路径")
    parser.add_argument("--config", default=str(ROOT / "xh1_focus_config.json"))
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    seq = json.loads(Path(args.sequence_json).read_text(encoding="utf-8"))
    results: List[Dict[str, Any]] = [evaluate_sequence(t, seq) for t in build_trackers(cfg)]

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    print(f"# F1 离线追踪对比（场景：{seq.get('scenario', 'unnamed')}）")
    print("注：以下仅为离线检测/跟踪指标，不代表相机真机合焦效果。\n")
    print("| 策略 | 检测召回 | 跟踪命中率 | 漏跟帧 | 误换目标帧 | 遮挡误发令 | 出画误保持 | 重获帧 / ms |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        dr = f"{r['detection_recall'] * 100:.1f}%" if r["detection_recall"] is not None else "-"
        tr = f"{r['tracking_hit_rate'] * 100:.1f}%" if r["tracking_hit_rate"] is not None else "-"
        rq = f"{r['reacquire_frames']} / {r['reacquire_ms']:.0f}ms" if r["reacquire_ms"] is not None else "-"
        print(
            f"| {r['tracker']} | {dr} | {tr} | {r['missed_track_frames']} "
            f"| {r['wrong_target_frames']} | {r['occlusion_false_emit_frames']} "
            f"| {r['post_exit_false_hold_frames']} | {rq} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
