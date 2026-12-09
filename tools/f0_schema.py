#!/usr/bin/env python3
"""Schema, validation, and aggregation for X-H1 Focus F0 baseline trials.

Follows docs/AF_BASELINE.md verbatim for core fields and metrics.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

CORE_FIELDS: Tuple[str, ...] = (
    "trial_id",
    "firmware",
    "build_sha256",
    "lens",
    "lens_fw",
    "af_mode",
    "af_preset",
    "scene",
    "frame_count",
    "scorable_frames",
    "sharp_frames",
    "background_switches",
    "reacquire_frames",
    "notes",
)

EXTENDED_FIELDS: Tuple[str, ...] = (
    "box_switches",
    "unscorable_frames",
    "missed_frames",
    "sample_interval_ms",
    "reacquire_ms",
    "target_switch_ms",
    "false_hold_frames",
    "device_anomalies",
)

ALL_FIELDS: Tuple[str, ...] = CORE_FIELDS + EXTENDED_FIELDS

NR_TOKEN = "NR"


@dataclass
class ValidationIssue:
    row_number: int
    trial_id: str
    severity: str  # "error" | "warning"
    field: str
    message: str


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _parse_nonneg_int(value: str, field: str, required: bool = True) -> Tuple[Optional[int], Optional[str]]:
    text = (value or "").strip()
    if not text:
        if required:
            return None, f"{field} 不能为空"
        return None, None
    try:
        parsed = int(text)
    except ValueError:
        return None, f"{field} 必须为非负整数，当前值: {text!r}"
    if parsed < 0:
        return None, f"{field} 不能为负数，当前值: {parsed}"
    return parsed, None


def _parse_nonneg_float_or_nr(value: str, field: str, allow_nr: bool = False) -> Tuple[Optional[float], bool, Optional[str]]:
    text = (value or "").strip()
    if not text:
        return None, False, None
    if allow_nr and text.upper() == NR_TOKEN:
        return None, True, None
    try:
        parsed = float(text)
    except ValueError:
        suffix = f" 或 {NR_TOKEN}" if allow_nr else ""
        return None, False, f"{field} 必须为非负数字{suffix}，当前值: {text!r}"
    if parsed < 0 or math.isnan(parsed) or math.isinf(parsed):
        return None, False, f"{field} 必须为有限非负数，当前值: {text!r}"
    return parsed, False, None


def _parse_reacquire_frames(value: str) -> Tuple[Optional[int], bool, Optional[str]]:
    text = (value or "").strip()
    if not text:
        return None, False, None
    if text.upper() == NR_TOKEN:
        return None, True, None
    try:
        parsed = int(text)
    except ValueError:
        return None, False, f"reacquire_frames 必须为非负整数或 {NR_TOKEN}，当前值: {text!r}"
    if parsed < 0:
        return None, False, f"reacquire_frames 不能为负数，当前值: {parsed}"
    return parsed, False, None


def read_trials_csv(csv_path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return headers, rows


def write_empty_template(csv_path: Path, include_extended: bool = True) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ALL_FIELDS if include_extended else CORE_FIELDS
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()


def append_trial_row(csv_path: Path, row: Dict[str, Any]) -> None:
    if not csv_path.exists():
        write_empty_template(csv_path, include_extended=True)
    headers, _ = read_trials_csv(csv_path)
    if not headers:
        write_empty_template(csv_path, include_extended=True)
        headers = list(ALL_FIELDS)
    normalized = {col: ("" if row.get(col) is None else str(row.get(col))) for col in headers}
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writerow(normalized)


def validate_trials(
    headers: List[str],
    rows: List[Dict[str, str]],
    config: Optional[Dict[str, Any]] = None,
) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []

    missing_core = [col for col in CORE_FIELDS if col not in headers]
    if missing_core:
        issues.append(
            ValidationIssue(
                row_number=1,
                trial_id="",
                severity="error",
                field="header",
                message=f"缺少必需表头字段: {', '.join(missing_core)}",
            )
        )
        return issues

    protocol = (config or {}).get("f0_protocol", {})
    allowed_scenes = set(protocol.get("recommended_scenes", []))
    allowed_presets = set(protocol.get("recommended_af_presets", []))
    seen_ids = set()

    for idx, row in enumerate(rows, start=2):
        trial_id = (row.get("trial_id") or "").strip()
        if not trial_id:
            issues.append(ValidationIssue(idx, "", "error", "trial_id", "trial_id 不能为空"))
        elif trial_id in seen_ids:
            issues.append(ValidationIssue(idx, trial_id, "error", "trial_id", f"trial_id 重复: {trial_id}"))
        else:
            seen_ids.add(trial_id)

        for req_str in ("firmware", "lens", "af_mode", "af_preset", "scene"):
            if not (row.get(req_str) or "").strip():
                issues.append(ValidationIssue(idx, trial_id, "error", req_str, f"{req_str} 不能为空"))

        scene = (row.get("scene") or "").strip()
        if scene and allowed_scenes and scene not in allowed_scenes:
            issues.append(
                ValidationIssue(
                    idx,
                    trial_id,
                    "warning",
                    "scene",
                    f"scene={scene!r} 不在推荐枚举 {sorted(allowed_scenes)} 中",
                )
            )

        af_preset = (row.get("af_preset") or "").strip()
        if af_preset and allowed_presets and af_preset not in allowed_presets:
            issues.append(
                ValidationIssue(
                    idx,
                    trial_id,
                    "warning",
                    "af_preset",
                    f"af_preset={af_preset!r} 不在推荐枚举 {sorted(allowed_presets)} 中",
                )
            )

        frame_count, err = _parse_nonneg_int(row.get("frame_count", ""), "frame_count", required=True)
        if err:
            issues.append(ValidationIssue(idx, trial_id, "error", "frame_count", err))

        scorable_frames, err = _parse_nonneg_int(row.get("scorable_frames", ""), "scorable_frames", required=True)
        if err:
            issues.append(ValidationIssue(idx, trial_id, "error", "scorable_frames", err))

        sharp_frames, err = _parse_nonneg_int(row.get("sharp_frames", ""), "sharp_frames", required=True)
        if err:
            issues.append(ValidationIssue(idx, trial_id, "error", "sharp_frames", err))

        bg_switches, err = _parse_nonneg_int(row.get("background_switches", ""), "background_switches", required=True)
        if err:
            issues.append(ValidationIssue(idx, trial_id, "error", "background_switches", err))

        if frame_count is not None and scorable_frames is not None and scorable_frames > frame_count:
            issues.append(
                ValidationIssue(
                    idx,
                    trial_id,
                    "error",
                    "scorable_frames",
                    f"scorable_frames ({scorable_frames}) 不能大于 frame_count ({frame_count})",
                )
            )
        if scorable_frames is not None and sharp_frames is not None and sharp_frames > scorable_frames:
            issues.append(
                ValidationIssue(
                    idx,
                    trial_id,
                    "error",
                    "sharp_frames",
                    f"sharp_frames ({sharp_frames}) 不能大于 scorable_frames ({scorable_frames})",
                )
            )

        _, _, err = _parse_reacquire_frames(row.get("reacquire_frames", ""))
        if err:
            issues.append(ValidationIssue(idx, trial_id, "error", "reacquire_frames", err))

        for opt_int in ("box_switches", "unscorable_frames", "missed_frames", "false_hold_frames"):
            if opt_int in row:
                _, err = _parse_nonneg_int(row.get(opt_int, ""), opt_int, required=False)
                if err:
                    issues.append(ValidationIssue(idx, trial_id, "error", opt_int, err))

        for opt_float, allow_nr in (
            ("sample_interval_ms", False),
            ("reacquire_ms", True),
            ("target_switch_ms", True),
        ):
            if opt_float in row:
                _, _, err = _parse_nonneg_float_or_nr(row.get(opt_float, ""), opt_float, allow_nr=allow_nr)
                if err:
                    issues.append(ValidationIssue(idx, trial_id, "error", opt_float, err))

        if bg_switches is not None and bg_switches > 0 and frame_count == 0:
            issues.append(
                ValidationIssue(
                    idx,
                    trial_id,
                    "warning",
                    "background_switches",
                    "frame_count 为 0 但记录了 background_switches > 0",
                )
            )

    return issues


def _median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def summarize_trials(
    rows: List[Dict[str, str]],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    protocol = (config or {}).get("f0_protocol", {})
    pilot_min = int(protocol.get("pilot_trials_min", 3))
    formal_min = int(protocol.get("formal_trials_min", 10))

    groups: Dict[Tuple[str, str, str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (
            (row.get("firmware") or "").strip(),
            (row.get("lens") or "").strip(),
            (row.get("af_mode") or "").strip(),
            (row.get("af_preset") or "").strip(),
            (row.get("scene") or "").strip(),
        )
        groups[key].append(row)

    group_summaries: List[Dict[str, Any]] = []
    for key in sorted(groups.keys()):
        items = groups[key]
        total_frames = 0
        total_scorable = 0
        total_sharp = 0
        total_unscorable = 0
        total_missed = 0
        bg_switch_trials = 0
        bg_switch_events = 0
        box_switch_trials = 0
        box_switch_events = 0
        reacquire_frames_vals: List[float] = []
        reacquire_ms_vals: List[float] = []
        nr_trials = 0

        for item in items:
            fc, _ = _parse_nonneg_int(item.get("frame_count", ""), "frame_count", required=True)
            sc, _ = _parse_nonneg_int(item.get("scorable_frames", ""), "scorable_frames", required=True)
            sh, _ = _parse_nonneg_int(item.get("sharp_frames", ""), "sharp_frames", required=True)
            bg, _ = _parse_nonneg_int(item.get("background_switches", ""), "background_switches", required=True)
            bx, _ = _parse_nonneg_int(item.get("box_switches", ""), "box_switches", required=False)
            un, _ = _parse_nonneg_int(item.get("unscorable_frames", ""), "unscorable_frames", required=False)
            ms, _ = _parse_nonneg_int(item.get("missed_frames", ""), "missed_frames", required=False)

            total_frames += fc or 0
            total_scorable += sc or 0
            total_sharp += sh or 0
            total_unscorable += un or 0
            total_missed += ms or 0

            if (bg or 0) > 0:
                bg_switch_trials += 1
                bg_switch_events += bg or 0
            if (bx or 0) > 0:
                box_switch_trials += 1
                box_switch_events += bx or 0

            rf, is_nr_f, _ = _parse_reacquire_frames(item.get("reacquire_frames", ""))
            rm, is_nr_m, _ = _parse_nonneg_float_or_nr(item.get("reacquire_ms", ""), "reacquire_ms", allow_nr=True)
            interval_ms, _, _ = _parse_nonneg_float_or_nr(
                item.get("sample_interval_ms", ""), "sample_interval_ms", allow_nr=False
            )

            if is_nr_f or is_nr_m:
                nr_trials += 1
            else:
                if rf is not None:
                    reacquire_frames_vals.append(float(rf))
                if rm is not None:
                    reacquire_ms_vals.append(rm)
                elif rf is not None and interval_ms is not None:
                    reacquire_ms_vals.append(rf * interval_ms)

        trial_count = len(items)
        hit_rate = (total_sharp / total_scorable) if total_scorable > 0 else None
        if trial_count >= formal_min:
            readiness = "formal_ready"
        elif trial_count >= pilot_min:
            readiness = "pilot_only"
        else:
            readiness = "insufficient"

        group_summaries.append(
            {
                "firmware": key[0],
                "lens": key[1],
                "af_mode": key[2],
                "af_preset": key[3],
                "scene": key[4],
                "trials": trial_count,
                "readiness": readiness,
                "total_frames": total_frames,
                "scorable_frames": total_scorable,
                "sharp_frames": total_sharp,
                "unscorable_frames": total_unscorable,
                "missed_frames": total_missed,
                "hit_rate": hit_rate,
                "bg_switch_trials": bg_switch_trials,
                "bg_switch_events": bg_switch_events,
                "box_switch_trials": box_switch_trials,
                "box_switch_events": box_switch_events,
                "nr_trials": nr_trials,
                "median_reacquire_frames": _median(reacquire_frames_vals),
                "median_reacquire_ms": _median(reacquire_ms_vals),
            }
        )

    return {
        "total_trials": len(rows),
        "pilot_trials_min": pilot_min,
        "formal_trials_min": formal_min,
        "groups": group_summaries,
    }


def format_summary_markdown(summary: Dict[str, Any]) -> str:
    total_trials = summary["total_trials"]
    if total_trials == 0:
        return (
            "# X-H1 Focus F0 原厂基线汇总\n\n"
            "当前尚无真实实拍样次记录（`total_trials = 0`）。\n"
            "请按 `docs/AF_BASELINE.md` 完成实拍后，使用 `python3 f0_record.py add ...` 录入真实样次。\n"
        )

    lines = [
        "# X-H1 Focus F0 原厂基线汇总",
        "",
        f"- 总样次数：`{total_trials}`",
        f"- 样次达标阈值：试跑 `>= {summary['pilot_trials_min']}` 次 / 正式对照 `>= {summary['formal_trials_min']}` 次",
        "",
        "| 固件 | 镜头 | AF 模式 | 预设 | 场景 | 样次 | 状态 | 合焦率 (sharp/scorable) | 焦平面跳焦 (试次/次数) | 框跳转 (试次/次数) | 中位重获 (帧 / ms) | 未重获 (NR) |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in summary["groups"]:
        hit_str = f"{g['hit_rate'] * 100:.1f}% ({g['sharp_frames']}/{g['scorable_frames']})" if g["hit_rate"] is not None else "N/A"
        rf_str = f"{g['median_reacquire_frames']:.1f}" if g["median_reacquire_frames"] is not None else "-"
        rm_str = f"{g['median_reacquire_ms']:.0f}ms" if g["median_reacquire_ms"] is not None else "-"
        lines.append(
            f"| {g['firmware']} | {g['lens']} | {g['af_mode']} | {g['af_preset']} | {g['scene']} "
            f"| {g['trials']} | {g['readiness']} | {hit_str} "
            f"| {g['bg_switch_trials']}/{g['bg_switch_events']} "
            f"| {g['box_switch_trials']}/{g['box_switch_events']} "
            f"| {rf_str} / {rm_str} | {g['nr_trials']} |"
        )
    lines.append("")
    return "\n".join(lines)
