#!/usr/bin/env python3
"""Offline verification suite for X-H1 Focus F0 schema, validation, and metrics.

Uses ephemeral temporary fixtures only; never writes synthetic data into data/.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.f0_schema import (  # noqa: E402
    ALL_FIELDS,
    CORE_FIELDS,
    append_trial_row,
    format_summary_markdown,
    load_config,
    read_trials_csv,
    summarize_trials,
    validate_trials,
    write_empty_template,
)


def test_core_schema_matches_af_baseline() -> None:
    expected = (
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
    assert CORE_FIELDS == expected, f"核心字段不匹配: {CORE_FIELDS}"
    assert ALL_FIELDS[: len(CORE_FIELDS)] == CORE_FIELDS


def test_empty_template_roundtrip() -> None:
    config = load_config(ROOT / "xh1_focus_config.json")
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "empty.csv"
        write_empty_template(csv_path, include_extended=True)
        headers, rows = read_trials_csv(csv_path)
        assert headers == list(ALL_FIELDS)
        assert rows == []
        issues = validate_trials(headers, rows, config=config)
        assert issues == []
        summary = summarize_trials(rows, config=config)
        assert summary["total_trials"] == 0
        md = format_summary_markdown(summary)
        assert "total_trials = 0" in md


def test_validation_catches_invalid_rows() -> None:
    config = load_config(ROOT / "xh1_focus_config.json")
    headers = list(ALL_FIELDS)
    bad_rows = [
        {
            "trial_id": "T01",
            "firmware": "2.15",
            "build_sha256": "",
            "lens": "XF35mmF1.4",
            "lens_fw": "1.13",
            "af_mode": "AF-C Wide/Tracking",
            "af_preset": "default",
            "scene": "short_occlusion",
            "frame_count": "20",
            "scorable_frames": "25",  # > frame_count
            "sharp_frames": "26",     # > scorable_frames
            "background_switches": "0",
            "reacquire_frames": "abc",  # invalid
            "notes": "",
        },
        {
            "trial_id": "T01",  # duplicate
            "firmware": "2.15",
            "build_sha256": "",
            "lens": "XF35mmF1.4",
            "lens_fw": "1.13",
            "af_mode": "AF-C Wide/Tracking",
            "af_preset": "default",
            "scene": "short_occlusion",
            "frame_count": "20",
            "scorable_frames": "18",
            "sharp_frames": "15",
            "background_switches": "1",
            "reacquire_frames": "NR",
            "notes": "",
        },
    ]
    issues = validate_trials(headers, bad_rows, config=config)
    error_fields = {i.field for i in issues if i.severity == "error"}
    assert "scorable_frames" in error_fields
    assert "sharp_frames" in error_fields
    assert "reacquire_frames" in error_fields
    assert "trial_id" in error_fields


def test_nr_and_box_vs_focal_aggregation() -> None:
    config = load_config(ROOT / "xh1_focus_config.json")
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "trials.csv"
        write_empty_template(csv_path, include_extended=True)
        fixtures = [
            {
                "trial_id": "FIX-01",
                "firmware": "2.15",
                "build_sha256": "",
                "lens": "XF56mmF1.2",
                "lens_fw": "1.00",
                "af_mode": "AF-C Wide/Tracking",
                "af_preset": "ignore_obstacles",
                "scene": "short_occlusion",
                "frame_count": "30",
                "scorable_frames": "20",
                "sharp_frames": "16",
                "background_switches": "0",
                "reacquire_frames": "3",
                "notes": "synthetic test fixture only",
                "box_switches": "1",
                "sample_interval_ms": "125",
            },
            {
                "trial_id": "FIX-02",
                "firmware": "2.15",
                "build_sha256": "",
                "lens": "XF56mmF1.2",
                "lens_fw": "1.00",
                "af_mode": "AF-C Wide/Tracking",
                "af_preset": "ignore_obstacles",
                "scene": "short_occlusion",
                "frame_count": "30",
                "scorable_frames": "20",
                "sharp_frames": "10",
                "background_switches": "1",
                "reacquire_frames": "NR",
                "notes": "synthetic test fixture only",
                "box_switches": "2",
                "sample_interval_ms": "125",
            },
            {
                "trial_id": "FIX-03",
                "firmware": "2.15",
                "build_sha256": "",
                "lens": "XF56mmF1.2",
                "lens_fw": "1.00",
                "af_mode": "AF-C Wide/Tracking",
                "af_preset": "ignore_obstacles",
                "scene": "short_occlusion",
                "frame_count": "30",
                "scorable_frames": "20",
                "sharp_frames": "14",
                "background_switches": "0",
                "reacquire_frames": "5",
                "notes": "synthetic test fixture only",
                "box_switches": "0",
                "sample_interval_ms": "125",
            },
        ]
        for row in fixtures:
            append_trial_row(csv_path, row)

        headers, rows = read_trials_csv(csv_path)
        issues = validate_trials(headers, rows, config=config)
        assert not [i for i in issues if i.severity == "error"], issues

        summary = summarize_trials(rows, config=config)
        assert summary["total_trials"] == 3
        g = summary["groups"][0]
        assert g["readiness"] == "pilot_only"
        assert abs(g["hit_rate"] - (40 / 60)) < 1e-9
        assert g["bg_switch_trials"] == 1
        assert g["bg_switch_events"] == 1
        assert g["box_switch_trials"] == 2
        assert g["box_switch_events"] == 3
        assert g["nr_trials"] == 1
        assert g["median_reacquire_frames"] == 4.0
        assert g["median_reacquire_ms"] == 500.0


def main() -> int:
    test_core_schema_matches_af_baseline()
    test_empty_template_roundtrip()
    test_validation_catches_invalid_rows()
    test_nr_and_box_vs_focal_aggregation()
    print("[PASS] verify_f0_protocol.py: all 4 tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
