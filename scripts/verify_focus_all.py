#!/usr/bin/env python3
"""Unified offline verification entry point for xh1_focus (F0 + F1)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.f0_schema import load_config, read_trials_csv, validate_trials  # noqa: E402


def verify_config_roundtrip() -> None:
    cfg_path = ROOT / "xh1_focus_config.json"
    cfg = load_config(cfg_path)
    assert json.loads(json.dumps(cfg, ensure_ascii=False)) == cfg
    assert cfg["constraints"]["modify_firmware"] is False
    assert cfg["constraints"]["fabricate_baseline_data"] is False
    print("[PASS] xh1_focus_config.json roundtrip & safety constraints")


def verify_data_csv() -> None:
    csv_path = ROOT / "data" / "f0_baseline_trials.csv"
    cfg = load_config(ROOT / "xh1_focus_config.json")
    headers, rows = read_trials_csv(csv_path)
    issues = validate_trials(headers, rows, config=cfg)
    errors = [i for i in issues if i.severity == "error"]
    assert not errors, f"data/f0_baseline_trials.csv 存在错误: {errors}"
    print(f"[PASS] data/f0_baseline_trials.csv valid ({len(rows)} real trials recorded)")


def main() -> int:
    verify_config_roundtrip()
    verify_data_csv()
    for script in ("verify_f0_protocol.py", "verify_f1_tracker.py"):
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=False)
        if res.returncode != 0:
            return res.returncode
    print("[PASS] verify_focus_all.py: all F0 + F1 checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
