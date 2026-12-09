#!/usr/bin/env python3
"""CLI tool to initialize, record, validate, and summarize X-H1 Focus F0 trials."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.f0_schema import (  # noqa: E402
    append_trial_row,
    format_summary_markdown,
    load_config,
    read_trials_csv,
    summarize_trials,
    validate_trials,
    write_empty_template,
)

DEFAULT_CSV = ROOT / "data" / "f0_baseline_trials.csv"
DEFAULT_CONFIG = ROOT / "xh1_focus_config.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_init(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    if csv_path.exists() and not args.force:
        print(f"记录表已存在：{csv_path}（如需重置空表请加 --force）")
        return 0
    write_empty_template(csv_path, include_extended=not args.core_only)
    print(f"已创建空 F0 基线记录表（0 条数据）：{csv_path}")
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    config = load_config(Path(args.config)) if Path(args.config).exists() else {}

    build_sha = args.build_sha256 or ""
    if args.build_file:
        build_sha = _sha256_file(Path(args.build_file))

    row = {
        "trial_id": args.trial_id,
        "firmware": args.firmware,
        "build_sha256": build_sha,
        "lens": args.lens,
        "lens_fw": args.lens_fw or "",
        "af_mode": args.af_mode,
        "af_preset": args.af_preset,
        "scene": args.scene,
        "frame_count": str(args.frame_count),
        "scorable_frames": str(args.scorable_frames),
        "sharp_frames": str(args.sharp_frames),
        "background_switches": str(args.background_switches),
        "reacquire_frames": args.reacquire_frames or "",
        "notes": args.notes or "",
        "box_switches": "" if args.box_switches is None else str(args.box_switches),
        "unscorable_frames": "" if args.unscorable_frames is None else str(args.unscorable_frames),
        "missed_frames": "" if args.missed_frames is None else str(args.missed_frames),
        "sample_interval_ms": "" if args.sample_interval_ms is None else str(args.sample_interval_ms),
        "reacquire_ms": args.reacquire_ms or "",
        "target_switch_ms": args.target_switch_ms or "",
        "false_hold_frames": "" if args.false_hold_frames is None else str(args.false_hold_frames),
        "device_anomalies": args.device_anomalies or "",
    }

    if csv_path.exists():
        headers, existing_rows = read_trials_csv(csv_path)
    else:
        write_empty_template(csv_path, include_extended=True)
        headers, existing_rows = read_trials_csv(csv_path)

    issues = validate_trials(headers, existing_rows + [row], config=config)
    errors = [item for item in issues if item.severity == "error"]
    if errors:
        for err in errors:
            print(f"[ERROR] row {err.row_number} ({err.field}): {err.message}", file=sys.stderr)
        return 1

    append_trial_row(csv_path, row)
    warnings = [item for item in issues if item.severity == "warning"]
    for warn in warnings:
        print(f"[WARN] row {warn.row_number} ({warn.field}): {warn.message}")
    print(f"已追加样次 {args.trial_id} -> {csv_path}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"[ERROR] 找不到记录表：{csv_path}", file=sys.stderr)
        return 1
    config = load_config(Path(args.config)) if Path(args.config).exists() else {}
    headers, rows = read_trials_csv(csv_path)
    issues = validate_trials(headers, rows, config=config)
    errors = [item for item in issues if item.severity == "error"]
    warnings = [item for item in issues if item.severity == "warning"]

    for item in issues:
        prefix = "[ERROR]" if item.severity == "error" else "[WARN]"
        print(f"{prefix} row {item.row_number} trial={item.trial_id or '-'} field={item.field}: {item.message}")

    print(f"校验完成：共 {len(rows)} 条样次，{len(errors)} 个错误，{len(warnings)} 条警告。")
    return 1 if errors else 0


def cmd_summarize(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"[ERROR] 找不到记录表：{csv_path}", file=sys.stderr)
        return 1
    config = load_config(Path(args.config)) if Path(args.config).exists() else {}
    headers, rows = read_trials_csv(csv_path)
    issues = validate_trials(headers, rows, config=config)
    errors = [item for item in issues if item.severity == "error"]
    if errors:
        for err in errors:
            print(f"[ERROR] row {err.row_number} ({err.field}): {err.message}", file=sys.stderr)
        return 1

    summary = summarize_trials(rows, config=config)
    if args.format == "json":
        output = json.dumps(summary, ensure_ascii=False, indent=2)
    else:
        output = format_summary_markdown(summary)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8")
        print(f"已写入汇总报告：{out_path}")
    else:
        print(output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="X-H1 Focus F0 原厂基线记录与汇总工具")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="F0 样次记录 CSV 路径")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="项目配置 JSON 路径")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="初始化空 F0 样次记录表")
    p_init.add_argument("--core-only", action="store_true", help="仅包含 docs/AF_BASELINE.md 的 14 个核心字段")
    p_init.add_argument("--force", action="store_true", help="覆盖已有记录表")
    p_init.set_defaults(func=cmd_init)

    p_add = sub.add_parser("add", help="录入一条真实实拍样次")
    p_add.add_argument("--trial-id", required=True)
    p_add.add_argument("--firmware", default="2.15")
    p_add.add_argument("--build-sha256", default="")
    p_add.add_argument("--build-file", default="", help="可选：自动计算构建文件 SHA-256")
    p_add.add_argument("--lens", required=True)
    p_add.add_argument("--lens-fw", default="")
    p_add.add_argument("--af-mode", required=True)
    p_add.add_argument("--af-preset", required=True)
    p_add.add_argument("--scene", required=True)
    p_add.add_argument("--frame-count", type=int, required=True)
    p_add.add_argument("--scorable-frames", type=int, required=True)
    p_add.add_argument("--sharp-frames", type=int, required=True)
    p_add.add_argument("--background-switches", type=int, required=True)
    p_add.add_argument("--reacquire-frames", default="")
    p_add.add_argument("--notes", default="")
    p_add.add_argument("--box-switches", type=int, default=None)
    p_add.add_argument("--unscorable-frames", type=int, default=None)
    p_add.add_argument("--missed-frames", type=int, default=None)
    p_add.add_argument("--sample-interval-ms", type=float, default=None)
    p_add.add_argument("--reacquire-ms", default="")
    p_add.add_argument("--target-switch-ms", default="")
    p_add.add_argument("--false-hold-frames", type=int, default=None)
    p_add.add_argument("--device-anomalies", default="")
    p_add.set_defaults(func=cmd_add)

    p_val = sub.add_parser("validate", help="校验 F0 样次记录表")
    p_val.set_defaults(func=cmd_validate)

    p_sum = sub.add_parser("summarize", help="按分组口径汇总 F0 基线数据")
    p_sum.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_sum.add_argument("--out", default="", help="可选：输出汇总文件路径")
    p_sum.set_defaults(func=cmd_summarize)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
