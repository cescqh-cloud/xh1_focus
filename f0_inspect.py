#!/usr/bin/env python3
"""Inspect a folder of local X-H1 test photos for EXIF/MakerNote & focus-plane sharpness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.focus_plane import analyze_sequence_focus_planes, parse_roi  # noqa: E402
from tools.fuji_exif import read_image_exif  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="检查本地 X-H1 实拍序列的 EXIF 与主/背焦平面清晰度")
    parser.add_argument("input_dir", help="包含连拍照片的目录（或单张图片）")
    parser.add_argument("--glob", default="*.jpg", help="文件名匹配模式（默认 *.jpg，大小写不敏感）")
    parser.add_argument(
        "--subject-roi",
        default="0.45,0.45,0.85,0.85",
        help="主体区域归一化坐标 x1,y1,x2,y2（默认 0.45,0.45,0.85,0.85）",
    )
    parser.add_argument(
        "--background-roi",
        default="0.20,0.02,0.62,0.32",
        help="背景区域归一化坐标 x1,y1,x2,y2（默认 0.20,0.02,0.62,0.32）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args()

    target = Path(args.input_dir)
    if target.is_file():
        files = [target]
    else:
        suffix = Path(args.glob).suffix.lower()
        files = sorted(
            [p for p in target.iterdir() if p.is_file() and (not suffix or p.suffix.lower() == suffix)]
        )

    if not files:
        print(f"[ERROR] 未找到匹配图片: {target}", file=sys.stderr)
        return 1

    subj_roi = parse_roi(args.subject_roi)
    bg_roi = parse_roi(args.background_roi)

    exif_rows = [read_image_exif(p) for p in files]
    sharp_rows = analyze_sequence_focus_planes(files, subj_roi, bg_roi)

    if args.json:
        print(json.dumps({"exif": exif_rows, "focus_plane": sharp_rows}, ensure_ascii=False, indent=2))
        return 0

    has_any_exif = any(r["has_exif"] for r in exif_rows)
    print(f"扫描目录：{target}（共 {len(files)} 张，EXIF 完整={has_any_exif}）")
    if not has_any_exif:
        print("提示：当前图片未含 EXIF（常见于聊天/压缩传输后的副本）；本地原始 DSCF*.JPG 可自动解析机身固件与富士 MakerNote 对焦字段。")
    print("")
    print("| 文件 | 分辨率 | 主体 LapVar | 主体 Tenengrad | 背景 LapVar | 背景 Tenengrad | 主/背清晰度比 |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for ex, sh in zip(exif_rows, sharp_rows):
        res = f"{ex['width']}x{ex['height']}"
        print(
            f"| {sh['file']} | {res} | {sh['subject_lap_var']:.1f} | {sh['subject_tenengrad']:.1f} "
            f"| {sh['background_lap_var']:.1f} | {sh['background_tenengrad']:.1f} | {sh['subj_to_bg_ratio']:.3f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
