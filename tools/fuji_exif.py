#!/usr/bin/env python3
"""Lightweight Fujifilm EXIF & MakerNote reader for local X-H1 test photos.

Gracefully handles images whose EXIF has been stripped (e.g. chat uploads).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore

FUJI_MAKERN_TAGS = {
    0x0000: "fuji_version",
    0x1001: "sharpness",
    0x1021: "focus_mode",
    0x1022: "af_mode",
    0x1023: "focus_pixel",
    0x102B: "priority_settings",
    0x102D: "focus_settings",
    0x102E: "afc_settings",
    0x1100: "auto_bracketing",
    0x1101: "sequence_number",
    0x1301: "focus_warning",
    0x1401: "film_mode",
    0x1422: "image_stabilization",
    0x4100: "faces_detected",
    0x4103: "face_positions",
}

FOCUS_MODE_MAP = {0: "Auto", 1: "Manual", 65535: "Movie"}
AF_MODE_MAP = {0: "No", 1: "Single Point", 256: "Zone", 512: "Wide/Tracking"}


def parse_fujifilm_makernote(data: bytes) -> Dict[str, Any]:
    if not data or not data.startswith(b"FUJIFILM") or len(data) < 12:
        return {}
    offset = struct.unpack_from("<I", data, 8)[0]
    if offset + 2 > len(data):
        return {}
    num_entries = struct.unpack_from("<H", data, offset)[0]
    pos = offset + 2
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
    result: Dict[str, Any] = {}
    for _ in range(num_entries):
        if pos + 12 > len(data):
            break
        tag, typ, count, val_off = struct.unpack_from("<HHII", data, pos)
        pos += 12
        if tag not in FUJI_MAKERN_TAGS:
            continue
        sz = type_sizes.get(typ, 1) * count
        if sz <= 4:
            raw = struct.pack("<I", val_off)[:sz]
        elif val_off + sz <= len(data):
            raw = data[val_off : val_off + sz]
        else:
            continue
        val: Any
        if typ == 2:
            val = raw.rstrip(b"\x00").decode("ascii", errors="replace")
        elif typ == 3 and count == 1 and len(raw) >= 2:
            val = struct.unpack_from("<H", raw, 0)[0]
        elif typ == 3 and count > 1 and len(raw) >= 2 * count:
            val = list(struct.unpack_from(f"<{count}H", raw, 0))
        elif typ == 4 and count == 1 and len(raw) >= 4:
            val = struct.unpack_from("<I", raw, 0)[0]
        elif typ == 4 and count > 1 and len(raw) >= 4 * count:
            val = list(struct.unpack_from(f"<{count}I", raw, 0))
        else:
            val = raw.hex()
        name = FUJI_MAKERN_TAGS[tag]
        if name == "focus_mode" and isinstance(val, int):
            val = FOCUS_MODE_MAP.get(val, str(val))
        elif name == "af_mode" and isinstance(val, int):
            val = AF_MODE_MAP.get(val, str(val))
        result[name] = val
    return result


def _fmt_ratio(val: Any) -> str:
    if val is None:
        return ""
    try:
        f = float(val)
        return f"{f:.4g}"
    except Exception:
        return str(val)


def read_image_exif(image_path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "file": image_path.name,
        "width": None,
        "height": None,
        "has_exif": False,
        "make": "",
        "model": "",
        "firmware_software": "",
        "lens_model": "",
        "datetime_original": "",
        "focal_length_mm": "",
        "f_number": "",
        "exposure_time_s": "",
        "iso": "",
        "makernote": {},
    }
    if Image is None:
        return info
    with Image.open(image_path) as im:
        info["width"], info["height"] = im.size
        exif = im.getexif()
        if not exif:
            return info
        info["has_exif"] = True
        info["make"] = str(exif.get(271, "") or "").strip()
        info["model"] = str(exif.get(272, "") or "").strip()
        info["firmware_software"] = str(exif.get(305, "") or "").strip()
        ifd = exif.get_ifd(0x8769) or {}
        info["lens_model"] = str(ifd.get(42036, "") or "").strip()
        info["datetime_original"] = str(ifd.get(36867, "") or exif.get(306, "") or "").strip()
        info["focal_length_mm"] = _fmt_ratio(ifd.get(37386))
        info["f_number"] = _fmt_ratio(ifd.get(33437))
        info["exposure_time_s"] = _fmt_ratio(ifd.get(33434))
        info["iso"] = str(ifd.get(34855, "") or "")
        mn = ifd.get(37500)
        if isinstance(mn, (bytes, bytearray)):
            info["makernote"] = parse_fujifilm_makernote(bytes(mn))
    return info
