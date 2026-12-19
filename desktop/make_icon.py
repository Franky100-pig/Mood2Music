#!/usr/bin/env python3
"""Generate desktop/assets/icon.icns (blue-orange rounded square + white waveform).

Needs numpy and macOS sips/iconutil.  Run with the project venv:
    .venv/bin/python desktop/make_icon.py
"""

from __future__ import annotations

import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "assets"
ICONSET = OUT / "Mood2Music.iconset"


def write_png(path: Path, rgba: np.ndarray) -> None:
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def main() -> None:
    S = 2048  # 2x supersampled, downsampled to 1024
    Y, X = np.mgrid[0:S, 0:S].astype(np.float32)

    x0, y0, x1, y1, r = 140, 140, 1908, 1908, 430
    cx = np.clip(X, x0 + r, x1 - r)
    cy = np.clip(Y, y0 + r, y1 - r)
    body = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1) & ((X - cx) ** 2 + (Y - cy) ** 2 <= r * r)

    t = np.clip(((X - x0) + (Y - y0)) / ((x1 - x0) + (y1 - y0)), 0, 1)[..., None]
    blue = np.array([0x25, 0x63, 0xEB], dtype=np.float32)
    orange = np.array([0xF9, 0x73, 0x16], dtype=np.float32)
    rgb = blue * (1 - t) + orange * t

    img = np.zeros((S, S, 4), dtype=np.float32)
    img[..., :3] = rgb
    img[..., 3] = body * 255.0

    bars = [0.24, 0.42, 0.62, 0.86, 0.62, 0.42, 0.24]
    bw, gap, hmax = 92.0, 52.0, 900.0
    total = len(bars) * bw + (len(bars) - 1) * gap
    bx = (S - total) / 2.0

    for i, hgt in enumerate(bars):
        xa = bx + i * (bw + gap)
        xb = xa + bw
        ya = S / 2 - hmax * hgt / 2
        yb = S / 2 + hmax * hgt / 2
        rr = bw / 2
        ccx = np.clip(X, xa + rr, xb - rr)
        ccy = np.clip(Y, ya + rr, yb - rr)
        bm = (X >= xa) & (X <= xb) & (Y >= ya) & (Y <= yb) & ((X - ccx) ** 2 + (Y - ccy) ** 2 <= rr * rr)
        img[bm] = [255, 255, 255, 255]

    img = img.reshape(1024, 2, 1024, 2, 4).mean(axis=(1, 3))
    rgba = np.clip(np.rint(img), 0, 255).astype(np.uint8)

    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / "icon_1024.png"
    write_png(base, rgba)

    shutil.rmtree(ICONSET, ignore_errors=True)
    ICONSET.mkdir(parents=True)
    sizes = {
        "icon_16x16.png": 16, "icon_16x16@2x.png": 32,
        "icon_32x32.png": 32, "icon_32x32@2x.png": 64,
        "icon_128x128.png": 128, "icon_128x128@2x.png": 256,
        "icon_256x256.png": 256, "icon_256x256@2x.png": 512,
        "icon_512x512.png": 512, "icon_512x512@2x.png": 1024,
    }
    for name, sz in sizes.items():
        subprocess.run(
            ["sips", "-z", str(sz), str(sz), str(base), "--out", str(ICONSET / name)],
            check=True, capture_output=True,
        )
    subprocess.run(["iconutil", "-c", "icns", str(ICONSET), "-o", str(OUT / "icon.icns")], check=True)
    shutil.rmtree(ICONSET)
    print("icon.icns ->", OUT / "icon.icns")


if __name__ == "__main__":
    main()
