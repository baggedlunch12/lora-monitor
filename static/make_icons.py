#!/usr/bin/env python3
"""Draw the app icon (PNG, no image library needed): radio waves over a dot, white on blue."""
import struct
import zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def icon(size, pad=0.0):
    """pad: share of the edge kept clear, for Android's round masks."""
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    img = np.zeros((size, size, 4))
    img[...] = (0x23 / 255, 0x70 / 255, 0xCD / 255, 1)              # the pages' accent blue
    s = 1 - 2 * pad
    cx, cy = 0.5, 0.62
    r = np.hypot((x - cx) / s, (y - cy) / s)
    ang = np.degrees(np.arctan2(x - cx, cy - y))                      # 0 straight up
    white = r < 0.07
    for k in (0.2, 0.31, 0.42):                                      # three arcs, 100 degrees wide
        white |= (np.abs(r - k) < 0.032) & (np.abs(ang) < 50)
    img[white] = (1, 1, 1, 1)
    return img


def png(img, path):
    h, w, _ = img.shape
    raw = b"".join(b"\0" + (np.clip(row, 0, 1) * 255).astype(np.uint8).tobytes() for row in img)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    for n in (192, 512):
        png(icon(n), HERE / f"icon-{n}.png")
    png(icon(512, pad=0.1), HERE / "icon-maskable-512.png")
