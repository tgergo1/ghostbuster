"""Line segmentation and preprocessing for narrow-blob Ghost Font masks."""

from __future__ import annotations

import cv2
import numpy as np


def segment_lines(
    mask: np.ndarray,
    *,
    min_line_height: int = 24,
    min_pixels: int = 80,
    pad_x: int = 16,
    pad_y: int = 10,
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Segment a binary narrow-blob mask into horizontal text line crops.

    Returns a list of ``(line_mask, (x1, y1, x2, y2))`` sorted top-to-bottom.
    """
    h, w = mask.shape[:2]
    binary = (mask > 0).astype(np.uint8)
    if int(binary.sum()) < min_pixels:
        return []

    # Smooth horizontal projection to bridge vertical dot gaps inside a line
    # without merging distinct lines.
    row_counts = binary.sum(axis=1).astype(np.float32)
    kernel_size = max(9, min(25, (h // 35) | 1))
    kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
    smooth = np.convolve(row_counts, kernel, mode="same")

    # Active rows where smoothed density is above a low threshold
    peak = float(smooth.max())
    if peak <= 0.0:
        return []
    thresh = max(0.35, peak * 0.06)
    active = smooth > thresh

    # Find contiguous vertical bands
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y, is_active in enumerate(active):
        if is_active and not in_band:
            start = y
            in_band = True
        elif not is_active and in_band:
            bands.append((start, y))
            in_band = False
    if in_band:
        bands.append((start, h))

    # Merge bands separated by tiny gaps (e.g. dotted top/bottom of a glyph)
    merged: list[tuple[int, int]] = []
    min_gap = max(8, h // 60)
    for y1, y2 in bands:
        if merged and (y1 - merged[-1][1]) < min_gap:
            merged[-1] = (merged[-1][0], y2)
        else:
            merged.append((y1, y2))

    lines: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    for y1, y2 in merged:
        band_bin = binary[y1:y2, :]
        if int(band_bin.sum()) < min_pixels:
            continue

        # Tighten y1..y2 and x1..x2 to actual nonzero pixels inside the band
        ys, xs = np.nonzero(band_bin)
        if ys.size == 0:
            continue
        ty1 = y1 + int(ys.min())
        ty2 = y1 + int(ys.max()) + 1
        tx1 = int(xs.min())
        tx2 = int(xs.max()) + 1

        if (ty2 - ty1) < min_line_height:
            continue

        cx1 = max(0, tx1 - pad_x)
        cx2 = min(w, tx2 + pad_x)
        cy1 = max(0, ty1 - pad_y)
        cy2 = min(h, ty2 + pad_y)

        crop = mask[cy1:cy2, cx1:cx2]
        lines.append((crop, (cx1, cy1, cx2, cy2)))

    return lines


def preprocess_line_for_ocr(
    line_mask: np.ndarray,
    *,
    img_height: int = 64,
    dilate: int = 2,
    pad_right: int = 8,
    pad_left: int = 8,
) -> np.ndarray:
    """Convert a binary narrow-blob line mask into a normalized (H, W) float32 array in [0, 1]."""
    work = (line_mask > 0).astype(np.uint8) * 255
    if dilate > 0:
        k = np.ones((3, 3), dtype=np.uint8)
        work = cv2.dilate(work, k, iterations=dilate)

    h, w = work.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((img_height, img_height), dtype=np.float32)

    scale = img_height / float(h)
    new_w = max(16, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(work, (new_w, img_height), interpolation=interp)

    # Boost contrast after INTER_AREA downsampling so thin outlines stay bright
    arr = resized.astype(np.float32) / 255.0
    max_val = float(arr.max())
    if max_val > 0.05:
        arr = np.clip(arr / max(max_val, 0.35), 0.0, 1.0)

    if pad_left > 0 or pad_right > 0:
        arr = np.pad(arr, ((0, 0), (pad_left, pad_right)), mode="constant", constant_values=0.0)

    return arr
