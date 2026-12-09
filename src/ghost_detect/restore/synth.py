"""Physics-exact synthetic Ghost Font frame generator for GhostRestoreUNet v3.

Reproduces exact Ghost Font stipple physics (3x3 blobs jittered inside 6x6 cells -> 25% density,
2 forbidden mod-6 residues), plus:
- 2-channel input: [narrow_blob_outline, mod-6 lattice_phase_interior]
- Higher resolution target (640x352)
- H.264 / JPEG compression + blur simulation
- Dense 36-char wrapped multi-line messages (1-4 lines, 56-320px) + mixed/lowercase
- Realistic 3px-wide dashed scrolling seams + grid-aligned missing edges
"""

from __future__ import annotations

from dataclasses import dataclass
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..detector import extract_lattice_phase_mask
from ..ocr.synth import discover_fonts, sample_random_text


def _build_cell_tiles(blob_size: int = 3) -> np.ndarray:
    """Precompute all (blob_size+1)^2 jittered k x k blob tiles inside a (2k x 2k) cell."""
    cell = blob_size * 2
    n_pos = blob_size + 1  # 0..k inclusive -> 4 positions for k=3
    tiles = np.zeros((n_pos * n_pos, cell, cell), dtype=np.uint8)
    idx = 0
    for ry in range(n_pos):
        for rx in range(n_pos):
            tiles[idx, ry : ry + blob_size, rx : rx + blob_size] = 255
            idx += 1
    return tiles


_TILES_CACHE: dict[int, np.ndarray] = {2: _build_cell_tiles(2), 3: _build_cell_tiles(3), 4: _build_cell_tiles(4)}


def make_ghost_stipple(
    h: int,
    w: int,
    blob_size: int,
    oy: int,
    ox: int,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized exact Ghost Font stipple texture: k x k blobs jittered inside 2k x 2k cells."""
    cell = blob_size * 2
    tiles = _TILES_CACHE.get(blob_size)
    if tiles is None:
        tiles = _build_cell_tiles(blob_size)
        _TILES_CACHE[blob_size] = tiles

    gh = (h // cell) + 3
    gw = (w // cell) + 3
    idx = np_rng.integers(0, tiles.shape[0], size=(gh, gw))
    grid = tiles[idx].transpose(0, 2, 1, 3).reshape(gh * cell, gw * cell)
    return grid[oy : oy + h, ox : ox + w]


def _normalize_channel(mask: np.ndarray, target_h: int, target_w: int, dilate: int = 1) -> np.ndarray:
    work = (mask > 0).astype(np.uint8) * 255
    if dilate > 0:
        work = cv2.dilate(work, np.ones((3, 3), dtype=np.uint8), iterations=dilate)
    resized = cv2.resize(work, (target_w, target_h), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    max_val = float(arr.max())
    if max_val > 0.05:
        arr = np.clip(arr / max(max_val, 0.35), 0.0, 1.0)
    return arr


def prepare_restore_input(
    narrow_mask: np.ndarray,
    phase_mask: np.ndarray | None = None,
    *,
    target_h: int = 352,
    target_w: int = 640,
    dilate: int = 1,
    in_channels: int = 2,
) -> np.ndarray:
    """Build (C, target_h, target_w) float32 input tensor for GhostRestoreUNet."""
    ch0 = _normalize_channel(narrow_mask, target_h, target_w, dilate=dilate)
    if in_channels == 1:
        return ch0[None, :, :]
    if phase_mask is None:
        ch1 = np.zeros((target_h, target_w), dtype=np.float32)
    else:
        ch1 = _normalize_channel(phase_mask, target_h, target_w, dilate=dilate)
    return np.stack([ch0, ch1], axis=0)


def _inject_dashed_seam(
    narrow: np.ndarray,
    blob_size: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    horizontal: bool = True,
) -> None:
    """Inject a realistic k-px dashed scrolling-tile wrap-around seam in-place."""
    h, w = narrow.shape
    density = rng.uniform(0.18, 0.36)
    thick = rng.choice([1, 2])
    if horizontal:
        y = rng.randint(12, h - 13)
        n_cells = (w // blob_size) + 2
        cells = (np_rng.random(n_cells) < density).astype(np.uint8) * 255
        dashes = np.repeat(cells, blob_size)[:w]
        narrow[y : y + thick, :] = np.maximum(narrow[y : y + thick, :], dashes[None, :])
    else:
        x = rng.randint(12, w - 13)
        n_cells = (h // blob_size) + 2
        cells = (np_rng.random(n_cells) < density).astype(np.uint8) * 255
        dashes = np.repeat(cells, blob_size)[:h]
        narrow[:, x : x + thick] = np.maximum(narrow[:, x : x + thick], dashes[:, None])


@dataclass
class SyntheticFrameGenerator:
    """Generates full 1280x720 Ghost Font frames with exact 6x6 cell physics & compression artifacts."""

    frame_h: int = 720
    frame_w: int = 1280
    target_h: int = 352
    target_w: int = 640

    def __post_init__(self) -> None:
        self.fonts = discover_fonts()
        if not self.fonts:
            raise RuntimeError("No bold sans-serif fonts found on this system.")
        self._font_cache: dict[tuple[str, int, int], ImageFont.FreeTypeFont] = {}

    def _get_font(self, path: str, idx: int, size: int) -> ImageFont.FreeTypeFont:
        key = (path, idx, size)
        f = self._font_cache.get(key)
        if f is None:
            f = ImageFont.truetype(path, size, index=idx)
            self._font_cache[key] = f
        return f

    def _render_multiline_glyphs(self, rng: random.Random) -> tuple[np.ndarray, list[tuple[int, int]]]:
        canvas = Image.new("L", (self.frame_w, self.frame_h), 0)
        draw = ImageDraw.Draw(canvas)

        # Include 1-4 lines covering short giant messages AND dense 36-char wrapped messages
        num_lines = rng.choices([1, 2, 3, 4], weights=[0.20, 0.45, 0.23, 0.12])[0]
        font_path, font_idx = rng.choice(self.fonts)

        if num_lines == 1:
            font_size = rng.randint(155, 320)
        elif num_lines == 2:
            font_size = rng.randint(135, 295)
        elif num_lines == 3:
            font_size = rng.randint(85, 170)
        else:
            font_size = rng.randint(58, 120)

        lines_text: list[str] = []
        for _ in range(num_lines):
            t = sample_random_text(rng)
            if num_lines >= 3 and rng.random() < 0.5:
                t = f"{t} {sample_random_text(rng)}"
            max_len = 7 if font_size >= 210 else (11 if font_size >= 130 else 16)
            t = t[:max_len].strip() or "AB"
            case_roll = rng.random()
            if case_roll < 0.14:
                t = t.lower()
            elif case_roll < 0.24:
                t = t.title()
            lines_text.append(t)

        font = self._get_font(font_path, font_idx, font_size)

        while font_size > 48:
            bboxes = [draw.textbbox((0, 0), line, font=font) for line in lines_text]
            widths = [bb[2] - bb[0] for bb in bboxes]
            heights = [bb[3] - bb[1] for bb in bboxes]
            line_gap = int(font_size * rng.uniform(0.16, 0.36))
            total_h = sum(heights) + line_gap * max(0, num_lines - 1)
            if max(widths) <= self.frame_w - 64 and total_h <= self.frame_h - 64:
                break
            font_size = int(font_size * 0.85)
            font = self._get_font(font_path, font_idx, font_size)

        bboxes = [draw.textbbox((0, 0), line, font=font) for line in lines_text]
        widths = [bb[2] - bb[0] for bb in bboxes]
        heights = [bb[3] - bb[1] for bb in bboxes]
        line_gap = int(font_size * rng.uniform(0.16, 0.36))
        total_h = sum(heights) + line_gap * max(0, num_lines - 1)

        y_start = (self.frame_h - total_h) // 2 + rng.randint(-30, 30)
        y_cursor = max(20, min(self.frame_h - total_h - 20, y_start))

        line_y_spans: list[tuple[int, int]] = []
        for line, bb, tw, th in zip(lines_text, bboxes, widths, heights):
            x_center = (self.frame_w - tw) // 2 + rng.randint(-40, 40)
            x_pos = max(20, min(self.frame_w - tw - 20, x_center))
            draw.text((x_pos - bb[0], y_cursor - bb[1]), line, fill=255, font=font)
            line_y_spans.append((y_cursor, y_cursor + th))
            y_cursor += th + line_gap

        arr = np.array(canvas, dtype=np.uint8)
        return (arr > 127).astype(np.uint8) * 255, line_y_spans

    def generate_pair(
        self,
        rng: random.Random,
        np_rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (input_2ch_float32, target_solid_float32) of shapes (2, H, W) and (H, W)."""
        glyph_mask, line_y_spans = self._render_multiline_glyphs(rng)
        h, w = glyph_mask.shape

        blob_size = 3 if rng.random() < 0.90 else rng.choice([2, 4])
        cell = blob_size * 2

        bg_oy = int(np_rng.integers(0, cell))
        bg_ox = int(np_rng.integers(0, cell))

        # 60% of samples: distinct foreground mod-6 phase (activates Channel 1 interior signal!)
        # 40% of samples: identical mod-6 phase (Channel 1 stays empty -> forces Channel 0 mastery!)
        if rng.random() < 0.60:
            fg_oy = (bg_oy + int(np_rng.integers(1, cell))) % cell
            fg_ox = bg_ox if rng.random() < 0.7 else (bg_ox + int(np_rng.integers(1, cell))) % cell
        else:
            fg_oy = bg_oy
            fg_ox = bg_ox

        bg = make_ghost_stipple(h, w, blob_size, bg_oy, bg_ox, np_rng)
        fg = make_ghost_stipple(h, w, blob_size, fg_oy, fg_ox, np_rng)
        composite = np.where(glyph_mask > 0, fg, bg)

        # Simulate H.264 / JPEG social-media compression artifacts before thresholding
        if rng.random() < 0.40:
            gray_frame = 255 - composite
            if rng.random() < 0.35:
                gray_frame = cv2.GaussianBlur(gray_frame, (3, 3), sigmaX=rng.uniform(0.3, 0.75))
            q = rng.randint(48, 90)
            ok, buf = cv2.imencode(".jpg", gray_frame, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                dec = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    _, composite = cv2.threshold(dec, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (blob_size, blob_size))
        opened = cv2.morphologyEx(composite, cv2.MORPH_OPEN, kernel)
        narrow = cv2.subtract(composite, opened)
        phase_mask = extract_lattice_phase_mask(composite, blob_size=blob_size, period=cell)

        # Occasionally drop Channel 1 even when present so model never over-relies on it
        if rng.random() < 0.15:
            phase_mask[:] = 0

        # Simulate grid-aligned missing horizontal edges on Channel 0
        if rng.random() < 0.30 and line_y_spans:
            y_top, y_bot = rng.choice(line_y_spans)
            ey = rng.choice([y_top, y_bot])
            narrow[max(0, ey - 3) : min(h, ey + 4), :] = 0

        # Inject realistic k-px dashed scrolling seams into Channel 0 (target stays 0)
        if rng.random() < 0.55:
            _inject_dashed_seam(narrow, blob_size, rng, np_rng, horizontal=True)
            if rng.random() < 0.20:
                _inject_dashed_seam(narrow, blob_size, rng, np_rng, horizontal=True)
        if rng.random() < 0.25:
            _inject_dashed_seam(narrow, blob_size, rng, np_rng, horizontal=False)

        if rng.random() < 0.25:
            drop_p = rng.uniform(0.03, 0.14)
            narrow = narrow * (np_rng.random(narrow.shape) > drop_p).astype(np.uint8)

        inp = prepare_restore_input(
            narrow,
            phase_mask,
            target_h=self.target_h,
            target_w=self.target_w,
            dilate=1,
            in_channels=2,
        )
        tgt = cv2.resize(glyph_mask, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA)
        tgt_f = (tgt > 127).astype(np.float32)
        return inp, tgt_f
