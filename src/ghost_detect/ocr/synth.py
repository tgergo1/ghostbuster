"""Physics-accurate synthetic Ghost Font narrow-blob line generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .charset import CHARSET
from .segment import preprocess_line_for_ocr

# Diverse pool of bold/heavy sans-serif fonts available on macOS
FONT_CANDIDATES: list[tuple[str, int]] = [
    ("/System/Library/Fonts/Supplemental/Arial Black.ttf", 0),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf", 0),
    ("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf", 0),
    ("/System/Library/Fonts/Helvetica.ttc", 1),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
    ("/System/Library/Fonts/Avenir Next.ttc", 0),
    ("/System/Library/Fonts/Avenir Next.ttc", 2),
    ("/System/Library/Fonts/Supplemental/Impact.ttf", 0),
    ("/System/Library/Fonts/Supplemental/Futura.ttc", 2),
]

ALPHANUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
PUNCT = "!?.,'-:/&@#%+$"

COMMON_WORDS = [
    "GHOST", "FONT", "ANTI", "MODEL", "TEXT", "READ", "ONLY", "REAL", "CLIP",
    "VIDEO", "NOISE", "DECOY", "FRAME", "MOTION", "SIGNAL", "SECRET", "HIDDEN",
    "PIXEL", "BLOB", "EDGE", "MASK", "VISION", "NEURAL", "LAYER", "PROMPT",
    "AGENT", "QUICK", "BROWN", "FOX", "JUMPS", "OVER", "LAZY", "DOG", "ALPHA",
    "BETA", "GAMMA", "DELTA", "OMEGA", "ZERO", "ONE", "TWO", "THREE", "FOUR",
    "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "OPEN", "CODE", "DATA", "TRAIN",
    "LOCAL", "FAST", "SAFE", "CLEAN", "SHARP", "WHITE", "BLACK", "DARK", "LIGHT",
]


def discover_fonts() -> list[tuple[str, int]]:
    """Return verified loadable (font_path, face_index) pairs on this system."""
    available: list[tuple[str, int]] = []
    for path, idx in FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        try:
            ImageFont.truetype(path, 64, index=idx)
            available.append((path, idx))
        except Exception:
            continue
    return available


def sample_random_text(rng: random.Random) -> str:
    """Sample a diverse uppercase text line (1..12 chars) covering all symbols."""
    mode = rng.random()
    if mode < 0.30:
        # 1-2 dictionary words, occasionally with digits or punctuation
        w1 = rng.choice(COMMON_WORDS)
        if rng.random() < 0.35:
            w2 = rng.choice(COMMON_WORDS)
            text = f"{w1} {w2}"
        elif rng.random() < 0.30:
            text = f"{w1} {rng.randint(0, 999)}"
        else:
            text = w1
        if rng.random() < 0.25:
            text += rng.choice("!?.,")
        return text[:14]
    if mode < 0.65:
        # Pure random letters & digits with occasional space
        length = rng.randint(2, 10)
        chars = [rng.choice(ALPHANUM) for _ in range(length)]
        if length >= 5 and rng.random() < 0.45:
            pos = rng.randint(2, length - 2)
            chars[pos] = " "
        return "".join(chars).strip()
    if mode < 0.82:
        # Digits + punctuation heavy (dates, prices, codes)
        length = rng.randint(2, 9)
        pool = DIGITS * 3 + LETTERS + PUNCT
        return "".join(rng.choice(pool) for _ in range(length)).strip()
    # Full charset uniform sampling so rare punctuation gets strong coverage
    length = rng.randint(2, 10)
    non_space = CHARSET.replace(" ", "")
    chars = [rng.choice(non_space) for _ in range(length)]
    if length >= 5 and rng.random() < 0.35:
        chars[rng.randint(1, length - 2)] = " "
    return "".join(chars).strip()


def _make_stipple_grid(
    h: int,
    w: int,
    blob_size: int,
    density: float,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Generate a random k x k stippled binary grid with random sub-blob phase shift."""
    gh = (h // blob_size) + 3
    gw = (w // blob_size) + 3
    cells = (np_rng.random((gh, gw)) < density).astype(np.uint8) * 255
    grid = np.repeat(np.repeat(cells, blob_size, axis=0), blob_size, axis=1)
    oy = int(np_rng.integers(0, blob_size))
    ox = int(np_rng.integers(0, blob_size))
    return grid[oy : oy + h, ox : ox + w]


@dataclass
class SyntheticGhostGenerator:
    """Generates realistic Ghost Font narrow-blob line images and ground-truth text."""

    img_height: int = 64
    seed: int = 42

    def __post_init__(self) -> None:
        self.fonts = discover_fonts()
        if not self.fonts:
            raise RuntimeError("No bold sans-serif system fonts found for synthetic generation.")
        self._font_cache: dict[tuple[str, int, int], ImageFont.FreeTypeFont] = {}

    def _get_font(self, path: str, idx: int, size: int) -> ImageFont.FreeTypeFont:
        key = (path, idx, size)
        font = self._font_cache.get(key)
        if font is None:
            font = ImageFont.truetype(path, size, index=idx)
            self._font_cache[key] = font
        return font

    def render_glyph_mask(
        self,
        text: str,
        font: ImageFont.FreeTypeFont,
        extra_tracking: int,
        pad: int = 24,
    ) -> np.ndarray:
        """Render binary text mask (uint8 0/255) with optional extra character tracking."""
        # Measure characters individually when extra_tracking != 0
        if extra_tracking == 0:
            dummy = Image.new("L", (16, 16), 0)
            draw = ImageDraw.Draw(dummy)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
            canvas = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
            draw = ImageDraw.Draw(canvas)
            draw.text((pad - bbox[0], pad - bbox[1]), text, fill=255, font=font)
        else:
            dummy = Image.new("L", (16, 16), 0)
            draw = ImageDraw.Draw(dummy)
            advances: list[float] = []
            max_h = 1
            min_y = 0
            max_y = 1
            for ch in text:
                bb = draw.textbbox((0, 0), ch, font=font)
                adv = max(float(draw.textlength(ch, font=font)), float(bb[2] - bb[0]))
                advances.append(adv)
                min_y = min(min_y, bb[1])
                max_y = max(max_y, bb[3])
            total_w = int(sum(advances) + extra_tracking * max(0, len(text) - 1)) + 4
            max_h = max(1, max_y - min_y) + 4
            canvas = Image.new("L", (total_w + 2 * pad, max_h + 2 * pad), 0)
            draw = ImageDraw.Draw(canvas)
            x = float(pad)
            y = float(pad - min_y)
            for ch, adv in zip(text, advances):
                draw.text((x, y), ch, fill=255, font=font)
                x += adv + extra_tracking

        arr = np.array(canvas, dtype=np.uint8)
        return (arr > 127).astype(np.uint8) * 255

    def generate_sample(
        self,
        rng: random.Random,
        np_rng: np.random.Generator,
        text: str | None = None,
    ) -> tuple[np.ndarray, str]:
        """Generate one (normalized_line_image, text) pair."""
        if text is None:
            text = sample_random_text(rng)

        font_path, font_idx = rng.choice(self.fonts)
        font_size = rng.randint(105, 225)
        extra_tracking = rng.randint(0, 12) if rng.random() < 0.65 else 0
        font = self._get_font(font_path, font_idx, font_size)

        glyph_mask = self.render_glyph_mask(text, font, extra_tracking=extra_tracking)
        h, w = glyph_mask.shape

        # Simulate Ghost Font 3x3 (or 2x2 / 4x4) stippled foreground + background composite
        blob_size = 3 if rng.random() < 0.85 else rng.choice([2, 4])
        density = float(np_rng.uniform(0.18, 0.34))
        bg = _make_stipple_grid(h, w, blob_size, density, np_rng)
        fg = _make_stipple_grid(h, w, blob_size, density, np_rng)
        composite = np.where(glyph_mask > 0, fg, bg)

        # Extract narrow boundary blobs using exact morphological opening residual
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (blob_size, blob_size))
        opened = cv2.morphologyEx(composite, cv2.MORPH_OPEN, kernel)
        narrow = cv2.subtract(composite, opened)

        # Occasional mild pixel dropout to simulate MP4 compression / sparse frames
        if rng.random() < 0.35:
            drop_p = rng.uniform(0.03, 0.15)
            keep = (np_rng.random(narrow.shape) > drop_p).astype(np.uint8)
            narrow = narrow * keep

        # Tightly crop around active narrow pixels with random small margin
        ys, xs = np.nonzero(narrow)
        if ys.size > 0:
            py = rng.randint(4, 16)
            px = rng.randint(6, 20)
            y1 = max(0, int(ys.min()) - py)
            y2 = min(h, int(ys.max()) + 1 + py)
            x1 = max(0, int(xs.min()) - px)
            x2 = min(w, int(xs.max()) + 1 + px)
            crop = narrow[y1:y2, x1:x2]
        else:
            crop = narrow

        # Occasional slight horizontal aspect jitter
        if rng.random() < 0.4:
            stretch = rng.uniform(0.88, 1.14)
            ch, cw = crop.shape
            crop = cv2.resize(crop, (max(8, int(round(cw * stretch))), ch), interpolation=cv2.INTER_NEAREST)

        dilate_iters = 2 if rng.random() < 0.75 else rng.choice([1, 3])
        arr = preprocess_line_for_ocr(crop, img_height=self.img_height, dilate=dilate_iters)
        return arr, text
