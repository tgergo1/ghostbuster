"""Core computer-vision detector for Ghost Font frames (narrow boundary blobs + lattice phase + FFT scale)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
MethodType = Literal["morph", "cc", "both"]
PolarityType = Literal["auto", "dark", "light", "both"]


@dataclass
class DetectionResult:
    """Result of running narrow-blob + lattice-phase detection on a single frame."""

    mask: np.ndarray
    outline_image: np.ndarray
    overlay_image: np.ndarray
    blob_size: int
    polarity: str
    total_blobs: int
    narrow_blobs: int
    narrow_pixel_count: int
    narrow_ratio: float
    phase_mask: np.ndarray | None = None
    scale_factor: float = 1.0
    frame_index: int | None = None


def load_frame(path: str | Path, frame_index: int = 0) -> tuple[np.ndarray, int | None]:
    """Load an image or extract a single frame from a video file (BGR uint8)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    if file_path.suffix.lower() in VIDEO_EXTENSIONS:
        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {file_path}")
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            target = max(0, min(frame_index, total_frames - 1)) if total_frames > 0 else max(0, frame_index)
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame {target} from {file_path}")
            return frame, target
        finally:
            cap.release()

    image = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not decode image file: {file_path}")
    return image, None


def estimate_stipple_period_fft(gray: np.ndarray) -> tuple[float, float]:
    """Estimate dominant stipple cell period (in px) and SNR via 2D FFT.

    On native 1280x720 Ghost Font frames (3x3 blobs in 6x6 cells), period is 6.0 px.
    """
    h, w = gray.shape[:2]
    if h < 48 or w < 48:
        return 6.0, 0.0

    f = gray.astype(np.float32)
    f -= f.mean()
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    mag = np.abs(np.fft.fft2(f * win))
    px = mag.mean(axis=0)
    py = mag.mean(axis=1)

    def _peak(prof: np.ndarray, size: int) -> tuple[float, float]:
        lo = max(2, int(size / 22.0))
        hi = min(size // 2 - 1, int(size / 2.8))
        if hi <= lo:
            return 6.0, 0.0
        seg = prof[lo:hi]
        idx = int(np.argmax(seg))
        med = float(np.median(seg)) + 1e-6
        snr = float(seg[idx] / med)
        # Parabolic sub-bin interpolation around the FFT peak for exact scale recovery
        freq = float(lo + idx)
        if 0 < idx < len(seg) - 1:
            y0, y1, y2 = float(seg[idx - 1]), float(seg[idx]), float(seg[idx + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-6:
                delta = 0.5 * (y0 - y2) / denom
                if -0.5 <= delta <= 0.5:
                    freq += delta
        return size / freq, snr

    per_x, snr_x = _peak(px, w)
    per_y, snr_y = _peak(py, h)

    # Prefer consistent X/Y periods; otherwise pick the stronger spectral peak
    if abs(per_x - per_y) <= max(0.5, 0.12 * min(per_x, per_y)):
        return 0.5 * (per_x + per_y), max(snr_x, snr_y)
    if snr_x >= snr_y:
        return per_x, snr_x
    return per_y, snr_y


def normalize_scale_for_ghost_font(
    image_bgr: np.ndarray,
    *,
    target_period: float = 6.0,
    min_snr: float = 1.25,
) -> tuple[np.ndarray, float]:
    """Rescale non-native Ghost Font screenshots so the stipple period snaps to `target_period` (6 px)."""
    gray = image_bgr if image_bgr.ndim == 2 else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    period, snr = estimate_stipple_period_fft(gray)

    if snr < min_snr or abs(period - target_period) <= 0.35:
        return image_bgr, 1.0

    scale = target_period / period
    # Guard against extreme accidental rescaling on non-stippled images
    if not (0.35 <= scale <= 2.5):
        return image_bgr, 1.0

    h, w = image_bgr.shape[:2]
    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    # INTER_CUBIC preserves crisp 3x3 stipple edges without INTER_AREA box-blurring
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return resized, scale


def _binarize(gray: np.ndarray, polarity: Literal["auto", "dark", "light"]) -> tuple[np.ndarray, str]:
    """Threshold grayscale image into binary mask where foreground blobs are 255."""
    _, dark_fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if polarity == "dark":
        return dark_fg, "dark"
    if polarity == "light":
        return cv2.bitwise_not(dark_fg), "light"

    dark_fraction = float((dark_fg > 0).mean())
    if dark_fraction <= 0.5:
        return dark_fg, "dark"
    return cv2.bitwise_not(dark_fg), "light"


def estimate_blob_size(binary_mask: np.ndarray) -> int:
    """Estimate the characteristic full blob dimension (in pixels) from connected components."""
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return 3

    widths = stats[1:, cv2.CC_STAT_WIDTH]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    min_dims = np.minimum(widths, heights)

    candidates = min_dims[min_dims >= 2]
    if candidates.size == 0:
        return int(max(2, np.median(min_dims)))

    values, counts = np.unique(candidates, return_counts=True)
    mode_size = int(values[int(np.argmax(counts))])
    return max(2, mode_size)


def extract_lattice_phase_mask(
    binary_mask: np.ndarray,
    *,
    blob_size: int = 3,
    period: int | None = None,
    forbidden_ratio: float = 0.45,
) -> np.ndarray:
    """Extract interior blobs that violate the dominant background mod-(2*k) lattice phase.

    In Ghost Font, k x k blobs are placed inside (2k x 2k) cells with jitter in [0..k], leaving
    (k - 1) residues forbidden in the background. When foreground and background phases differ,
    every blob inside the hidden text landing on a background-forbidden residue lights up with
    near-zero background noise.
    """
    h, w = binary_mask.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    cell_period = period if period is not None else blob_size * 2
    if cell_period < 4:
        return out

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 10:
        return out

    xs = stats[1:, cv2.CC_STAT_LEFT]
    ys = stats[1:, cv2.CC_STAT_TOP]
    ws = stats[1:, cv2.CC_STAT_WIDTH]
    hs = stats[1:, cv2.CC_STAT_HEIGHT]
    exact = (ws == blob_size) & (hs == blob_size)
    if int(exact.sum()) < 50:
        return out

    ex_xs = xs[exact]
    ex_ys = ys[exact]
    hx = np.bincount(ex_xs % cell_period, minlength=cell_period)
    hy = np.bincount(ex_ys % cell_period, minlength=cell_period)

    max_x = int(hx.max())
    max_y = int(hy.max())
    if max_x == 0 or max_y == 0:
        return out

    forb_x = set(np.where(hx < max_x * forbidden_ratio)[0].tolist())
    forb_y = set(np.where(hy < max_y * forbidden_ratio)[0].tolist())
    if not forb_x and not forb_y:
        return out

    # Vectorized hit selection
    hit_x = np.isin(ex_xs % cell_period, list(forb_x)) if forb_x else np.zeros(ex_xs.shape, dtype=bool)
    hit_y = np.isin(ex_ys % cell_period, list(forb_y)) if forb_y else np.zeros(ex_ys.shape, dtype=bool)
    hits = hit_x | hit_y

    for x, y in zip(ex_xs[hits], ex_ys[hits]):
        ix, iy = int(x), int(y)
        out[iy : iy + blob_size, ix : ix + blob_size] = 255

    return out


def _detect_single_polarity(
    binary_mask: np.ndarray,
    blob_size: int,
    method: MethodType,
) -> tuple[np.ndarray, int, int]:
    """Extract narrow blobs from a single binary foreground mask."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    total_blobs = max(0, num_labels - 1)

    areas = stats[1:, cv2.CC_STAT_AREA]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    min_dims = np.minimum(widths, heights)

    narrow_cc_flags = (areas < blob_size * blob_size) | (min_dims < blob_size)
    narrow_blobs = int(narrow_cc_flags.sum())

    if method in ("cc", "both"):
        lut = np.zeros(num_labels, dtype=np.uint8)
        lut[1:] = np.where(narrow_cc_flags, 255, 0).astype(np.uint8)
        cc_mask = lut[labels]
    else:
        cc_mask = None

    if method in ("morph", "both"):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (blob_size, blob_size))
        opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        morph_mask = cv2.subtract(binary_mask, opened)
    else:
        morph_mask = None

    if method == "cc":
        assert cc_mask is not None
        mask = cc_mask
    elif method == "morph":
        assert morph_mask is not None
        mask = morph_mask
    else:
        assert cc_mask is not None and morph_mask is not None
        mask = cv2.bitwise_or(morph_mask, cc_mask)

    return mask, total_blobs, narrow_blobs


def detect_narrow_blobs(
    image_bgr: np.ndarray,
    *,
    blob_size: int | None = None,
    method: MethodType = "morph",
    polarity: PolarityType = "auto",
    border_margin: int = 4,
    dilate: int = 1,
    auto_scale: bool = False,
    frame_index: int | None = None,
) -> DetectionResult:
    """Detect narrow/clipped blobs and mod-(2k) lattice-phase interior blobs in a Ghost Font frame."""
    scale_factor = 1.0
    work_bgr = image_bgr
    if auto_scale:
        work_bgr, scale_factor = normalize_scale_for_ghost_font(work_bgr)

    if work_bgr.ndim == 2:
        gray = work_bgr
        base_bgr = cv2.cvtColor(work_bgr, cv2.COLOR_GRAY2BGR)
    else:
        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
        base_bgr = work_bgr.copy()

    if polarity == "both":
        dark_bw, _ = _binarize(gray, "dark")
        light_bw, _ = _binarize(gray, "light")
        k = blob_size if blob_size is not None else estimate_blob_size(dark_bw)
        mask_d, tot_d, nar_d = _detect_single_polarity(dark_bw, k, method)
        mask_l, tot_l, nar_l = _detect_single_polarity(light_bw, k, method)
        mask = cv2.bitwise_or(mask_d, mask_l)
        phase_mask = extract_lattice_phase_mask(dark_bw, blob_size=k)
        total_blobs = tot_d + tot_l
        narrow_blobs = nar_d + nar_l
        detected_polarity = "both"
    else:
        bw, detected_polarity = _binarize(gray, polarity)
        k = blob_size if blob_size is not None else estimate_blob_size(bw)
        mask, total_blobs, narrow_blobs = _detect_single_polarity(bw, k, method)
        phase_mask = extract_lattice_phase_mask(bw, blob_size=k)

    if border_margin > 0:
        h, w = mask.shape
        m = min(border_margin, h // 4, w // 4)
        for arr in (mask, phase_mask):
            arr[:m, :] = 0
            arr[h - m :, :] = 0
            arr[:, :m] = 0
            arr[:, w - m :] = 0

    narrow_pixel_count = int((mask > 0).sum())
    narrow_ratio = narrow_pixel_count / float(mask.size) if mask.size > 0 else 0.0

    vis_mask = mask
    if dilate > 0:
        vis_kernel = np.ones((3, 3), dtype=np.uint8)
        vis_mask = cv2.dilate(mask, vis_kernel, iterations=dilate)

    outline_image = 255 - vis_mask
    overlay_image = cv2.addWeighted(base_bgr, 0.45, np.full_like(base_bgr, 255), 0.55, 0)
    overlay_image[vis_mask > 0] = (0, 0, 230)

    return DetectionResult(
        mask=mask,
        outline_image=outline_image,
        overlay_image=overlay_image,
        blob_size=k,
        polarity=detected_polarity,
        total_blobs=total_blobs,
        narrow_blobs=narrow_blobs,
        narrow_pixel_count=narrow_pixel_count,
        narrow_ratio=narrow_ratio,
        phase_mask=phase_mask,
        scale_factor=scale_factor,
        frame_index=frame_index,
    )
