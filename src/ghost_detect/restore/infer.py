"""Inference for GhostRestoreUNet + off-the-shelf OCR bridges (Apple Vision & Tesseract)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import torch

from ..detector import DetectionResult, detect_narrow_blobs, load_frame
from ..ocr.train import select_device
from .model import GhostRestoreUNet
from .synth import prepare_restore_input
from .train import DEFAULT_RESTORE_MODEL_PATH

_VISION_SWIFT_SRC = r"""
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: vision_ocr <image_path>\n", stderr)
    exit(1)
}
let path = CommandLine.arguments[1]
guard let nsImg = NSImage(contentsOfFile: path),
      let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image: \(path)\n", stderr)
    exit(1)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false

let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
do {
    try handler.perform([request])
    let results = (request.results ?? []).sorted { a, b in
        // Vision coordinates have origin at bottom-left; sort top-to-bottom
        a.boundingBox.midY > b.boundingBox.midY
    }
    for obs in results {
        if let top = obs.topCandidates(1).first {
            print(top.string)
        }
    }
} catch {
    fputs("Vision OCR error: \(error)\n", stderr)
    exit(1)
}
"""


@dataclass
class RestoreResult:
    """Reconstructed clean solid text image + optional OCR output."""

    restored_image: np.ndarray  # uint8 black text on white background (H, W)
    probability_map: np.ndarray  # float32 in [0, 1]
    detection: DetectionResult
    ocr_text: str | None = None
    ocr_engine: str | None = None


def _pad_quiet_zone(image_gray: np.ndarray, pad: int = 140) -> np.ndarray:
    """Add a generous white margin so off-the-shelf OCR handles giant display text cleanly."""
    return cv2.copyMakeBorder(image_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def run_tesseract(image_gray: np.ndarray, *, psm: int = 6) -> str:
    """Run installed Tesseract OCR on a clean black-on-white grayscale image."""
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        raise RuntimeError("`tesseract` not found on PATH. Install it (e.g. `brew install tesseract`) or use --engine vision.")

    padded = _pad_quiet_zone(image_gray)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        cv2.imwrite(tmp.name, padded)
        proc = subprocess.run(
            [tesseract_bin, tmp.name, "stdout", "--psm", str(psm)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Tesseract failed: {proc.stderr.strip()}")
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return "\n".join(lines)


def _get_vision_helper_bin() -> Path:
    """Compile and cache the tiny macOS Apple Vision OCR helper binary on first use."""
    cache_dir = Path(tempfile.gettempdir()) / "ghost_detect_vision_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "vision_ocr"
    src_path = cache_dir / "vision_ocr.swift"

    if bin_path.exists():
        return bin_path

    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise RuntimeError("`swiftc` not found; Apple Vision OCR is only available on macOS with Swift.")

    src_path.write_text(_VISION_SWIFT_SRC, encoding="utf-8")
    proc = subprocess.run(
        [swiftc, "-O", str(src_path), "-o", str(bin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile Apple Vision OCR helper: {proc.stderr.strip()}")
    return bin_path


def run_apple_vision(image_gray: np.ndarray) -> str:
    """Run macOS built-in Apple Vision OCR (VNRecognizeTextRequest) on a grayscale image."""
    helper = _get_vision_helper_bin()
    padded = _pad_quiet_zone(image_gray)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        cv2.imwrite(tmp.name, padded)
        proc = subprocess.run(
            [str(helper), tmp.name],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Apple Vision OCR failed: {proc.stderr.strip()}")
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return "\n".join(lines)


class GhostRestorer:
    """Reconstructs clean solid black-on-white text from Ghost Font frames for any OCR engine."""

    def __init__(self, model_path: str | Path = DEFAULT_RESTORE_MODEL_PATH, device: str = "auto") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Restore checkpoint not found at {self.model_path}. Run `uv run ghost-restore-train` first."
            )

        self.device = select_device(device)
        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.in_channels = int(ckpt.get("in_channels", 1))
        self.target_h = int(ckpt.get("target_h", 352))
        self.target_w = int(ckpt.get("target_w", 640))
        base_channels = int(ckpt.get("base_channels", 36))

        self.model = GhostRestoreUNet(in_channels=self.in_channels, base_channels=base_channels)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def restore_mask(
        self,
        narrow_mask: np.ndarray,
        phase_mask: np.ndarray | None = None,
        *,
        threshold: float = 0.5,
        upscale_to_original: bool = True,
        min_speck_area: int = 120,
        tta: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (black_on_white_uint8, probability_map_float32) using optional 3-pass flip TTA."""
        orig_h, orig_w = narrow_mask.shape[:2]
        inp = prepare_restore_input(
            narrow_mask,
            phase_mask,
            target_h=self.target_h,
            target_w=self.target_w,
            dilate=1,
            in_channels=self.in_channels,
        )
        tensor = torch.from_numpy(inp[None, :, :, :]).to(self.device)

        if tta:
            p0 = torch.sigmoid(self.model(tensor))
            p_h = torch.flip(torch.sigmoid(self.model(torch.flip(tensor, dims=[-1]))), dims=[-1])
            p_v = torch.flip(torch.sigmoid(self.model(torch.flip(tensor, dims=[-2]))), dims=[-2])
            prob = ((p0 + p_h + p_v) / 3.0).cpu().numpy()[0, 0]
        else:
            prob = torch.sigmoid(self.model(tensor)).cpu().numpy()[0, 0]

        if upscale_to_original and (orig_h, orig_w) != prob.shape:
            prob_out = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        else:
            prob_out = prob

        solid_fg = (prob_out >= threshold).astype(np.uint8) * 255

        # Remove tiny stray dust specks that could be misread as diacritics/punctuation
        if min_speck_area > 0:
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(solid_fg, connectivity=8)
            for idx in range(1, n_cc):
                if stats[idx, cv2.CC_STAT_AREA] < min_speck_area:
                    solid_fg[labels == idx] = 0

        black_on_white = 255 - solid_fg
        return black_on_white, prob_out

    def restore_file(
        self,
        path: str | Path,
        *,
        frame_index: int = 30,
        blob_size: int | None = None,
        method: str = "morph",
        polarity: str = "auto",
        border_margin: int = 4,
        threshold: float = 0.5,
        auto_scale: bool = True,
        tta: bool = True,
        ocr_engine: str | None = None,
    ) -> RestoreResult:
        frame, actual_frame = load_frame(path, frame_index=frame_index)
        detection = detect_narrow_blobs(
            frame,
            blob_size=blob_size,
            method=method,  # type: ignore[arg-type]
            polarity=polarity,  # type: ignore[arg-type]
            border_margin=border_margin,
            auto_scale=auto_scale,
            frame_index=actual_frame,
        )
        restored, prob = self.restore_mask(
            detection.mask,
            detection.phase_mask,
            threshold=threshold,
            tta=tta,
        )

        ocr_text: str | None = None
        if ocr_engine == "vision":
            ocr_text = run_apple_vision(restored)
        elif ocr_engine == "tesseract":
            ocr_text = run_tesseract(restored)
        elif ocr_engine not in (None, "none"):
            raise ValueError(f"Unknown OCR engine: {ocr_engine}")

        return RestoreResult(
            restored_image=restored,
            probability_map=prob,
            detection=detection,
            ocr_text=ocr_text,
            ocr_engine=ocr_engine,
        )
