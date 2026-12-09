"""Inference wrapper for GhostOCRNet on Ghost Font images and videos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..detector import DetectionResult, detect_narrow_blobs, load_frame
from .charset import NUM_CLASSES, ctc_greedy_decode
from .model import GhostOCRNet
from .segment import preprocess_line_for_ocr, segment_lines
from .train import DEFAULT_MODEL_PATH, select_device


@dataclass
class OCRLine:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass
class OCRResult:
    text: str
    lines: list[OCRLine]
    detection: DetectionResult


class GhostOCR:
    """Loads a trained GhostOCRNet checkpoint and reads text from Ghost Font frames."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, device: str = "auto") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"OCR checkpoint not found at {self.model_path}. Run `uv run ghost-ocr-train` first."
            )

        self.device = select_device(device)
        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.img_height = int(ckpt.get("img_height", 64))
        hidden_size = int(ckpt.get("hidden_size", 256))
        charset = ckpt.get("charset")
        num_classes = (len(charset) + 1) if charset else NUM_CLASSES

        self.model = GhostOCRNet(num_classes=num_classes, hidden_size=hidden_size)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def recognize_mask(self, mask: np.ndarray, *, dilate: int = 2) -> list[OCRLine]:
        """Segment a narrow-blob binary mask into lines and decode each line."""
        segmented = segment_lines(mask)
        results: list[OCRLine] = []
        for crop, bbox in segmented:
            arr = preprocess_line_for_ocr(crop, img_height=self.img_height, dilate=dilate)
            # Pad width to multiple of 4
            h, w = arr.shape
            pad_w = ((w + 3) // 4) * 4
            if pad_w > w:
                arr = np.pad(arr, ((0, 0), (0, pad_w - w)), mode="constant", constant_values=0.0)
            tensor = torch.from_numpy(arr[None, None, :, :]).to(self.device)
            log_probs = self.model(tensor).cpu().numpy()[:, 0, :]  # (T, C)
            text, conf = ctc_greedy_decode(log_probs)
            results.append(OCRLine(text=text, confidence=conf, bbox=bbox))
        return results

    def recognize_image(
        self,
        image_bgr: np.ndarray,
        *,
        blob_size: int | None = None,
        method: str = "morph",
        polarity: str = "auto",
        border_margin: int = 4,
        frame_index: int | None = None,
    ) -> OCRResult:
        detection = detect_narrow_blobs(
            image_bgr,
            blob_size=blob_size,
            method=method,  # type: ignore[arg-type]
            polarity=polarity,  # type: ignore[arg-type]
            border_margin=border_margin,
            frame_index=frame_index,
        )
        lines = self.recognize_mask(detection.mask)
        full_text = "\n".join(line.text for line in lines if line.text)
        return OCRResult(text=full_text, lines=lines, detection=detection)

    def recognize_file(
        self,
        path: str | Path,
        *,
        frame_index: int = 30,
        blob_size: int | None = None,
        method: str = "morph",
        polarity: str = "auto",
        border_margin: int = 4,
    ) -> OCRResult:
        frame, actual_frame = load_frame(path, frame_index=frame_index)
        return self.recognize_image(
            frame,
            blob_size=blob_size,
            method=method,
            polarity=polarity,
            border_margin=border_margin,
            frame_index=actual_frame,
        )
