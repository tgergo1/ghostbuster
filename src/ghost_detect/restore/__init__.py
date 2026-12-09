"""Learned text reconstruction (narrow-blob outline -> solid text for off-the-shelf OCR)."""

from .infer import GhostRestorer, RestoreResult, run_apple_vision, run_tesseract
from .model import GhostRestoreUNet
from .synth import SyntheticFrameGenerator, prepare_restore_input

__all__ = [
    "GhostRestoreUNet",
    "GhostRestorer",
    "RestoreResult",
    "SyntheticFrameGenerator",
    "prepare_restore_input",
    "run_apple_vision",
    "run_tesseract",
]
