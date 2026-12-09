"""Character set and CTC encoding/decoding utilities for Ghost Font OCR."""

from __future__ import annotations

import numpy as np

# Index 0 is reserved for the CTC blank token.
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 !?.,'-:/&@#%+$"
BLANK_IDX = 0
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(CHARSET)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(CHARSET)}
NUM_CLASSES = len(CHARSET) + 1


def encode_text(text: str) -> list[int]:
    """Encode uppercase text into 1-based class indices, skipping unknown chars."""
    upper = text.upper()
    return [CHAR_TO_IDX[ch] for ch in upper if ch in CHAR_TO_IDX]


def ctc_greedy_decode(log_probs: np.ndarray) -> tuple[str, float]:
    """Greedy CTC decode of a single sequence of shape (T, num_classes).

    Returns (decoded_text, mean_confidence).
    """
    best_indices = np.argmax(log_probs, axis=-1)
    best_probs = np.exp(np.max(log_probs, axis=-1))

    chars: list[str] = []
    confs: list[float] = []
    prev = BLANK_IDX
    for idx, prob in zip(best_indices, best_probs):
        idx_int = int(idx)
        if idx_int != BLANK_IDX and idx_int != prev:
            ch = IDX_TO_CHAR.get(idx_int)
            if ch is not None:
                chars.append(ch)
                confs.append(float(prob))
        prev = idx_int

    text = "".join(chars).strip()
    confidence = float(np.mean(confs)) if confs else 0.0
    return text, confidence


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev_row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr_row = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr_row.append(
                min(
                    curr_row[j - 1] + 1,      # insertion
                    prev_row[j] + 1,          # deletion
                    prev_row[j - 1] + cost,   # substitution
                )
            )
        prev_row = curr_row
    return prev_row[-1]
