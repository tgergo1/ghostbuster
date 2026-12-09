# Ghost Buster

Detects, reconstructs, and reads hidden text from **single paused frames** of [Ghost Font](https://www.mixfont.com/ghost-font) ("the anti-AI font only humans can read").

![Ghost Buster live pipeline demo](assets/hero_demo.gif)

---

## Quick Start

Pretrained checkpoints (`models/ghost_restore.pt` and `models/ghost_ocr.pt`) are included in the repository so you can run inference immediately with [`uv`](https://docs.astral.sh/uv/):

```bash
# Reconstruct solid black-on-white text and read it with Tesseract (default)
uv run ghostbuster samples/hello_human.png -o restored.png

# Use macOS Apple Vision (VNRecognizeTextRequest) instead of Tesseract
uv run ghostbuster samples/hello_human.png --engine vision

# Works directly on downloaded Ghost Font MP4 videos (inspects a single frame)
uv run ghostbuster path/to/ghost-message.mp4 --frame 30 -o restored.png

# Works automatically on rescaled screenshots and JPEG re-compressed frames
uv run ghostbuster samples/hello_human_1p5x.png
uv run ghostbuster samples/hello_human_jpg65.jpg
```

---

## How It Works

Ghost Font hides text in a single static frame by compositing two moving stipple textures—one inside the glyph mask and one outside. Inspecting native `1280×720` frames reveals two strong single-frame structural leaks:

1. **Narrow Boundary Blobs (`bw - open(bw, 3×3)`):** Normal stipple blobs are uniform `3×3` px squares. Wherever the glyph boundary clips the foreground or background texture, blobs are sliced into `1–2` px narrow slivers that outline the letters.
2. **`mod 6` Lattice-Phase Interior X-Ray:** Each `3×3` blob is placed inside a `6×6` cell (25% density) with `0..3` px jitter, leaving **2 of 6 residues in X and Y 100% forbidden** in the background. Whenever the foreground and background layers have different `mod 6` phases (~2/3 of frames), flagging `3×3` blobs at background-forbidden `mod 6` residues reveals the **solid interior** of the hidden text with near-zero background noise.
3. **2D FFT Auto-Scale Normalization:** On non-native screenshots (e.g. `1.5×` or `2×` browser zoom), sub-bin parabolic 2D FFT peak estimation detects the stipple period and resamples the image back to exact `6px` cell period (`3×3` blobs) automatically.
4. **Learned Solid-Text Reconstruction (`GhostRestoreUNet` v3):** A 12.66M-parameter 5-level Residual + SE + ASPP U-Net (`640×352`, trained with `BCE + Dice + Sobel Edge` loss and 3-pass flip TTA) converts the 2-channel `[narrow_blobs, mod6_phase]` signal into crisp, solid black-on-white typography ready for any off-the-shelf OCR engine (**Tesseract**, **Apple Vision**, etc.).

![Four-stage single-frame pipeline](assets/pipeline_stages.gif)

---

## Visual Examples

### Moving Ghost Font (`TEST 123`)
Even as the stippled texture scrolls at `120 px/s` and a horizontal tile seam drifts across the top, every frame is independently decoded and restored to solid typography:

![Moving Ghost Font TEST 123 demo](assets/moving_test_123.gif)

### Single-Frame Comparisons

| Input Frame | Narrow-Blob Overlay | `GhostRestoreUNet` v3 Output | Tesseract / Apple Vision OCR |
|---|---|---|---|
| ![GHOST BUSTER raw](samples/ghost_buster.png) | ![GHOST BUSTER overlay](samples/out_ghost_buster_overlay.png) | ![GHOST BUSTER restored](samples/restored_ghost_buster.png) | **`GHOST` / `BUSTER`** |
| ![HELLO HUMAN raw](samples/hello_human.png) | ![HELLO HUMAN overlay](samples/out_hello_human_overlay.png) | ![HELLO HUMAN restored](samples/restored_hello_human.png) | **`HELLO` / `HUMAN`** |
| ![TEST 123 raw](samples/test_123.png) | ![TEST 123 overlay](samples/out_test_123_overlay.png) | ![TEST 123 restored](samples/restored_test_123.png) | **`TEST` / `123`** |
| **1.5× Rescaled Screenshot** *(FFT auto-scaled)* | — | ![1.5x restored](samples/restored_1p5x.png) | **`HELLO` / `HUMAN`** |
| **JPEG Quality 65** *(re-compressed)* | — | ![JPEG 65 restored](samples/restored_jpg65.png) | **`HELLO` / `HUMAN`** |

---

## Model Progression & Benchmarks

Standard OCR fails completely on raw dotted outlines (Tesseract outputs gibberish on `out_hello_human_outline.png`). Reconstructing solid typography with `GhostRestoreUNet` bridges the gap cleanly:

| Model | Input & Resolution | Loss / Features | Val Dice | Val IoU |
|---|---|---|---|---|
| **v1** (4-level U-Net) | 1-ch narrow blobs, `512×288` | BCE + Dice | `86.43%` | `76.10%` |
| **v2** (5-level Res-SE-ASPP) | 1-ch narrow blobs, `448×256` | BCE + Dice + EMA + `3px` seams | `88.97%` | `80.14%` |
| **v3** (5-level Res-SE-ASPP) | 2-ch `[narrow, mod6_phase]`, `640×352` | BCE + Dice + Sobel Edge + JPEG aug + TTA | **`96.05%`** | **`92.41%`** |

---

## CLI Reference

### 1. `ghostbuster` / `ghost-restore` (Recommended — U-Net Restoration + Standard OCR)
```bash
# Restore and run Tesseract (default)
uv run ghostbuster samples/hello_human.png -o restored.png

# Use Apple Vision on macOS
uv run ghostbuster samples/hello_human.png --engine vision

# Print only recognized text
uv run ghostbuster samples/test_123.png --plain

# Export only the cleaned black-on-white image for any external OCR tool
uv run ghostbuster samples/test_123.png -o restored.png --engine none
```

### 2. `ghost-detect` (Pure Computer-Vision Narrow-Blob Detector)
```bash
# Save clean black-on-white outline + red overlay on original frame
uv run ghost-detect samples/hello_human.png -o outline.png --overlay overlay.png

# Connected-component narrow-blob filter only
uv run ghost-detect samples/hello_human.png --method cc -o outline_cc.png

# Combine narrow-blob visualization with built-in CRNN OCR
uv run ghost-detect samples/hello_human.png --ocr -o outline.png
```

### 3. `ghost-ocr` (Standalone End-to-End CRNN + CTC OCR)
```bash
# Read hidden text directly with the custom PyTorch CRNN (no external OCR required)
uv run ghost-ocr samples/hello_human.png
uv run ghost-ocr path/to/ghost-message.mp4 --frame 30 --plain
```

### 4. Training From Scratch (Apple Silicon MPS / CUDA / CPU)
```bash
# Retrain GhostRestoreUNet v3 (640x352, 2-channel, Sobel edge loss)
uv run ghost-restore-train --epochs 16 --samples-per-epoch 1800

# Retrain GhostOCRNet (CRNN + CTC)
uv run ghost-ocr-train --epochs 12 --samples-per-epoch 8000
```
