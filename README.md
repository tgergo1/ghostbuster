# Ghost Buster

Detects, reconstructs, and reads hidden text from paused [Ghost Font](https://www.mixfont.com/ghost-font) images or single video frames.

### Quick Start

```bash
# Reconstruct solid black-on-white text and read it with Tesseract (default)
uv run ghostbuster samples/hello_human.png -o restored.png

# Use macOS Apple Vision instead of Tesseract
uv run ghostbuster samples/hello_human.png --engine vision
```

## Why it works

In Ghost Font, the stippled texture is built from uniform square blobs (e.g., `3×3` px on native `1280×720` output). Where the text mask clips the moving foreground and background textures, full blobs are sliced into `1–2` px narrow slivers. Isolating blobs narrower than the characteristic blob size (via morphological opening residual `bw - open(bw, k×k)` or connected-component filtering) strips away the background noise and leaves a clean outline of the hidden message from a single static frame.

## Usage

```bash
# Run on a single static frame (PNG/JPG/WebP)
uv run ghost-detect samples/hello_human.png -o out_outline.png --overlay out_overlay.png

# Run directly on a downloaded Ghost Font MP4 (inspects a single frame)
uv run ghost-detect path/to/ghost-message.mp4 --frame 30 -o out_outline.png

# Use pure connected-component narrow-blob filtering instead of morphological residual
uv run ghost-detect samples/hello_human.png --method cc -o out_cc.png
```

### Key options

- `--method {morph,cc,both}`: `morph` (default) catches both standalone narrow blobs and narrow slivers touching full blobs; `cc` selects only isolated small/narrow connected components.
- `--blob-size K`: Override auto-detected blob size (`3` on native `1280×720`).
- `--polarity {auto,dark,light,both}`: Automatically handles normal and inverted (white-on-black) frames.
- `--frame N`: Frame index to extract when the input is a video file (default: `30`).
- `--overlay PATH`: Save an overlay image highlighting the detected narrow blobs in red on top of the original frame.
- `--border-margin PX`: Ignore outer canvas edge wrap-around seams (default: `4`).
- `--dilate N`: Dilate detected narrow slivers for readability (default: `1`; `0` for raw pixels).
- `--ocr`: Run the trained `GhostOCRNet` model on the detected narrow-blob mask to print recognized text.

## OCR Model (`GhostOCRNet`)

Includes a PyTorch CRNN (CNN + 2-layer BiGRU + CTC) trained purely on synthetic `3×3` stippled Ghost Font narrow-blob outlines across bold sans-serif fonts.

```bash
# Read hidden text directly from a static image or video frame
uv run ghost-ocr samples/hello_human.png
uv run ghost-ocr path/to/ghost-message.mp4 --frame 30

# Plain text output only
uv run ghost-ocr samples/test_123.png --plain

# Retrain the OCR model from scratch (uses Apple Silicon MPS / CUDA / CPU automatically)
uv run ghost-ocr-train --epochs 12 --samples-per-epoch 8000
```

## Text Restoration for Off-the-Shelf OCR (`GhostRestoreUNet` v3)

Instead of training an end-to-end OCR recognizer, `GhostRestoreUNet` is a 12.66M-parameter 5-level Residual + SE + ASPP U-Net (`640×352`) whose sole job is converting Ghost Font frames into crisp, solid black-on-white text for standard OCR engines (Tesseract or macOS Apple Vision).

Key v3 features:
- **2-channel input:** `[narrow_blob_outline, mod-6_lattice_phase_interior]` — exploits Ghost Font's `6×6`-cell jittered `3×3` stipple physics (2 forbidden `mod 6` residues in the background) to reveal solid letter interiors whenever foreground/background phases differ, while seamlessly falling back to the narrow-blob outline when phases coincide.
- **2D FFT automatic scale normalization:** detects non-native screenshot scales (`1.5×`, `2×`, etc.) via sub-bin parabolic FFT peak estimation and resamples back to exact `6px` cell period (`3×3` blobs) automatically.
- **Sobel edge-aware loss + 3-pass flip TTA + speck cleanup:** produces sharp, clean letter corners without stray dots.
- **Compression & layout robustness:** trained with JPEG/H.264 re-compression artifacts, 1–4 line wrapped messages (`58–320px`), mixed/lowercase text, grid-aligned missing edges, and `3px`-dash scrolling seams.

```bash
# Reconstruct solid black-on-white text and read it with Tesseract (default)
uv run ghost-restore samples/hello_human.png -o restored.png

# Use macOS Apple Vision instead of Tesseract
uv run ghost-restore samples/hello_human.png --engine vision

# Works automatically on rescaled screenshots and JPEG re-compressed frames
uv run ghost-restore samples/hello_human_1p5x.png
uv run ghost-restore samples/hello_human_jpg65.jpg

# Only export the cleaned image for any external OCR tool
uv run ghost-restore samples/test_123.png -o restored.png --engine none

# Retrain the restoration U-Net
uv run ghost-restore-train --epochs 16 --samples-per-epoch 1800
```
