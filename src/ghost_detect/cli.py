"""Command-line interface for ghost-detect."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

from .detector import detect_narrow_blobs, load_frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghost-detect",
        description=(
            "Search a paused Ghost Font image or video frame for narrow/clipped "
            "boundary blobs that outline the hidden text."
        ),
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a static image (.png, .jpg, .webp) or video (.mp4, .mov, .webm).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path for the clean black-on-white outline image (default: <input_stem>_detected.png).",
    )
    parser.add_argument(
        "--overlay",
        type=Path,
        default=None,
        help="Optional output path for an overlay image highlighting narrow blobs in red on the original frame.",
    )
    parser.add_argument(
        "--method",
        choices=("morph", "cc", "both"),
        default="morph",
        help=(
            "Detection method: 'morph' (morphological opening residual, default; catches isolated "
            "and touching narrow slivers), 'cc' (connected components smaller/narrower than blob size), "
            "or 'both'."
        ),
    )
    parser.add_argument(
        "--blob-size",
        type=int,
        default=None,
        help="Characteristic full blob size in pixels (auto-detected if omitted; 3 on native 1280x720).",
    )
    parser.add_argument(
        "--polarity",
        choices=("auto", "dark", "light", "both"),
        default="auto",
        help="Blob polarity to analyze (default: auto).",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=30,
        help="Frame index to inspect when input is a video file (default: 30).",
    )
    parser.add_argument(
        "--border-margin",
        type=int,
        default=4,
        help="Pixels to ignore along the outer canvas border (default: 4).",
    )
    parser.add_argument(
        "--dilate",
        type=int,
        default=1,
        help="3x3 dilation iterations for output readability (default: 1; use 0 for raw pixels).",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Run the trained GhostOCRNet model on the detected narrow-blob mask to read the text.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/ghost_ocr.pt"),
        help="Path to trained OCR checkpoint (default: models/ghost_ocr.pt).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        frame, actual_frame = load_frame(args.input, frame_index=args.frame)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    result = detect_narrow_blobs(
        frame,
        blob_size=args.blob_size,
        method=args.method,
        polarity=args.polarity,
        border_margin=args.border_margin,
        dilate=args.dilate,
        frame_index=actual_frame,
    )

    output_path = args.output or args.input.with_name(f"{args.input.stem}_detected.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), result.outline_image)

    if args.overlay is not None:
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay), result.overlay_image)

    h, w = frame.shape[:2]
    frame_info = f" (frame {result.frame_index})" if result.frame_index is not None else ""
    print(f"Input:          {args.input}{frame_info} [{w}x{h}]")
    print(f"Polarity:       {result.polarity}")
    print(f"Blob size:      {result.blob_size}x{result.blob_size} px")
    print(f"Method:         {args.method}")
    print(f"Total blobs:    {result.total_blobs}")
    print(f"Narrow blobs:   {result.narrow_blobs}")
    print(f"Narrow pixels:  {result.narrow_pixel_count} ({result.narrow_ratio * 100:.2f}% of frame)")
    print(f"Saved outline:  {output_path}")
    if args.overlay is not None:
        print(f"Saved overlay:  {args.overlay}")

    if args.ocr:
        from .ocr.infer import GhostOCR

        ocr = GhostOCR(model_path=args.model)
        lines = ocr.recognize_mask(result.mask)
        print("OCR lines:")
        if not lines:
            print("  (no text lines detected)")
        for i, line in enumerate(lines, start=1):
            print(f"  [{i}] {line.text}  (conf={line.confidence * 100:.1f}%, bbox={line.bbox})")

    return 0


def ocr_main(argv: list[str] | None = None) -> int:
    """Standalone CLI that reads hidden text from a Ghost Font image or video frame."""
    parser = argparse.ArgumentParser(
        prog="ghost-ocr",
        description="Read hidden Ghost Font text from a static image or video frame using GhostOCRNet.",
    )
    parser.add_argument("input", type=Path, help="Path to image (.png/.jpg/.webp) or video (.mp4/.mov/.webm).")
    parser.add_argument("--model", type=Path, default=Path("models/ghost_ocr.pt"), help="Trained checkpoint path.")
    parser.add_argument("--frame", type=int, default=30, help="Frame index for video inputs (default: 30).")
    parser.add_argument("--blob-size", type=int, default=None, help="Override auto-detected blob size.")
    parser.add_argument("--method", choices=("morph", "cc", "both"), default="morph")
    parser.add_argument("--polarity", choices=("auto", "dark", "light", "both"), default="auto")
    parser.add_argument("--device", default="auto", help="Inference device: auto, mps, cuda, cpu.")
    parser.add_argument("--plain", action="store_true", help="Print only the recognized text.")
    args = parser.parse_args(argv)

    from .ocr.infer import GhostOCR

    try:
        ocr = GhostOCR(model_path=args.model, device=args.device)
        res = ocr.recognize_file(
            args.input,
            frame_index=args.frame,
            blob_size=args.blob_size,
            method=args.method,
            polarity=args.polarity,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.plain:
        print(res.text)
        return 0

    frame_info = f" (frame {res.detection.frame_index})" if res.detection.frame_index is not None else ""
    print(f"Input: {args.input}{frame_info}")
    if not res.lines:
        print("Recognized: (no text lines detected)")
        return 0
    for i, line in enumerate(res.lines, start=1):
        print(f"Line {i}: {line.text}  (conf={line.confidence * 100:.1f}%)")
    return 0


def restore_main(argv: list[str] | None = None) -> int:
    """Reconstruct solid black-on-white text from Ghost Font frames and optionally run off-the-shelf OCR."""
    parser = argparse.ArgumentParser(
        prog="ghost-restore",
        description=(
            "Reconstruct clean solid black-on-white text from a Ghost Font narrow-blob outline "
            "using GhostRestoreUNet, and optionally read it with Apple Vision or Tesseract."
        ),
    )
    parser.add_argument("input", type=Path, help="Path to image (.png/.jpg/.webp) or video (.mp4/.mov/.webm).")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the reconstructed clean black-on-white PNG.",
    )
    parser.add_argument(
        "--engine",
        choices=("tesseract", "vision", "none"),
        default="tesseract",
        help="Off-the-shelf OCR engine to run on the restored image (default: tesseract; use 'none' to only save image).",
    )
    parser.add_argument("--model", type=Path, default=Path("models/ghost_restore.pt"), help="Restore U-Net checkpoint.")
    parser.add_argument("--frame", type=int, default=30, help="Frame index for video inputs (default: 30).")
    parser.add_argument("--blob-size", type=int, default=None, help="Override auto-detected blob size.")
    parser.add_argument("--method", choices=("morph", "cc", "both"), default="morph")
    parser.add_argument("--polarity", choices=("auto", "dark", "light", "both"), default="auto")
    parser.add_argument("--threshold", type=float, default=0.5, help="Sigmoid threshold for solid text (default: 0.5).")
    parser.add_argument("--no-auto-scale", action="store_true", help="Disable 2D FFT automatic scale normalization.")
    parser.add_argument("--no-tta", action="store_true", help="Disable 3-pass flip test-time augmentation.")
    parser.add_argument("--device", default="auto", help="Inference device: auto, mps, cuda, cpu.")
    parser.add_argument("--plain", action="store_true", help="Print only the recognized OCR text.")
    args = parser.parse_args(argv)

    from .restore.infer import GhostRestorer

    try:
        restorer = GhostRestorer(model_path=args.model, device=args.device)
        res = restorer.restore_file(
            args.input,
            frame_index=args.frame,
            blob_size=args.blob_size,
            method=args.method,
            polarity=args.polarity,
            threshold=args.threshold,
            auto_scale=not args.no_auto_scale,
            tta=not args.no_tta,
            ocr_engine=None if args.engine == "none" else args.engine,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), res.restored_image)

    if args.plain:
        if res.ocr_text is not None:
            print(res.ocr_text)
        return 0

    frame_info = f" (frame {res.detection.frame_index})" if res.detection.frame_index is not None else ""
    print(f"Input:     {args.input}{frame_info}")
    if args.output is not None:
        print(f"Restored:  {args.output}")
    if res.ocr_engine is not None:
        print(f"OCR ({res.ocr_engine}):")
        if res.ocr_text:
            for line in res.ocr_text.splitlines():
                print(f"  {line}")
        else:
            print("  (no text recognized)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
