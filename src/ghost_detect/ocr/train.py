"""Training pipeline for GhostOCRNet on synthetic Ghost Font narrow-blob lines."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .charset import BLANK_IDX, CHARSET, NUM_CLASSES, ctc_greedy_decode, encode_text, levenshtein_distance
from .model import GhostOCRNet
from .synth import SyntheticGhostGenerator

DEFAULT_MODEL_PATH = Path("models/ghost_ocr.pt")


class OnTheFlyGhostDataset(Dataset):
    """Generates fresh synthetic Ghost Font line samples on each access."""

    def __init__(self, num_samples: int, img_height: int = 64, base_seed: int = 1000) -> None:
        self.num_samples = num_samples
        self.img_height = img_height
        self.base_seed = base_seed
        self._gen: SyntheticGhostGenerator | None = None
        self.epoch = 0

    def _get_gen(self) -> SyntheticGhostGenerator:
        if self._gen is None:
            self._gen = SyntheticGhostGenerator(img_height=self.img_height)
        return self._gen

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[np.ndarray, list[int], str]:
        gen = self._get_gen()
        seed = self.base_seed + self.epoch * 1_000_003 + idx * 31
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        img, text = gen.generate_sample(rng, np_rng)
        encoded = encode_text(text)
        return img, encoded, text


class FixedGhostDataset(Dataset):
    """Pre-generated deterministic validation dataset."""

    def __init__(self, num_samples: int, img_height: int = 64, seed: int = 999_999) -> None:
        gen = SyntheticGhostGenerator(img_height=img_height)
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        self.samples: list[tuple[np.ndarray, list[int], str]] = []
        for _ in range(num_samples):
            img, text = gen.generate_sample(rng, np_rng)
            self.samples.append((img, encode_text(text), text))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, list[int], str]:
        return self.samples[idx]


def collate_batch(
    batch: list[tuple[np.ndarray, list[int], str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Pad variable-width line images to the batch maximum width (multiple of 4)."""
    imgs, targets_list, texts = zip(*batch)
    h = imgs[0].shape[0]
    max_w = max(im.shape[1] for im in imgs)
    max_w = ((max_w + 3) // 4) * 4

    padded = np.zeros((len(imgs), 1, h, max_w), dtype=np.float32)
    input_lengths = []
    for i, im in enumerate(imgs):
        w = im.shape[1]
        padded[i, 0, :, :w] = im
        input_lengths.append(max(1, w // 4))

    flat_targets: list[int] = []
    target_lengths: list[int] = []
    for t in targets_list:
        flat_targets.extend(t)
        target_lengths.append(len(t))

    return (
        torch.from_numpy(padded),
        torch.tensor(flat_targets, dtype=torch.long),
        torch.tensor(input_lengths, dtype=torch.long),
        torch.tensor(target_lengths, dtype=torch.long),
        list(texts),
    )


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(
    model: GhostOCRNet,
    loader: DataLoader,
    device: torch.device,
    ctc_loss: nn.CTCLoss,
) -> tuple[float, float, float]:
    """Return (val_loss, cer, exact_line_acc)."""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    total_edits = 0
    total_chars = 0
    exact_matches = 0
    total_lines = 0

    for x, targets, input_lengths, target_lengths, texts in loader:
        x = x.to(device)
        log_probs = model(x)
        # Run CTCLoss on CPU for guaranteed stability across MPS/CUDA/CPU
        loss = ctc_loss(log_probs.cpu(), targets, input_lengths, target_lengths)
        total_loss += float(loss.item())
        total_batches += 1

        lp_np = log_probs.cpu().numpy()  # (T, B, C)
        for b, gt in enumerate(texts):
            t_len = int(input_lengths[b].item())
            pred, _ = ctc_greedy_decode(lp_np[:t_len, b, :])
            total_edits += levenshtein_distance(pred, gt)
            total_chars += max(1, len(gt))
            if pred == gt:
                exact_matches += 1
            total_lines += 1

    avg_loss = total_loss / max(1, total_batches)
    cer = total_edits / max(1, total_chars)
    acc = exact_matches / max(1, total_lines)
    return avg_loss, cer, acc


def train_model(
    *,
    epochs: int = 12,
    samples_per_epoch: int = 8000,
    val_samples: int = 400,
    batch_size: int = 48,
    lr: float = 1.5e-3,
    hidden_size: int = 256,
    img_height: int = 64,
    num_workers: int = 4,
    device_name: str = "auto",
    output_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    device = select_device(device_name)
    print(f"Training GhostOCRNet on device={device} (epochs={epochs}, samples/epoch={samples_per_epoch}, batch={batch_size})")

    t0 = time.time()
    val_ds = FixedGhostDataset(num_samples=val_samples, img_height=img_height)
    print(f"Generated {val_samples} validation lines in {time.time() - t0:.1f}s")

    train_ds = OnTheFlyGhostDataset(num_samples=samples_per_epoch, img_height=img_height)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_batch,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )

    model = GhostOCRNet(num_classes=NUM_CLASSES, hidden_size=hidden_size).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    ctc_loss = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    best_cer = float("inf")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_ds.epoch = epoch
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        steps = 0

        for x, targets, input_lengths, target_lengths, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad(set_to_none=True)
            log_probs = model(x)
            # Compute CTC loss on CPU (exact & supported on all PyTorch builds)
            loss = ctc_loss(log_probs.cpu(), targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            steps += 1

        train_loss = running_loss / max(1, steps)
        val_loss, val_cer, val_acc = evaluate(model, val_loader, device, ctc_loss)
        elapsed = time.time() - ep_t0

        saved_mark = ""
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "charset": CHARSET,
                    "img_height": img_height,
                    "hidden_size": hidden_size,
                    "val_cer": val_cer,
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
                output_path,
            )
            saved_mark = "  *saved*"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:4.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_CER={val_cer * 100:5.2f}% | val_exact={val_acc * 100:5.2f}%{saved_mark}",
            flush=True,
        )

    print(f"Best validation CER: {best_cer * 100:.2f}% -> {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ghost-ocr-train",
        description="Train a CRNN+CTC OCR model to read Ghost Font narrow-blob outlines.",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs (default: 12).")
    parser.add_argument("--samples-per-epoch", type=int, default=8000, help="Synthetic lines per epoch (default: 8000).")
    parser.add_argument("--val-samples", type=int, default=400, help="Validation lines (default: 400).")
    parser.add_argument("--batch-size", type=int, default=48, help="Batch size (default: 48).")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Max learning rate (default: 1.5e-3).")
    parser.add_argument("--hidden-size", type=int, default=256, help="BiGRU hidden size (default: 256).")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (default: 4).")
    parser.add_argument("--device", default="auto", help="Device: auto, mps, cuda, cpu (default: auto).")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_MODEL_PATH, help="Output checkpoint path.")
    args = parser.parse_args(argv)

    train_model(
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_size=args.hidden_size,
        num_workers=args.workers,
        device_name=args.device,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
