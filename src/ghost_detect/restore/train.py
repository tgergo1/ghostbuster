"""Training script for GhostRestoreUNet v3 (2-channel 640x352 Residual-SE-ASPP U-Net + Sobel edge loss + EMA)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..ocr.train import select_device
from .model import GhostRestoreUNet
from .synth import SyntheticFrameGenerator

DEFAULT_RESTORE_MODEL_PATH = Path("models/ghost_restore.pt")


class OnTheFlyFrameDataset(Dataset):
    def __init__(self, num_samples: int, target_h: int = 352, target_w: int = 640, base_seed: int = 9000) -> None:
        self.num_samples = num_samples
        self.target_h = target_h
        self.target_w = target_w
        self.base_seed = base_seed
        self.epoch = 0
        self._gen: SyntheticFrameGenerator | None = None

    def _get_gen(self) -> SyntheticFrameGenerator:
        if self._gen is None:
            self._gen = SyntheticFrameGenerator(target_h=self.target_h, target_w=self.target_w)
        return self._gen

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = self._get_gen()
        seed = self.base_seed + self.epoch * 1_000_003 + idx * 41
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        inp, tgt = gen.generate_pair(rng, np_rng)
        return torch.from_numpy(inp), torch.from_numpy(tgt[None, :, :])


class FixedFrameDataset(Dataset):
    def __init__(self, num_samples: int, target_h: int = 352, target_w: int = 640, seed: int = 888_888) -> None:
        gen = SyntheticFrameGenerator(target_h=target_h, target_w=target_w)
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(num_samples):
            self.pairs.append(gen.generate_pair(rng, np_rng))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        inp, tgt = self.pairs[idx]
        return torch.from_numpy(inp), torch.from_numpy(tgt[None, :, :])


class _EdgeAwareLoss(nn.Module):
    """BCEWithLogits + Soft Dice + Sobel boundary L1 loss for crisp letter corners."""

    def __init__(self, edge_weight: float = 0.5) -> None:
        super().__init__()
        self.edge_weight = edge_weight
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        ky = kx.t()
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3))

    def _grad_mag(self, t: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(t, self.sobel_x, padding=1)
        gy = F.conv2d(t, self.sobel_y, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_loss = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
        edge_loss = F.l1_loss(self._grad_mag(probs), self._grad_mag(targets))
        return bce + dice_loss + self.edge_weight * edge_loss


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(decay).add_(p, alpha=1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.copy_(b)


@torch.no_grad()
def evaluate_restore(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_inter = 0.0
    total_union = 0.0
    total_pred = 0.0
    total_tgt = 0.0
    batches = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        total_loss += float(criterion(logits, y).item())
        pred = (torch.sigmoid(logits) > 0.5).float()
        inter = float((pred * y).sum().item())
        p_sum = float(pred.sum().item())
        t_sum = float(y.sum().item())
        total_inter += inter
        total_pred += p_sum
        total_tgt += t_sum
        total_union += p_sum + t_sum - inter
        batches += 1

    avg_loss = total_loss / max(1, batches)
    dice = (2.0 * total_inter + 1e-6) / (total_pred + total_tgt + 1e-6)
    iou = (total_inter + 1e-6) / (total_union + 1e-6)
    return avg_loss, dice, iou


def train_restore_model(
    *,
    epochs: int = 16,
    samples_per_epoch: int = 1800,
    val_samples: int = 140,
    batch_size: int = 12,
    lr: float = 1.5e-3,
    base_channels: int = 36,
    target_h: int = 352,
    target_w: int = 640,
    ema_decay: float = 0.995,
    num_workers: int = 4,
    device_name: str = "auto",
    output_path: Path = DEFAULT_RESTORE_MODEL_PATH,
) -> Path:
    device = select_device(device_name)
    print(
        f"Training GhostRestoreUNet v3 on device={device} "
        f"(epochs={epochs}, samples/epoch={samples_per_epoch}, size={target_w}x{target_h}, 2-ch, batch={batch_size})"
    )

    t0 = time.time()
    val_ds = FixedFrameDataset(num_samples=val_samples, target_h=target_h, target_w=target_w)
    print(f"Generated {val_samples} validation frames in {time.time() - t0:.1f}s")

    train_ds = OnTheFlyFrameDataset(num_samples=samples_per_epoch, target_h=target_h, target_w=target_w)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = GhostRestoreUNet(in_channels=2, base_channels=base_channels).to(device)
    ema_model = copy.deepcopy(model).to(device)
    criterion = _EdgeAwareLoss(edge_weight=0.5).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.10,
    )

    best_dice = -1.0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_ds.epoch = epoch
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        steps = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            _update_ema(ema_model, model, decay=ema_decay)

            running_loss += float(loss.item())
            steps += 1

        train_loss = running_loss / max(1, steps)
        val_loss, val_dice, val_iou = evaluate_restore(model, val_loader, device, criterion)
        ema_loss, ema_dice, ema_iou = evaluate_restore(ema_model, val_loader, device, criterion)
        elapsed = time.time() - ep_t0

        use_ema = ema_dice >= val_dice
        eval_dice = ema_dice if use_ema else val_dice
        eval_iou = ema_iou if use_ema else val_iou
        eval_loss = ema_loss if use_ema else val_loss
        chosen = ema_model if use_ema else model

        saved_mark = ""
        if eval_dice > best_dice:
            best_dice = eval_dice
            torch.save(
                {
                    "state_dict": chosen.state_dict(),
                    "in_channels": 2,
                    "base_channels": base_channels,
                    "target_h": target_h,
                    "target_w": target_w,
                    "val_dice": eval_dice,
                    "val_iou": eval_iou,
                    "epoch": epoch,
                    "ema": use_ema,
                },
                output_path,
            )
            saved_mark = f"  *saved ({'ema' if use_ema else 'raw'})*"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:4.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={eval_loss:.4f} | "
            f"val_Dice={eval_dice * 100:5.2f}% | val_IoU={eval_iou * 100:5.2f}%{saved_mark}",
            flush=True,
        )

    print(f"Best validation Dice: {best_dice * 100:.2f}% -> {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ghost-restore-train",
        description="Train GhostRestoreUNet v3 (2-channel 640x352 + Sobel edge loss + EMA).",
    )
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--samples-per-epoch", type=int, default=1800)
    parser.add_argument("--val-samples", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--base-channels", type=int, default=36)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_RESTORE_MODEL_PATH)
    args = parser.parse_args(argv)

    train_restore_model(
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        val_samples=args.val_samples,
        batch_size=args.batch_size,
        lr=args.lr,
        base_channels=args.base_channels,
        num_workers=args.workers,
        device_name=args.device,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
