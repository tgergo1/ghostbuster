"""CRNN (CNN + BiGRU + CTC) model for Ghost Font narrow-blob OCR."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .charset import NUM_CLASSES


class GhostOCRNet(nn.Module):
    """Lightweight CRNN for reading dotted/narrow-blob Ghost Font text lines.

    Input shape:  (B, 1, 64, W)
    Output shape: (T, B, num_classes) log-probabilities for CTC decoding, where T = W // 4.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, hidden_size: int = 256) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size

        self.cnn = nn.Sequential(
            # (B, 1, 64, W) -> (B, 32, 32, W/2)
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # (B, 32, 32, W/2) -> (B, 64, 16, W/4)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # (B, 64, 16, W/4) -> (B, 128, 8, W/4)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # (B, 128, 8, W/4) -> (B, 256, 4, W/4)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # (B, 256, 4, W/4) -> (B, 256, 1, W/4)
            nn.Conv2d(256, 256, kernel_size=(4, 1), padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.dropout = nn.Dropout(0.15)
        self.rnn = nn.GRU(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.15,
            batch_first=False,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)                 # (B, 256, 1, T)
        feat = feat.squeeze(2)             # (B, 256, T)
        feat = feat.permute(2, 0, 1)       # (T, B, 256)
        feat = self.dropout(feat)
        seq, _ = self.rnn(feat)            # (T, B, 2*H)
        logits = self.classifier(seq)      # (T, B, C)
        return F.log_softmax(logits, dim=-1)
