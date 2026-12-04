"""Imbalance- and ordinal-aware losses. Each is selected by name so experiments vary one thing at a time."""
import math

import torch
import torch.nn.functional as F
from torch import nn


def class_weights(counts, mode: str, beta: float = 0.999):
    counts = torch.as_tensor(counts, dtype=torch.float32)
    if mode == "inverse":            # w_c ∝ 1/n_c
        w = 1.0 / counts
    elif mode == "sqrt_inverse":     # milder
        w = 1.0 / counts.sqrt()
    elif mode == "class_balanced":   # Cui et al. 2019, effective number of samples
        w = (1 - beta) / (1 - torch.pow(beta, counts))
    else:
        return None
    return w / w.sum() * len(counts)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma, self.ls = gamma, label_smoothing
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, y):
        ce = F.cross_entropy(logits, y, weight=self.weight, reduction="none", label_smoothing=self.ls)
        pt = torch.softmax(logits, 1).gather(1, y[:, None]).squeeze(1)
        return ((1 - pt) ** self.gamma * ce).mean()


class OrdinalRegressionLoss(nn.Module):
    """Smooth-L1 on the grade value (head='ordinal'). Penalises 0->4 errors more than 0->1."""

    def __init__(self, weight=None):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, out, y):
        l = F.smooth_l1_loss(out.squeeze(1), y.float(), reduction="none")
        if self.weight is not None:
            l = l * self.weight[y]
        return l.mean()


def build_loss(cfg, counts):
    w = class_weights(counts, cfg.get("class_weight", "none"))
    name = cfg.get("loss", "ce")
    if cfg.get("head", "ce") == "ordinal":
        return OrdinalRegressionLoss(w)
    if name == "ce":
        return nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.get("label_smoothing", 0.0))
    if name == "focal":
        return FocalLoss(cfg.get("focal_gamma", 2.0), w, cfg.get("label_smoothing", 0.0))
    raise ValueError(name)
