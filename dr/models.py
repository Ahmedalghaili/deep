"""Model definitions. Everything the network needs beyond the official evaluate.py
transform (Resize(512,512) -> ToTensor -> ImageNet Normalize) lives *inside* the module,
so the exported TorchScript file works with the unchanged official evaluator.

Input : float tensor [B,3,512,512], ImageNet-normalized (exactly what evaluate.py feeds)
Output: float tensor [B,5] scores; evaluate.py takes argmax -> class index (class_to_idx.txt order)
"""
from typing import List

import timm
import torch
import torch.nn.functional as F
from torch import nn

NUM_CLASSES = 5


def create_backbone(name: str, pretrained: bool = True, drop_path: float = 0.1):
    kw = dict(pretrained=pretrained, num_classes=0, scriptable=True, exportable=True)
    if drop_path > 0:
        kw["drop_path_rate"] = drop_path
    try:
        m = timm.create_model(name, **kw)
    except TypeError:  # some archs do not take drop_path_rate
        kw.pop("drop_path_rate", None)
        m = timm.create_model(name, **kw)
    return m, m.num_features


class DRNet(nn.Module):
    """backbone -> dropout -> head.

    head='ce'      : 5 logits.
    head='ordinal' : 1 regression output r (grade on a 0..4 scale); scores_k = -(r-k)^2, so argmax
                     is the nearest grade. Lets us train with a distance-aware (ordinal) loss while
                     staying compatible with evaluate.py's argmax.
    in_size        : internal resolution. If != 512 the (already normalized) input is bilinearly
                     resized inside the model. Upsampling cannot add information but gives the CNN
                     larger feature maps for tiny lesions (microaneurysms are ~1-3 px at 512).
    tta            : 0 = none, 1 = average over {id, hflip}, 2 = {id, hflip, vflip, hvflip}.
    preproc        : 'none' or 'ben' (Ben Graham, Kaggle DR 2015): img <- 4*img - 4*GaussianBlur(img) + 0.5,
                     done on the de-normalized [0,1] image inside the model, then re-normalized. Removes
                     illumination differences and enhances local contrast (lesions, vessels).
    """

    def __init__(self, backbone: nn.Module, feat_dim: int, head: str = "ce", in_size: int = 512,
                 dropout: float = 0.3, tta: int = 0, preproc: str = "none"):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.ordinal = head == "ordinal"
        self.fc = nn.Linear(feat_dim, 1 if self.ordinal else NUM_CLASSES)
        self.in_size = in_size
        self.tta = tta
        self.ben = preproc == "ben"
        sigma = in_size / 30.0  # ~ Graham's sigma = radius/30 ... scaled to the image side
        r = int(3 * sigma)
        k = torch.exp(-(torch.arange(-r, r + 1, dtype=torch.float32) ** 2) / (2 * sigma ** 2))
        self.register_buffer("gk", (k / k.sum()).view(1, 1, 1, -1).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("grades", torch.arange(NUM_CLASSES, dtype=torch.float32), persistent=False)

    def raw(self, x: torch.Tensor) -> torch.Tensor:
        """Head output before decoding: [B,5] logits or [B,1] regression."""
        if x.shape[-1] != self.in_size or x.shape[-2] != self.in_size:
            x = F.interpolate(x, size=[self.in_size, self.in_size], mode="bilinear", align_corners=False)
        if self.ben:
            img = x * self.std + self.mean
            r = self.gk.shape[-1] // 2
            b = F.conv2d(F.pad(img, [r, r, 0, 0], mode="reflect"), self.gk, groups=3)
            b = F.conv2d(F.pad(b, [0, 0, r, r], mode="reflect"), self.gk.transpose(2, 3), groups=3)
            img = torch.clamp(4.0 * img - 4.0 * b + 0.5, 0.0, 1.0)
            x = (img - self.mean) / self.std
        f = self.drop(self.backbone(x))
        # == self.fc(f), written as matmul + bias: torch 1.12's CUDA fuser (used on the KFlow server)
        # prints a warning for aten::linear in TorchScript graphs, which breaks the platform's JSON parsing.
        return torch.matmul(f, self.fc.weight.t()) + self.fc.bias

    def decode(self, out: torch.Tensor) -> torch.Tensor:
        """Map head output to [B,5] scores whose argmax is the predicted class."""
        if self.ordinal:
            return -(out - self.grades.view(1, -1)) ** 2
        return torch.log_softmax(out, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tta == 0:
            return self.decode(self.raw(x))
        views: List[torch.Tensor] = [x, torch.flip(x, [3])]
        if self.tta >= 2:
            views.append(torch.flip(x, [2]))
            views.append(torch.flip(x, [2, 3]))
        if self.ordinal:  # average the regression value, then decode
            r = self.raw(views[0])
            for v in views[1:]:
                r = r + self.raw(v)
            return self.decode(r / float(len(views)))
        p = torch.softmax(self.raw(views[0]), dim=1)
        for v in views[1:]:
            p = p + torch.softmax(self.raw(v), dim=1)
        return torch.log(p / float(len(views)) + 1e-8)


class Ensemble(nn.Module):
    """Average class probabilities of several DRNets (each may use its own in_size/TTA)."""

    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.zeros(x.shape[0], 5, device=x.device, dtype=x.dtype)  # 5 = NUM_CLASSES (TorchScript can't read globals)
        for m in self.models:
            p = p + torch.softmax(m(x), dim=1)
        return torch.log(p / float(len(self.models)) + 1e-8)


def build_model(cfg: dict, pretrained: bool = True) -> DRNet:
    bb, dim = create_backbone(cfg["backbone"], pretrained, cfg.get("drop_path", 0.1))
    return DRNet(bb, dim, head=cfg.get("head", "ce"), in_size=cfg.get("in_size", 512),
                 dropout=cfg.get("dropout", 0.3), tta=0, preproc=cfg.get("preproc", "none"))
