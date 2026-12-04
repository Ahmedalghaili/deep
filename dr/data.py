"""Data loading. Images are cached at exactly the official evaluation resize
(PIL -> transforms.Resize((512,512))) so training sees the same pixels as evaluate.py."""
import hashlib, json, os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSMAP = json.loads(open(os.path.join(ROOT, "class_to_idx.txt")).read())
IDX_TO_CLASS = {v: k for k, v in CLASSMAP.items()}
CACHE_DIR = os.path.join(ROOT, "cache")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EVAL_SIZE = 512


def list_split(split):
    """Return [(path, label)] for a split, using the official class map."""
    d = os.path.join(ROOT, split)
    items = []
    for cls, idx in sorted(CLASSMAP.items(), key=lambda kv: kv[1]):
        cdir = os.path.join(d, cls)
        if not os.path.isdir(cdir):
            continue
        for f in sorted(os.listdir(cdir)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                items.append((os.path.join(cdir, f), idx))
    return items


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cache(split):
    """Cache uint8 [N,3,512,512] produced by the official eval resize."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    items = list_split(split)
    out = os.path.join(CACHE_DIR, f"{split}_{EVAL_SIZE}.pt")
    if os.path.exists(out):
        c = torch.load(out)
        if c["paths"] == [os.path.relpath(p, ROOT) for p, _ in items]:
            return c
    resize = transforms.Resize((EVAL_SIZE, EVAL_SIZE))
    imgs = []
    for p, _ in items:
        im = resize(Image.open(p).convert("RGB"))
        imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
    c = {"images": torch.stack(imgs), "labels": torch.tensor([l for _, l in items]),
         "paths": [os.path.relpath(p, ROOT) for p, _ in items]}
    torch.save(c, out)
    return c


def build_train_aug(strength="medium"):
    """Fundus-appropriate augmentation on uint8 512x512 tensors (before normalize).
    Fundus images have no canonical orientation -> flips + full rotation are label-preserving."""
    s = {"light": (15, 0.1, 0.95, 0.0), "medium": (180, 0.2, 0.85, 0.02),
         "strong": (180, 0.3, 0.75, 0.05)}[strength]
    rot, cj, min_scale, hue = s
    ops = [v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
           v2.RandomRotation(rot, interpolation=v2.InterpolationMode.BILINEAR)]
    if min_scale < 1.0:
        ops.append(v2.RandomResizedCrop(EVAL_SIZE, scale=(min_scale, 1.0), ratio=(0.9, 1.1), antialias=True))
    ops.append(v2.ColorJitter(brightness=cj, contrast=cj, saturation=cj / 2, hue=hue))
    return v2.Compose(ops)


class CachedDataset(Dataset):
    def __init__(self, cache, aug=None):
        self.x, self.y, self.aug = cache["images"], cache["labels"], aug
        self.norm = v2.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.aug is not None:
            x = self.aug(x)
        x = self.norm(x.float() / 255.0)
        return x, self.y[i]
