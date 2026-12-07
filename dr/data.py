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


# ---------------------------------------------------------------- external data
EXT_CACHE = os.environ.get("DR_EXT_CACHE", os.path.join(os.path.dirname(ROOT), "external_data", "cache"))


def _thumbs_from_cache(c):
    import torch.nn.functional as Fn
    g = c["images"].float().mean(1, keepdim=True)
    return Fn.interpolate(g, size=(32, 32), mode="area").squeeze(1).numpy()


def load_external(src, split, idrid_caches=(), dup_thr=0.97):
    """Return (memmap images [N,3,512,512] uint8, labels tensor, kept indices) for one source/split.
    Images that look like any IDRiD train/val image are dropped: 32x32 grey thumbnails, minus the mean
    thumbnail (removes the shared round-fundus shape), correlation > dup_thr."""
    meta = json.load(open(os.path.join(EXT_CACHE, f"{src}_meta.json")))
    x = np.load(os.path.join(EXT_CACHE, f"{src}_512.npy"), mmap_mode="r")
    keep = np.array([i for i, s in enumerate(meta["split"]) if s == split])
    if idrid_caches and len(keep):
        def z(a):
            a = a.reshape(len(a), -1).astype(np.float32)
            a -= a.mean(1, keepdims=True)
            return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
        ext = np.load(os.path.join(EXT_CACHE, f"{src}_thumbs.npy"))[keep].astype(np.float32)
        ref = np.concatenate([_thumbs_from_cache(c) for c in idrid_caches]).astype(np.float32)
        mean = np.concatenate([ext, ref]).mean(0)
        ext, ref = z(ext - mean), z(ref - mean)
        mx = np.concatenate([(ext[i:i + 4096] @ ref.T).max(1) for i in range(0, len(ext), 4096)])
        if (mx > dup_thr).any():
            print(f"  {src}/{split}: dropped {(mx > dup_thr).sum()} near-duplicates of IDRiD images")
        keep = keep[mx <= dup_thr]
    labels = torch.tensor([meta["labels"][i] for i in keep])
    return x, labels, keep


class MemmapDataset(Dataset):
    def __init__(self, x, labels, idx, aug=None):
        self.x, self.y, self.idx, self.aug = x, labels, idx, aug
        self.norm = v2.Normalize(MEAN, STD)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.x[self.idx[i]]))
        if self.aug is not None:
            x = self.aug(x)
        return self.norm(x.float() / 255.0), self.y[i]
