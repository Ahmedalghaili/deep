"""Phase 1: dataset analysis — counts, imbalance, resolution, corruption, leakage, samples."""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dr.data import ROOT, CLASSMAP, IDX_TO_CLASS, list_split, file_hash, build_cache

OUT = os.path.join(ROOT, "results", "dataset_analysis"); os.makedirs(OUT, exist_ok=True)
report = {"class_to_idx": CLASSMAP}
hashes = defaultdict(list); names = defaultdict(list)
for split in ("train", "val"):
    items = list_split(split)
    cnt = Counter(IDX_TO_CLASS[l] for _, l in items)
    sizes, modes, bad, stats = Counter(), Counter(), [], []
    for p, l in items:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                sizes[im.size] += 1; modes[im.mode] += 1
                small = np.asarray(im.convert("RGB").resize((256, 256)), dtype=np.float32)
                stats.append((small.mean(), small.std(), (small.max(2) < 15).mean()))
        except Exception as e:
            bad.append((p, str(e)))
        hashes[file_hash(p)].append(f"{split}/{IDX_TO_CLASS[l]}/{os.path.basename(p)}")
        names[os.path.basename(p)].append(f"{split}/{IDX_TO_CLASS[l]}")
    st = np.array(stats)
    report[split] = {"total": len(items), "per_class": dict(cnt),
                     "imbalance_ratio_max_min": max(cnt.values()) / max(1, min(cnt.values())),
                     "sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()}, "modes": dict(modes),
                     "corrupted": bad,
                     "brightness_mean": float(st[:, 0].mean()), "brightness_min": float(st[:, 0].min()),
                     "brightness_max": float(st[:, 0].max()),
                     "black_border_fraction_mean": float(st[:, 2].mean())}
dups = {h: v for h, v in hashes.items() if len(v) > 1}
report["exact_duplicate_files"] = dups
report["cross_split_exact_duplicates"] = {h: v for h, v in dups.items()
                                          if len({x.split('/')[0] for x in v}) > 1}
report["same_filename_different_location"] = {n: v for n, v in names.items() if len(v) > 1}

# near-duplicate check on 32x32 grayscale thumbnails of the eval-resized images
caches = {s: build_cache(s) for s in ("train", "val")}
def thumbs(c):
    import torch.nn.functional as F
    t = F.interpolate(c["images"].float().mean(1, keepdim=True), size=(32, 32), mode="area").flatten(1)
    t = t - t.mean(1, keepdim=True); return t / t.norm(dim=1, keepdim=True)
tt, tv = thumbs(caches["train"]), thumbs(caches["val"])
sim = tv @ tt.T
near = []
for i in range(sim.shape[0]):
    j = int(sim[i].argmax())
    if sim[i, j] > 0.995:
        near.append({"val": caches["val"]["paths"][i], "train": caches["train"]["paths"][j], "corr": float(sim[i, j])})
report["near_duplicates_val_vs_train(corr>0.995)"] = near
report["max_val_train_thumbnail_corr"] = float(sim.max())
json.dump(report, open(os.path.join(OUT, "dataset_report.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in report.items() if k not in ("same_filename_different_location",)}, indent=1)[:4000])
print("same filename in >1 location:", len(report["same_filename_different_location"]))

# plots: class distribution
fig, ax = plt.subplots(figsize=(7, 4)); w = 0.4; x = np.arange(5)
for k, split in enumerate(("train", "val")):
    ax.bar(x + (k - 0.5) * w, [report[split]["per_class"].get(IDX_TO_CLASS[i], 0) for i in range(5)], w, label=split)
ax.set_xticks(x, [f"{i}:{IDX_TO_CLASS[i]}" for i in range(5)]); ax.set_ylabel("images"); ax.legend()
ax.set_title("Class distribution"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "class_distribution.png"), dpi=120)
# sample grid (as seen by the evaluator: 512x512 squashed)
c = caches["train"]; fig, axes = plt.subplots(5, 4, figsize=(10, 12.5))
for i in range(5):
    idx = (c["labels"] == i).nonzero().flatten()[:4]
    for j, k in enumerate(idx):
        axes[i, j].imshow(c["images"][k].permute(1, 2, 0).numpy()); axes[i, j].axis("off")
        axes[i, j].set_title(f"{IDX_TO_CLASS[i]}\n{os.path.basename(c['paths'][k])}", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "samples_per_class.png"), dpi=90)
print("saved to", OUT)
