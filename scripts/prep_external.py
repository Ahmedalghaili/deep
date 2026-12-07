"""Preprocess external DR grading datasets into the competition's image framing.

Competition images are cropped to the fundus and padded to a black square (~3416 px),
then evaluate.py resizes them to 512x512. We do the same for every external image:
crop to the non-black bounding box -> pad to a centred black square -> resize 512.

Output per source (in <ext>/cache/): <src>_512.u8 (uint8 memmap [N,3,512,512]) and
<src>_meta.json (names, labels, split, 32x32 grey thumbnails for duplicate checks).
APTOS: a stratified 20% hold-out ("test") is never used for training.

Usage: python scripts/prep_external.py aptos messidor2 ddr eyepacs
"""
import io, json, os, sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

EXT = os.environ.get("DR_EXT", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "external_data"))
OUT = os.path.join(EXT, "cache")
S = 512


def frame(im):
    """Crop to fundus bounding box, pad to a centred square, resize to 512."""
    im = im.convert("RGB")
    small = np.asarray(im.convert("L").resize((256, int(256 * im.height / im.width) or 1)))
    m = small > 15
    rows, cols = np.where(m.mean(1) > 0.02)[0], np.where(m.mean(0) > 0.02)[0]
    if len(rows) > 10 and len(cols) > 10:
        sx, sy = im.width / small.shape[1], im.height / small.shape[0]
        box = (int(cols[0] * sx), int(rows[0] * sy), int((cols[-1] + 1) * sx), int((rows[-1] + 1) * sy))
        im = im.crop(box)
    side = max(im.size)
    sq = Image.new("RGB", (side, side))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    out = sq.resize((S, S), Image.BILINEAR)
    thumb = np.asarray(out.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.uint8)
    return np.asarray(out, dtype=np.uint8).transpose(2, 0, 1).copy(), thumb


def load_path(p):
    return frame(Image.open(p))


def load_bytes(b):
    return frame(Image.open(io.BytesIO(b)))


def items_aptos():
    import csv
    d = os.path.join(EXT, "aptos_full")
    rows = list(csv.DictReader(open(os.path.join(d, "train.csv"))))
    names = [r["id_code"] for r in rows]
    labels = [int(r["diagnosis"]) for r in rows]
    rng = np.random.RandomState(0)
    split = ["train"] * len(rows)
    for c in range(5):  # stratified 20% hold-out
        idx = [i for i, l in enumerate(labels) if l == c]
        rng.shuffle(idx)
        for i in idx[: round(0.2 * len(idx))]:
            split[i] = "test"
    srcs = [os.path.join(d, "train_images", n + ".png") for n in names]
    return names, labels, split, srcs, load_path


def items_ddr():
    d = os.path.join(EXT, "ddr", "DR_grading")
    names, labels, split, srcs = [], [], [], []
    for sp in ("train", "valid", "test"):
        for line in open(os.path.join(d, sp + ".txt")):
            parts = line.split()
            if len(parts) != 2 or int(parts[1]) > 4:  # 5 = ungradable
                continue
            p = os.path.join(d, sp, parts[0])
            if os.path.exists(p):
                names.append(parts[0]); labels.append(int(parts[1])); split.append("train"); srcs.append(p)
    return names, labels, split, srcs, load_path


def items_parquet(sub, label_col):
    import pyarrow.parquet as pq
    d = os.path.join(EXT, sub, "data")
    names, labels, srcs = [], [], []
    for f in sorted(os.listdir(d)):
        t = pq.read_table(os.path.join(d, f), columns=["image", label_col]).to_pydict()
        for i, (im, l) in enumerate(zip(t["image"], t[label_col])):
            names.append(f"{f}:{i}"); labels.append(int(l)); srcs.append(im["bytes"])
    return names, labels, ["train"] * len(names), srcs, load_bytes


SOURCES = {
    "aptos": items_aptos,
    "ddr": items_ddr,
    "messidor2": lambda: items_parquet("messidor2", "label"),
    "eyepacs": lambda: items_parquet("eyepacs", "label_code"),
}


def run(src):
    names, labels, split, srcs, fn = SOURCES[src]()
    n = len(names)
    print(f"{src}: {n} images, label counts {np.bincount(labels, minlength=5).tolist()}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    mm = np.lib.format.open_memmap(os.path.join(OUT, f"{src}_512.npy"), "w+", np.uint8, (n, 3, S, S))
    thumbs = np.zeros((n, 32, 32), np.uint8)
    with Pool(14) as pool:
        for i, (img, th) in enumerate(pool.imap(fn, srcs, chunksize=8)):
            mm[i] = img; thumbs[i] = th
            if i % 2000 == 0:
                print(f"  {src} {i}/{n}", flush=True)
    mm.flush(); del mm
    np.save(os.path.join(OUT, f"{src}_thumbs.npy"), thumbs)
    json.dump({"names": names, "labels": labels, "split": split},
              open(os.path.join(OUT, f"{src}_meta.json"), "w"))
    print(f"{src}: done", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
