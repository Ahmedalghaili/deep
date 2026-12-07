"""Evaluate trained runs on the held-out APTOS split (never trained on) and on IDRiD val.

Usage: python scripts/eval_ext_holdout.py --runs A_resnet50_s0 B_sampler_s3 ... [--tta 0]
Prints each run alone and the softmax-average ensemble of all given runs.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.utils.data import DataLoader

from dr.data import ROOT, CachedDataset, MemmapDataset, build_cache, load_external
from dr.metrics import compute_metrics
from dr.models import build_model


@torch.no_grad()
def probs(model, dl, dev):
    out = []
    for x, _ in dl:
        out.append(torch.softmax(model(x.to(dev).to(memory_format=torch.channels_last)).float(), 1).cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tta", type=int, default=0)
    ap.add_argument("--ckpt", default="best_ema")
    a = ap.parse_args()
    dev = torch.device("cuda")
    x, lab, idx = load_external("aptos", "test")
    sets = {"aptos_holdout": (DataLoader(MemmapDataset(x, lab, idx), 32, num_workers=8), lab),
            "idrid_val": None}
    va = build_cache("val")
    sets["idrid_val"] = (DataLoader(CachedDataset(va), 32, num_workers=4), va["labels"])
    acc = {k: [] for k in sets}
    print(f"{'run':28s} {'IDRiD val':>10s} {'APTOS hold-out':>15s} {'APTOS QWK':>10s}")
    for r in a.runs:
        cfg = json.load(open(os.path.join(ROOT, "results", "runs", r, "config.json")))
        m = build_model(cfg, pretrained=False)
        m.load_state_dict(torch.load(os.path.join(ROOT, "results", "runs", r, f"{a.ckpt}.pt"), map_location="cpu"))
        m = m.to(dev).to(memory_format=torch.channels_last).eval(); m.tta = a.tta
        res = {}
        for k, (dl, y) in sets.items():
            p = probs(m, dl, dev); acc[k].append(p)
            res[k] = compute_metrics(y.numpy(), p.argmax(1).numpy())
        print(f"{r:28s} {res['idrid_val']['accuracy']:10.2f} {res['aptos_holdout']['accuracy']:15.2f} "
              f"{res['aptos_holdout']['qwk']:10.3f}", flush=True)
    if len(a.runs) > 1:
        res = {k: compute_metrics(sets[k][1].numpy(), torch.stack(v).mean(0).argmax(1).numpy()) for k, v in acc.items()}
        print(f"{'ENSEMBLE (mean softmax)':28s} {res['idrid_val']['accuracy']:10.2f} "
              f"{res['aptos_holdout']['accuracy']:15.2f} {res['aptos_holdout']['qwk']:10.3f}")


if __name__ == "__main__":
    main()
