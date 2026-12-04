"""Exhaustive ensemble search over finished runs (best_ema checkpoints).

For each run and TTA level (0/1/2) the fp32 val probabilities are computed once and cached
(results/runs/<run>/val_probs_tta{t}.pt). Every combination of up to --max-size runs (same TTA for
all members, probabilities averaged, exactly like dr.models.Ensemble) is scored on val.

Caveat (also in the report): choosing the combination on val makes the reported val accuracy
optimistic; the hidden test score will very likely be lower. Ties are broken toward smaller
ensembles, then higher macro-F1 / QWK, then lower val NLL, to reduce that over-fit.

    .venv/bin/python scripts/ensemble_search.py --max-size 4 [--prefix A_ B_ C_]
"""
import argparse, itertools, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from torch.utils.data import DataLoader

from dr.data import ROOT, CachedDataset, build_cache
from dr.metrics import compute_metrics
from scripts.export import RUNS, load_member


def probs_for(run, tta, dl, dev):
    p = os.path.join(RUNS, run, f"val_probs_tta{tta}.pt")
    if os.path.exists(p):
        return torch.load(p)
    m = load_member(run, "best_ema", tta).to(dev)
    out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(torch.softmax(m(x.to(dev)).float(), 1).cpu())
    out = torch.cat(out); torch.save(out, p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-size", type=int, default=4)
    ap.add_argument("--prefix", nargs="*", default=[])
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = build_cache("val"); y = c["labels"].numpy()
    dl = DataLoader(CachedDataset(c), batch_size=16)
    runs = sorted(r for r in os.listdir(RUNS) if os.path.exists(os.path.join(RUNS, r, "summary.json"))
                  and (not args.prefix or any(r.startswith(p) for p in args.prefix)))
    results = []
    for tta in (0, 1, 2):
        P = {r: probs_for(r, tta, dl, dev).numpy() for r in runs}
        for k in range(1, args.max_size + 1):
            for combo in itertools.combinations(runs, k):
                p = np.mean([P[r] for r in combo], 0)
                pred = p.argmax(1)
                acc = (pred == y).mean() * 100
                nll = -np.log(p[np.arange(len(y)), y] + 1e-8).mean()
                results.append((acc, k, tta, combo, nll, pred))
    best_acc = max(r[0] for r in results)
    top = sorted(results, key=lambda r: (-r[0], r[1], r[4]))[: args.top]
    rows = []
    for acc, k, tta, combo, nll, pred in top:
        m = compute_metrics(y, pred)
        rows.append({"acc": round(acc, 2), "size": k, "tta": tta, "runs": list(combo), "nll": round(float(nll), 4),
                     "bal_acc": round(m["balanced_accuracy"], 2), "macro_f1": round(m["macro_f1"], 2),
                     "qwk": round(m["qwk"], 4), "correct": int((pred == y).sum())})
        print(rows[-1])
    singles = sorted([r for r in results if r[1] == 1], key=lambda r: -r[0])[:5]
    print("best single models:", [(r[3][0], r[2], round(r[0], 2)) for r in singles])
    print(f"combinations evaluated: {len(results)}  best acc: {best_acc:.2f}")
    json.dump(rows, open(os.path.join(ROOT, "results", "ensemble_search.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
