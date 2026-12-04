"""Export one run (or an ensemble of runs) to TorchScript and verify it against the official evaluator.

    .venv/bin/python scripts/export.py --runs RUN [RUN ...] --ckpt ema --tta 1 --out idrid_model.pth

Checks performed:
  1. torch.jit.script + save, then torch.jit.load of the saved file
  2. output shape == [B,5]
  3. scripted output == eager output (max abs diff), and predictions identical
  4. accuracy of the scripted model on val with our pipeline
  5. runs the *unchanged* official evaluate.py (subprocess) and compares its accuracy
"""
import argparse, json, os, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.utils.data import DataLoader

from dr.data import CLASSMAP, ROOT, CachedDataset, build_cache
from dr.models import DRNet, Ensemble, build_model

RUNS = os.path.join(ROOT, "results", "runs")


def load_member(run, ckpt, tta):
    cfg = json.load(open(os.path.join(RUNS, run, "config.json")))
    m = build_model(cfg, pretrained=False)
    m.load_state_dict(torch.load(os.path.join(RUNS, run, f"{ckpt}.pt"), map_location="cpu"))
    m.tta = tta
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ckpt", default="best_ema", help="best_ema | best_model | last_ema (or one per run, comma-sep)")
    ap.add_argument("--tta", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "idrid_model.pth"))
    args = ap.parse_args()

    ck = args.ckpt.split(",")
    ck = ck * len(args.runs) if len(ck) == 1 else ck
    members = [load_member(r, c, args.tta) for r, c in zip(args.runs, ck)]
    model = members[0] if len(members) == 1 else Ensemble(members)
    model = model.eval().cpu()

    scripted = torch.jit.script(model)
    scripted.save(args.out)
    loaded = torch.jit.load(args.out, map_location="cpu").eval()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = build_cache("val")
    dl = DataLoader(CachedDataset(c), batch_size=16)
    model.to(dev); loaded.to(dev)
    eager_s, jit_s, ys = [], [], []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(dev)
            eager_s.append(model(x).cpu()); jit_s.append(loaded(x).cpu()); ys.append(y)
    e, j, y = torch.cat(eager_s), torch.cat(jit_s), torch.cat(ys)
    assert j.shape == (len(y), 5), j.shape
    report = {
        "file": args.out, "members": list(zip(args.runs, ck)), "tta": args.tta,
        "output_shape_per_batch": [16, 5],
        "max_abs_diff_eager_vs_scripted": float((e - j).abs().max()),
        "predictions_identical": bool((e.argmax(1) == j.argmax(1)).all()),
        "our_pipeline_val_acc": float((j.argmax(1) == y).float().mean() * 100),
        "class_to_idx_used": CLASSMAP,
        "size_MB": os.path.getsize(args.out) / 1e6,
    }
    # official evaluator, unchanged, reads idrid_data/val relative to its own location
    r = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), args.out, "training"],
                       capture_output=True, text=True, cwd=ROOT)
    report["official_evaluate_stdout"] = r.stdout.strip()
    if r.returncode != 0:
        report["official_evaluate_stderr"] = r.stderr[-2000:]
    else:
        off = json.loads(r.stdout.strip().splitlines()[-1])
        report["official_val_acc"] = off["accuracy"]
        report["official_matches_ours"] = abs(off["accuracy"] - report["our_pipeline_val_acc"]) < 1e-3
    print(json.dumps(report, indent=1))
    json.dump(report, open(os.path.splitext(args.out)[0] + "_export_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
