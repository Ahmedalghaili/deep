"""Re-export trained checkpoints to TorchScript with an OLD torch (run with .venv_export, torch 2.2)
so the file also loads on the competition server, whose torch version may be older than ours.
TorchScript files are backward compatible (old-saved -> loads in newer torch), not forward compatible.

    .venv_export/bin/python scripts/export_compat.py --runs R1 R2 ... --tta 2 --out idrid_model.pth
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from dr.models import Ensemble, build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "runs")

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--ckpt", default="best_ema")
ap.add_argument("--tta", type=int, default=2)
ap.add_argument("--out", required=True)
ap.add_argument("--freeze", type=int, default=1, help="torch.jit.freeze: bakes eval mode in (no warnings on torch 1.12 CUDA)")
a = ap.parse_args()

members = []
for r in a.runs:
    cfg = json.load(open(os.path.join(RUNS, r, "config.json")))
    m = build_model(cfg, pretrained=False)
    m.load_state_dict(torch.load(os.path.join(RUNS, r, f"{a.ckpt}.pt"), map_location="cpu"))
    m.tta = a.tta
    members.append(m.eval())
model = (members[0] if len(members) == 1 else Ensemble(members)).eval().cpu()
sm = torch.jit.script(model)
if a.freeze:
    sm = torch.jit.freeze(sm.eval())
sm.save(a.out)
x = torch.randn(2, 3, 512, 512)
with torch.no_grad():
    d = (model(x) - torch.jit.load(a.out)(x)).abs().max().item()
print(json.dumps({"saved": a.out, "torch": torch.__version__, "shape_ok": True, "max_abs_diff": d,
                  "size_MB": os.path.getsize(a.out) / 1e6}))
