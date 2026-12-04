"""Full evaluation of an exported TorchScript model on the official val split:
metrics (acc, balanced acc, P/R/F1, macro F1, per-class acc, QWK), classification report,
confusion matrix and a grid of misclassified images.

    .venv/bin/python scripts/final_eval.py idrid_model.pth results/final
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from dr.data import CachedDataset, build_cache
from dr.metrics import CLASS_NAMES, compute_metrics
from scripts.analyze_runs import plot_cm

model_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = torch.jit.load(model_path, map_location=dev).eval()
c = build_cache("val")
scores = []
with torch.no_grad():
    for x, _ in DataLoader(CachedDataset(c), batch_size=16):
        scores.append(m(x.to(dev)).float().cpu())
s = torch.cat(scores); y = c["labels"]; p = s.argmax(1)
met = compute_metrics(y.numpy(), p.numpy())
rep = classification_report(y.numpy(), p.numpy(), labels=list(range(5)), target_names=CLASS_NAMES, digits=3, zero_division=0)
json.dump(met, open(os.path.join(out, "metrics.json"), "w"), indent=1)
open(os.path.join(out, "classification_report.txt"), "w").write(rep)
plot_cm(torch.tensor(met["confusion_matrix"]).numpy(), os.path.join(out, "confusion_matrix.png"),
        f"{os.path.basename(model_path)} val acc={met['accuracy']:.2f}%  QWK={met['qwk']:.3f}")
wrong = (p != y).nonzero().flatten().tolist()
prob = torch.softmax(s, 1)
n = len(wrong); cols = 6; rows = max(1, (n + cols - 1) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.7))
for a in axes.flatten():
    a.axis("off")
for a, i in zip(axes.flatten(), wrong):
    a.imshow(c["images"][i].permute(1, 2, 0).numpy())
    a.set_title(f"{os.path.basename(c['paths'][i])}\ntrue {CLASS_NAMES[y[i]]}\npred {CLASS_NAMES[p[i]]} ({prob[i, p[i]]:.2f})", fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(out, "misclassified.png"), dpi=90)
json.dump([{"file": c["paths"][i], "true": CLASS_NAMES[y[i]], "pred": CLASS_NAMES[p[i]],
            "probs": [round(v, 3) for v in prob[i].tolist()]} for i in wrong],
          open(os.path.join(out, "misclassified.json"), "w"), indent=1)
print(rep); print(json.dumps({k: v for k, v in met.items() if k not in ("per_class",)}, indent=1))
