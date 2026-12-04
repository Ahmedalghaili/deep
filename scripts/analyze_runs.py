"""Aggregate all runs into comparison tables (per run and per config averaged over seeds) and plot
learning curves + confusion matrices for every run.

    .venv/bin/python scripts/analyze_runs.py [prefix ...]
"""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dr.data import ROOT
from dr.metrics import CLASS_NAMES

RUNS = os.path.join(ROOT, "results", "runs")
OUT = os.path.join(ROOT, "results")
KEYS = ["backbone", "head", "in_size", "loss", "class_weight", "sampler", "label_smoothing", "aug",
        "lr", "weight_decay", "dropout", "epochs", "mixup", "batch_size"]


def plot_run(d, hist, summ):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].plot(h.epoch, h.ema_val_loss, label="val (EMA)"); ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(h.epoch, h.train_acc, label="train"); ax[1].plot(h.epoch, h.val_acc, label="val")
    ax[1].plot(h.epoch, h.ema_val_acc, label="val (EMA)"); ax[1].set_title("accuracy (%)"); ax[1].legend()
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=.3)
    fig.suptitle(os.path.basename(d)); fig.tight_layout(); fig.savefig(os.path.join(d, "curves.png"), dpi=100); plt.close(fig)
    m = summ["best_ema_tta0"]
    plot_cm(np.array(m["confusion_matrix"]), os.path.join(d, "confusion_best_ema.png"),
            f"{os.path.basename(d)} best EMA  acc={m['accuracy']:.1f}%")


def plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(5), CLASS_NAMES, rotation=30); ax.set_yticks(range(5), CLASS_NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    prefixes = sys.argv[1:]
    rows = []
    for name in sorted(os.listdir(RUNS)):
        d = os.path.join(RUNS, name)
        sp = os.path.join(d, "summary.json")
        if not os.path.exists(sp) or (prefixes and not any(name.startswith(p) for p in prefixes)):
            continue
        summ = json.load(open(sp)); hist = json.load(open(os.path.join(d, "history.json")))
        plot_run(d, hist, summ)
        c = summ["config"]; e0, e1 = summ["best_ema_tta0"], summ["best_ema_tta1"]
        rows.append({"run": name, "group": re.sub(r"_s\d+$", "", name), "seed": c["seed"],
                     **{k: c.get(k) for k in KEYS},
                     "best_ep": summ["best_epoch"]["ema"],
                     "acc": e0["accuracy"], "bal_acc": e0["balanced_accuracy"], "macro_f1": e0["macro_f1"],
                     "qwk": e0["qwk"], "acc_tta1": e1["accuracy"], "acc_tta2": summ["best_ema_tta2"]["accuracy"],
                     "raw_best_acc": summ["best_model_tta0"]["accuracy"],
                     "last5_ema_acc": summ["last5_mean_ema_val_acc"], "last_ema_acc": summ["last_ema_val_acc"],
                     "last_ema_qwk": summ["last_ema_val_qwk"],
                     "mild_recall": e0["per_class"]["bmildDR"]["recall(=per-class acc)"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "runs_table.csv"), index=False)
    met = ["acc", "acc_tta1", "acc_tta2", "bal_acc", "macro_f1", "qwk", "last5_ema_acc", "last_ema_acc", "mild_recall"]
    g = df.groupby("group")
    agg = g[met].mean().round(2)
    agg.insert(0, "n_seeds", g.size())
    for m in ("acc", "last5_ema_acc"):
        agg[m + "_std"] = g[m].std().round(2)
    agg = agg.sort_values("last5_ema_acc", ascending=False)
    agg.to_csv(os.path.join(OUT, "groups_table.csv"))
    with open(os.path.join(OUT, "groups_table.md"), "w") as f:
        f.write(agg.to_markdown())
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(agg.to_string())


if __name__ == "__main__":
    main()
