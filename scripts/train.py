"""Reproducible training run. Usage:
    .venv/bin/python scripts/train.py --config configs/base.yaml --name my_run --seed 0 --set backbone=resnet50 lr=3e-4

Writes results/runs/<name>/{config.json,history.json,summary.json,best_model.pt,best_ema.pt}.
Only the official train split is used for training; val is used for model selection
(the competition leaderboard ranks by val accuracy). The hidden test set is never touched.
"""
import argparse, copy, json, math, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from dr.data import EXT_CACHE, ROOT, CachedDataset, MemmapDataset, build_cache, build_train_aug, load_external
from dr.losses import build_loss
from dr.metrics import compute_metrics
from dr.models import build_model

DEFAULTS = dict(
    backbone="efficientnet_b3", head="ce", in_size=512, dropout=0.3, drop_path=0.1,
    epochs=40, batch_size=16, lr=2e-4, head_lr_mult=5.0, weight_decay=0.02, warmup_epochs=2,
    aug="medium", loss="ce", class_weight="none", label_smoothing=0.0, focal_gamma=2.0,
    sampler="none", sampler_power=0.5, mixup=0.0, ema_decay=0.995, patience=40, grad_clip=1.0,
    num_workers=8, preproc="none",
    ext_sources="", ext_epoch_size=0, init="", aptos_eval=1,
)


def parse_val(v):
    try:
        x = yaml.safe_load(v)
    except Exception:
        return v
    if isinstance(x, str):  # YAML 1.1 reads "1e-4" as a string
        try:
            return float(x)
        except ValueError:
            pass
    return x


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate(model, loader, device, tta=0):
    model.eval()
    old = model.tta; model.tta = tta
    scores, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        s = model(x)  # fp32, exactly like the official evaluate.py
        scores.append(s.float().cpu()); ys.append(y)
    model.tta = old
    s, y = torch.cat(scores), torch.cat(ys)
    loss = F.nll_loss(torch.log_softmax(s, 1), y).item()
    m = compute_metrics(y.numpy(), s.argmax(1).numpy())
    m["loss"] = loss
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "runs"))
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(yaml.safe_load(open(args.config)) or {})
    for kv in args.set:
        k, v = kv.split("=", 1)
        assert k in DEFAULTS, f"unknown key {k}"
        cfg[k] = parse_val(v)
    cfg["seed"] = args.seed
    run_dir = os.path.join(args.out, args.name); os.makedirs(run_dir, exist_ok=True)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    tr_c, va_c = build_cache("train"), build_cache("val")
    counts = torch.bincount(tr_c["labels"], minlength=5)
    print("train counts", counts.tolist(), "val n", len(va_c["labels"]))
    aug = build_train_aug(cfg["aug"])
    train_ds = CachedDataset(tr_c, aug)
    all_labels = tr_c["labels"]
    if cfg["ext_sources"]:  # stage 1: external DR datasets + IDRiD train
        parts = [train_ds]
        for src in str(cfg["ext_sources"]).split(","):
            x, lab, idx = load_external(src, "train", (tr_c, va_c))
            print(f"external {src}: {len(idx)} images, counts {torch.bincount(lab, minlength=5).tolist()}")
            parts.append(MemmapDataset(x, lab, idx, aug))
            all_labels = torch.cat([all_labels, lab])
        train_ds = ConcatDataset(parts)
        counts = torch.bincount(all_labels, minlength=5)
        print("combined train counts", counts.tolist())
    val_ds = CachedDataset(va_c, None)
    g = torch.Generator(); g.manual_seed(args.seed)
    n_epoch = int(cfg["ext_epoch_size"]) or len(all_labels)
    if cfg["sampler"] == "weighted" or cfg["ext_sources"]:
        w = (1.0 / counts.float() ** cfg["sampler_power"])[all_labels]
        if cfg["sampler"] != "weighted":
            w = torch.ones_like(w)
        sampler = WeightedRandomSampler(w, num_samples=n_epoch, replacement=True, generator=g)
        train_dl = DataLoader(train_ds, cfg["batch_size"], sampler=sampler, num_workers=cfg["num_workers"],
                              drop_last=True, pin_memory=True, persistent_workers=True)
    else:
        train_dl = DataLoader(train_ds, cfg["batch_size"], shuffle=True, generator=g, num_workers=cfg["num_workers"],
                              drop_last=True, pin_memory=True, persistent_workers=True,
                              worker_init_fn=lambda i: np.random.seed(args.seed * 100 + i))
    val_dl = DataLoader(val_ds, 16, num_workers=4, pin_memory=True)

    model = build_model(cfg)
    if cfg["init"]:  # stage 2: start from stage-1 weights
        sd = torch.load(cfg["init"], map_location="cpu")
        print("init from", cfg["init"], model.load_state_dict(sd, strict=False))
    model = model.to(device).to(memory_format=torch.channels_last)
    crit = build_loss(cfg, counts).to(device)
    head_p = list(model.fc.parameters())
    head_ids = {id(p) for p in head_p}
    decay, no_decay = [], []
    for n, p in model.backbone.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]},
        {"params": no_decay, "lr": cfg["lr"], "weight_decay": 0.0},
        {"params": head_p, "lr": cfg["lr"] * cfg["head_lr_mult"], "weight_decay": cfg["weight_decay"]},
    ])
    base_lrs = [gr["lr"] for gr in opt.param_groups]
    steps_per_epoch = len(train_dl)
    total, warm = cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch
    ema = EMA(model, cfg["ema_decay"])

    hist, best = [], {"model": (-1, 1e9, -1), "ema": (-1, 1e9, -1)}
    step, since_best, t0 = 0, 0, time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in train_dl:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            f = step / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for gr, b in zip(opt.param_groups, base_lrs):
                gr["lr"] = b * f
            use_mix = cfg["mixup"] > 0 and cfg["head"] == "ce"
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if use_mix:
                    lam = float(np.random.beta(cfg["mixup"], cfg["mixup"]))
                    perm = torch.randperm(x.size(0), device=device)
                    out = model.raw(lam * x + (1 - lam) * x[perm])
                    loss = lam * crit(out.float(), y) + (1 - lam) * crit(out.float(), y[perm])
                else:
                    out = model.raw(x)
                    loss = crit(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step(); ema.update(model); step += 1
            tl += loss.item() * y.size(0); tn += y.size(0)
            tc += (model.decode(out.float().detach()).argmax(1) == y).sum().item()
        vm, _ = evaluate(model, val_dl, device)
        ve, _ = evaluate(ema.m, val_dl, device)
        rec = {"epoch": ep + 1, "train_loss": tl / tn, "train_acc": 100 * tc / tn,
               "val_loss": vm["loss"], "val_acc": vm["accuracy"], "val_qwk": vm["qwk"], "val_macro_f1": vm["macro_f1"],
               "ema_val_loss": ve["loss"], "ema_val_acc": ve["accuracy"], "ema_val_qwk": ve["qwk"],
               "ema_val_macro_f1": ve["macro_f1"], "time": time.time() - t0}
        hist.append(rec)
        improved = False
        for key, m, net in (("model", vm, model), ("ema", ve, ema.m)):
            if (m["accuracy"], -m["loss"]) > (best[key][0], -best[key][1]):  # acc, tie-break on lower loss
                best[key] = (m["accuracy"], m["loss"], ep + 1)
                torch.save(net.state_dict(), os.path.join(run_dir, f"best_{key}.pt"))
                improved = True
        since_best = 0 if improved else since_best + 1
        print(f"ep {ep+1:3d} tl {rec['train_loss']:.3f} ta {rec['train_acc']:5.1f} | val {vm['accuracy']:5.1f} "
              f"qwk {vm['qwk']:.3f} l {vm['loss']:.3f} | ema {ve['accuracy']:5.1f} qwk {ve['qwk']:.3f} "
              f"l {ve['loss']:.3f} | {rec['time']:.0f}s", flush=True)
        json.dump(hist, open(os.path.join(run_dir, "history.json"), "w"), indent=1)
        if since_best >= cfg["patience"]:
            print("early stop"); break

    torch.save(ema.m.state_dict(), os.path.join(run_dir, "last_ema.pt"))
    # final detailed metrics of the selected checkpoints, with and without flip-TTA
    summary = {"name": args.name, "config": cfg, "best_epoch": {k: v[2] for k, v in best.items()}}
    for key in ("model", "ema"):
        model.load_state_dict(torch.load(os.path.join(run_dir, f"best_{key}.pt")))
        for tta in (0, 1, 2):
            m, s = evaluate(model, val_dl, device, tta)
            summary[f"best_{key}_tta{tta}"] = m
            if tta == 0:
                torch.save(s, os.path.join(run_dir, f"val_scores_best_{key}.pt"))
    if cfg["aptos_eval"] and os.path.exists(os.path.join(EXT_CACHE, "aptos_meta.json")):
        x, lab, idx = load_external("aptos", "test")  # held-out APTOS, never trained on
        ap_dl = DataLoader(MemmapDataset(x, lab, idx), 32, num_workers=8)
        model.load_state_dict(torch.load(os.path.join(run_dir, "best_ema.pt")))
        for tta in (0, 2):
            m, s = evaluate(model, ap_dl, device, tta)
            summary[f"aptos_test_best_ema_tta{tta}"] = m
            torch.save(s, os.path.join(run_dir, f"aptos_scores_tta{tta}.pt"))
        print("APTOS hold-out (best_ema):", summary["aptos_test_best_ema_tta0"]["accuracy"],
              "tta2:", summary["aptos_test_best_ema_tta2"]["accuracy"])
    last = hist[-5:]
    summary["last5_mean_val_acc"] = float(np.mean([h["val_acc"] for h in last]))
    summary["last5_mean_ema_val_acc"] = float(np.mean([h["ema_val_acc"] for h in last]))
    summary["last_ema_val_acc"] = hist[-1]["ema_val_acc"]
    summary["last_ema_val_qwk"] = hist[-1]["ema_val_qwk"]
    json.dump(summary, open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
    print(json.dumps({k: (v["accuracy"] if isinstance(v, dict) and "accuracy" in v else v)
                      for k, v in summary.items() if k != "config"}, indent=0))


if __name__ == "__main__":
    main()
