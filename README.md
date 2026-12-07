# Diabetic Retinopathy Grading on IDRiD — Competition 2026

Five-class diabetic retinopathy (DR) grading of retinal fundus photos (IDRiD), scored on the KFlow platform by the official `evaluate.py` (validation accuracy).

| Model | Validation accuracy (KFlow) |
|---|---|
| Course baseline (3-conv CNN, from the brief) | 54.76% |
| Single EfficientNet-B3 + class-balanced loss + 4-flip TTA (`idrid_model.pth` in this repo) | **76.19%** |
| Ensemble of 4 networks, IDRiD only (not in the repo, 291 MB) | **80.95%** (68/84) |
| Ensemble of 4 networks, + APTOS/Messidor-2 pre-training (not in the repo, 291 MB) | **86.90%** (73/84), official `evaluate.py` run locally with PyTorch 1.12.1 |

## What we did

**Model changes** (everything lives inside the TorchScript file, `evaluate.py` is unchanged)
- Replaced the small baseline CNN with ImageNet-pretrained backbones from [timm](https://github.com/huggingface/pytorch-image-models): EfficientNet-B3, ResNet50, ConvNeXt-Tiny.
- Removed their ImageNet classifier; added dropout 0.3 + a linear layer with 5 outputs (written as a matmul so PyTorch 1.12 prints no warnings).
- Optional 4-flip test-time augmentation and multi-model averaging built into the forward pass.
- Exported with `torch.jit.script` + `torch.jit.freeze` using PyTorch 1.12.1, the grading server's version.

**Training recipe** (`scripts/train.py`)
- AdamW (wd 0.02), lr 2e-4 (head ×5), 2-epoch warm-up + cosine, 40 epochs, batch 16, EMA 0.995, bf16, grad-clip 1.0.
- Augmentation: H/V flips, rotation ±180°, random resized crop (scale 0.85–1.0), colour jitter.
- Class imbalance: weighted sampler (∝ 1/√n), class-balanced loss (β = 0.999), label smoothing 0.1.
- Training uses only the train split; validation is used only to select epochs, settings and ensemble members.

**What helped** (one change per run, validation accuracy, single seed)

| Change | Before → after |
|---|---|
| Noisy Student weights instead of ImageNet | 72.6 → 77.4 |
| Label smoothing 0.1 | 70.2 → 75.0 |
| Stronger augmentation | 70.2 → 73.8 |
| Weighted sampler | 70.2 → 72.6 |
| 4-flip TTA | 72.6 → 76.2 |
| Ensemble of 4 networks | 77.4 → 80.95 |
| Focal loss / ordinal head / EfficientNet-B4 / Ben Graham preprocessing | worse, dropped |

Final ensemble: EfficientNet-B3 (Noisy Student, sampler) + EfficientNet-B3 (ImageNet, sampler) + ResNet50 + ConvNeXt-T (class-balanced + label smoothing), softmax averaged. Kappa 0.845, balanced accuracy 69.1%; the rare grades are the weak spot (mild 2/4, proliferative 3/10).

## Phase G: external data (APTOS 2019 + Messidor-2)

External DR-graded datasets were allowed for training. We used the two closest to IDRiD: APTOS 2019 (3,662 images) and Messidor-2 (1,744 images). No other copy of IDRiD was used.

- **Same framing as the competition images** (`scripts/prep_external.py`): crop to the fundus, pad to a centred black square, resize to 512.
- **Duplicate check** against IDRiD train and val (`dr/data.py`, correlation of 32×32 thumbnails); none were found.
- **APTOS hold-out**: a stratified 20% (733 images) is never trained on and is used as a second, independent test set.
- **Stage 1** (`configs/queues/G1_ext_pretrain.txt`): train on APTOS (80%) + Messidor-2 + IDRiD train, 15 epochs, weighted sampler, label smoothing 0.1.
- **Stage 2** (`configs/queues/G2_idrid_finetune.txt`): start from the stage-1 weights, fine-tune on IDRiD train only (30 epochs, lower lr).

| Run | IDRiD val (4-flip TTA) | APTOS hold-out |
|---|---|---|
| Old 4-network ensemble (IDRiD only) | 80.95 | 62.76 |
| EfficientNet-B3 NS, stage 1 → stage 2 | 82.14 | 84.04 |
| ConvNeXt-T, stage 1 → stage 2 | 78.57 | 81.31 |
| **New ensemble** (EffNet-B3 ImageNet [old], ResNet50 stage 1, ConvNeXt-T stage 2 CB+LS, EffNet-B3 NS stage 2) | **86.90** | **82.40** |

New ensemble: kappa 0.922, balanced accuracy 81.5% (was 69.1%), macro F1 82.1%. Its members were chosen by an exhaustive search on the validation set, so the hidden-test score is likely somewhat lower; the APTOS hold-out result shows the gain is not only val over-fitting.

## Repository layout

```
dr/                 data caching, model (DRNet, TTA, ensemble), losses, metrics
scripts/train.py    train one configuration: --name RUN --seed S --set key=value ...
scripts/run_queue.sh            run a queue file from configs/queues/
scripts/ensemble_search.py      exhaustive search over cached validation probabilities
scripts/export_compat.py        export runs to a platform-safe TorchScript file
scripts/prep_external.py        reframe APTOS / Messidor-2 to the competition format
scripts/eval_ext_holdout.py     score runs on IDRiD val and the APTOS hold-out
scripts/run_phaseG.sh           phase G pipeline (prep, stage 1, stage 2)
configs/queues/     all experiment configurations (phases A–G)
evaluate.py         official evaluation script (unchanged)
class_to_idx.txt    official class mapping (unchanged)
idrid_model.pth     submitted single model, 76.19%
```

## Usage

The dataset is not included. Put the course data next to the code as `train/` and `val/` (one sub-folder per grade).

```bash
# train one run
python scripts/train.py --name B_sampler_s0 --seed 0 --set backbone=efficientnet_b3 sampler=weighted
# or a whole phase
bash scripts/run_queue.sh configs/queues/B_effb3_ablation.txt
# pick an ensemble
python scripts/ensemble_search.py --max-size 4
# export with PyTorch 1.12.1 (the server's version)
python scripts/export_compat.py --runs A_resnet50_s0 B_sampler_s3 D_convnextt_cb_ls_s0 F_ns_sampler_s0 --tta 0 --out idrid_model.pth
# phase G: external pre-training then IDRiD fine-tuning
python scripts/prep_external.py aptos messidor2
bash scripts/run_queue.sh configs/queues/G1_ext_pretrain.txt
bash scripts/run_queue.sh configs/queues/G2_idrid_finetune.txt
python scripts/eval_ext_holdout.py --runs G2_ns_ft_s0 G2_cnxt_ft_s0 --tta 2
# evaluate (expects idrid_data/val -> val/)
mkdir -p idrid_data && ln -s ../val idrid_data/val
python evaluate.py idrid_model.pth
```

Training environment: PyTorch 2.x + timm 1.0, one RTX 4080 (~4.5 min per run). Export environment: Python 3.9 + PyTorch 1.12.1.
