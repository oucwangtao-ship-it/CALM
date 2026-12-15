# CALM

Consistency-Anchored Landing with Bias Mitigation for continual test-time adaptation (CTTA).

Mainline implementation: ImageNet-C / CIFAR-10-C / CIFAR-100-C, ViT-B/16 backbone.

## Method

For each test batch:

1. **Feature-level WCT bridge** (`models/feat_wct.py`, `robustbench/model_zoo/architectures/style_vit.py`).
   A proxy batch (synthetic images generated from the label space once, offline) is transported
   onto the covariance of the test batch, with a per-layer dose profile. The mean is kept
   (shape-only transport).
2. **Relational anchor** (`methods/calm.py:_rel_anchor_loss`).
   Cross-class pairwise angles of the proxy features are matched between the adapted model and
   the frozen source model (`theta_0`).
3. **Reference vote** (`models/ref_vote.py`).
   The same adapted model reads the test batch landed onto offline source statistics; the two
   logits are added with a fixed weight.
4. **Self-training**: symmetric cross-entropy of the native and augmented test logits against
   the EMA teacher.

## Layout

```
calm/
  test_time.py                 entry point (continual protocol over corruption domains)
  conf.py                      configuration (yacs)
  configs/
    calm_imagenet_c.yaml       ImageNet-C mainline
    calm_cifar10_c.yaml        CIFAR-10-C
    calm_cifar100_c.yaml       CIFAR-100-C
  methods/
    calm.py                    CALM method
    base.py                    TTAMethod base class
    source.py / tent.py        hosts used by control experiments
  models/
    model.py                   backbone / checkpoint loading
    feat_wct.py                feature-level WCT operator
    ref_vote.py                reference vote (source-statistics landing)
    custom_clip.py, resnet26.py
  datasets/                    test / proxy data loaders (+ class-name lists)
  augmentations/               TTA transforms
  utils/                       registry, losses, evaluation, misc
  robustbench/                 model zoo (contains style_vit, the ViT with the style bridge)
  results/                     mainline result logs
  assets -> ...                data root (symlink, see below)
  assets_local -> ...          auxiliary statistics (symlink, see below)
```

## Environment

Python 3.10 + PyTorch 2.1 (CUDA 12.1). See `requirements.txt`.

## Data and assets

`assets/` and `assets_local/` are symlinks (placed outside the repository):

- `assets/` contains
  - `ImageNet-C/<corruption>/<severity>/...` (also `CIFAR-10-C`, `CIFAR-100-C`),
  - `ckpt/` with the CIFAR-10/100 ViT-B checkpoints
    (`vit_base_patch16_224_augreg_in1k-CIFAR10-best.pth`,
    `vit_base_patch16_224_augreg_in1k-CIFAR100-best.pth`),
  - `Syn_datasets/synthetic_data_imagenet/` — the SD1.5 proxy library (1000 classes × 10 images,
    512×512), `synthetic_data_cifar10/`, `synthetic_data_cifar100/`.
    The ImageNet ViT-B weights are loaded by timm (`vit_base_patch16_224.augreg_in1k`).
- `assets_local/` contains the offline source statistics used by the reference vote:
  `src_stats_tokens.pt` (ImageNet), `src_stats_cifar10.pt`, `src_stats_cifar100_v2.pt`.

## Run

```bash
# ImageNet-C (15 corruptions, severity 5, continual)
CUDA_VISIBLE_DEVICES=0 python test_time.py --cfg configs/calm_imagenet_c.yaml

# CIFAR-10-C / CIFAR-100-C
CUDA_VISIBLE_DEVICES=0 python test_time.py --cfg configs/calm_cifar10_c.yaml
CUDA_VISIBLE_DEVICES=0 python test_time.py --cfg configs/calm_cifar100_c.yaml
```

Notes:
- Run on a single GPU (`CUDA_VISIBLE_DEVICES=<id>`); with several visible GPUs the script wraps the
  method in `DataParallel`.
- Optional env vars used by the original runs: `CAST_GRAD_CKPT=1` (gradient checkpointing, saves
  memory), `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` (offline timm weights).

## Results (15-domain mean error, %)

| dataset | config | error |
|---|---|---|
| ImageNet-C | `configs/calm_imagenet_c.yaml` | 40.98 |
| CIFAR-10-C | `configs/calm_cifar10_c.yaml` | 8.78 |
| CIFAR-100-C | `configs/calm_cifar100_c.yaml` | 26.68 |

Proxy-generator comparison (ImageNet-C, same config, different proxy library):

| proxy library | error |
|---|---|
| SD 1.5 (mainline) | 40.98 |
| SD 3.5 | 41.67 |
| BigGAN-deep-512 | 40.88 |

The result logs are in `results/` (main runs) and `results/ablation/` (component ablation).
