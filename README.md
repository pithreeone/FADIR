# FADIR: Fidelity-Aware Diffusion for All-in-One Image Restoration

Official code for the AAAI 2027 paper **"Fidelity-Aware Diffusion for All-in-One Image
Restoration"**.

FADIR is a two-stage all-in-one image restoration framework that unifies
regression-based fidelity with generative diffusion:

1. **Stage 1 — lightweight regression restorer.** A compact U-Net with
   degradation-aware feature-wise linear modulation (DA-FiLM) maps a degraded
   input to a high-fidelity prediction, serving both as a standalone output and
   as a fidelity reference for the diffusion stage.
2. **Stage 2 — fidelity-aware diffusion.** An image-space IR-SDE diffusion model
   refines the restoration, conditioned on **dual-granularity context** (a
   global embedding for scene-level statistics and a local map for spatial
   detail) via a context-aware transformer block (CA-TB), with its per-step
   clean estimate **anchored** toward the regression prediction.

At inference, a **controllable sampling** strategy interpolates between
deterministic (high-fidelity) and stochastic (high-perception) trajectories,
navigating the distortion–perception tradeoff **without retraining**. Across five
tasks (dehazing, deraining, denoising, deblurring, low-light), FADIR reaches an
average **PSNR 31.12 dB / SSIM 0.924** under deterministic sampling and **LPIPS
0.059** under stochastic sampling.

> This implementation builds on the publicly available IR-SDE / DA-CLIP
> image-restoration codebase.

## Repository structure

- [universal-image-restoration/config/daclip-sde](universal-image-restoration/config/daclip-sde/) — main code
  - `train_ff.py` / `test_ff.py` — **Stage 1**: regression restorer (DA-FiLM)
  - `train_fs.py` / `test_fs.py` — **Stage 2**: fidelity-aware diffusion (CA-TB context, trajectory anchoring, controllable sampling)
  - [options](universal-image-restoration/config/daclip-sde/options/) — YAML configuration files
  - `models/`, `data/`, `utils/` — network architectures, data loading, and helpers
- [scripts](scripts/) — data-preparation and preprocessing helpers

## Installation

```bash
conda create -n fadir python=3.9 -y
conda activate fadir
pip install -U pip
pip install -r requirements.txt
```

## Environment

The code was developed and tested with the following setup:

| Component    | Version   |
|--------------|-----------|
| Python       | 3.9       |
| PyTorch      | 2.8.0     |
| torchvision  | 0.23.0    |
| CUDA         | 12.4      |

See [`requirements.txt`](requirements.txt) for the complete package list.
Multi-GPU training uses `torchrun` (PyTorch distributed).

## Dataset preparation

All commands are run from `universal-image-restoration/config/daclip-sde`, and
paths in `options/*.yml` are relative to that directory. Place (or symlink) your
data there as `datasets/`:

```bash
cd universal-image-restoration/config/daclip-sde
ln -s /path/to/your/datasets datasets
```

Expected folder structure:

```
# training
datasets/train
|--hazy         |--LQ/*.png  |--GT/*.png
|--low-light    |--LQ/*.png  |--GT/*.png
|--motion-blurry|--LQ/*.png  |--GT/*.png
|--noisy        |--noisy_25/ |--GT/*.png        # Gaussian noise added on the fly
|--rainy        |--RainTrainH/{LQ,GT}/*.png  |--RainTrainL/{LQ,GT}/*.png

# testing
datasets/test
|--denoising_testsets |--CBSD68  |--CBSD68_15  |--CBSD68_25  |--CBSD68_50
|--Rain100L           |--input   |--target
|--SOTS_outdoor       |--IN      |--GT
|--GoPro              |--input   |--target
|--LOL                |--low     |--high
```

For denoising, Gaussian noise is added on the fly during training, so no
pre-generated low-quality images are required.

Datasets used for each task (see the paper for citations):

| Category          | Dehazing   | Deraining   | Denoising         | Deblurring  | Low-light | Total |
|-------------------|------------|-------------|-------------------|-------------|-----------|-------|
| Training Dataset  | RESIDE-β   | RainTrainL  | BSD400 + WED      | GoPro       | LOL       | —     |
| # Training Images | 72135      | 200         | 4744 + 400        | 2103        | 485       | 80067 |
| Testing Dataset   | SOTS       | Rain100L    | CBSD68 (15,25,50) | GoPro       | LOL       | —     |
| # Testing Images  | 500        | 100         | 68                | 1111        | 15        | 1930  |

## Training

FADIR is trained in two sequential stages from the
`universal-image-restoration/config/daclip-sde` directory.

**Stage 1 — regression restorer.** Configure `options/train_ff.yml`, in particular:
- `gpu_ids` — GPUs to use.
- `datasets.train.dataroot` / `datasets.val.dataroot` — training / validation data.
- `datasets.train.batch_size`, `train.n_iter` — batch size and iterations.
- `network_G.setting.spatial_transformer_layer` — U-Net stages with transformer layers.

```bash
cd universal-image-restoration/config/daclip-sde
torchrun --nproc_per_node=2 --master_port=4444 train_ff.py --opt=options/train_ff.yml --launcher pytorch
```

**Stage 2 — fidelity-aware diffusion.** The Stage-1 restorer is frozen and loaded
through `reg_restorer_opt` in `options/train_fs.yml`, which points to
`options/test_ff.yml`; set `path.pretrain_model_G` there to your trained
restorer checkpoint (default: the released `pretrained/fadir_restorer.pth`), then:

```bash
torchrun --nproc_per_node=2 --master_port=4444 train_fs.py --opt=options/train_fs.yml --launcher pytorch
```

## Pretrained models

| Model ([Hugging Face](https://huggingface.co/pithreeone/FADIR)) | File | Size |
|---|---|---|
| Stage 1 — regression restorer | `fadir_restorer.pth` | 84 MB |
| Stage 2 — fidelity-aware diffusion | `fadir_diffusion.pth` | 226 MB |

Download both into `universal-image-restoration/config/daclip-sde/pretrained/`:

```bash
cd universal-image-restoration/config/daclip-sde
hf download pithreeone/FADIR --local-dir pretrained
```

## Evaluation

Five-task benchmark (Table 1 of the paper):

```bash
cd universal-image-restoration/config/daclip-sde
python test_fs.py --opt=options/test_fs.yml      # deterministic sampling (D.S.)
python test_fs.py --opt=options/test_fs_ss.yml   # stochastic sampling (S.S.)
```

Metrics are written to the log under `results/<name>/`. The two configs differ
only in the inference-time settings of the `sde:` block, the sampling noise
scale γ (`eta_constant`) and the trajectory-anchoring strength ρ (`dc_weight`):

| Mode                          | `eta_constant` | `dc_weight` | Optimizes            |
|-------------------------------|:--------------:|:-----------:|----------------------|
| Deterministic sampling (D.S.) | `0.0`          | `0.2`       | fidelity (PSNR/SSIM) |
| Stochastic sampling (S.S.)    | `1.0`          | `0.05`      | perception (LPIPS)   |

Expected results (PSNR / SSIM / LPIPS):

| Mode | SOTS | Rain100L | CBSD68 (σ=25) | GoPro | LOL-v1 | Average |
|---|---|---|---|---|---|---|
| D.S. | 32.35 / 0.981 / 0.011 | 37.44 / 0.980 / 0.014 | 31.44 / 0.884 / 0.133 | 30.82 / 0.911 / 0.131 | 23.54 / 0.866 / 0.113 | 31.12 / 0.924 / 0.080 |
| S.S. | 32.09 / 0.978 / 0.011 | 36.74 / 0.976 / 0.015 | 29.85 / 0.852 / 0.084 | 29.85 / 0.891 / 0.095 | 23.59 / 0.855 / 0.091 | 30.42 / 0.910 / 0.059 |

S.S. draws fresh noise at every step, so its numbers can vary slightly between runs.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{fadir,
  title     = {Fidelity-Aware Diffusion for All-in-One Image Restoration},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

This work was conducted as part of a research collaboration project with
MediaTek Inc. We thank MediaTek for their support.

This implementation builds on [IR-SDE](https://github.com/Algolzw/image-restoration-sde)
and [DA-CLIP](https://github.com/Algolzw/daclip-uir). We thank the authors for
releasing their code.
