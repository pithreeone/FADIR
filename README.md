# FADIR: Fidelity-Aware Diffusion for All-in-One Image Restoration

[**Project Page**](https://pithreeone.github.io/FADIR/)

<p align="center">
  <a href="https://pithreeone.github.io/FADIR/"><img src="https://pithreeone.github.io/FADIR/assets/fadir_teaser.webp" alt="FADIR on dehazing, deraining, denoising, deblurring and low-light enhancement"></a>
</p>

*Each clip compares Input with FADIR (D.S., γ = 0), then D.S. (γ = 0) with S.S. (γ = 1).
Drag the divider and the γ slider yourself on the [project page](https://pithreeone.github.io/FADIR/).*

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

![Comparison with DFPIR and DA-RCOT on the five tasks](assets/fig_compare.png)

*Selected crops from the test sets. D.S. and S.S. are the same trained model
sampled with γ = 0 and γ = 1.*

## News

- **[2026-12-11]** [Project page](https://pithreeone.github.io/FADIR/) is online, with interactive comparisons.
- **[2026-12-10]** Code is released.
- **[2026-11-30]** FADIR is accepted to AAAI 2027.

## TODO

- [x] Release code
- [ ] Release paper on arXiv
- [ ] Release pretrained checkpoints
- [x] Release project page

## Repository structure

- `test.py` — **main evaluation** of the full FADIR pipeline (regression restorer + diffusion)
- `train_restorer.py` / `test_restorer.py` — **Stage 1**: regression restorer (DA-FiLM)
- `train_diffusion.py` — **Stage 2**: fidelity-aware diffusion (CA-TB context, trajectory anchoring, controllable sampling)
- [options](options/) — YAML configuration files
- `models/`, `data/`, `utils/` — network architectures, data loading, and helpers
- [scripts](scripts/) — data preparation (`prepare_datasets.py` downloads and arranges all datasets)
- [examples](examples/) — two test images per task for a quick check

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

## Quick start

After downloading the [pretrained models](#pretrained-models), restore the sample
images in [`examples/`](examples/) (two per task, with ground truth) without
downloading any dataset:

```bash
python test.py --opt=options/test_ds.yml --dataset_path=options/examples.yml
```

Results and the log, with PSNR / SSIM / LPIPS per image, are written to
`results/fadir-ds_<timestamp>/`.

## Dataset preparation

All commands are run from the repository root, and paths in `options/*.yml` are
relative to it. The script below downloads every dataset from its original
source (or the mirror its authors link to) and arranges it as `datasets/`:

```bash
python scripts/prepare_datasets.py               # test sets only (~10 GB download, ~2.7 GB on disk)
python scripts/prepare_datasets.py --split all   # + training and validation sets (~25 GB download)
```

The datasets are not redistributed here; their original licenses and terms of
use apply. If a host refuses an automated download, the script prints the URL;
save the file under `datasets/_downloads/` and run it again. Extracting WED
(training split only) needs a RAR extractor, e.g. `conda install -c conda-forge libarchive`.
To use data you already have, place (or symlink) it as `datasets/` in the layout below.

| Task | Training | Testing | Source |
|---|---|---|---|
| Dehazing | RESIDE OTS (72,135) | SOTS-Outdoor (500) | [RESIDE](https://sites.google.com/view/reside-dehaze-datasets) |
| Deraining | RainTrainL (200) | Rain100L (100) | JORDER |
| Denoising | BSD400 + WED (5,144) | CBSD68, σ = 25 (68) | [BSDS](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/), [WED](https://ece.uwaterloo.ca/~k29ma/exploration/) |
| Deblurring | GoPro (2,103) | GoPro (1,111) | [GoPro](https://seungjunnah.github.io/Datasets/gopro) |
| Low-light | LOL (485) | LOL (15) | [LOL](https://daooshee.github.io/BMVC2018website/) |

Expected folder structure:

```
datasets
|--train
|  |--hazy           |--LQ  |--GT
|  |--rainy          |--RainTrainL  |--LQ  |--GT
|  |--noisy_25       |--GT                    # noise is added on the fly
|  |--motion-blurry  |--LQ  |--GT
|  |--low-light      |--LQ  |--GT
|--val               # <task>/{LQ,GT}; only used to monitor training
|  |--hazy  |--rainy_L  |--noisy_25  |--motion-blurry  |--low-light
|--test
   |--SOTS_outdoor        |--IN     |--GT
   |--Rain100L            |--input  |--target
   |--denoising_testsets  |--CBSD68  |--CBSD68_25
   |--GoPro               |--input  |--target
   |--LOL                 |--low    |--high
```

Pairs are matched by file name (`LQ` ↔ `GT`); for OTS and SOTS, several hazy
images share one clear image and are matched by the name prefix. Use the SOTS
**outdoor** split with the PNG ground truth. Rain100L is cropped from 481×321 to
480×320. `val/` holds the five test sets (the script builds it from `test/` with
hard links); it is only used to monitor training.

The noisy test images are synthesized from the clean CBSD68 images (seed 0;
`prepare_datasets.py` runs this for you):

```bash
python scripts/generate_LQ.py --input datasets/test/denoising_testsets/CBSD68 \
    --output datasets/test/denoising_testsets/CBSD68_25 --sigma 25
```

## Training

FADIR is trained in two sequential stages.

`datasets.train.batch_size` is the total batch size across GPUs. The released
models were trained with the settings in the configs: the restorer on 8 GPUs
(batch 64, 1.4M iterations), the diffusion model on 2 GPUs (batch 16; the
released checkpoint is iteration 360k).

**Stage 1 — regression restorer.** Configure `options/train_restorer.yml`
(`datasets.train.dataroot` / `datasets.val.dataroot` point to the training and
validation data), then:

```bash
torchrun --nproc_per_node=8 --master_port=4444 train_restorer.py --opt=options/train_restorer.yml --launcher pytorch
```

**Stage 2 — fidelity-aware diffusion.** The Stage-1 restorer is frozen and loaded
through `restorer_opt` in `options/train_diffusion.yml`, which points to
`options/test_restorer.yml`; set `path.pretrain_model_G` there to your trained
restorer checkpoint (default: the released `pretrained/fadir_restorer.pth`), then:

```bash
torchrun --nproc_per_node=2 --master_port=4444 train_diffusion.py --opt=options/train_diffusion.yml --launcher pytorch
```

Both stages write checkpoints, logs, and validation images to
`experiments/<name>_<timestamp>/`: `models/<iter>_G.pth` every
`save_checkpoint_freq` iterations, `latest_G.pth` at the end, and the EMA weights
as `latest_EMA.pth`. Without `--launcher pytorch`, training runs on a single GPU.

## Pretrained models

| Model ([Hugging Face](https://huggingface.co/pithreeone/FADIR)) | File | Size |
|---|---|---|
| Stage 1 — regression restorer | `fadir_restorer.pth` | 84 MB |
| Stage 2 — fidelity-aware diffusion | `fadir_diffusion.pth` | 226 MB |

Download both into `pretrained/`:

```bash
hf download pithreeone/FADIR --local-dir pretrained
```

## Evaluation

`test.py` is the main evaluation script: it runs the full FADIR pipeline
(regression restorer + fidelity-aware diffusion) on the five-task benchmark
(Table 1 of the paper):

```bash
python test.py --opt=options/test_ds.yml   # deterministic sampling (D.S.)
python test.py --opt=options/test_ss.yml   # stochastic sampling (S.S.)
```

Metrics are written to the log under `results/<name>_<timestamp>/`, next to the
restored images. The two configs differ
only in the inference-time settings of the `sde:` block, the sampling noise
scale γ (`gamma`) and the trajectory-anchoring strength ρ (`rho`):

| Mode                          | `gamma` | `rho`  | Optimizes            |
|-------------------------------|:-------:|:------:|----------------------|
| Deterministic sampling (D.S.) | `0.0`   | `0.2`  | fidelity (PSNR/SSIM) |
| Stochastic sampling (S.S.)    | `1.0`   | `0.05` | perception (LPIPS)   |

The same trained model gives both outputs. D.S. stays closest to the ground truth
in PSNR, while S.S. restores finer texture such as skin, writing, and fabric:

![Deterministic vs. stochastic sampling](assets/fig_sampling.png)

Expected results (PSNR / SSIM / LPIPS):

| Mode | SOTS | Rain100L | CBSD68 (σ=25) | GoPro | LOL-v1 | Average |
|---|---|---|---|---|---|---|
| D.S. | 32.35 / 0.981 / 0.011 | 37.44 / 0.980 / 0.014 | 31.44 / 0.884 / 0.133 | 30.82 / 0.911 / 0.131 | 23.54 / 0.866 / 0.113 | 31.12 / 0.924 / 0.080 |
| S.S. | 32.09 / 0.978 / 0.011 | 36.74 / 0.976 / 0.015 | 29.85 / 0.852 / 0.084 | 29.85 / 0.891 / 0.095 | 23.59 / 0.855 / 0.091 | 30.42 / 0.910 / 0.059 |

The CBSD68 column uses the paper's noisy images. With the `CBSD68_25` generated
by `prepare_datasets.py` (seed 0), CBSD68 gives 31.37 / 0.884 / 0.135 (D.S.) and
29.81 / 0.852 / 0.086 (S.S.). S.S. draws fresh noise at every step; the configs
fix `manual_seed`, so its numbers can still vary slightly across GPUs and
library versions.

To restore your own images, add an entry with `mode: LQ` and only `dataroot_LQ`
to a dataset file like `options/test_dataset.yml`, named after the degradation
type (`hazy`, `rainy_L`, `noisy_25`, `motion-blurry` or `low-light`), and pass it
with `--dataset_path`. `--deg_type` overrides the type for every test set.

### Scope

The released models handle the five training degradations (haze, rain, Gaussian
noise σ = 25, motion blur, low light), and the degradation type of each input is
given at inference (the dataset name in `options/test_dataset.yml`). They are not
intended for unseen degradation types or real-world mixed degradations.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{fadir,
  title     = {Fidelity-Aware Diffusion for All-in-One Image Restoration},
  author    = {Chen, Yan-Ting and Xu, Yu-Syuan and Chen, Hao-Wei and Kuo, Hsien-Kai and Lee, Chun-Yi},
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
