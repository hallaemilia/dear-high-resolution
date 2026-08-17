# dear_highres

A standalone, installable fork of **DEAR** (Disentangled gEnerative causAl
Representation learning), extended to train at 64/96/128 px resolutions on
Pendulum and satellite/xView imagery.

- **Upstream**: [xwshen51/DEAR](https://github.com/xwshen51/DEAR), Apache-2.0.
- **Paper**: Shen, Liu, Dong, Lian, Chen, Zhang. *Weakly Supervised
  Disentangled Generative Causal Representation Learning*. JMLR 23(241),
  2022. [jmlr.org/papers/v23/21-0080](http://jmlr.org/papers/v23/21-0080.html)

DEAR jointly trains an encoder, a SAGAN-based decoder, a structural causal
model (SCM) prior over a subset of latent dimensions, and a discriminator, so
that intervening on the learned causal factors produces controllable
counterfactual images. This fork extends the resolution-64 upstream
implementation to 96 and 128 px (see "What this fork changes" below), fixes a
discriminator broadcasting bug present upstream, and replaces the original
Weights & Biases integration with local stdout/CSV/JSON logging.

## Dataset support

| Dataset | Task | Resolutions | Channels | Label / factor format | Directory structure | Status |
|---|---|---|---|---|---|---|
| Pendulum | Causal disentanglement, 4 factors (angle, light, shadow length, shadow position) | 64, 96, 128 | 3 (RGB) | Filename-encoded floats, or a hash-verified JSON manifest | `<data_dir>/train/<name>_<a>_<l>_<sl>_<sp>.png` (see docs/datasets.md) | **Tested** (CPU smoke-trained end-to-end on synthetic data in `tests/test_smoke.py`; not validated against published results) |
| Satellite / xView | Causal disentanglement, 3 binary factors (buildings, roads, cars) | 64, 96, 128 | 3 (RGB) | CSV columns in `{-1, 0, 1}` | `<data_dir>/labels.csv` + image files (see docs/datasets.md) | **Tested** (same caveat as above) |
| Satellite / xView | as above | 256 | 3 (RGB) | as above | as above | Supported but not formally tested here (higher memory use; no bundled smoke test) |
| CelebA | Causal disentanglement, `smile`/`age` factor sets | 128 (fixed center-crop before resize) | 3 (RGB) | torchvision `CelebA` attribute files | Standard extracted torchvision CelebA layout | **Experimental** — inherited from upstream DEAR, not adapted for multi-resolution training, not covered by any test here |

"Tested" means the training code path runs correctly end-to-end (verified by
this repository's own CPU smoke tests on synthetic data); it is not a claim
about generated-image quality or a reproduction of any published numbers,
which are not included in this repository.

## Requirements

- Python >= 3.9 (tested locally with 3.9.6; CI additionally runs 3.11)
- PyTorch >= 2.0 (tested locally with 2.8.0)
- CPU is sufficient for the smoke tests and tiny runs in this README. Real
  training (hundreds of epochs at 64-128 px) is impractical on CPU and was
  developed against a single CUDA GPU; Apple Silicon `mps` is accepted by
  `--device` but not verified here.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

`torchvision` is only needed for CelebA loading; install it separately
(`pip install -e ".[celeba]"`) if you need that experimental path.

## Quick start (five minutes)

No dataset download required — this generates a tiny synthetic Pendulum-shaped
dataset, trains for one step, and generates images from the checkpoint:

```bash
bash examples/quickstart.sh
```

Or run the pieces yourself:

```bash
python examples/generate_synthetic_pendulum.py --output-dir /tmp/pendulum_demo --n 8

python -m dear_highres.train \
  --dataset pendulum --labels pend --sup_type l2 \
  --data_dir /tmp/pendulum_demo --image_size 64 \
  --latent_dim 6 --enc_arch resnet18 --enc_fc_size 32 \
  --g_conv_dim 8 --d_conv_dim 8 --dis_fc_size 32 \
  --batch_size 2 --num_workers 0 --n_epochs 1 --max-batches-per-epoch 1 \
  --output-dir /tmp/pendulum_demo_run

python -m dear_highres.evaluate \
  --checkpoint /tmp/pendulum_demo_run/model1.sav \
  --output-dir /tmp/pendulum_demo_eval
```

## Dataset preparation

See [docs/datasets.md](docs/datasets.md) for the exact directory layout and
label format each loader requires, and for what "native resolution" means for
Pendulum. Real Pendulum data is generated from factor renders (see the
upstream DEAR README for the original data source); real satellite/xView
tiles come from the [xView dataset](http://xviewdataset.org/). Neither
dataset is bundled with this repository.

## Training

Config files in `configs/` hold the resolved arguments for each verified
dataset/resolution combination; `--config` loads one as defaults, and any
explicit CLI flag overrides it:

```bash
python -m dear_highres.train --config configs/pendulum_64.json  --data_dir /path/to/pendulum_64
python -m dear_highres.train --config configs/pendulum_96.json  --data_dir /path/to/pendulum_96
python -m dear_highres.train --config configs/pendulum_128.json --data_dir /path/to/pendulum_128

python -m dear_highres.train --config configs/satellite_64.json  --data_dir /path/to/xView_1
python -m dear_highres.train --config configs/satellite_96.json  --data_dir /path/to/xView_1
python -m dear_highres.train --config configs/satellite_128.json --data_dir /path/to/xView_1
```

Run `python -m dear_highres.train --help` for the full flag list.

## Evaluation and image generation

```bash
python -m dear_highres.evaluate \
  --checkpoint results/pendulum/pendulum_dear_linscm_res64/model100.sav \
  --output-dir results/pendulum/pendulum_dear_linscm_res64/eval_100 \
  --data-dir /path/to/pendulum_64 \
  --n-samples 16 --n-recons 8
```

Writes `gen.png` (unconditional samples), `trav.png` (per-factor latent
traversals), and — if `--data-dir` is given — `recon.png` (real/reconstructed
image pairs), plus a `metadata.json` describing the run. `--data-dir` is
optional; omit it to only generate unconditional samples and traversals.

## Checkpoints

See [docs/checkpoints.md](docs/checkpoints.md). In short: every checkpoint
embeds its full training configuration (so `evaluate` can rebuild the model
from the checkpoint alone), loading is always strict (`strict=True`, no
silent partial loads), and output directories fail if they already exist
unless you pass `--resume <checkpoint path>`.

## Reproducibility and seeds

See [docs/reproducibility.md](docs/reproducibility.md) for the component-seed
derivation formula and why it cannot collide. In short: `--seed-mode derived`
(the default) derives six independent, collision-free component seeds from
one user-facing `--seed`; `legacy_shared` and `explicit_separate` remain
available for reproducing historical runs.

## Output directory structure

```
<output-dir>/
  config.json               # resolved CLI arguments for this run
  metadata.json              # git commit, Python/Torch/CUDA versions, determinism flags
  log.txt                    # plain-text training log
  training_progress.csv      # per-logged-batch losses and scores
  epoch_summary.csv          # per-epoch timing and instability flags
  model<epoch>.sav           # checkpoints (see docs/checkpoints.md)
  matrices/epoch_<NNNN>/     # learned SCM adjacency matrix exports (.npy/.csv/.svg)
  recon_<epoch>_<step>.png   # periodic reconstruction grid (if sample_every_epoch > 0)
  gen_<epoch>_<step>.png     # periodic unconditional samples
  trav_<epoch>_<step>.png    # periodic latent traversals
```

## Correctness fixes relative to upstream DEAR

- **Discriminator output shape.** Upstream's image-discriminator head applies
  `torch.squeeze` to a `[B, 1]` score, collapsing it to `[B]` (or a bare
  scalar when `B == 1`). Combined with the unsqueezed `[B, 1]` scores from the
  other two discriminator heads, this silently broadcasts into an unintended
  `[B, B]` tensor for any batch size `B > 1`, corrupting every downstream
  loss. This fork removes the squeeze: every discriminator branch returns
  exactly `[B, 1]`, verified in `tests/test_models.py`.
- **Image domain.** Real and generated images share the `[-1,1]` tanh
  training domain; `--normalize_images false` is rejected outright before
  training starts. Saved images use a fixed `[-1,1] -> [0,1]` affine
  conversion (`image_domain.denorm`) at the model boundary, replacing an
  upstream-inherited per-image min/max rescale that was silently distorting
  absolute pixel intensities in saved PNGs (see `tests/test_evaluate.py`).
- **Component seeds.** See "Reproducibility and seeds" above.
- **Resolution-generic architecture.** Upstream hard-codes separate
  generator/discriminator branches per resolution (64/128/512), with a
  256 px branch that references an undefined `self.block7`. This fork
  computes block counts and self-attention placement generically from
  `image_size` for any resolution >= 64 that is a multiple of 16.

## Known limitations

- No real-dataset training results are included in this repository; "tested"
  status (see the dataset table) refers only to the code path running
  correctly on synthetic data, not to model quality.
- CelebA support is inherited from upstream and not adapted for
  multi-resolution training (see the dataset table).
- 256 px satellite training is supported by the architecture but not covered
  by a bundled smoke test.
- GPU-specific behavior (multi-GPU `DataParallel`, CUDA determinism, `mps`)
  was not re-verified when this repository was extracted; see the project's
  verification notes for exactly what was and wasn't checked locally.
- No quantitative disentanglement or image-quality metrics are included in
  this repository.

## Citation and license

Licensed under Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). If
you use this software, please cite it (see [CITATION.cff](CITATION.cff)) and
cite the original DEAR paper for the underlying method:

```bibtex
@article{JMLR:v23:21-0080,
  author  = {Xinwei Shen and Furui Liu and Hanze Dong and Qing Lian and Zhitang Chen and Tong Zhang},
  title   = {Weakly Supervised Disentangled Generative Causal Representation Learning},
  journal = {Journal of Machine Learning Research},
  year    = {2022},
  volume  = {23},
  number  = {241},
  pages   = {1--55},
  url     = {http://jmlr.org/papers/v23/21-0080.html}
}
```
