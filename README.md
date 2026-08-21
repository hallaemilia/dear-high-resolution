# DEAR High-Resolution

An installable extension of
[DEAR](https://github.com/xwshen51/DEAR) for causal representation learning at
64×64, 96×96, and 128×128. The public package contains one model stack, one
data layer, one trainer, versioned checkpoint handling, and shared inference
primitives for reconstruction, sampling, counterfactuals, and lightweight
evaluation.

## Supported data

| Dataset | Factors, in configured order | On-disk input | Verified resolutions |
|---|---|---|---|
| Pendulum | `angle`, `light`, `shadow_length`, `shadow_position` | PNGs with filename labels, or a hash-verified manifest | 64, 96, 128 |
| Satellite/xView-derived tiles | `buildings`, `roads`, `cars` | `labels.csv` plus preprocessed RGB tiles | 64, 96, 128 |

The satellite loader does not parse raw xView annotations. It consumes a
preprocessed and labelled tile dataset whose preparation provenance must be
kept separately. No other original DEAR dataset is advertised: inherited
CelebA code was removed because it was not verified at every public
resolution.

“Verified” means the acceptance suite materializes native-size RGB inputs,
loads them through the public data layer, performs model/discriminator forward
passes, trains a real optimizer step, saves and strictly reloads a checkpoint,
and reconstructs an image at each dataset/resolution pair. These are synthetic
smoke datasets; this repository does not claim reproduced paper metrics or
real-dataset image quality. The exact schemas, split rules, normalization, and
resize behavior are in [docs/datasets.md](docs/datasets.md).

## Install

Python 3.9 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Commands

Train from one of the six small YAML configurations. Explicit CLI arguments
override configuration values.

```bash
python -m dear_highres.train \
  --config configs/pendulum_64.yaml \
  --data_dir /path/to/pendulum_64 \
  --output-dir runs/pendulum_64
```

The same pattern applies to `pendulum_{96,128}.yaml` and
`satellite_{64,96,128}.yaml`.

Reconstruct deterministic input/checkpoint pairs. Pass `--config` or
`--data-dir` when data moved after training.

```bash
python -m dear_highres.reconstruct \
  --checkpoint runs/pendulum_64/model5.sav \
  --config configs/pendulum_64.yaml \
  --data-dir /path/to/pendulum_64
```

Generate paired deterministic counterfactuals. Intervention values explicitly
address learned model-space causal coordinates; the package does not pretend
that classifier logits are calibrated raw physical units.

```bash
python -m dear_highres.counterfactuals \
  --checkpoint runs/pendulum_64/model5.sav \
  --config configs/pendulum_64.yaml \
  --data-dir /path/to/pendulum_64 \
  --intervention angle=0.5

python -m dear_highres.counterfactuals \
  --checkpoint runs/pendulum_64/model5.sav \
  --data-dir /path/to/pendulum_64 --no-op
```

Sample or compute lightweight reconstruction metrics:

```bash
python -m dear_highres.sample --checkpoint runs/pendulum_64/model5.sav

python -m dear_highres.evaluate \
  --checkpoint runs/pendulum_64/model5.sav \
  --data-dir /path/to/pendulum_64 \
  --output-dir runs/pendulum_64/evaluation
```

Every command has `--help`. `bash examples/quickstart.sh` runs a disposable
synthetic Pendulum training and inference walkthrough.

## Scientific contract

- Every discriminator branch and the joint score return `[batch, 1]`, including
  at batch size one. Encoder normalization is also safe for a one-item training
  batch.
- Raw pixels follow `[0,255] → [0,1] → [-1,1]`. Real training images therefore
  share the generator's `tanh` domain. Training rejects
  `normalize_images=false`; this mismatch cannot be configured silently.
- Ordered factor names and a directed acyclic adjacency mask are mandatory for
  SCM training and are stored in checkpoints. `graph[parent][child] == 1`
  permits that direct edge.
- One training seed resolves to explicit encoder, decoder, SCM,
  discriminator, data-order, and training-noise seeds. Initialization and
  runtime-operation streams are isolated so paired seeds remain comparable
  across resolutions.
- Reconstruction, sampling, and counterfactual decoding use isolated seeds.
  Factual and intervened images reuse the same implicit-decoder noise. A no-op
  returns an exact clone; an actual intervention clamps its target and
  recomputes descendants by abduction–action–prediction.
- Native checkpoints record architecture, image normalization and resize,
  ordered factors, graph, seed policy, and training counters before strict
  state loading is allowed.

See [docs/reproducibility.md](docs/reproducibility.md) and
[docs/checkpoints.md](docs/checkpoints.md) for the complete contracts.

## Legacy checkpoints

Unversioned or unknown checkpoints are never guessed from parameter names or
shapes. Convert a supported format with explicit architecture and normalization:

```bash
python -m dear_highres.convert_checkpoint \
  --input /path/to/legacy/model.sav \
  --output /path/to/converted/model_v2.sav \
  --legacy-format upstream-dear-v1 \
  --normalization zero-one \
  --config /path/to/fully-resolved-legacy-config.yaml
```

Converted artifacts record their source SHA-256 and limitations and are
inference-only. The `upstream-dear-v1` mapping is intentionally limited to the
structurally equivalent 64px model. The upstream Pendulum path's historical
`[0,1]` real/`[-1,1]` fake mismatch is preserved as metadata, never enabled for
new training. Training continuation is not exposed: v2 does not serialize
optimizer/RNG/data-order state, so treating a weights-only reload as an exact
resume would be misleading.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers both datasets at all three public resolutions, model and
discriminator forward paths, one optimizer step, strict checkpoint round-trip,
reconstruction, deterministic sampling and data order, component seeds,
real/fake domains, no-op counterfactuals, and an actual causal intervention.

## Attribution

Based on DEAR by Shen et al. See [CITATION.cff](CITATION.cff) for citation
details and [UPSTREAM.md](UPSTREAM.md) for source lineage. Apache-2.0; see
[LICENSE](LICENSE).
