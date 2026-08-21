# Checkpoints

## Version 2 contract

Every native checkpoint is a `torch.save` dictionary identified by:

```text
kind = "dear_highres.checkpoint"
format_version = 2
```

Version 2 records the model contract directly. The resolved training `config`
is retained for provenance, but it is not used as an implicit substitute for
the required metadata below.

| Key | Contents |
|---|---|
| `architecture` | Canonical model/discriminator revision and every constructor field that changes tensor shapes or forward behaviour |
| `normalization` | Raw, real-training, and generator-output image domains; affine normalization; generator activation; whether domains match |
| `causal` | Prior type, factor count, and adjacency orientation |
| `factors` | Ordered, unique factor names |
| `graph` | Explicit directed adjacency/allowed-edge matrix for the configured SCM |
| `seeds` | Component-seed mode, training seed, and resolved per-component seeds when available |
| `training` | Epoch/next epoch, update and image counters, and determinism flags |
| `model` | `BGM.state_dict()` |
| `discriminator` | `BigJointDiscriminator.state_dict()` |
| `config` | Full resolved run configuration, retained as provenance |
| `inference_only` | Whether the artifact is restricted to inference and prohibited from native weight-loading/training use |

The current writer also retains the former flat `epoch`, `global_update`,
`images_presented`, seed, determinism, and discriminator fields for callers
migrating from the first standalone release. New code should read their
canonical version under `training`, `seeds`, or `architecture`.

Native training checkpoints use normalization contract
`tanh-minus-one-one-v1`: raw `[0,1]` images are transformed with channel-wise
mean/std `(0.5, 0.5, 0.5)`, placing real images in `[-1,1]`, exactly matching
the decoder's `tanh` output. A native checkpoint with mismatched real/fake
domains cannot be created or loaded.

Checkpoints are written atomically: `save_checkpoint_atomic` validates the v2
metadata, writes to a `.tmp` file, then uses `os.replace`, so a crash cannot
partially replace an existing checkpoint.

## Loading and validation

`checkpoint.read_checkpoint` performs one `torch.load` and validates all v2
metadata before any state dict is applied. `checkpoint.load_checkpoint_state`
strictly applies an already-read dictionary, which lets inference code avoid a
second file read. The convenience `checkpoint.load_checkpoint` combines those
steps for native weight loading.

State loading always uses `strict=True`. Missing, unexpected, or shape-mismatched
parameters fail rather than being silently ignored. Basic target-model metadata
(class, image size, latent size, causal factor count/prior, and discriminator
variant) is also checked before state loading.

Explicitly converted checkpoints are marked `inference_only`. They are rejected
by `load_checkpoint`; inference code must opt in with
`load_checkpoint_for_inference`. This prevents a legacy artifact without
optimizer/RNG/data-order state from being mistaken for an exact training resume.

The native v2 payload records training counters but not optimizer, RNG, or
data-order-generator state. The public trainer therefore has no `--resume`
option: a weights-only reload must not be presented as exact continuation.

## Legacy checkpoints: conversion is mandatory

An absent or unknown `format_version` raises `LegacyCheckpointError`. The
loader never guesses architecture, normalization, factor order, graph, or a
legacy format from key names or tensor shapes.

Convert a supported artifact explicitly:

```bash
python -m dear_highres.convert_checkpoint \
  --input /path/to/legacy/model.sav \
  --output /path/to/converted/model_v2.sav \
  --legacy-format upstream-dear-v1 \
  --normalization zero-one \
  --config /path/to/fully-resolved-legacy-config.yaml
```

Supported legacy-format declarations are:

- `upstream-dear-v1`: the original DEAR top-level `model` and
  `discriminator` state dictionaries for the structurally equivalent 64px
  SAGAN. Named generator/discriminator blocks are remapped explicitly. The
  upstream 128px attention placement and noise tensors are not equivalent to
  v2 and are rejected with a limitation message rather than approximated.
- `dear-highres-v1`: unversioned checkpoints from the first standalone
  `dear_highres` release.

`--normalization` is always required:

- `minus-one-one` declares that real images were normalized to the generator's
  `[-1,1]` tanh domain.
- `zero-one` declares the historical mismatch where real images remained in
  `[0,1]` while generated images were in `[-1,1]`. The converter records that
  limitation explicitly. Such a checkpoint is inference-only and the mismatch
  must never be used for new training.

The JSON or YAML file passed to `--config` must be a fully resolved architecture
config, not a partial defaults file. It must include the dataset, ordered
`factor_names`, graph, and all model/discriminator constructor fields. The
resize contract must also be explicit as `resize_method: bilinear` and
`resize_antialias: true`. The converter refuses missing preprocessing fields
or a config whose `normalize_images` value contradicts the explicit
`--normalization` declaration.

Before writing output, conversion:

1. constructs the declared architecture;
2. applies only the declared format's explicit key mapping (the pinned
   upstream mapping is 64px-only), then requires exact key sets;
3. requires every tensor shape to match;
4. loads both state dictionaries with `strict=True`;
5. records the source file's SHA-256, declared legacy format and normalization,
   and conversion limitations; and
6. marks the result `inference_only` because the supported legacy formats do
   not define complete optimizer, RNG, and data-order state.

Conversion never overwrites an existing output path.

## Reconstructing a model

`load_inference_bundle` reads once, validates canonical metadata, constructs
the declared architecture and graph, applies state strictly, and returns the
model with its resolved inference configuration. Lower-level callers can use
`config_from_checkpoint`, `construct_from_checkpoint`, and
`load_checkpoint_state` separately. No inference path derives architecture
from a filename.

Public v2 inference commands include:

```bash
python -m dear_highres.sample --checkpoint /path/to/model.sav
python -m dear_highres.reconstruct --checkpoint /path/to/model.sav --data-dir /path/to/data
python -m dear_highres.counterfactuals --checkpoint /path/to/model.sav \
  --data-dir /path/to/data --intervention angle=0.5
python -m dear_highres.evaluate --checkpoint /path/to/model.sav \
  --data-dir /path/to/data --output-dir /path/to/evaluation
```

These commands explicitly use the inference loader and therefore accept
converted `inference_only` v2 artifacts. The lower-level native state loader
rejects them unless its inference-only path is selected explicitly.

## Output directories

`prepare_output_dir` refuses to reuse an existing output directory. There is no
implicit overwrite or resume path.
