# Reproducibility

## Component seeds

DEAR initializes five independent stochastic components plus a training-noise
stream:

| Component | What it seeds |
|---|---|
| `encoder_seed` | Encoder (ResNet) weight initialization |
| `decoder_seed` | Decoder (SAGAN generator) weight initialization |
| `scm_seed` | Causal SCM prior weight initialization |
| `discriminator_seed` | Joint discriminator weight initialization |
| `data_order_seed` | `DataLoader` shuffling order |
| `training_noise_seed` | Latent-prior sampling, reparameterization noise, generator noise injection |

Sharing one global seed across all of them (the historical default) made runs
sensitive to unrelated changes: building a wider decoder consumes a different
number of random draws during construction, which could silently shift the
data order or noise stream of an otherwise-identical run.

### `--seed-mode derived` (default)

Given one user-facing `--seed` (the training seed), each component seed is
derived by bit-packing:

```
component_seed = (training_seed << 3) | component_index
```

with a fixed component order: `0=encoder, 1=decoder, 2=scm, 3=discriminator,
4=data_order, 5=training_noise` (see `COMPONENT_SEED_NAMES` in `seeds.py`).

This is collision-free by construction:

- **Within one training seed**, the six component seeds differ only in their
  low 3 bits, so they are always pairwise distinct.
- **Across two distinct training seeds** `a != b`, the derived seeds occupy
  disjoint ranges `[a*8, a*8+5]` and `[b*8, b*8+5]`, which never overlap
  because `a*8 + 5 < (a+1)*8` for any integer `a`.

`--seed` must therefore satisfy `0 <= seed < 2**60` (so the packed value stays
under `2**63`); this is enforced in `seeds.derive_component_seed`.

Each component's initialization runs inside `seeds.seeded_torch_rng`, which
forks and restores the CPU default RNG generator around that component's
construction (`torch.random.fork_rng(devices=[])`). This means seeding one
component can never perturb the outer stream used for data ordering or
training noise, no matter how many parameters that component happens to
construct — including across resolutions: a 128 px generator builds more
blocks than a 64 px one, but both leave the outer RNG stream untouched
(see `tests/test_models.py::ComponentSeedIndependenceTest`).

Training also derives a fresh operation seed from
`(training_noise_seed, global_update, phase, repetition)` with a personalized
BLAKE2b digest. The coordinates describe semantic operations, never tensor
shapes. The discriminator and generator phases reset their Torch streams at
those boundaries, so extra resolution-dependent decoder draws cannot shift
the next paired phase or batch. The acceptance suite verifies this property by
placing different-size random draws between identically addressed operations.

### Historical `legacy_shared` provenance

A single global stream, seeded once from `--seed`, drives every component's
initialization plus data ordering and training noise, with no isolation.
This describes original/pre-fork artifacts; resolution changes can shift data
order and noise. New public training does not expose this mode. Explicitly
converted legacy checkpoints retain it only as historical provenance before
the converter marks their component seeds unknown.

### `--seed-mode explicit_separate`

Supply all six `--<component>-seed` flags manually (all-or-nothing, and they
must be pairwise distinct). Each component still initializes inside
`seeded_torch_rng`, same isolation as `derived` mode, but the values are
whatever you provide instead of being derived from one seed.

## Every run's exact configuration is saved

`config.json` (full resolved CLI arguments) and `metadata.json` (git commit,
Python/Torch/CUDA versions, determinism flags) are written to the output
directory at the start of every run. The same configuration is also embedded
in every checkpoint for provenance. Inference construction uses the
checkpoint's canonical architecture, normalization, ordered factors, and graph
fields rather than trusting that provenance copy (see `docs/checkpoints.md`).

## Deterministic inference comparisons

Reconstruction, sampling, and counterfactual decoding run inside isolated
Torch RNG contexts and restore the caller's CPU/CUDA/MPS RNG state. For a
counterfactual pair, the factual and intervened latent values are decoded with
the same seed. Thus implicit generator noise is paired instead of being a
source of visual differences. The factual latent is encoded once; an empty
intervention is an exact clone, while a non-empty SCM intervention uses
abduction–action–prediction and clamps each requested target exactly.

## Determinism

`--deterministic-training true` calls `torch.use_deterministic_algorithms(True)`
and sets `cudnn.deterministic = True` / `cudnn.benchmark = False`. On CUDA this
additionally requires `CUBLAS_WORKSPACE_CONFIG` to be set to `:4096:8` or
`:16:8` *before the Python process starts* (it cannot be set from within the
script). This is independent of the seed mode above — determinism controls
whether individual GPU kernels are allowed to be nondeterministic, not which
seeds are used.

## What is not covered

This repository does not include GPU-specific reproducibility testing (exact
bitwise reproducibility across different GPU models/driver versions is not
guaranteed by PyTorch even with `deterministic_training` enabled). All seed
and checkpoint tests in `tests/` run on CPU.
