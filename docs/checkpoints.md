# Checkpoints

## Format

A checkpoint (`model<epoch>.sav`) is a `torch.save` dict with:

| Key | Contents |
|---|---|
| `model` | `BGM.state_dict()` |
| `discriminator` | `BigJointDiscriminator.state_dict()` |
| `epoch` | Epoch number this checkpoint was written at |
| `global_update` | Cumulative optimizer-step count |
| `images_presented` | Cumulative number of training images seen |
| `component_seeds` | The six resolved component seeds, or `None` in `legacy_shared` mode |
| `component_seed_mode` | `derived`, `legacy_shared`, or `explicit_separate` |
| `discriminator_128_extra_downsample` | `learned` or `avgpool` (128 px discriminator variant) |
| `joint_discriminator_parameter_count` | Sanity-check parameter count |
| `deterministic_training`, `deterministic_algorithms_enabled` | Determinism flags in effect for the run |
| `config` | The full resolved CLI arguments for the run, sufficient to reconstruct the model architecture |

Checkpoints are written atomically: `save_checkpoint_atomic` writes to a
`.tmp` file and `os.replace`s it into place, so a crash mid-write cannot
corrupt an existing checkpoint.

## Loading is always strict

`checkpoint.load_checkpoint` calls `load_state_dict(..., strict=True)` for
both the model and the discriminator. A checkpoint that no longer matches the
current model definition (e.g. after a code change to layer shapes) raises
immediately instead of silently dropping or mismatching parameters. There is
no compatibility mode for partial loads.

## Reconstructing a model from a checkpoint alone

Because `config` is embedded in every checkpoint, `dear_highres.evaluate` can
rebuild the exact model architecture without needing a separate config file:

```bash
python -m dear_highres.evaluate \
  --checkpoint results/pendulum/pendulum_dear_linscm_res64/model100.sav \
  --output-dir results/pendulum/pendulum_dear_linscm_res64/eval_100
```

## Output directories fail if they already exist

`prepare_output_dir` refuses to reuse an existing output directory unless you
explicitly pass `--resume <checkpoint path>`, which both loads that checkpoint
(strictly) and permits reusing its directory to continue logging. There is no
implicit overwrite path.

## Compatibility notes

- Checkpoints saved by this repository are **not** compatible with the
  original upstream DEAR (`external/DEAR`/`xwshen51/DEAR`) checkpoint format:
  this fork's discriminator fixes a broadcasting bug in the upstream
  discriminator head (see README "Correctness fixes"), so the state dicts
  have different (correct) shapes for the affected layers.
- Checkpoints are architecture-specific: loading a checkpoint into a model
  built with different `--latent_dim`/`--g_conv_dim`/`--image_size`/etc. than
  the checkpoint's own `config` will fail strict loading rather than silently
  reshaping.
