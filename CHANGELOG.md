# Changelog

## 0.1.0 - 2026-08-17

Initial standalone release, extracted from a larger research repository.

- Restructured into an installable `src/dear_highres` package with separate
  model, dataset, training, checkpoint, evaluation, and logging modules.
- Removed all Weights & Biases integration (CLI flags, environment
  variables, logging calls); training now logs to stdout plus local CSV/JSON
  files only.
- Replaced the seven shell-script configs with JSON config files loaded via
  `--config`.
- Added collision-free, checkpointed derivation of the six component seeds
  (encoder/decoder/SCM/discriminator/data-order/training-noise) from a single
  user-facing training seed, as the new default seeding mode; the previous
  shared-stream and manual-per-component modes remain available for
  reproducing historical runs.
- Fixed the image-saving path to use a fixed `[-1,1] -> [0,1]` conversion
  (`image_domain.denorm`) instead of per-image min/max rescaling.
- Enforced strict checkpoint loading and made output directories fail if
  they already exist unless `--resume <checkpoint>` is passed.
- Removed dead code inherited from upstream DEAR (an unreachable, broken
  CelebA-CSV loader branch; an uninstantiated discriminator head; unused
  `--dec_arch`/`--sample_every` CLI flags; a broken `--resume` fallback that
  referenced a never-defined `args.model_type`).
- Documented dataset support status (tested vs. experimental) for Pendulum,
  satellite/xView, and CelebA.
