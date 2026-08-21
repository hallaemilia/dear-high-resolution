# Changelog

## 0.2.0 - 2026-08-21

- Reduced the public data surface to Pendulum and preprocessed
  satellite/xView-derived tiles, with exact schemas and native-size acceptance
  coverage at 64, 96, and 128 px; removed unverified CelebA paths and result
  assets.
- Replaced JSON experiment copies with six readable YAML configurations that
  declare ordered factors, a DAG edge mask, architecture revision,
  normalization/resize behavior, and independent seed policy.
- Added public deterministic `sample`, `reconstruct`, and `counterfactuals`
  commands plus a shared lightweight evaluator. Sampling now passes exogenous
  noise through the learned SCM; paired counterfactual decodes reuse identical
  implicit-generator noise and implement exact no-op behavior.
- Introduced validated checkpoint format v2 with canonical architecture,
  image-domain/resize, factor, graph, component-seed, and training-counter
  metadata. Added strict one-read construction/loading and atomic writes.
- Added an explicit legacy conversion command. The pinned upstream 64px SAGAN
  has a tested named-block remap; architecturally different upstream 128px
  checkpoints are rejected explicitly. Historical real/fake domain mismatch
  is recorded and inference-only, never silently enabled for training.
- Enforced `[batch,1]` discriminator scores, batch-size-one training behavior,
  real/fake `[-1,1]` domain consistency, explicit/verified component and data
  seeds, semantic runtime sub-seeds, and explicit acyclic graph/factor order.
- Removed the misleading weight-only training resume path and made every output
  directory fail closed on reuse.
- Added pinned upstream lineage and a release manifest so configs, dataset and
  checkpoint documentation, citation, licence, notice, and modification
  history ship with source and wheel distributions.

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
