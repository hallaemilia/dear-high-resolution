# Datasets

The public data layer supports only Pendulum and preprocessed
satellite/xView-derived tiles, each at exactly **64, 96, and 128 px**. CelebA is not part of
the public high-resolution package because that inherited path was not adapted
or verified at all three resolutions.

This document covers the exact on-disk contracts each loader enforces. A
training loader shuffles and drops an incomplete final batch. Inference tools
must use `make_inference_dataloader`, which preserves sorted/CSV row order and
retains the final incomplete batch.

## Shared image preprocessing

- Every image is converted to three-channel RGB.
- With exact/native-resolution checking disabled, the complete image is
  resized directly to an `image_size × image_size` square using Pillow
  **bilinear** interpolation. There is no crop and the original aspect ratio
  is not preserved.
- With exact/native-resolution checking enabled, no resize is performed and a
  non-square or wrong-sized image raises `ValueError`.
- The implementation uses local Pillow/NumPy/Torch operations, not
  torchvision transforms, so installing an optional package cannot change
  interpolation or antialias defaults.
- Pixel bytes are converted by `[0,255] -> [0,1] -> [-1,1]`, with
  `x_model = 2 * x_byte / 255 - 1`. Training requires this normalization so
  real images match the generator's tanh domain. `normalize_images=False` is
  available only to non-training callers.

## Pendulum

Two loading modes, selected by whether `--pendulum-manifest` is set.

### Legacy directory mode (no manifest)

```
<data_dir>/train/<name>_<angle>_<light>_<shadow_length>_<shadow_position>.png
```

- Any filename prefix before the first underscore is ignored.
- The four underscore-separated tokens after the prefix (extension stripped)
  are parsed as floats, in the order `angle, light, shadow_length,
  shadow_position`.
- Values must be finite and lie respectively in `[0,40.5]`, `[48,88.5]`,
  `[2,14.8639]`, and `[2.0178,14.4211]`. CE supervision scales those ranges to
  `[0,1]`. The upstream-compatible fallback L2 statistics are means
  `(20.25,68.25,6.9928,8.7982)` and standard deviations
  `(11.8357,11.8357,2.8422,2.1776)`; formal manifest-based L2 runs record and
  validate their own train-split statistics.
- Files are sorted by filename before loading, so training order is
  deterministic across filesystems.
- Images are resized to `--image_size` unless
  `--strict-native-resolution true`, in which case on-disk images must already match `--image_size`
  exactly (a mismatch raises `ValueError`). See the shared preprocessing
  section for the pinned resize method.
- The loader accepts only `.png` files. Each filename must encode exactly the
  four supported factors, in this fixed order: `angle`, `light`,
  `shadow_length`, `shadow_position`.
- Public resolutions are 64, 96, and 128 px. Any other `image_size` is
  rejected before data loading.

### Manifest mode (`--pendulum-manifest <path>`)

A JSON manifest that hash-verifies every image against a recorded factor set
before training starts. Required top-level fields: `schema_version` (exactly
`pendulum-factorial-dataset-v1`), a self-consistent
`manifest_sha256`/`dataset_id` pair, `factor_names` (must equal
`["angle", "light", "shadow_length", "shadow_position"]`), `spec.resolutions`,
`spec.split_counts`, `sources[]` (each with `source_id`, `split`,
`loader_factors`), and `observational_renders[]` (each with `source_id`,
`split`, `resolution`, and an `image` block with a manifest-relative `path`,
`width`/`height`/`channels`/`mode`, and `sha256`).

`--data_dir` must equal `<manifest directory>/native/<image_size>/`. Every
registered image must exist at that path, its actual dimensions/mode/SHA-256
must match the manifest, its filename-encoded labels must match the
manifest's `loader_factors`, and the manifest's registered image set must
exactly equal the directory listing (no extra or missing files).

`--pendulum-normalization-manifest` (defaults to `--pendulum-manifest`)
supplies frozen label mean/std for `--sup_type l2`, read from
`normalization.dear_raw_labels` in the manifest.

## Satellite / xView

This loader consumes an already-preprocessed, labelled tile dataset derived
from satellite imagery. It does not parse raw xView annotations or define how
the three binary factors should be derived; dataset preparation must do that
before training and preserve its provenance separately.

```
<data_dir>/labels.csv
<data_dir>/images/<relative/path/to/file>
```

- `labels.csv` must be directly under the exact `--data_dir` supplied. Image
  identifiers are paths relative to `<data_dir>/images/`; absolute paths and
  `..` escapes are rejected. The loader performs no recursive basename search.
- `--label_file` (default `labels.csv`) must contain an image-identifier
  column, auto-detected as the first of `image_id, filename, file_name, file,
  path, image, tile` present, else the CSV's first column.
- Every column named in the required explicit `factor_names` configuration
  must exist. Factor order is exactly the configured column order. Values must be coercible to
  `{-1, 0, 1}`; non-conforming rows are dropped.
- A named split requires a `split` column and is matched against `train ==
  {train, training, 0}`, `val == {val, valid, validation, dev, 1}`, `test ==
  {test, testing, 2}`. A missing split column or a split with zero matching
  rows raises `ValueError`; there is no fallback to the full table. Use the
  explicit split name `all` to intentionally consume every CSV row, whether or
  not a split column exists.
- `--satellite_fully_labelled_only true` drops rows containing any `-1`
  label; the default keeps them (semi-supervised).
- By default, images are resized to the requested square resolution using the
  shared preprocessing contract. `--satellite_require_exact_resolution true`
  instead requires materialized native tiles of the exact requested size.
- Public resolutions are 64, 96, and 128 px. Any other `image_size` is
  rejected before data loading.
- `--satellite_expected_row_count` and `--satellite_expected_label_sha256`
  optionally freeze the exact row count and label-file hash, failing loudly
  if the on-disk data has drifted.

## Public image domain

Native training and inference loaders use the shared `[-1,1]` image-domain
mapping above. An explicitly converted historical `zero-one` checkpoint is the
only inference path that requests unnormalized `[0,1]` real images. Generated
images are always converted back to `[0,1]` with the fixed affine map in
`image_domain.denorm`, never per-image min/max rescaling.
