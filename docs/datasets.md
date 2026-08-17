# Datasets

See the README's dataset support table for tested-vs-experimental status.
This document covers the exact on-disk contracts each loader enforces.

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
- Files are sorted by filename before loading, so training order is
  deterministic across filesystems.
- Images are resized to `--image_size` unless `--strict-native-resolution
  true`, in which case on-disk images must already match `--image_size`
  exactly (a mismatch raises `ValueError`).

### Manifest mode (`--pendulum-manifest <path>`)

A JSON manifest that hash-verifies every image against a recorded factor set
before training starts. Required top-level fields: `schema_version` (one of
`pendulum-factorial-dataset-v1` or
`informal-dear-128px-nested-training-dataset-v1`), a self-consistent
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

```
<data_dir>/labels.csv          # or <data_dir>/xView_1/labels.csv, or <data_dir>/data/xView_1/labels.csv
<data_dir>/images/<file>.png   # or images/img/imgs/train/tiles/<file>, or anywhere under a recursive search
```

- `--label_file` (default `labels.csv`) must contain an image-identifier
  column, auto-detected as the first of `image_id, filename, file_name, file,
  path, image, tile` present, else the CSV's first column.
- Every column named in `--satellite_attrs` (default `buildings,roads,cars`)
  must exist, with values coercible to `{-1, 0, 1}`; non-conforming rows are
  dropped, not errored.
- An optional `split` column, if present, is matched against `train ==
  {train, training, 0}`, `val == {val, valid, validation, dev, 1}`, `test ==
  {test, testing, 2}`; requesting a split with zero matching rows raises
  `ValueError` (no silent fallback to the full table).
- `--satellite_fully_labelled_only true` drops rows containing any `-1`
  label; the default keeps them (semi-supervised).
- Images are resolved by filename under `<root>`, then `images/`, `img/`,
  `imgs/`, `train/`, `tiles/`, then a recursive filesystem search as a last
  resort.
- `--satellite_expected_row_count` and `--satellite_expected_label_sha256`
  optionally freeze the exact row count and label-file hash, failing loudly
  if the on-disk data has drifted.

## CelebA (experimental, not adapted for this fork)

Uses `torchvision.datasets.CelebA`'s standard extracted-directory layout
(`img_align_celeba/`, `list_attr_celeba.txt`, `list_eval_partition.txt`,
`identity_CelebA.txt`, `list_bbox_celeba.txt`,
`list_landmarks_align_celeba.txt`) under `--data_dir`, with the integrity
check relaxed to accept already-extracted files (no original zip archives
required). Requires the `torchvision` optional dependency
(`pip install "dear_highres[celeba]"`). The transform pipeline always
center-crops to 128 px before resizing to `--image_size`, inherited unchanged
from upstream DEAR; this path is not covered by any test in this repository.

## Public image domain

All loaders normalize to `[-1,1]` (the tanh generator domain) via
`ToTensor()` (`[0,255] -> [0,1]`) followed by `Normalize((0.5,)*3, (0.5,)*3)`
(`[0,1] -> [-1,1]`), unless `--normalize_images false` is passed for
non-training use. Saved images (reconstructions, samples, traversals) are
converted back to `[0,1]` with a fixed affine map (`image_domain.denorm`),
never per-image min/max rescaling — see docs/checkpoints.md and the README's
"Correctness fixes" section.
