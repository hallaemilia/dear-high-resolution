"""Dataset loaders for DEAR: Pendulum and preprocessed satellite/xView tiles.

All loaders normalize images to `[-1,1]` (the tanh generator domain) unless
`normalize_images=False` is passed explicitly for non-training use; see
`image_domain.py` for the inverse conversion used when saving images.
`docs/datasets.md` documents the exact directory layout and label format
each loader expects.  Image preprocessing is implemented locally with Pillow
and Torch so installing torchvision cannot silently change resize semantics.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

SUPPORTED_RESOLUTIONS = (64, 96, 128)
PENDULUM_FACTOR_NAMES = ('angle', 'light', 'shadow_length', 'shadow_position')
PENDULUM_FACTOR_MIN = (0.0, 48.0, 2.0, 2.0178)
PENDULUM_FACTOR_MAX = (40.5, 88.5, 14.8639, 14.4211)
PENDULUM_L2_MEAN = (20.25, 68.25, 6.9928, 8.7982)
PENDULUM_L2_STD = (11.8357, 11.8357, 2.8422, 2.1776)
SATELLITE_DEFAULT_FACTOR_NAMES = ('buildings', 'roads', 'cars')
PENDULUM_MANIFEST_DATASET_PREFIXES = {
    'pendulum-factorial-dataset-v1': 'pendulum-factorial-dataset:',
}


def _validate_public_resolution(image_size):
    if isinstance(image_size, bool):
        raise ValueError('image_size must be one of {}, got {!r}'.format(
            SUPPORTED_RESOLUTIONS, image_size
        ))
    try:
        image_size = int(image_size)
    except (TypeError, ValueError) as exc:
        raise ValueError('image_size must be one of {}, got {!r}'.format(
            SUPPORTED_RESOLUTIONS, image_size
        )) from exc
    if image_size not in SUPPORTED_RESOLUTIONS:
        raise ValueError(
            'Unsupported public image_size {}; expected one of {}'.format(
                image_size, SUPPORTED_RESOLUTIONS
            )
        )
    return image_size


def _validate_pendulum_factors(values, *, source):
    values = [float(value) for value in values]
    if len(values) != len(PENDULUM_FACTOR_NAMES) or not np.isfinite(values).all():
        raise ValueError('{} must contain four finite Pendulum factors'.format(source))
    for name, value, minimum, maximum in zip(
        PENDULUM_FACTOR_NAMES, values, PENDULUM_FACTOR_MIN, PENDULUM_FACTOR_MAX
    ):
        if not minimum <= value <= maximum:
            raise ValueError(
                '{} factor {}={} is outside [{}, {}]'.format(
                    source, name, value, minimum, maximum
                )
            )
    return values


class _RGBImageTransform:
    """Convert a Pillow image to CHW float32 with a fixed resize/domain policy.

    Resizing is an exact square resize (aspect ratio is not preserved) using
    Pillow bilinear interpolation.  Keeping this implementation local avoids
    torchvision-version-dependent interpolation or antialias defaults.
    """

    def __init__(self, image_size, *, resize, normalize_images):
        self.image_size = _validate_public_resolution(image_size)
        self.resize = bool(resize)
        self.normalize_images = bool(normalize_images)

    def __call__(self, image):
        image = image.convert('RGB')
        if self.resize:
            resampling = getattr(Image, 'Resampling', Image)
            image = image.resize(
                (self.image_size, self.image_size),
                resample=resampling.BILINEAR,
            )
        array = np.asarray(image, dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        if self.normalize_images:
            tensor = tensor.mul(2.0).sub(1.0)
        return tensor


def _satellite_factor_names(args):
    configured = getattr(args, 'factor_names', None)
    if configured in (None, ''):
        raise ValueError('Satellite loading requires explicit ordered factor_names')
    if isinstance(configured, str):
        names = [name.strip() for name in configured.split(',') if name.strip()]
    else:
        names = [str(name).strip() for name in configured if str(name).strip()]
    if not names:
        raise ValueError('Satellite factor_names must contain at least one CSV column name')
    if len(set(names)) != len(names):
        raise ValueError('Satellite factor_names must be unique, got {}'.format(names))
    return names


def make_dataloader(args, *, training=True):
    """Build a `DataLoader` for `args.dataset`.

    Data ordering uses an independent `torch.Generator` seeded from
    `args.data_order_seed` when supplied, isolated from the global torch
    RNG stream used for training noise (see `seeds.py`).  Training loaders
    shuffle and drop incomplete batches; inference/evaluation loaders use
    stable file order and retain the final incomplete batch.
    """
    if training and getattr(args, 'normalize_images', None) is not True:
        raise ValueError(
            'Training loaders require normalize_images=true so real images match '
            'the generator tanh domain [-1,1]'
        )
    test_loader = None
    train_loader = None
    data_order_generator = None
    if getattr(args, 'data_order_seed', None) is not None:
        data_order_generator = torch.Generator()
        data_order_generator.manual_seed(int(args.data_order_seed))
    data_order_kwargs = (
        {'generator': data_order_generator} if data_order_generator is not None else {}
    )
    if args.dataset == 'pendulum':
        train_set = dataload_withlabel(args.data_dir, image_size=args.image_size,
                                       mode='train', sup_prop=args.sup_prop,
                                       normalize_images=args.normalize_images,
                                       strict_native_resolution=getattr(args, 'strict_native_resolution', False),
                                       pendulum_manifest=getattr(args, 'pendulum_manifest', ''))
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=bool(training),
            drop_last=bool(training),
            num_workers=args.num_workers, **data_order_kwargs
        )

    elif args.dataset == 'satellite':
        attr_names = _satellite_factor_names(args)
        train_set = SatelliteLabelDataset(
            args.data_dir,
            image_size=args.image_size,
            label_file=args.label_file,
            attr_names=attr_names,
            split=getattr(args, 'satellite_split', 'train'),
            sup_prop=args.sup_prop,
            normalize_images=args.normalize_images,
            fully_labelled_only=getattr(args, 'satellite_fully_labelled_only', False),
            require_exact_resolution=getattr(args, 'satellite_require_exact_resolution', False),
            expected_row_count=getattr(args, 'satellite_expected_row_count', 0),
            expected_label_sha256=getattr(args, 'satellite_expected_label_sha256', ''),
        )
        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=bool(training),
            drop_last=bool(training),
            num_workers=args.num_workers,
            **data_order_kwargs,
        )
    else:
        raise ValueError(
            'Unsupported dataset {!r}; supported datasets are pendulum and satellite'.format(
                args.dataset
            )
        )

    return train_loader, test_loader


def make_inference_dataloader(args):
    """Build the deterministic, non-dropping loader used by inference tools."""
    loader, _ = make_dataloader(args, training=False)
    return loader


def _read_pendulum_manifest(manifest_path):
    manifest_path = Path(manifest_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError('Pendulum manifest not found: {}'.format(manifest_path))
    with manifest_path.open() as handle:
        manifest = json.load(handle)
    schema_version = manifest.get('schema_version')
    dataset_id_prefix = PENDULUM_MANIFEST_DATASET_PREFIXES.get(schema_version)
    if dataset_id_prefix is None:
        raise ValueError(
            'Unsupported Pendulum manifest schema {!r} in {}'.format(
                schema_version, manifest_path
            )
        )
    core = {
        key: value for key, value in manifest.items()
        if key not in ('dataset_id', 'manifest_sha256')
    }
    canonical_core = json.dumps(
        core,
        allow_nan=False,
        ensure_ascii=True,
        separators=(',', ':'),
        sort_keys=True,
    ).encode('utf-8')
    expected_manifest_hash = 'sha256:' + hashlib.sha256(canonical_core).hexdigest()
    if manifest.get('manifest_sha256') != expected_manifest_hash:
        raise ValueError(
            'Pendulum manifest self-hash mismatch in {}: recorded={}, actual={}'.format(
                manifest_path, manifest.get('manifest_sha256'), expected_manifest_hash
            )
        )
    expected_dataset_id = dataset_id_prefix + expected_manifest_hash
    if manifest.get('dataset_id') != expected_dataset_id:
        raise ValueError(
            'Pendulum manifest dataset_id mismatch in {}: recorded={}, expected={}'.format(
                manifest_path, manifest.get('dataset_id'), expected_dataset_id
            )
        )
    factor_names = tuple(manifest.get('factor_names', ()))
    if factor_names != PENDULUM_FACTOR_NAMES:
        raise ValueError(
            'Pendulum manifest factor_names must be {}, got {}'.format(
                list(PENDULUM_FACTOR_NAMES), list(factor_names)
            )
        )
    return manifest_path, manifest


def load_pendulum_l2_stats(manifest_path):
    """Load the frozen Pendulum label mean/std used for L2 supervision."""
    manifest_path, manifest = _read_pendulum_manifest(manifest_path)
    try:
        stats = manifest['normalization']['dear_raw_labels']
    except (KeyError, TypeError) as exc:
        raise ValueError(
            'Pendulum manifest {} has no normalization.dear_raw_labels block'.format(manifest_path)
        ) from exc

    if tuple(stats.get('factor_names', ())) != PENDULUM_FACTOR_NAMES:
        raise ValueError('DEAR normalization factor_names do not match the frozen Pendulum factor order')
    if stats.get('factor_space') != 'causaldiffae':
        raise ValueError(
            'DEAR normalization must use factor_space="causaldiffae", got {!r}'.format(
                stats.get('factor_space')
            )
        )
    if stats.get('source_split') != 'train':
        raise ValueError('DEAR normalization must be derived from source_split="train"')

    means = np.asarray(stats.get('means'), dtype=np.float64)
    stds = np.asarray(stats.get('stds'), dtype=np.float64)
    if means.shape != (4,) or stds.shape != (4,):
        raise ValueError('DEAR normalization means and stds must each contain four values')
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds <= 0).any():
        raise ValueError('DEAR normalization means/stds must be finite and every std must be positive')

    expected_count = manifest.get('spec', {}).get('split_counts', {}).get('train')
    if isinstance(stats.get('count'), bool) or not isinstance(stats.get('count'), int) or stats['count'] <= 0:
        raise ValueError('DEAR normalization count must be a positive integer')
    if expected_count is not None and stats['count'] != expected_count:
        raise ValueError(
            'DEAR normalization count {} does not match train split count {}'.format(
                stats['count'], expected_count
            )
        )
    return means.astype(np.float32), stds.astype(np.float32)


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return 'sha256:' + digest.hexdigest()


def _manifest_pendulum_examples(manifest_path, root, split, image_size):
    manifest_path, manifest = _read_pendulum_manifest(manifest_path)
    image_size = int(image_size)
    manifest_root = manifest_path.parent.resolve()
    expected_root = (manifest_root / 'native' / str(image_size)).resolve()
    supplied_root = Path(root).expanduser().resolve()
    if supplied_root != expected_root:
        raise ValueError(
            'Pendulum data_dir must be the manifest native-resolution root {}; got {}'.format(
                expected_root, supplied_root
            )
        )
    if image_size not in [int(value) for value in manifest.get('spec', {}).get('resolutions', ())]:
        raise ValueError('Resolution {} is not registered in {}'.format(image_size, manifest_path))

    source_rows = [row for row in manifest.get('sources', ()) if row.get('split') == split]
    sources = {}
    for row in source_rows:
        source_id = str(row.get('source_id'))
        if source_id in sources:
            raise ValueError('Duplicate Pendulum source_id {!r} in split {}'.format(source_id, split))
        sources[source_id] = row

    records = [
        row for row in manifest.get('observational_renders', ())
        if row.get('split') == split and int(row.get('resolution', -1)) == image_size
    ]
    expected_count = manifest.get('spec', {}).get('split_counts', {}).get(split)
    if expected_count is None or int(expected_count) != len(sources) or int(expected_count) != len(records):
        raise ValueError(
            'Pendulum manifest split/resolution cross-product is incomplete for split={} resolution={}: '
            'declared={}, sources={}, renders={}'.format(
                split, image_size, expected_count, len(sources), len(records)
            )
        )

    records_by_source = {}
    for record in records:
        source_id = str(record.get('source_id'))
        if source_id in records_by_source:
            raise ValueError(
                'Duplicate Pendulum observational render for source_id={!r}, resolution={}'.format(
                    source_id, image_size
                )
            )
        records_by_source[source_id] = record
    if set(records_by_source) != set(sources):
        raise ValueError('Pendulum manifest source/render IDs do not match for the requested split and resolution')

    examples = []
    for source_id, record in sorted(records_by_source.items(), key=lambda item: item[1]['image']['path']):
        image_record = record.get('image', {})
        relative_path = Path(image_record.get('path', ''))
        if relative_path.is_absolute():
            raise ValueError('Pendulum manifest image paths must be relative: {}'.format(relative_path))
        image_path = (manifest_root / relative_path).resolve()
        try:
            image_path.relative_to((expected_root / split).resolve())
        except ValueError as exc:
            raise ValueError(
                'Pendulum manifest image escapes native/{}/{}: {}'.format(image_size, split, relative_path)
            ) from exc
        if not image_path.is_file():
            raise FileNotFoundError('Pendulum image registered by manifest is missing: {}'.format(image_path))

        declared_shape = (
            image_record.get('width'), image_record.get('height'),
            image_record.get('channels'), image_record.get('mode')
        )
        if declared_shape != (image_size, image_size, 3, 'RGB'):
            raise ValueError(
                'Pendulum manifest declares non-native RGB image metadata for {}: {}'.format(
                    relative_path, declared_shape
                )
            )
        with Image.open(image_path) as image:
            actual_shape = (image.width, image.height, len(image.getbands()), image.mode)
        if actual_shape != declared_shape:
            raise ValueError(
                'Pendulum image metadata mismatch for {}: manifest={}, actual={}'.format(
                    relative_path, declared_shape, actual_shape
                )
            )
        actual_hash = _sha256_file(image_path)
        if actual_hash != image_record.get('sha256'):
            raise ValueError(
                'Pendulum image SHA-256 mismatch for {}: manifest={}, actual={}'.format(
                    relative_path, image_record.get('sha256'), actual_hash
                )
            )

        loader_factors = sources[source_id].get('loader_factors', {})
        try:
            label = _validate_pendulum_factors(
                [loader_factors[name] for name in PENDULUM_FACTOR_NAMES],
                source='Pendulum manifest source_id={!r}'.format(source_id),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Invalid loader_factors for Pendulum source_id={!r}'.format(source_id)) from exc
        filename_tokens = image_path.stem.split('_')[1:]
        if len(filename_tokens) != 4 or [float(token) for token in filename_tokens] != label:
            raise ValueError(
                'Pendulum filename labels disagree with manifest loader_factors for {}'.format(relative_path)
            )
        examples.append((str(image_path), label))

    actual_images = {path.resolve() for path in (expected_root / split).iterdir()}
    registered_images = {Path(path).resolve() for path, _ in examples}
    if actual_images != registered_images:
        raise ValueError(
            'Pendulum native directory contents do not exactly match the frozen manifest for split={} '
            'resolution={}'.format(split, image_size)
        )
    return examples


def _validate_native_images(image_paths, image_size):
    expected = (int(image_size), int(image_size))
    for image_path in image_paths:
        with Image.open(image_path) as image:
            actual = image.size
        if actual != expected:
            raise ValueError(
                'Strict native-resolution loading expected {}x{} PNGs, but {} is {}x{}'.format(
                    expected[0], expected[1], image_path, actual[0], actual[1]
                )
            )


class dataload_withlabel(torch.utils.data.Dataset):
    """Pendulum image/factor loader.

    Two ways to enumerate examples: a legacy directory listing
    (`<root>/<mode>/*.png`, factors parsed from the filename) or a frozen
    manifest (`pendulum_manifest`) that hash-verifies every image against a
    recorded factor set. `strict_native_resolution` skips the resize step
    and instead requires on-disk images to already match `image_size`.
    """

    def __init__(self, root, image_size=64, mode="train", sup_prop=1., num_sample=0,
                 normalize_images=True, strict_native_resolution=False, pendulum_manifest=''):
        image_size = _validate_public_resolution(image_size)
        if not 0.0 <= float(sup_prop) <= 1.0:
            raise ValueError('sup_prop must be between 0 and 1, got {}'.format(sup_prop))
        if pendulum_manifest:
            examples = _manifest_pendulum_examples(pendulum_manifest, root, mode, image_size)
            self.imgs = [path for path, _ in examples]
            self.imglabel = [label for _, label in examples]
        else:
            root = Path(root) / mode
            if not root.is_dir():
                raise FileNotFoundError('Pendulum split directory not found: {}'.format(root))
            paths = sorted(
                path for path in root.iterdir()
                if path.is_file() and path.suffix.lower() == '.png'
            )
            if not paths:
                raise ValueError('No Pendulum PNG images found in {}'.format(root))
            self.imgs = [str(path) for path in paths]
            self.imglabel = []
            for path in paths:
                tokens = path.stem.split('_')[1:]
                if len(tokens) != len(PENDULUM_FACTOR_NAMES):
                    raise ValueError(
                        'Pendulum filename {} must encode exactly four factors in order {}'.format(
                            path.name, list(PENDULUM_FACTOR_NAMES)
                        )
                    )
                try:
                    values = [float(token) for token in tokens]
                except ValueError as exc:
                    raise ValueError(
                        'Pendulum filename {} contains a non-numeric factor'.format(path.name)
                    ) from exc
                self.imglabel.append(_validate_pendulum_factors(
                    values, source='Pendulum filename {}'.format(path.name)
                ))
        if strict_native_resolution and not pendulum_manifest:
            _validate_native_images(self.imgs, image_size)
        self.transforms = _RGBImageTransform(
            image_size,
            resize=not strict_native_resolution,
            normalize_images=normalize_images,
        )
        # Fixed seed: which examples carry labels must be reproducible
        # independent of the training seed, since it defines the dataset.
        rng = np.random.RandomState(2)
        self.n = len(self.imgs)
        self.available_label_index = set(
            rng.choice(self.n, int(self.n * float(sup_prop)), replace=False).tolist()
        )

    def __getitem__(self, idx):
        img_path = self.imgs[idx]
        if idx not in self.available_label_index:
            label = torch.zeros(4).long() - 1
        else:
            label = torch.from_numpy(np.asarray(self.imglabel[idx]))
        label = torch.as_tensor(label).clone().detach()
        with Image.open(img_path) as pil_img:
            data = self.transforms(pil_img)
        return data, label.float()

    def __len__(self):
        return len(self.imgs)


class SatelliteLabelDataset(torch.utils.data.Dataset):
    """xView-style satellite tile loader with a CSV label file.

    See docs/datasets.md for the directory layout and label CSV format.
    """

    def __init__(
        self,
        root,
        image_size=64,
        label_file='labels.csv',
        attr_names=None,
        split='train',
        sup_prop=1.0,
        normalize_images=True,
        fully_labelled_only=False,
        require_exact_resolution=False,
        expected_row_count=0,
        expected_label_sha256='',
    ):
        self.root = self._resolve_root(root, label_file)
        self.image_size = _validate_public_resolution(image_size)
        self.label_file = label_file
        self.attr_names = list(attr_names or SATELLITE_DEFAULT_FACTOR_NAMES)
        if not self.attr_names or len(set(self.attr_names)) != len(self.attr_names):
            raise ValueError('Satellite attr_names must be a non-empty list of unique CSV columns')
        self.split = str(split).strip().lower()
        self.fully_labelled_only = bool(fully_labelled_only)
        self.require_exact_resolution = bool(require_exact_resolution)
        if not 0.0 <= float(sup_prop) <= 1.0:
            raise ValueError('sup_prop must be between 0 and 1, got {}'.format(sup_prop))

        label_path = os.path.join(self.root, label_file)
        if expected_label_sha256:
            digest = hashlib.sha256()
            with open(label_path, 'rb') as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != str(expected_label_sha256):
                raise ValueError(
                    'Satellite label-file SHA-256 mismatch: expected {}, got {}'.format(
                        expected_label_sha256, digest.hexdigest()
                    )
                )
        rows = pd.read_csv(label_path)
        image_col = self._image_column(rows)
        missing = [name for name in self.attr_names if name not in rows.columns]
        if missing:
            raise ValueError('Missing satellite label columns {} in {}'.format(missing, os.path.join(self.root, label_file)))

        rows = rows.rename(columns={image_col: 'image_id'}).copy()
        rows['image_id'] = rows['image_id'].astype(str)

        if self.split != 'all' and 'split' not in rows.columns:
            raise ValueError(
                'Satellite split {!r} was requested, but {} has no split column; '
                'add a split column or request split="all" explicitly'.format(
                    self.split, label_path
                )
            )
        if self.split != 'all':
            aliases = self._split_aliases(self.split)
            selected = rows[rows['split'].astype(str).str.strip().str.lower().isin(aliases)]
            if selected.empty:
                raise ValueError(
                    'Requested satellite split {!r} has no rows in {}'.format(
                        self.split, os.path.join(self.root, label_file)
                    )
                )
            rows = selected.reset_index(drop=True)

        numeric_labels = rows[self.attr_names].apply(pd.to_numeric, errors='coerce')
        valid_label_rows = numeric_labels.isin([-1, 0, 1]).all(axis=1)
        rows = rows.loc[valid_label_rows].copy()
        rows.loc[:, self.attr_names] = numeric_labels.loc[valid_label_rows].astype(int)
        if self.fully_labelled_only:
            rows = rows.loc[rows[self.attr_names].isin([0, 1]).all(axis=1)].copy()
        rows = rows.reset_index(drop=True)

        if rows.empty:
            raise ValueError(
                'No valid satellite rows found in {} after filtering with fully_labelled_only={}'.format(
                    os.path.join(self.root, label_file), self.fully_labelled_only
                )
            )

        expected_row_count = int(expected_row_count or 0)
        if expected_row_count < 0:
            raise ValueError('satellite_expected_row_count must be non-negative')
        if expected_row_count and len(rows) != expected_row_count:
            raise ValueError(
                'Expected {} satellite rows after filtering, found {}'.format(
                    expected_row_count, len(rows)
                )
            )

        self.rows = rows
        self.transforms = self._transforms(normalize_images)
        self.n = len(self.rows)
        # Fixed seed: which rows carry labels must be reproducible
        # independent of the training seed, since it defines the dataset.
        rng = np.random.RandomState(2)
        self.available_label_index = set(
            rng.choice(self.n, int(self.n * float(sup_prop)), replace=False).tolist()
        )

    def _transforms(self, normalize_images):
        return _RGBImageTransform(
            self.image_size,
            resize=not self.require_exact_resolution,
            normalize_images=normalize_images,
        )

    @staticmethod
    def _split_aliases(split):
        split = split.lower()
        if split == 'train':
            return {'train', 'training', '0'}
        if split in ('val', 'valid', 'validation'):
            return {'val', 'valid', 'validation', 'dev', '1'}
        if split == 'test':
            return {'test', 'testing', '2'}
        return {split}

    @staticmethod
    def _image_column(rows):
        for name in ('image_id', 'filename', 'file_name', 'file', 'path', 'image', 'tile'):
            if name in rows.columns:
                return name
        return rows.columns[0]

    @staticmethod
    def _resolve_root(root, label_file):
        root = os.path.abspath(os.path.expanduser(root))
        relative = Path(str(label_file))
        if (
            relative.is_absolute() or len(relative.parts) != 1
            or relative.name in ('', '.', '..')
        ):
            raise ValueError(
                'Satellite label_file must be one filename directly under data_dir'
            )
        if os.path.isfile(os.path.join(root, label_file)):
            return root
        raise FileNotFoundError(
            'Could not find {} directly under satellite data_dir {}'.format(label_file, root)
        )

    def _resolve_image(self, filename):
        image_root = (Path(self.root) / 'images').resolve()
        relative_path = Path(str(filename))
        if relative_path.is_absolute():
            raise ValueError('Satellite image paths must be relative to the images directory')
        candidate = (image_root / relative_path).resolve()
        try:
            candidate.relative_to(image_root)
        except ValueError as exc:
            raise ValueError(
                'Satellite image path escapes the images directory: {}'.format(filename)
            ) from exc
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(
            'Could not find satellite image {} at {}'.format(filename, candidate)
        )

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        with Image.open(self._resolve_image(row['image_id'])) as image:
            if self.require_exact_resolution and image.size != (self.image_size, self.image_size):
                raise ValueError(
                    'Satellite image {} has size {}; expected materialized {}'.format(
                        row['image_id'], image.size, (self.image_size, self.image_size)
                    )
                )
            data = self.transforms(image)
        if idx not in self.available_label_index:
            label = torch.full((len(self.attr_names),), -1.0)
        else:
            label = torch.as_tensor(row[self.attr_names].to_numpy(dtype=np.float32))
        return data, label.float()

    def __len__(self):
        return self.n
