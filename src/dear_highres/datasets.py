"""Dataset loaders for DEAR: Pendulum, satellite/xView, and CelebA.

All loaders normalize images to `[-1,1]` (the tanh generator domain) unless
`normalize_images=False` is passed explicitly for non-training use; see
`image_domain.py` for the inverse conversion used when saving images.
`docs/datasets.md` documents the exact directory layout and label format
each loader expects.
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

try:
    from torchvision import datasets, transforms
except ImportError:
    datasets = None

    class _Compose:
        def __init__(self, steps):
            self.steps = steps

        def __call__(self, image):
            for step in self.steps:
                image = step(image)
            return image

    class _Resize:
        def __init__(self, size):
            self.size = size if isinstance(size, tuple) else (size, size)

        def __call__(self, image):
            return image.resize(self.size[::-1] if len(self.size) == 2 else self.size)

    class _ToTensor:
        def __call__(self, image):
            array = np.asarray(image, dtype=np.float32) / 255.0
            if array.ndim == 2:
                array = array[:, :, None]
            return torch.from_numpy(array.transpose(2, 0, 1))

    class _Normalize:
        def __init__(self, mean, std):
            self.mean = torch.as_tensor(mean, dtype=torch.float32).view(-1, 1, 1)
            self.std = torch.as_tensor(std, dtype=torch.float32).view(-1, 1, 1)

        def __call__(self, tensor):
            return (tensor - self.mean) / self.std

    class _CenterCrop:
        def __init__(self, size):
            self.size = int(size)

        def __call__(self, image):
            width, height = image.size
            left = (width - self.size) // 2
            top = (height - self.size) // 2
            return image.crop((left, top, left + self.size, top + self.size))

    class _Transforms:
        Compose = _Compose
        Resize = _Resize
        ToTensor = _ToTensor
        Normalize = _Normalize
        CenterCrop = _CenterCrop

    transforms = _Transforms()


if datasets is not None:
    class ExtractedCelebA(datasets.CelebA):
        """Use extracted CelebA files without requiring torchvision's original zips.

        `torchvision.datasets.CelebA` verifies the original Google Drive
        archive files before reading data; this skips that check so
        already-extracted `img_align_celeba/` + attribute-file layouts work.

        Experimental: CelebA support is inherited from upstream DEAR and was
        not part of this fork's high-resolution adaptation work (the
        transform pipeline below always center-crops to 128px regardless of
        `image_size`). It is not covered by any test in this repository.
        """

        def _check_integrity(self):
            return True
else:
    ExtractedCelebA = None


PENDULUM_FACTOR_NAMES = ('angle', 'light', 'shadow_length', 'shadow_position')
PENDULUM_MANIFEST_DATASET_PREFIXES = {
    'pendulum-factorial-dataset-v1': 'pendulum-factorial-dataset:',
    'informal-dear-128px-nested-training-dataset-v1':
        'informal-dear-128px-nested-training-dataset:',
}


def make_dataloader(args):
    """Build the training `DataLoader` for `args.dataset`.

    Data ordering uses an independent `torch.Generator` seeded from
    `args.data_order_seed` when supplied, isolated from the global torch
    RNG stream used for training noise (see `seeds.py`).
    """
    test_loader = None
    train_loader = None
    data_order_generator = None
    if getattr(args, 'data_order_seed', None) is not None:
        data_order_generator = torch.Generator()
        data_order_generator.manual_seed(int(args.data_order_seed))
    data_order_kwargs = (
        {'generator': data_order_generator} if data_order_generator is not None else {}
    )
    if args.dataset == 'celeba':
        if ExtractedCelebA is None:
            raise ImportError('CelebA loading requires torchvision; install it in the DEAR environment.')

        trans_f = transforms.Compose([
            transforms.CenterCrop(128),
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_set = ExtractedCelebA(args.data_dir, split='train', download=False, transform=trans_f)
        train_loader = torch.utils.data.DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, pin_memory=False,
            drop_last=True, num_workers=args.num_workers, **data_order_kwargs
        )

    elif 'pendulum' in args.dataset:
        train_set = dataload_withlabel(args.data_dir, image_size=args.image_size,
                                       mode='train', sup_prop=args.sup_prop,
                                       normalize_images=args.normalize_images,
                                       strict_native_resolution=getattr(args, 'strict_native_resolution', False),
                                       pendulum_manifest=getattr(args, 'pendulum_manifest', ''))
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers, **data_order_kwargs
        )

    elif args.dataset in ('satellite', 'xview', 'xView_1'):
        attr_names = [name.strip() for name in args.satellite_attrs.split(',') if name.strip()]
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
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            **data_order_kwargs,
        )

    return train_loader, test_loader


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
            label = [float(loader_factors[name]) for name in PENDULUM_FACTOR_NAMES]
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
        if pendulum_manifest:
            examples = _manifest_pendulum_examples(pendulum_manifest, root, mode, image_size)
            self.imgs = [path for path, _ in examples]
            self.imglabel = [label for _, label in examples]
        else:
            root = os.path.join(root, mode)
            imgs = sorted(os.listdir(root))
            self.imgs = [os.path.join(root, k) for k in imgs]
            self.imglabel = [list(map(float, k[:-4].split("_")[1:])) for k in imgs]
        if strict_native_resolution and not pendulum_manifest:
            _validate_native_images(self.imgs, image_size)
        transform_steps = []
        if not strict_native_resolution:
            transform_steps.append(transforms.Resize((image_size, image_size)))
        transform_steps.append(transforms.ToTensor())
        if normalize_images:
            transform_steps.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        self.transforms = transforms.Compose(transform_steps)
        # Fixed seed: which examples carry labels must be reproducible
        # independent of the training seed, since it defines the dataset.
        np.random.seed(2)
        self.n = len(self.imgs)
        self.available_label_index = np.random.choice(self.n, int(self.n * sup_prop), replace=0)

    def __getitem__(self, idx):
        img_path = self.imgs[idx]
        if idx not in self.available_label_index:
            label = torch.zeros(4).long() - 1
        else:
            label = torch.from_numpy(np.asarray(self.imglabel[idx]))
        pil_img = Image.open(img_path).convert('RGB')
        label = torch.as_tensor(label).clone().detach()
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
        self.image_size = int(image_size)
        self.label_file = label_file
        self.attr_names = attr_names or ['buildings', 'roads', 'cars']
        self.split = split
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

        if 'split' in rows.columns:
            aliases = self._split_aliases(split)
            selected = rows[rows['split'].astype(str).str.strip().str.lower().isin(aliases)]
            if selected.empty:
                raise ValueError(
                    'Requested satellite split {!r} has no rows in {}'.format(
                        split, os.path.join(self.root, label_file)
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
        self._image_index = None

    def _transforms(self, normalize_images):
        steps = [transforms.ToTensor()]
        if not self.require_exact_resolution:
            steps.insert(0, transforms.Resize((self.image_size, self.image_size)))
        if normalize_images:
            steps.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        return transforms.Compose(steps)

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
        for candidate in (root, os.path.join(root, 'xView_1'), os.path.join(root, 'data', 'xView_1')):
            if os.path.isfile(os.path.join(candidate, label_file)):
                return candidate
        raise FileNotFoundError('Could not find {} under {}'.format(label_file, root))

    def _resolve_image(self, filename):
        candidates = [
            os.path.join(self.root, filename),
            os.path.join(self.root, 'images', filename),
            os.path.join(self.root, 'img', filename),
            os.path.join(self.root, 'imgs', filename),
            os.path.join(self.root, 'train', filename),
            os.path.join(self.root, 'tiles', filename),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        if self._image_index is None:
            suffixes = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
            self._image_index = {}
            for current_root, _dirs, files in os.walk(self.root):
                for file_name in files:
                    if file_name.lower().endswith(suffixes):
                        self._image_index[file_name] = os.path.join(current_root, file_name)
        if filename in self._image_index:
            return self._image_index[filename]
        raise FileNotFoundError('Could not find satellite image {} under {}'.format(filename, self.root))

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        image = Image.open(self._resolve_image(row['image_id'])).convert('RGB')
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
