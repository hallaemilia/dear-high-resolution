"""Pendulum and satellite/xView dataset loaders: directory contracts and image-domain conversion."""
import csv
import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dear_highres import datasets


class PendulumLoaderTest(unittest.TestCase):
    @staticmethod
    def _write_png(path, size=(8, 8), colour=(20, 40, 60)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', size, colour).save(path)
        return 'sha256:' + hashlib.sha256(path.read_bytes()).hexdigest()

    def _write_manifest(self, root, resolution=64):
        factor_names = list(datasets.PENDULUM_FACTOR_NAMES)
        rows = [
            ('source-b', [4.0, 66.0, 8.0, 12.0], (30, 40, 50)),
            ('source-a', [2.0, 64.0, 7.5, 11.0], (10, 20, 30)),
        ]
        sources, renders = [], []
        for index, (source_id, factors, colour) in enumerate(rows):
            filename = 'a_{}_{}_{}_{}.png'.format(*factors)
            relative = Path('native') / str(resolution) / 'train' / filename
            digest = self._write_png(root / relative, size=(resolution, resolution), colour=colour)
            sources.append({
                'source_id': source_id, 'source_index': index, 'split': 'train',
                'loader_factors': dict(zip(factor_names, factors)),
            })
            renders.append({
                'source_id': source_id, 'split': 'train', 'resolution': resolution,
                'image': {
                    'path': str(relative), 'sha256': digest,
                    'width': resolution, 'height': resolution, 'channels': 3, 'mode': 'RGB',
                },
            })
        manifest = {
            'schema_version': 'pendulum-factorial-dataset-v1',
            'spec': {'resolutions': [resolution], 'split_counts': {'train': 2}},
            'factor_names': factor_names,
            'sources': sources,
            'observational_renders': renders,
            'normalization': {
                'dear_raw_labels': {
                    'factor_names': factor_names,
                    'means': [3.0, 65.0, 7.75, 11.5],
                    'stds': [1.0, 1.0, 0.25, 0.5],
                    'count': 2,
                    'source_split': 'train',
                    'factor_space': 'causaldiffae',
                }
            },
        }
        core_bytes = json.dumps(
            manifest, allow_nan=False, ensure_ascii=True, separators=(',', ':'), sort_keys=True
        ).encode('utf-8')
        manifest_hash = 'sha256:' + hashlib.sha256(core_bytes).hexdigest()
        manifest = {
            'dataset_id': 'pendulum-factorial-dataset:' + manifest_hash,
            'manifest_sha256': manifest_hash,
            **manifest,
        }
        manifest_path = root / 'manifest.json'
        manifest_path.write_text(json.dumps(manifest))
        return manifest_path

    def test_manifest_records_are_sorted_hash_verified_and_correctly_labelled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest_path = self._write_manifest(root)
            dataset = datasets.dataload_withlabel(
                str(root / 'native' / '64'), image_size=64, mode='train',
                strict_native_resolution=True, pendulum_manifest=str(manifest_path),
            )
            names = [Path(p).name for p in dataset.imgs]
            self.assertEqual(names, sorted(names))
            image, label = dataset[0]
            self.assertEqual(tuple(image.shape), (3, 64, 64))
            expected = [float(t) for t in Path(dataset.imgs[0]).stem.split('_')[1:]]
            np.testing.assert_allclose(label.numpy(), expected)

            means, stds = datasets.load_pendulum_l2_stats(manifest_path)
            np.testing.assert_allclose(means, [3.0, 65.0, 7.75, 11.5])
            np.testing.assert_allclose(stds, [1.0, 1.0, 0.25, 0.5])

    def test_legacy_loader_sorts_filenames_and_resizes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_root = Path(temp_dir) / 'train'
            self._write_png(train_root / 'z_4_66_8_12.png', size=(7, 8))
            self._write_png(train_root / 'a_2_64_7.5_11.png', size=(7, 8))
            dataset = datasets.dataload_withlabel(temp_dir, image_size=64)
            names = [Path(p).name for p in dataset.imgs]
            self.assertEqual(names, sorted(names))
            self.assertEqual(tuple(dataset[0][0].shape), (3, 64, 64))

    def test_strict_native_loader_rejects_mismatched_dimensions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_root = Path(temp_dir) / 'train'
            self._write_png(train_root / 'a_2_64_7.5_11.png', size=(7, 8))
            with self.assertRaisesRegex(ValueError, 'Strict native-resolution'):
                datasets.dataload_withlabel(temp_dir, image_size=64, strict_native_resolution=True)

    def test_loader_maps_0_255_pixels_to_the_tanh_domain(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_root = Path(temp_dir) / 'train'
            train_root.mkdir(parents=True)
            columns = np.resize(np.array([0, 128, 255], dtype=np.uint8), 64)
            pixels = np.repeat(np.repeat(columns[None, :, None], 64, axis=0), 3, axis=2)
            Image.fromarray(pixels).save(train_root / 'a_2_64_7.5_11.png')
            dataset = datasets.dataload_withlabel(
                temp_dir, image_size=64, strict_native_resolution=True,
            )
            image, _label = dataset[0]
            np.testing.assert_allclose(
                image[0, 0, :3].numpy(),
                [-1.0, 2.0 * 128.0 / 255.0 - 1.0, 1.0],
                atol=1e-6,
            )

    def test_loads_materialized_native_images_at_every_supported_resolution(self):
        for resolution in datasets.SUPPORTED_RESOLUTIONS:
            with self.subTest(resolution=resolution), tempfile.TemporaryDirectory() as temp_dir:
                train_root = Path(temp_dir) / 'train'
                self._write_png(
                    train_root / 'a_2_64_7.5_11.png',
                    size=(resolution, resolution),
                )
                dataset = datasets.dataload_withlabel(
                    temp_dir,
                    image_size=resolution,
                    strict_native_resolution=True,
                )
                image, label = dataset[0]
                self.assertEqual(tuple(image.shape), (3, resolution, resolution))
                self.assertEqual(label.tolist(), [2.0, 64.0, 7.5, 11.0])

    def test_resize_is_explicit_square_bilinear_without_normalization(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_root = Path(temp_dir) / 'train'
            train_root.mkdir(parents=True)
            source = Image.fromarray(np.array([[[0, 0, 0], [255, 128, 64]]], dtype=np.uint8))
            source.save(train_root / 'a_2_64_7.5_11.png')
            dataset = datasets.dataload_withlabel(
                temp_dir, image_size=64, normalize_images=False,
            )
            actual, _ = dataset[0]
            resampling = getattr(Image, 'Resampling', Image)
            expected_array = np.asarray(
                source.resize((64, 64), resample=resampling.BILINEAR),
                dtype=np.float32,
            ).copy() / 255.0
            expected = torch.from_numpy(expected_array).permute(2, 0, 1).contiguous()
            torch.testing.assert_close(actual, expected)

    def test_dataset_construction_does_not_mutate_numpy_global_rng(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_root = Path(temp_dir) / 'train'
            self._write_png(train_root / 'a_2_64_7.5_11.png', size=(64, 64))
            np.random.seed(941)
            before = np.random.get_state()
            datasets.dataload_withlabel(temp_dir, image_size=64, sup_prop=0.5)
            after = np.random.get_state()
            self.assertEqual(before[0], after[0])
            np.testing.assert_array_equal(before[1], after[1])
            self.assertEqual(before[2:], after[2:])

    def test_unsupported_public_resolution_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, 'Unsupported public image_size'):
                datasets.dataload_withlabel(temp_dir, image_size=80)

    def test_nonfinite_and_out_of_schema_factors_are_rejected(self):
        for filename, message in (
            ('a_nan_60_3_4.png', 'finite'),
            ('a_2_100_3_4.png', 'outside'),
        ):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as temp_dir:
                self._write_png(Path(temp_dir) / 'train' / filename)
                with self.assertRaisesRegex(ValueError, message):
                    datasets.dataload_withlabel(temp_dir, image_size=64)


class SatelliteLoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        image_dir = self.root / 'images'
        image_dir.mkdir()
        self.rows = [
            ('labelled_train.png', 1, 0, 1, 'train'),
            ('unlabelled_train.png', -1, -1, -1, 'train'),
            ('invalid_train.png', 2, 0, 1, 'train'),
            ('labelled_test.png', 0, 1, 0, 'test'),
        ]
        for index, row in enumerate(self.rows):
            Image.new('RGB', (5, 7), color=(index * 20, 40, 60)).save(image_dir / row[0])
        with (self.root / 'labels.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['image', 'buildings', 'roads', 'cars', 'split'])
            writer.writerows(self.rows)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_semi_supervised_mode_retains_labelled_and_unlabelled_rows(self):
        dataset = datasets.SatelliteLabelDataset(self.root, image_size=64, split='train')
        self.assertEqual(len(dataset), 2)
        image, labelled = dataset[0]
        _, unlabelled = dataset[1]
        self.assertEqual(tuple(image.shape), (3, 64, 64))
        self.assertEqual(labelled.tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(unlabelled.tolist(), [-1.0, -1.0, -1.0])

    def test_fully_labelled_mode_drops_unlabelled_rows(self):
        dataset = datasets.SatelliteLabelDataset(self.root, split='train', fully_labelled_only=True)
        self.assertEqual(len(dataset), 1)

    def test_split_column_with_no_requested_rows_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "split 'validation' has no rows"):
            datasets.SatelliteLabelDataset(self.root, split='validation')

    def test_named_split_requires_a_split_column(self):
        with (self.root / 'labels.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['image', 'buildings', 'roads', 'cars'])
            writer.writerow(['labelled_train.png', 1, 0, 1])
        with self.assertRaisesRegex(ValueError, 'has no split column'):
            datasets.SatelliteLabelDataset(self.root, split='train')
        dataset = datasets.SatelliteLabelDataset(self.root, split='all')
        self.assertEqual(len(dataset), 1)

    def test_sup_prop_outside_unit_interval_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'sup_prop must be between 0 and 1'):
            datasets.SatelliteLabelDataset(self.root, sup_prop=1.1)

    def test_can_freeze_label_count_and_hash(self):
        label_hash = hashlib.sha256((self.root / 'labels.csv').read_bytes()).hexdigest()
        dataset = datasets.SatelliteLabelDataset(
            self.root, image_size=64, split='train', fully_labelled_only=True,
            expected_row_count=1, expected_label_sha256=label_hash,
        )
        self.assertEqual(len(dataset), 1)
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            datasets.SatelliteLabelDataset(self.root, split='train', expected_label_sha256='0' * 64)

    def test_loader_maps_0_255_pixels_to_the_tanh_domain(self):
        columns = np.resize(np.array([0, 128, 255], dtype=np.uint8), 64)
        pixels = np.repeat(np.repeat(columns[None, :, None], 64, axis=0), 3, axis=2)
        Image.fromarray(pixels).save(self.root / 'images' / 'gradient.png')
        with (self.root / 'labels.csv').open('a', newline='') as handle:
            csv.writer(handle).writerow(['gradient.png', 1, 0, 1, 'train'])
        dataset = datasets.SatelliteLabelDataset(
            self.root, image_size=64, split='train', require_exact_resolution=True,
        )
        row_index = dataset.rows.index[dataset.rows['image_id'] == 'gradient.png'][0]
        image, _label = dataset[row_index]
        np.testing.assert_allclose(
            image[0, 0, :3].numpy(),
            [-1.0, 2.0 * 128.0 / 255.0 - 1.0, 1.0],
            atol=1e-6,
        )

    def test_loads_materialized_native_tiles_at_every_supported_resolution(self):
        for resolution in datasets.SUPPORTED_RESOLUTIONS:
            with self.subTest(resolution=resolution), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                image_dir = root / 'images'
                image_dir.mkdir()
                Image.new('RGB', (resolution, resolution), (20, 40, 60)).save(
                    image_dir / 'tile.png'
                )
                with (root / 'labels.csv').open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['image', 'buildings', 'roads', 'cars', 'split'])
                    writer.writerow(['tile.png', 1, 0, 1, 'train'])
                dataset = datasets.SatelliteLabelDataset(
                    root,
                    image_size=resolution,
                    split='train',
                    require_exact_resolution=True,
                )
                image, label = dataset[0]
                self.assertEqual(tuple(image.shape), (3, resolution, resolution))
                self.assertEqual(label.tolist(), [1.0, 0.0, 1.0])

    def test_image_identifier_is_resolved_only_under_images_directory(self):
        Image.new('RGB', (64, 64), (1, 2, 3)).save(self.root / 'outside.png')
        with (self.root / 'labels.csv').open('a', newline='') as handle:
            csv.writer(handle).writerow(['outside.png', 1, 0, 1, 'train'])
        dataset = datasets.SatelliteLabelDataset(self.root, image_size=64, split='train')
        row_index = dataset.rows.index[dataset.rows['image_id'] == 'outside.png'][0]
        with self.assertRaisesRegex(FileNotFoundError, 'images'):
            dataset[row_index]

    def test_label_file_must_be_a_direct_child_filename(self):
        for label_file in ('../labels.csv', str((self.root / 'labels.csv').resolve())):
            with self.subTest(label_file=label_file):
                with self.assertRaisesRegex(ValueError, 'directly under data_dir'):
                    datasets.SatelliteLabelDataset(
                        self.root, image_size=64, label_file=label_file, split='train'
                    )

    def test_unsupported_public_resolution_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported public image_size'):
            datasets.SatelliteLabelDataset(self.root, image_size=256, split='train')

    def test_make_dataloader_uses_explicit_factor_names(self):
        args = Namespace(
            dataset='satellite',
            data_dir=str(self.root),
            image_size=64,
            label_file='labels.csv',
            factor_names=['roads', 'buildings', 'cars'],
            satellite_split='train',
            satellite_fully_labelled_only=True,
            satellite_require_exact_resolution=False,
            satellite_expected_row_count=0,
            satellite_expected_label_sha256='',
            sup_prop=1.0,
            normalize_images=True,
            batch_size=1,
            num_workers=0,
            data_order_seed=1,
        )
        loader, _ = datasets.make_dataloader(args, training=False)
        _, labels = next(iter(loader))
        self.assertEqual(labels[0].tolist(), [0.0, 1.0, 1.0])
        args.normalize_images = False
        with self.assertRaisesRegex(ValueError, 'Training loaders require'):
            datasets.make_dataloader(args, training=True)


class InferenceLoaderTest(unittest.TestCase):
    def test_inference_loader_is_sorted_repeatable_and_keeps_partial_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_dir = Path(temp_dir) / 'train'
            train_dir.mkdir()
            for name, first_factor in [('c', 3), ('a', 1), ('b', 2)]:
                Image.new('RGB', (64, 64), (first_factor, 0, 0)).save(
                    train_dir / '{}_{}_60_3_4.png'.format(name, first_factor)
                )
            args = Namespace(
                dataset='pendulum',
                data_dir=temp_dir,
                image_size=64,
                sup_prop=1.0,
                normalize_images=True,
                strict_native_resolution=True,
                pendulum_manifest='',
                batch_size=2,
                num_workers=0,
                data_order_seed=123,
            )
            first = datasets.make_inference_dataloader(args)
            second = datasets.make_inference_dataloader(args)
            first_batches = [labels[:, 0].tolist() for _, labels in first]
            second_batches = [labels[:, 0].tolist() for _, labels in second]
            self.assertEqual(first_batches, [[1.0, 2.0], [3.0]])
            self.assertEqual(second_batches, first_batches)
            self.assertIsInstance(first.sampler, torch.utils.data.SequentialSampler)


if __name__ == '__main__':
    unittest.main()
