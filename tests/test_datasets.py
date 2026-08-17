"""Pendulum and satellite/xView dataset loaders: directory contracts and image-domain conversion."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dear_highres import datasets


class PendulumLoaderTest(unittest.TestCase):
    @staticmethod
    def _write_png(path, size=(8, 8), colour=(20, 40, 60)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', size, colour).save(path)
        return 'sha256:' + hashlib.sha256(path.read_bytes()).hexdigest()

    def _write_manifest(self, root):
        factor_names = list(datasets.PENDULUM_FACTOR_NAMES)
        rows = [
            ('source-b', [4.0, 106.0, 8.0, 12.0], (30, 40, 50)),
            ('source-a', [2.0, 104.0, 7.5, 11.0], (10, 20, 30)),
        ]
        sources, renders = [], []
        for index, (source_id, factors, colour) in enumerate(rows):
            filename = 'a_{}_{}_{}_{}.png'.format(*factors)
            relative = Path('native') / '8' / 'train' / filename
            digest = self._write_png(root / relative, colour=colour)
            sources.append({
                'source_id': source_id, 'source_index': index, 'split': 'train',
                'loader_factors': dict(zip(factor_names, factors)),
            })
            renders.append({
                'source_id': source_id, 'split': 'train', 'resolution': 8,
                'image': {
                    'path': str(relative), 'sha256': digest,
                    'width': 8, 'height': 8, 'channels': 3, 'mode': 'RGB',
                },
            })
        manifest = {
            'schema_version': 'pendulum-factorial-dataset-v1',
            'spec': {'resolutions': [8], 'split_counts': {'train': 2}},
            'factor_names': factor_names,
            'sources': sources,
            'observational_renders': renders,
            'normalization': {
                'dear_raw_labels': {
                    'factor_names': factor_names,
                    'means': [3.0, 105.0, 7.75, 11.5],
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
                str(root / 'native' / '8'), image_size=8, mode='train',
                strict_native_resolution=True, pendulum_manifest=str(manifest_path),
            )
            names = [Path(p).name for p in dataset.imgs]
            self.assertEqual(names, sorted(names))
            image, label = dataset[0]
            self.assertEqual(tuple(image.shape), (3, 8, 8))
            expected = [float(t) for t in Path(dataset.imgs[0]).stem.split('_')[1:]]
            np.testing.assert_allclose(label.numpy(), expected)

            means, stds = datasets.load_pendulum_l2_stats(manifest_path)
            np.testing.assert_allclose(means, [3.0, 105.0, 7.75, 11.5])
            np.testing.assert_allclose(stds, [1.0, 1.0, 0.25, 0.5])

    def test_legacy_loader_sorts_filenames_and_resizes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_root = Path(temp_dir) / 'train'
            self._write_png(train_root / 'z_4_106_8_12.png', size=(7, 8))
            self._write_png(train_root / 'a_2_104_7.5_11.png', size=(7, 8))
            dataset = datasets.dataload_withlabel(temp_dir, image_size=9)
            names = [Path(p).name for p in dataset.imgs]
            self.assertEqual(names, sorted(names))
            self.assertEqual(tuple(dataset[0][0].shape), (3, 9, 9))

    def test_strict_native_loader_rejects_mismatched_dimensions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_root = Path(temp_dir) / 'train'
            self._write_png(train_root / 'a_2_104_7.5_11.png', size=(7, 8))
            with self.assertRaisesRegex(ValueError, 'Strict native-resolution'):
                datasets.dataload_withlabel(temp_dir, image_size=8, strict_native_resolution=True)

    def test_loader_maps_0_255_pixels_to_the_tanh_domain(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            train_root = Path(temp_dir) / 'train'
            train_root.mkdir(parents=True)
            columns = np.array([0, 128, 255], dtype=np.uint8)
            pixels = np.repeat(np.repeat(columns[None, :, None], 3, axis=0), 3, axis=2)
            Image.fromarray(pixels).save(train_root / 'a_2_104_7.5_11.png')
            dataset = datasets.dataload_withlabel(temp_dir, image_size=3)
            image, _label = dataset[0]
            np.testing.assert_allclose(
                image[0, 0].numpy(), [-1.0, 2.0 * 128.0 / 255.0 - 1.0, 1.0], atol=1e-6,
            )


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
        dataset = datasets.SatelliteLabelDataset(self.root, image_size=8, split='train')
        self.assertEqual(len(dataset), 2)
        image, labelled = dataset[0]
        _, unlabelled = dataset[1]
        self.assertEqual(tuple(image.shape), (3, 8, 8))
        self.assertEqual(labelled.tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(unlabelled.tolist(), [-1.0, -1.0, -1.0])

    def test_fully_labelled_mode_drops_unlabelled_rows(self):
        dataset = datasets.SatelliteLabelDataset(self.root, split='train', fully_labelled_only=True)
        self.assertEqual(len(dataset), 1)

    def test_split_column_with_no_requested_rows_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "split 'validation' has no rows"):
            datasets.SatelliteLabelDataset(self.root, split='validation')

    def test_sup_prop_outside_unit_interval_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'sup_prop must be between 0 and 1'):
            datasets.SatelliteLabelDataset(self.root, sup_prop=1.1)

    def test_can_freeze_label_count_and_hash(self):
        label_hash = hashlib.sha256((self.root / 'labels.csv').read_bytes()).hexdigest()
        dataset = datasets.SatelliteLabelDataset(
            self.root, image_size=8, split='train', fully_labelled_only=True,
            expected_row_count=1, expected_label_sha256=label_hash,
        )
        self.assertEqual(len(dataset), 1)
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            datasets.SatelliteLabelDataset(self.root, split='train', expected_label_sha256='0' * 64)

    def test_loader_maps_0_255_pixels_to_the_tanh_domain(self):
        columns = np.array([0, 128, 255], dtype=np.uint8)
        pixels = np.repeat(np.repeat(columns[None, :, None], 3, axis=0), 3, axis=2)
        Image.fromarray(pixels).save(self.root / 'images' / 'gradient.png')
        with (self.root / 'labels.csv').open('a', newline='') as handle:
            csv.writer(handle).writerow(['gradient.png', 1, 0, 1, 'train'])
        dataset = datasets.SatelliteLabelDataset(self.root, image_size=3, split='train', require_exact_resolution=False)
        row_index = dataset.rows.index[dataset.rows['image_id'] == 'gradient.png'][0]
        image, _label = dataset[row_index]
        np.testing.assert_allclose(
            image[0, 0].numpy(), [-1.0, 2.0 * 128.0 / 255.0 - 1.0, 1.0], atol=1e-6,
        )


if __name__ == '__main__':
    unittest.main()
