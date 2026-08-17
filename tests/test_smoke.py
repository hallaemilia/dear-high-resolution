"""Tiny end-to-end CPU smoke training at every documented resolution.

Uses procedurally generated synthetic images (no downloaded dataset
required) so these tests can run anywhere, including CI. They check that
the code path runs to completion and writes a checkpoint, not that the
model learns anything meaningful.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dear_highres import train

RESOLUTIONS = (64, 96, 128)


def _write_pendulum_dataset(root, n=4):
    train_dir = Path(root) / 'train'
    train_dir.mkdir(parents=True)
    rng = np.random.RandomState(0)
    for i in range(n):
        angle, light, shadow_len, shadow_pos = rng.uniform(0, 40, size=4)
        pixels = rng.randint(0, 256, size=(8, 8, 3), dtype=np.uint8)
        name = 'ex{}_{:.1f}_{:.1f}_{:.1f}_{:.1f}.png'.format(i, angle, light, shadow_len, shadow_pos)
        Image.fromarray(pixels).save(train_dir / name)


def _write_satellite_dataset(root, n=4):
    root = Path(root)
    image_dir = root / 'images'
    image_dir.mkdir(parents=True)
    rng = np.random.RandomState(0)
    lines = ['image,buildings,roads,cars,split']
    for i in range(n):
        pixels = rng.randint(0, 256, size=(8, 8, 3), dtype=np.uint8)
        name = 'tile{}.png'.format(i)
        Image.fromarray(pixels).save(image_dir / name)
        lines.append('{},1,0,1,train'.format(name))
    (root / 'labels.csv').write_text('\n'.join(lines) + '\n')


def _tiny_common_args(data_dir, image_size):
    return [
        '--data_dir', str(data_dir),
        '--image_size', str(image_size),
        '--latent_dim', '4',
        '--enc_arch', 'resnet18',
        '--enc_fc_size', '16',
        '--g_conv_dim', '4',
        '--d_conv_dim', '4',
        '--dis_fc_size', '16',
        '--dec_dist', 'implicit',
        '--prior', 'linscm',
        '--batch_size', '2',
        '--num_workers', '0',
        '--n_epochs', '1',
        '--max-batches-per-epoch', '1',
        '--save_model_every', '1',
        '--sample_every_epoch', '0',
        '--print_every', '1',
        '--seed', '51',
    ]


class PendulumSmokeTest(unittest.TestCase):
    def test_trains_one_step_at_every_resolution(self):
        for resolution in RESOLUTIONS:
            with self.subTest(resolution=resolution):
                with tempfile.TemporaryDirectory() as temp_dir:
                    data_dir = Path(temp_dir) / 'data'
                    _write_pendulum_dataset(data_dir)
                    output_dir = Path(temp_dir) / 'out'
                    args = [
                        '--dataset', 'pendulum', '--labels', 'pend',
                        '--sup_type', 'l2', '--sup_prop', '1', '--sup_coef', '1',
                        '--output-dir', str(output_dir),
                        *_tiny_common_args(data_dir, resolution),
                    ]
                    train.main(args)
                    checkpoints = list(output_dir.glob('model*.sav'))
                    self.assertTrue(checkpoints, 'no checkpoint written for resolution {}'.format(resolution))
                    self.assertTrue((output_dir / 'config.json').exists())
                    self.assertTrue((output_dir / 'metadata.json').exists())
                    self.assertTrue((output_dir / 'training_progress.csv').exists())


class SatelliteSmokeTest(unittest.TestCase):
    def test_trains_one_step_at_every_resolution(self):
        for resolution in RESOLUTIONS:
            with self.subTest(resolution=resolution):
                with tempfile.TemporaryDirectory() as temp_dir:
                    data_dir = Path(temp_dir) / 'data'
                    _write_satellite_dataset(data_dir)
                    output_dir = Path(temp_dir) / 'out'
                    args = [
                        '--dataset', 'satellite', '--labels', 'bcr',
                        '--satellite_fully_labelled_only', 'true',
                        '--sup_type', 'ce', '--sup_prop', '1', '--sup_coef', '1',
                        '--output-dir', str(output_dir),
                        *_tiny_common_args(data_dir, resolution),
                    ]
                    train.main(args)
                    checkpoints = list(output_dir.glob('model*.sav'))
                    self.assertTrue(checkpoints, 'no checkpoint written for resolution {}'.format(resolution))


if __name__ == '__main__':
    unittest.main()
