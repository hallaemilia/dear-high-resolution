#!/usr/bin/env python3
"""Generate a tiny synthetic Pendulum-shaped dataset for trying the training loop.

This does NOT produce realistic Pendulum images (see docs/datasets.md for
where to get the real dataset) -- it exists only so `--help`-level quick
starts and CI don't require a real download.

    python examples/generate_synthetic_pendulum.py --output-dir /tmp/pendulum_demo --n 8
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--n', type=int, default=8)
    parser.add_argument('--size', type=int, default=8, help='on-disk image size (the loader resizes to --image_size)')
    args = parser.parse_args()

    train_dir = Path(args.output_dir) / 'train'
    train_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    for i in range(args.n):
        angle, light, shadow_len, shadow_pos = rng.uniform(0, 40, size=4)
        pixels = rng.randint(0, 256, size=(args.size, args.size, 3), dtype=np.uint8)
        name = 'ex{}_{:.1f}_{:.1f}_{:.1f}_{:.1f}.png'.format(i, angle, light, shadow_len, shadow_pos)
        Image.fromarray(pixels).save(train_dir / name)
    print('Wrote {} synthetic images to {}'.format(args.n, train_dir))


if __name__ == '__main__':
    main()
