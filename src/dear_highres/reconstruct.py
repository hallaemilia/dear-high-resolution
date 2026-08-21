"""Deterministic reconstruction command for DEAR high-resolution."""
import argparse
import json
from pathlib import Path

import torch

from . import checkpoint as ckpt
from . import datasets
from .cli_common import apply_inference_config, prepare_output_dir, resolve_device
from .image_domain import denorm
from .inference import interleave_recon_grid, reconstruct_batch, save_grid_01


def build_argparser():
    parser = argparse.ArgumentParser(description='Reconstruct dataset images with DEAR.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', default='', help='optional JSON/YAML data-location overrides')
    parser.add_argument('--data-dir', default='', help='override the checkpoint/config data directory')
    parser.add_argument('--output-dir', default='')
    parser.add_argument('--n-images', type=int, default=8)
    parser.add_argument('--nrow', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    return parser


def main(argv=None):
    args = build_argparser().parse_args(argv)
    if args.n_images <= 0:
        raise ValueError('--n-images must be positive')
    device = resolve_device(args.device)
    checkpoint, model, _discriminator, config = ckpt.load_inference_bundle(
        args.checkpoint, device=device
    )
    apply_inference_config(config, checkpoint, args.config)
    if args.data_dir:
        config.data_dir = args.data_dir
    if not getattr(config, 'data_dir', ''):
        raise ValueError('No data directory is recorded; pass --data-dir or --config')
    config.batch_size = args.n_images
    config.num_workers = 0
    loader = datasets.make_inference_dataloader(config)
    images, _labels = next(iter(loader))
    images = images[:args.n_images].to(device)
    with torch.no_grad():
        reconstructed, _latents = reconstruct_batch(model, images, seed=args.seed)
    if checkpoint['normalization']['domains_match']:
        grid_01 = denorm(interleave_recon_grid(images.cpu(), reconstructed.cpu()))
    else:
        grid_01 = interleave_recon_grid(
            images.cpu().clamp(0, 1), denorm(reconstructed.cpu())
        )
    output_dir = prepare_output_dir(args.checkpoint, args.output_dir, 'reconstruction')
    output = output_dir / 'reconstruction.png'
    save_grid_01(grid_01, output, nrow=args.nrow)
    metadata = {
        'checkpoint': str(Path(args.checkpoint).expanduser().resolve()),
        'data_dir': str(Path(config.data_dir).expanduser().resolve()),
        'dataset': config.dataset,
        'image_size': config.image_size,
        'images': int(images.shape[0]),
        'seed': args.seed,
        'normalization': checkpoint['normalization'],
        'output': str(output.resolve()),
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
