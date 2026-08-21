"""Deterministic sampling command for a versioned DEAR checkpoint."""
import argparse
import json
from pathlib import Path

from . import checkpoint as ckpt
from .cli_common import prepare_output_dir, resolve_device
from .inference import sample_batch, save_grid


def build_argparser():
    parser = argparse.ArgumentParser(description='Sample images from a DEAR checkpoint.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', default='')
    parser.add_argument('--n-samples', type=int, default=16)
    parser.add_argument('--nrow', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    return parser


def main(argv=None):
    args = build_argparser().parse_args(argv)
    if args.n_samples <= 0:
        raise ValueError('--n-samples must be positive')
    device = resolve_device(args.device)
    checkpoint, model, _discriminator, config = ckpt.load_inference_bundle(
        args.checkpoint, device=device
    )
    output_dir = prepare_output_dir(args.checkpoint, args.output_dir, 'samples')
    images, _latents = sample_batch(
        model, args.n_samples, prior=config.prior, latent_dim=config.latent_dim,
        seed=args.seed, device=device,
    )
    image_path = save_grid(images, output_dir / 'samples.png', nrow=args.nrow)
    metadata = {
        'checkpoint': str(Path(args.checkpoint).expanduser().resolve()),
        'format_version': checkpoint['format_version'],
        'normalization': checkpoint['normalization'],
        'n_samples': args.n_samples,
        'seed': args.seed,
        'output': str(image_path),
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
