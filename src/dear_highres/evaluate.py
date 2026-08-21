"""Reconstruction, sampling, and traversal image generation for DEAR.

Used both during training (periodic diagnostic images, see
`run_periodic_evaluation`) and standalone from a saved checkpoint:

    python -m dear_highres.evaluate --checkpoint /path/to/model.sav \\
        --output-dir /path/to/evaluation --data-dir /path/to/data

All saved images are in the public `[0,1]` domain; `image_domain.denorm`
performs the fixed conversion from the model's internal `[-1,1]` domain,
never per-image min/max rescaling.
"""
import argparse
import json
from pathlib import Path

import torch

from . import checkpoint as ckpt
from . import datasets
from .cli_common import prepare_output_dir
from .image_domain import denorm
from .inference import (
    generate_deterministic,
    interleave_recon_grid as _interleave_recon_grid,
    isolated_torch_rng,
    reconstruction_metrics,
    reconstruct_batch,
    sample_batch,
    save_grid_01,
)


def interleave_recon_grid(x, x_recon):
    """Compatibility wrapper around the shared inference grid primitive."""
    return _interleave_recon_grid(x, x_recon)


def _save_grid(images_01, path, nrow=8):
    """Compatibility wrapper around the shared deterministic grid writer."""
    return save_grid_01(images_01, path, nrow=nrow)


def run_periodic_evaluation(
    epoch, step, model, real_batch, save_dir, *, fixed_noise, fixed_zeros,
    nrow, device, seed=0,
):
    """Write reconstruction/generation/traversal diagnostic images for one training checkpoint."""
    was_training = model.training
    model.eval()
    save_dir = Path(save_dir)
    with torch.no_grad():
        x = real_batch.to(device)
        x_recon, _ = reconstruct_batch(ckpt.unwrap_model(model), x, seed=seed)
        recon_path = save_dir / 'recon_{}_{}.png'.format(epoch, step)
        _save_grid(denorm(interleave_recon_grid(x.cpu(), x_recon.cpu())), recon_path, nrow=nrow)
        del x_recon

        samples = generate_deterministic(
            ckpt.unwrap_model(model), fixed_noise, seed=seed
        ).cpu()
        gen_path = save_dir / 'gen_{}_{}.png'.format(epoch, step)
        _save_grid(denorm(samples), gen_path, nrow=nrow)

        with isolated_torch_rng(seed, device):
            traversal = ckpt.unwrap_model(model).traverse(fixed_zeros).cpu()
        trav_path = save_dir / 'trav_{}_{}.png'.format(epoch, step)
        _save_grid(denorm(traversal), trav_path, nrow=10)
    model.train(was_training)
    return recon_path, gen_path, trav_path


def resolve_device(name):
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(name)


def build_argparser():
    parser = argparse.ArgumentParser(
        description='Generate reconstructions, samples, and traversals from a trained DEAR checkpoint.'
    )
    parser.add_argument(
        '--checkpoint', required=True,
        help='path to a native or explicitly converted version 2 .sav checkpoint',
    )
    parser.add_argument(
        '--output-dir', default='',
        help='directory to write images into; defaults beside the checkpoint and must not exist',
    )
    parser.add_argument(
        '--data-dir', default='',
        help='dataset directory to draw reconstruction inputs from; omit to only generate '
             'unconditional samples and traversals',
    )
    parser.add_argument('--n-samples', type=int, default=16)
    parser.add_argument('--n-recons', type=int, default=8)
    parser.add_argument('--nrow', type=int, default=8)
    parser.add_argument('--max-batches', type=int, default=0,
                        help='limit reconstruction metric batches; 0 evaluates the full selected split')
    parser.add_argument(
        '--seed', type=int, default=0,
        help="seed for the generation noise; independent of the checkpoint's training seeds",
    )
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    return parser


def main(argv=None):
    args = build_argparser().parse_args(argv)
    device = resolve_device(args.device)

    checkpoint_dict, model, _discriminator, config = ckpt.load_inference_bundle(
        args.checkpoint, map_location='cpu', device=device, load_discriminator=False
    )

    output_dir = prepare_output_dir(args.checkpoint, args.output_dir, 'evaluation')

    latent_dim = config.latent_dim
    zeros = torch.zeros(1, latent_dim, device=device)

    with torch.no_grad():
        samples, _noise = sample_batch(
            model, args.n_samples, prior=config.prior, latent_dim=latent_dim,
            seed=args.seed, device=device,
        )
        samples = samples.cpu()
        _save_grid(denorm(samples), output_dir / 'gen.png', nrow=args.nrow)
        with isolated_torch_rng(args.seed, device):
            traversal = ckpt.unwrap_model(model).traverse(zeros).cpu()
        _save_grid(denorm(traversal), output_dir / 'trav.png', nrow=10)

    metrics = None
    if args.data_dir:
        config.data_dir = args.data_dir
        config.batch_size = args.n_recons
        config.num_workers = 0
        loader = datasets.make_inference_dataloader(config)
        real_batch, _ = next(iter(loader))
        with torch.no_grad():
            x = real_batch.to(device)
            x_recon, _ = reconstruct_batch(model, x, seed=args.seed)
        if checkpoint_dict['normalization']['domains_match']:
            recon_grid = denorm(interleave_recon_grid(x.cpu(), x_recon.cpu()))
        else:
            # Explicit converted legacy mismatch: real inputs are already [0,1],
            # while decoder outputs still require the tanh inverse.
            real_01 = x.cpu().clamp(0, 1)
            fake_01 = denorm(x_recon.cpu())
            recon_grid = interleave_recon_grid(real_01, fake_01)
        _save_grid(recon_grid, output_dir / 'recon.png', nrow=args.nrow)
        if checkpoint_dict['normalization']['domains_match']:
            metrics_loader = datasets.make_inference_dataloader(config)
            metrics = reconstruction_metrics(
                model, metrics_loader, device=device, seed=args.seed,
                max_batches=args.max_batches,
            )
        else:
            metrics = {
                'skipped': 'legacy real/fake domain mismatch; metrics are not comparable'
            }

    metadata = {
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'output_dir': str(output_dir.resolve()),
        'n_samples': args.n_samples,
        'seed': args.seed,
        'dataset': config.dataset,
        'image_size': config.image_size,
        'format_version': checkpoint_dict['format_version'],
        'normalization': checkpoint_dict['normalization'],
        'metrics': metrics,
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
