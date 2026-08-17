"""Reconstruction, sampling, and traversal image generation for DEAR.

Used both during training (periodic diagnostic images, see
`run_periodic_evaluation`) and standalone from a saved checkpoint:

    python -m dear_highres.evaluate --checkpoint results/.../model99.sav \\
        --output-dir results/.../eval_99 --data-dir data/generated/pendulum_64

All saved images are in the public `[0,1]` domain; `image_domain.denorm`
performs the fixed conversion from the model's internal `[-1,1]` domain,
never per-image min/max rescaling.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import checkpoint as ckpt
from . import datasets
from .image_domain import denorm


def interleave_recon_grid(x, x_recon):
    """Interleave real and reconstructed images so adjacent grid columns pair them up."""
    x_l, x_recon_l = x.tolist(), x_recon.tolist()
    result = [None] * (len(x_l) + len(x_recon_l))
    result[::2] = x_l
    result[1::2] = x_recon_l
    return torch.FloatTensor(result)


def _save_grid(images_01, path, nrow=8):
    """Save a batch of `[0,1]` CHW tensors as one PNG grid."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        from torchvision.utils import save_image as _tv_save_image
        _tv_save_image(images_01, str(path), nrow=nrow, normalize=False)
        return
    except ImportError:
        pass

    data = images_01.detach().cpu().float().clamp(0, 1)
    if data.ndim == 3:
        data = data.unsqueeze(0)
    n_images, channels, height, width = data.shape
    nrow = max(1, min(int(nrow), n_images))
    ncol = int(np.ceil(n_images / nrow))
    if channels == 1:
        grid = np.zeros((ncol * height, nrow * width), dtype=np.uint8)
    else:
        grid = np.zeros((ncol * height, nrow * width, 3), dtype=np.uint8)
    for idx, image in enumerate(data):
        row, col = divmod(idx, nrow)
        tile = (image * 255).byte().numpy()
        tile = tile[0] if channels == 1 else np.transpose(tile[:3], (1, 2, 0))
        grid[row * height:(row + 1) * height, col * width:(col + 1) * width] = tile
    Image.fromarray(grid).save(path)


def run_periodic_evaluation(epoch, step, model, real_batch, save_dir, *, fixed_noise, fixed_zeros, nrow, device):
    """Write reconstruction/generation/traversal diagnostic images for one training checkpoint."""
    model.eval()
    save_dir = Path(save_dir)
    with torch.no_grad():
        x = real_batch.to(device)
        x_recon = model(x, recon=True)
        recon_path = save_dir / 'recon_{}_{}.png'.format(epoch, step)
        _save_grid(denorm(interleave_recon_grid(x.cpu(), x_recon.cpu())), recon_path, nrow=nrow)
        del x_recon

        samples = model(z=fixed_noise).cpu()
        gen_path = save_dir / 'gen_{}_{}.png'.format(epoch, step)
        _save_grid(denorm(samples), gen_path, nrow=nrow)

        traversal = ckpt.unwrap_model(model).traverse(fixed_zeros).cpu()
        trav_path = save_dir / 'trav_{}_{}.png'.format(epoch, step)
        _save_grid(denorm(traversal), trav_path, nrow=10)
    model.train()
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
    parser.add_argument('--checkpoint', required=True, help='path to a .sav checkpoint saved by dear_highres.train')
    parser.add_argument('--output-dir', required=True, help='directory to write images into; must not already exist')
    parser.add_argument(
        '--data-dir', default='',
        help='dataset directory to draw reconstruction inputs from; omit to only generate '
             'unconditional samples and traversals',
    )
    parser.add_argument('--n-samples', type=int, default=16)
    parser.add_argument('--n-recons', type=int, default=8)
    parser.add_argument('--nrow', type=int, default=8)
    parser.add_argument(
        '--seed', type=int, default=0,
        help="seed for the generation noise; independent of the checkpoint's training seeds",
    )
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    return parser


def main(argv=None):
    args = build_argparser().parse_args(argv)
    device = resolve_device(args.device)

    checkpoint_dict = torch.load(args.checkpoint, map_location='cpu')
    config = argparse.Namespace(**checkpoint_dict['config'])
    label_idx, num_label = ckpt.resolve_labels(config)
    A = ckpt.default_adjacency(config.labels, num_label)
    model, discriminator = ckpt.build_model_and_discriminator(
        config, num_label, A, checkpoint_dict.get('component_seeds')
    )
    ckpt.load_checkpoint(args.checkpoint, model, discriminator)
    model = model.to(device)
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(args.seed)
    latent_dim = config.latent_dim
    if config.prior == 'uniform':
        noise = torch.rand(args.n_samples, latent_dim, device=device) * 2 - 1
    else:
        noise = torch.randn(args.n_samples, latent_dim, device=device)
    zeros = torch.zeros(1, latent_dim, device=device)

    with torch.no_grad():
        samples = model(z=noise).cpu()
        _save_grid(denorm(samples), output_dir / 'gen.png', nrow=args.nrow)
        traversal = ckpt.unwrap_model(model).traverse(zeros).cpu()
        _save_grid(denorm(traversal), output_dir / 'trav.png', nrow=10)

    if args.data_dir:
        config.data_dir = args.data_dir
        config.batch_size = args.n_recons
        config.num_workers = 0
        loader, _ = datasets.make_dataloader(config)
        real_batch, _ = next(iter(loader))
        with torch.no_grad():
            x = real_batch.to(device)
            x_recon = model(x, recon=True)
        _save_grid(denorm(interleave_recon_grid(x.cpu(), x_recon.cpu())), output_dir / 'recon.png', nrow=args.nrow)

    metadata = {
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'output_dir': str(output_dir.resolve()),
        'n_samples': args.n_samples,
        'seed': args.seed,
        'dataset': config.dataset,
        'image_size': config.image_size,
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
