"""Paired deterministic counterfactual generation command."""
import argparse
import json
from pathlib import Path

import torch

from . import checkpoint as ckpt
from . import datasets
from .cli_common import apply_inference_config, prepare_output_dir, resolve_device
from .image_domain import denorm
from .inference import (
    counterfactual_batch,
    counterfactual_grid,
    save_grid_01,
)


def _parse_intervention(text):
    try:
        factor, raw_value = text.split('=', 1)
        return factor.strip(), float(raw_value)
    except (ValueError, AttributeError) as exc:
        raise argparse.ArgumentTypeError('intervention must use FACTOR=VALUE') from exc


def build_argparser():
    parser = argparse.ArgumentParser(
        description='Generate deterministic paired DEAR counterfactuals.'
    )
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', default='', help='optional JSON/YAML data/intervention config')
    parser.add_argument('--data-dir', default='')
    parser.add_argument('--output-dir', default='')
    parser.add_argument('--intervention', action='append', type=_parse_intervention, default=[],
                        help='FACTOR=VALUE; repeat for multiple simultaneous interventions')
    parser.add_argument('--factor', default='', help='single-intervention convenience option')
    parser.add_argument('--value', type=float, default=None)
    parser.add_argument('--no-op', action='store_true', help='generate an exact no-op comparison')
    parser.add_argument('--n-images', type=int, default=8)
    parser.add_argument('--nrow', type=int, default=6)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    return parser


def _resolve_interventions(args, config_values, config):
    pairs = list(args.intervention)
    if args.factor or args.value is not None:
        if not args.factor or args.value is None:
            raise ValueError('--factor and --value must be supplied together')
        pairs.append((args.factor, args.value))
    configured = config_values.get('interventions', {})
    if configured:
        if not isinstance(configured, dict):
            raise ValueError('config interventions must be a factor-to-value mapping')
        pairs.extend((str(name), float(value)) for name, value in configured.items())
    if args.no_op:
        if pairs:
            raise ValueError('--no-op cannot be combined with interventions')
        return {}
    if not pairs:
        raise ValueError('Specify --intervention FACTOR=VALUE, --factor/--value, or --no-op')
    interventions = {}
    for name, value in pairs:
        if name in interventions:
            raise ValueError('Duplicate intervention factor {!r}'.format(name))
        interventions[name] = float(value)
    return interventions


def main(argv=None):
    args = build_argparser().parse_args(argv)
    if args.n_images <= 0:
        raise ValueError('--n-images must be positive')
    device = resolve_device(args.device)
    checkpoint, model, _discriminator, config = ckpt.load_inference_bundle(
        args.checkpoint, device=device
    )
    config_values = apply_inference_config(config, checkpoint, args.config)
    if args.data_dir:
        config.data_dir = args.data_dir
    if not getattr(config, 'data_dir', ''):
        raise ValueError('No data directory is recorded; pass --data-dir or --config')
    interventions = _resolve_interventions(args, config_values, config)
    config.batch_size = args.n_images
    config.num_workers = 0
    loader = datasets.make_inference_dataloader(config)
    images, _labels = next(iter(loader))
    images = images[:args.n_images].to(device)
    with torch.no_grad():
        result = counterfactual_batch(
            model, images, interventions, checkpoint['factors'], seed=args.seed
        )
    if checkpoint['normalization']['domains_match']:
        grid_01 = denorm(counterfactual_grid(
            images.cpu(), result.factual_reconstruction.cpu(), result.counterfactual.cpu()
        ))
    else:
        count = images.shape[0]
        grid_01 = torch.empty(count * 3, *images.shape[1:])
        grid_01[0::3] = images.cpu().clamp(0, 1)
        grid_01[1::3] = denorm(result.factual_reconstruction.cpu())
        grid_01[2::3] = denorm(result.counterfactual.cpu())
    output_dir = prepare_output_dir(args.checkpoint, args.output_dir, 'counterfactuals')
    output = output_dir / 'counterfactuals.png'
    save_grid_01(grid_01, output, nrow=args.nrow)
    metadata = {
        'checkpoint': str(Path(args.checkpoint).expanduser().resolve()),
        'data_dir': str(Path(config.data_dir).expanduser().resolve()),
        'dataset': config.dataset,
        'image_size': config.image_size,
        'factor_order': checkpoint['factors'],
        'graph': checkpoint['graph'],
        'interventions_model_space': interventions,
        'intervention_value_space': 'model-latent-coordinate',
        'seed': args.seed,
        'deterministic_pairing': True,
        'no_op': not bool(interventions),
        'output': str(output.resolve()),
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
