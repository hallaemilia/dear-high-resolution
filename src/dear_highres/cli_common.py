"""Small shared helpers for the public inference command modules."""
from __future__ import annotations

from pathlib import Path

import torch

from .configuration import load_config


DATA_OVERRIDE_KEYS = {
    'data_dir', 'label_file', 'satellite_split', 'satellite_fully_labelled_only',
    'satellite_require_exact_resolution', 'satellite_expected_row_count',
    'satellite_expected_label_sha256', 'strict_native_resolution',
    'pendulum_manifest', 'pendulum_normalization_manifest', 'sup_prop',
}


def resolve_device(name):
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA but torch.cuda.is_available() is false')
    if device.type == 'mps' and not (
        hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    ):
        raise RuntimeError('Requested MPS but torch.backends.mps.is_available() is false')
    return device


def apply_inference_config(config, checkpoint, config_path=''):
    """Apply data-only overrides while verifying scientific identity fields."""
    values = load_config(config_path) if config_path else {}
    expected = {
        'dataset': config.dataset,
        'image_size': config.image_size,
        'factor_names': list(checkpoint['factors']),
        'graph': checkpoint['graph']['adjacency'] or [],
        'architecture_id': checkpoint['architecture']['revision'],
    }
    for key, canonical in expected.items():
        if key in values and values[key] != canonical:
            raise ValueError(
                'Inference config {}={!r} conflicts with checkpoint {!r}'.format(
                    key, values[key], canonical
                )
            )
    for key in DATA_OVERRIDE_KEYS:
        if key in values:
            setattr(config, key, values[key])
    return values


def prepare_output_dir(checkpoint_path, output_dir, suffix):
    if output_dir:
        path = Path(output_dir).expanduser()
    else:
        checkpoint = Path(checkpoint_path).expanduser()
        path = checkpoint.parent / '{}_{}'.format(checkpoint.stem, suffix)
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()
