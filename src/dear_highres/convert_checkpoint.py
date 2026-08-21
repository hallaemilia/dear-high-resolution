"""Explicit conversion of supported legacy DEAR checkpoints to version 2.

The converter deliberately requires the caller to name the legacy format,
normalization contract, and complete resolved architecture config.  It never
infers historical behaviour from missing checkpoint keys or tensor shapes.
"""
import argparse
import hashlib
import json
import re
from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path

import torch

from . import checkpoint as ckpt
from .configuration import load_config


LEGACY_FORMATS = ckpt.SUPPORTED_LEGACY_FORMATS
NORMALIZATION_CHOICES = tuple(ckpt.LEGACY_NORMALIZATION_IDS)
REQUIRED_ARCHITECTURE_KEYS = {
    'architecture_id',
    'dataset',
    'factor_names',
    'graph',
    'image_size',
    'latent_dim',
    'enc_arch',
    'enc_dist',
    'enc_fc_size',
    'enc_noise_dim',
    'dec_dist',
    'g_conv_dim',
    'prior',
    'd_conv_dim',
    'dis_fc_size',
    'discriminator_128_extra_downsample',
    'resize_method',
    'resize_antialias',
}


class LegacyConversionError(ValueError):
    """Raised when explicit legacy conversion cannot be completed exactly."""


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(path):
    config = load_config(path)
    missing = sorted(REQUIRED_ARCHITECTURE_KEYS - set(config))
    if missing:
        raise LegacyConversionError(
            'Conversion config must be a fully resolved architecture config; missing: {}.'.format(
                ', '.join(missing)
            )
        )
    if config['resize_method'] != 'bilinear':
        raise LegacyConversionError(
            'Conversion config resize_method must explicitly be bilinear.'
        )
    if config['resize_antialias'] is not True:
        raise LegacyConversionError(
            'Conversion config resize_antialias must explicitly be true.'
        )
    return config


def _validate_normalization_declaration(config, normalization):
    recorded = config.get('normalize_images')
    expected = normalization == 'minus-one-one'
    if recorded is not None and recorded is not expected:
        raise LegacyConversionError(
            'The explicit --normalization {!r} contradicts config normalize_images={!r}.'.format(
                normalization, recorded
            )
        )


def _adjacency_from_config(config, num_label):
    graph = config.get('graph', config.get('adjacency'))
    if isinstance(graph, Mapping):
        graph = graph.get('adjacency')
    if graph is None or graph == []:
        if 'scm' in str(config.get('prior', '')):
            raise LegacyConversionError(
                'SCM conversion config must explicitly provide the causal graph.'
            )
        return None
    adjacency = torch.as_tensor(graph, dtype=torch.float32)
    if tuple(adjacency.shape) != (num_label, num_label):
        raise LegacyConversionError(
            'Configured graph has shape {}; expected ({}, {}).'.format(
                tuple(adjacency.shape), num_label, num_label
            )
        )
    if not torch.isfinite(adjacency).all():
        raise LegacyConversionError('Configured graph contains non-finite entries.')
    return adjacency


def _state_dict_for_format(raw, legacy_format, key):
    # Both supported formats used these explicit top-level names.  Keeping the
    # selection format-specific makes future formats opt-in rather than guessed.
    state_key_by_format = {
        'upstream-dear-v1': {'model': 'model', 'discriminator': 'discriminator'},
        'dear-highres-v1': {'model': 'model', 'discriminator': 'discriminator'},
    }
    state_key = state_key_by_format[legacy_format][key]
    state = raw.get(state_key) if isinstance(raw, Mapping) else None
    if not isinstance(state, Mapping):
        raise LegacyConversionError(
            '{} checkpoint must contain a {!r} state-dict mapping.'.format(
                legacy_format, state_key
            )
        )
    return state


def _remap_upstream_dear_64(state, *, state_name, discriminator_block_count):
    """Map the pinned upstream 64px named SAGAN blocks to v2 ModuleLists.

    This mapping is intentionally format- and resolution-specific. Upstream
    128px attention placement and implicit-noise tensors differ from v2, so
    that architecture is rejected rather than approximated.
    """
    converted = {}
    for legacy_key, value in state.items():
        current_key = legacy_key
        if state_name == 'model':
            match = re.match(r'^(decoder\.decoder)\.block([1-9][0-9]*)\.(.+)$', legacy_key)
            if match:
                current_key = '{}.blocks.{}.{}'.format(
                    match.group(1), int(match.group(2)) - 1, match.group(3)
                )
        else:
            match = re.match(r'^(discriminator)\.block([1-9][0-9]*)\.(.+)$', legacy_key)
            if match:
                block_number = int(match.group(2))
                if block_number <= discriminator_block_count:
                    current_key = '{}.blocks.{}.{}'.format(
                        match.group(1), block_number - 1, match.group(3)
                    )
                elif block_number == discriminator_block_count + 1:
                    current_key = '{}.final_block.{}'.format(
                        match.group(1), match.group(3)
                    )
        if current_key in converted:
            raise LegacyConversionError(
                'Upstream key remapping collides at {!r}.'.format(current_key)
            )
        converted[current_key] = value
    return converted


def _validate_exact_state_dict(name, legacy_state, target_state):
    legacy_keys = set(legacy_state)
    target_keys = set(target_state)
    missing = sorted(target_keys - legacy_keys)
    unexpected = sorted(legacy_keys - target_keys)
    mismatched = []
    for key in sorted(legacy_keys & target_keys):
        legacy_value = legacy_state[key]
        target_value = target_state[key]
        legacy_shape = tuple(getattr(legacy_value, 'shape', ()))
        target_shape = tuple(getattr(target_value, 'shape', ()))
        if legacy_shape != target_shape:
            mismatched.append('{}: {} != {}'.format(key, legacy_shape, target_shape))
    if missing or unexpected or mismatched:
        details = []
        if missing:
            details.append('missing keys={}'.format(missing))
        if unexpected:
            details.append('unexpected keys={}'.format(unexpected))
        if mismatched:
            details.append('shape mismatches={}'.format(mismatched))
        raise LegacyConversionError(
            '{} is not exactly compatible with the declared architecture: {}.'.format(
                name, '; '.join(details)
            )
        )


def _optional_nonnegative_int(raw, key):
    value = raw.get(key) if isinstance(raw, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return int(value)


def convert_checkpoint(input_path, output_path, *, legacy_format, normalization, config_path):
    """Convert one explicitly described legacy checkpoint and return its v2 payload."""
    if legacy_format not in LEGACY_FORMATS:
        raise LegacyConversionError(
            'legacy_format must be one of {}, got {!r}.'.format(LEGACY_FORMATS, legacy_format)
        )
    if normalization not in NORMALIZATION_CHOICES:
        raise LegacyConversionError(
            'normalization must be one of {}, got {!r}.'.format(
                NORMALIZATION_CHOICES, normalization
            )
        )
    input_path = Path(input_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError('Legacy checkpoint not found: {}'.format(input_path))
    if output_path.exists():
        raise FileExistsError('Refusing to overwrite converted checkpoint: {}'.format(output_path))

    config = _load_config(config_path)
    _validate_normalization_declaration(config, normalization)
    if legacy_format == 'upstream-dear-v1':
        if int(config['image_size']) != 64:
            raise LegacyConversionError(
                'upstream-dear-v1 conversion supports only the structurally equivalent '
                '64px architecture. Upstream 128px attention/noise behavior requires the '
                'pinned upstream code and cannot be converted to v2 exactly.'
            )
        if config['discriminator_128_extra_downsample'] != 'learned':
            raise LegacyConversionError(
                'upstream-dear-v1 requires the original learned discriminator path.'
            )
    raw = torch.load(input_path, map_location='cpu')
    if isinstance(raw, Mapping) and raw.get('format_version') == ckpt.CHECKPOINT_FORMAT_VERSION:
        raise LegacyConversionError('Input is already a version 2 checkpoint; conversion refused.')
    if not isinstance(raw, Mapping):
        raise LegacyConversionError('Legacy checkpoint must be a mapping.')

    args_values = dict(config)
    # These describe the conversion process, not facts inferred from the source.
    args_values['normalize_images'] = True
    # Legacy state does not carry trustworthy per-component initialization
    # provenance; the final converted payload records this as ``unknown``.
    args_values['component_seed_mode'] = 'legacy_shared'
    args_values.setdefault('deterministic_training', False)
    args_values.setdefault('deterministic_algorithms_enabled', False)
    args = Namespace(**args_values)
    configured_factors = config['factor_names']
    if isinstance(configured_factors, str):
        configured_factors = [
            name.strip() for name in configured_factors.split(',') if name.strip()
        ]
    if not isinstance(configured_factors, (list, tuple)) or not configured_factors:
        raise LegacyConversionError(
            'Conversion factor_names must be a non-empty ordered list.'
        )
    num_label = len(configured_factors)
    adjacency = _adjacency_from_config(config, num_label)
    model, discriminator = ckpt.build_model_and_discriminator(args, num_label, adjacency, None)

    legacy_model = _state_dict_for_format(raw, legacy_format, 'model')
    legacy_discriminator = _state_dict_for_format(raw, legacy_format, 'discriminator')
    if legacy_format == 'upstream-dear-v1':
        discriminator_block_indices = {
            int(match.group(1))
            for key in discriminator.state_dict()
            for match in [re.match(r'^discriminator\.blocks\.([0-9]+)\.', key)]
            if match
        }
        discriminator_block_count = (
            max(discriminator_block_indices) + 1 if discriminator_block_indices else 0
        )
        legacy_model = _remap_upstream_dear_64(
            legacy_model, state_name='model',
            discriminator_block_count=discriminator_block_count,
        )
        legacy_discriminator = _remap_upstream_dear_64(
            legacy_discriminator, state_name='discriminator',
            discriminator_block_count=discriminator_block_count,
        )
    _validate_exact_state_dict('model state dict', legacy_model, model.state_dict())
    _validate_exact_state_dict(
        'discriminator state dict', legacy_discriminator, discriminator.state_dict()
    )
    model.load_state_dict(legacy_model, strict=True)
    discriminator.load_state_dict(legacy_discriminator, strict=True)

    epoch = _optional_nonnegative_int(raw, 'epoch')
    global_update = _optional_nonnegative_int(raw, 'global_update')
    images_presented = _optional_nonnegative_int(raw, 'images_presented')
    payload = ckpt.checkpoint_payload(
        model,
        discriminator,
        epoch=epoch or 0,
        component_seeds=None,
        args=args,
        global_update=global_update or 0,
        images_presented=images_presented or 0,
        inference_only=True,
    )
    payload['config'] = dict(config)
    payload['inference_only'] = True
    payload['normalization'] = ckpt._normalization_metadata(
        normalization_id=(
            ckpt.NORMALIZATION_ID
            if normalization == 'minus-one-one'
            else ckpt.LEGACY_ZERO_ONE_NORMALIZATION_ID
        ),
        resize_method=config['resize_method'],
        resize_antialias=config['resize_antialias'],
    )
    payload['training'].update({
        'epoch': epoch,
        'next_epoch': epoch + 1 if epoch is not None else None,
        'global_update': global_update,
        'images_presented': images_presented,
    })
    payload['epoch'] = epoch
    payload['global_update'] = global_update
    payload['images_presented'] = images_presented
    payload['seeds'] = {
        'mode': 'unknown',
        'training_seed': config.get('seed'),
        'components': None,
    }
    payload['component_seed_mode'] = 'unknown'
    payload['component_seeds'] = None
    limitations = [
        'Optimizer, RNG, and data-order generator state are unavailable; training resume is disabled.',
        'Architecture, causal graph, factor order, and normalization were supplied explicitly at conversion time.',
    ]
    if legacy_format == 'upstream-dear-v1':
        limitations.append(
            'Pinned upstream 64px named SAGAN blocks were explicitly remapped to the '
            'structurally equivalent v2 ModuleList layout.'
        )
    if normalization == 'zero-one':
        limitations.append(
            'Legacy real images used [0,1] while the tanh generator emitted [-1,1]; '
            'the mismatch is preserved as metadata and must not be used for new training.'
        )
    payload['conversion'] = {
        'legacy_format': legacy_format,
        'source_sha256': _sha256(input_path),
        'source_filename': input_path.name,
        'declared_normalization': normalization,
        'limitations': limitations,
    }
    ckpt.validate_checkpoint_metadata(payload, path=output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt.save_checkpoint_atomic(output_path, payload)
    return payload


def build_argparser():
    parser = argparse.ArgumentParser(
        description='Explicitly convert a supported legacy DEAR checkpoint to version 2.'
    )
    parser.add_argument('--input', required=True, help='legacy checkpoint path')
    parser.add_argument('--output', required=True, help='new version 2 checkpoint path')
    parser.add_argument('--legacy-format', required=True, choices=LEGACY_FORMATS)
    parser.add_argument('--normalization', required=True, choices=NORMALIZATION_CHOICES)
    parser.add_argument(
        '--config',
        required=True,
        help='fully resolved JSON/YAML config declaring legacy architecture, causal setup, and resize preprocessing',
    )
    return parser


def main(argv=None):
    args = build_argparser().parse_args(argv)
    payload = convert_checkpoint(
        args.input,
        args.output,
        legacy_format=args.legacy_format,
        normalization=args.normalization,
        config_path=args.config,
    )
    summary = {
        'output': str(Path(args.output).expanduser().resolve()),
        'kind': payload['kind'],
        'format_version': payload['format_version'],
        'inference_only': payload['inference_only'],
        'source_sha256': payload['conversion']['source_sha256'],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
