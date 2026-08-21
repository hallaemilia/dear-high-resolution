"""Versioned checkpoint construction, validation, and strict state loading.

Version 2 checkpoints carry a canonical architecture description, the image
normalization contract, ordered causal factors and graph, seed provenance, and
training counters.  The resolved command-line configuration is retained for
provenance, but loaders use the canonical metadata rather than inferring model
behaviour from incidental config keys.

Unversioned checkpoints are never guessed at.  They must first pass through
the explicit :mod:`dear_highres.convert_checkpoint` command.
"""
import math
import os
from argparse import Namespace
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from .bgm import BGM, BigJointDiscriminator
from .seeds import COMPONENT_SEED_NAMES, derive_component_seed, seeded_torch_rng


CHECKPOINT_KIND = 'dear_highres.checkpoint'
CHECKPOINT_FORMAT_VERSION = 2
ARCHITECTURE_REVISION = 'dear-highres-sagan-v2'
NORMALIZATION_ID = 'tanh-minus-one-one-v1'
LEGACY_ZERO_ONE_NORMALIZATION_ID = 'legacy-zero-one-real-v1'
GRAPH_SEMANTICS = 'rows are source factors; columns are target factors'
SUPPORTED_LEGACY_FORMATS = ('upstream-dear-v1', 'dear-highres-v1')
LEGACY_NORMALIZATION_IDS = {
    'minus-one-one': NORMALIZATION_ID,
    'zero-one': LEGACY_ZERO_ONE_NORMALIZATION_ID,
}


class CheckpointValidationError(ValueError):
    """Raised when a versioned checkpoint violates its declared schema."""


class LegacyCheckpointError(CheckpointValidationError):
    """Raised when a checkpoint needs an explicit, user-directed conversion."""


def _converter_hint(path=None):
    source = str(path) if path is not None else '<legacy-checkpoint>'
    return (
        'Convert it explicitly with: python -m dear_highres.convert_checkpoint '
        '--input {} --output <converted.sav> --legacy-format <format> '
        '--normalization <normalization> --config <resolved-config.yaml>'.format(source)
    )


def _legacy_error(path, version):
    if version is None:
        detail = 'Checkpoint has no format_version and is therefore treated as legacy.'
    else:
        detail = 'Unsupported checkpoint format_version {!r}.'.format(version)
    return LegacyCheckpointError('{} {}'.format(detail, _converter_hint(path)))


def prepare_output_dir(path):
    """Create a new run directory without an overwrite/reuse path."""
    output_path = Path(path).expanduser().resolve()
    try:
        output_path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            'Refusing to overwrite existing output directory: {}.'.format(output_path)
        ) from exc
    return output_path


def build_model(args, num_label, A, component_seeds):
    """Construct the BGM with explicit component seeds."""
    return BGM(
        args.latent_dim, args.g_conv_dim, args.image_size,
        args.enc_dist, args.enc_arch, args.enc_fc_size, args.enc_noise_dim, args.dec_dist,
        args.prior, num_label, A,
        encoder_seed=(component_seeds or {}).get('encoder_seed'),
        decoder_seed=(component_seeds or {}).get('decoder_seed'),
        scm_seed=(component_seeds or {}).get('scm_seed'),
    )


def build_discriminator(args, component_seeds):
    """Construct the joint discriminator with its isolated seed."""
    with seeded_torch_rng((component_seeds or {}).get('discriminator_seed')):
        return BigJointDiscriminator(
            args.latent_dim, args.d_conv_dim, args.image_size, args.dis_fc_size,
            discriminator_128_extra_downsample=args.discriminator_128_extra_downsample,
        )


def build_model_and_discriminator(args, num_label, A, component_seeds):
    """Construct BGM + BigJointDiscriminator with explicit, checkpointed seeds."""
    model = build_model(args, num_label, A, component_seeds)
    discriminator = build_discriminator(args, component_seeds)
    return model, discriminator


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def _get_arg(args, name, default=None):
    return getattr(args, name, default)


def _normalization_metadata(
    *,
    normalization_id=NORMALIZATION_ID,
    resize_method='bilinear',
    resize_antialias=True,
):
    resize = {
        'method': str(resize_method),
        'antialias': bool(resize_antialias),
    }
    if normalization_id == NORMALIZATION_ID:
        return {
            'id': NORMALIZATION_ID,
            'normalize_real_images': True,
            'raw_image_domain': [0.0, 1.0],
            'real_training_domain': [-1.0, 1.0],
            'generator_output_domain': [-1.0, 1.0],
            'generator_activation': 'tanh',
            'domains_match': True,
            'affine': {
                'mean': [0.5, 0.5, 0.5],
                'std': [0.5, 0.5, 0.5],
            },
            'resize': resize,
        }
    if normalization_id == LEGACY_ZERO_ONE_NORMALIZATION_ID:
        return {
            'id': LEGACY_ZERO_ONE_NORMALIZATION_ID,
            'normalize_real_images': False,
            'raw_image_domain': [0.0, 1.0],
            'real_training_domain': [0.0, 1.0],
            'generator_output_domain': [-1.0, 1.0],
            'generator_activation': 'tanh',
            'domains_match': False,
            'affine': None,
            'resize': resize,
        }
    raise CheckpointValidationError(
        'Unknown normalization contract {!r}.'.format(normalization_id)
    )


def _factor_names(args, num_label):
    configured = _get_arg(args, 'factors', None)
    if configured is None:
        configured = _get_arg(args, 'factor_names', None)
    if isinstance(configured, str):
        configured = [part.strip() for part in configured.split(',') if part.strip()]
    if configured is None:
        raise CheckpointValidationError(
            'Native checkpoints require explicit ordered factor_names.'
        )
    names = [str(name) for name in configured]
    if len(names) != num_label or any(not name for name in names):
        raise CheckpointValidationError(
            'Expected {} non-empty ordered factor names, got {!r}.'.format(num_label, names)
        )
    if len(set(names)) != len(names):
        raise CheckpointValidationError('Factor names must be unique, got {!r}.'.format(names))
    return names


def _plain_adjacency(value):
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get('adjacency')
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        value = value.detach().cpu().tolist()
    elif hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 0:
        return None
    return [list(row) for row in value]


def _configured_adjacency(args, model):
    configured = _get_arg(args, 'graph', None)
    if configured is None:
        configured = _get_arg(args, 'adjacency', None)
    if configured is None:
        if 'scm' in str(_get_arg(args, 'prior', '')):
            raise CheckpointValidationError(
                'Native SCM checkpoints require an explicit configured graph.'
            )
        return None
    return _plain_adjacency(configured)


def _architecture_metadata(args, model, discriminator, num_label):
    unwrapped_model = unwrap_model(model)
    unwrapped_discriminator = unwrap_model(discriminator)
    configured_revision = _get_arg(args, 'architecture_id', ARCHITECTURE_REVISION)
    if configured_revision != ARCHITECTURE_REVISION:
        raise CheckpointValidationError(
            'Configured architecture_id {!r} is not supported by this writer; expected {!r}.'.format(
                configured_revision, ARCHITECTURE_REVISION
            )
        )
    return {
        'revision': ARCHITECTURE_REVISION,
        'model_class': type(unwrapped_model).__name__,
        'discriminator_class': type(unwrapped_discriminator).__name__,
        'image_size': int(_get_arg(args, 'image_size', unwrapped_model.image_size)),
        'image_channels': 3,
        'latent_dim': int(_get_arg(args, 'latent_dim', unwrapped_model.latent_dim)),
        'num_factors': int(num_label),
        'encoder': {
            'architecture': _get_arg(args, 'enc_arch'),
            'distribution': _get_arg(args, 'enc_dist'),
            'fc_size': int(_get_arg(args, 'enc_fc_size')),
            'noise_dim': int(_get_arg(args, 'enc_noise_dim')),
        },
        'decoder': {
            'architecture': 'sagan',
            'distribution': _get_arg(args, 'dec_dist'),
            'base_channels': int(_get_arg(args, 'g_conv_dim')),
        },
        'prior': _get_arg(args, 'prior'),
        'discriminator': {
            'architecture': 'big-joint-discriminator',
            'base_channels': int(_get_arg(args, 'd_conv_dim')),
            'fc_size': int(_get_arg(args, 'dis_fc_size')),
            'extra_downsample_128': _get_arg(
                args, 'discriminator_128_extra_downsample', 'learned'
            ),
        },
    }


def _checkpoint_metadata(
    model,
    discriminator,
    epoch,
    component_seeds,
    args,
    *,
    global_update,
    images_presented,
):
    unwrapped_model = unwrap_model(model)
    num_label = int(
        unwrapped_model.num_label
        if getattr(unwrapped_model, 'num_label', None) is not None
        else _get_arg(args, 'latent_dim', unwrapped_model.latent_dim)
    )
    factors = _factor_names(args, num_label)
    adjacency = _configured_adjacency(args, unwrapped_model)
    architecture = _architecture_metadata(args, unwrapped_model, discriminator, num_label)
    if _get_arg(args, 'normalize_images', True) is not True:
        raise CheckpointValidationError(
            'Native version 2 checkpoints require normalized real images in [-1,1]; '
            'a [0,1] real-image / tanh-generator mismatch cannot be saved.'
        )
    return {
        'architecture': architecture,
        'normalization': _normalization_metadata(
            resize_method=_get_arg(args, 'resize_method', 'bilinear'),
            resize_antialias=_get_arg(args, 'resize_antialias', True),
        ),
        'causal': {
            'prior': _get_arg(args, 'prior'),
            'num_factors': num_label,
            'graph_semantics': GRAPH_SEMANTICS,
        },
        'factors': factors,
        'graph': {
            'type': 'directed-adjacency',
            'constraint': 'allowed-edges' if adjacency is not None else 'unconstrained',
            'adjacency': adjacency,
        },
        'seeds': {
            'mode': _get_arg(args, 'component_seed_mode', 'legacy_shared'),
            'training_seed': _get_arg(args, 'seed', None),
            'components': dict(component_seeds) if component_seeds is not None else None,
        },
        'training': {
            'epoch': int(epoch),
            'next_epoch': int(epoch) + 1,
            'global_update': int(global_update),
            'images_presented': int(images_presented),
            'deterministic_training': bool(_get_arg(args, 'deterministic_training', False)),
            'deterministic_algorithms_enabled': bool(
                _get_arg(args, 'deterministic_algorithms_enabled', False)
            ),
        },
    }


def _require_mapping(container, key, *, location='checkpoint'):
    value = container.get(key)
    if not isinstance(value, Mapping):
        raise CheckpointValidationError(
            '{}.{} must be a mapping, got {}.'.format(location, key, type(value).__name__)
        )
    return value


def _require_keys(container, keys, *, location):
    missing = sorted(set(keys) - set(container))
    if missing:
        raise CheckpointValidationError(
            '{} is missing required keys: {}.'.format(location, ', '.join(missing))
        )


def _validate_domain(domain, *, location):
    if not isinstance(domain, Sequence) or isinstance(domain, (str, bytes)) or len(domain) != 2:
        raise CheckpointValidationError('{} must be a two-value numeric range.'.format(location))
    try:
        low, high = float(domain[0]), float(domain[1])
    except (TypeError, ValueError) as exc:
        raise CheckpointValidationError('{} must contain numbers.'.format(location)) from exc
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise CheckpointValidationError('{} must be finite and increasing.'.format(location))


def _validate_adjacency_dag(adjacency):
    size = len(adjacency)
    if any(float(adjacency[index][index]) != 0.0 for index in range(size)):
        raise CheckpointValidationError('Checkpoint graph diagonal must be zero.')
    indegree = [
        sum(int(float(adjacency[parent][child])) for parent in range(size))
        for child in range(size)
    ]
    ready = [index for index, degree in enumerate(indegree) if degree == 0]
    visited = 0
    while ready:
        parent = ready.pop()
        visited += 1
        for child, edge in enumerate(adjacency[parent]):
            if float(edge) != 0.0:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
    if visited != size:
        raise CheckpointValidationError('Checkpoint graph must be acyclic.')


def validate_checkpoint_metadata(checkpoint, *, path=None):
    """Validate the v2 contract without mutating or loading any state dict.

    Missing and unknown versions deliberately raise :class:`LegacyCheckpointError`
    so callers cannot silently infer historical architecture or normalization.
    """
    if not isinstance(checkpoint, Mapping):
        raise CheckpointValidationError(
            'Checkpoint must be a mapping, got {}.'.format(type(checkpoint).__name__)
        )
    version = checkpoint.get('format_version')
    if version != CHECKPOINT_FORMAT_VERSION:
        raise _legacy_error(path, version)
    if checkpoint.get('kind') != CHECKPOINT_KIND:
        raise CheckpointValidationError(
            'Checkpoint kind must be {!r}, got {!r}.'.format(
                CHECKPOINT_KIND, checkpoint.get('kind')
            )
        )
    _require_keys(
        checkpoint,
        {
            'architecture', 'normalization', 'causal', 'factors', 'graph',
            'seeds', 'training', 'config', 'model', 'discriminator', 'inference_only',
        },
        location='checkpoint',
    )

    architecture = _require_mapping(checkpoint, 'architecture')
    _require_keys(
        architecture,
        {
            'revision', 'model_class', 'discriminator_class', 'image_size',
            'image_channels', 'latent_dim', 'num_factors', 'encoder', 'decoder',
            'prior', 'discriminator',
        },
        location='checkpoint.architecture',
    )
    if architecture['revision'] != ARCHITECTURE_REVISION:
        raise CheckpointValidationError(
            'Unsupported architecture revision {!r}.'.format(architecture['revision'])
        )
    if architecture['model_class'] != 'BGM':
        raise CheckpointValidationError('checkpoint.architecture.model_class must be BGM.')
    if architecture['discriminator_class'] != 'BigJointDiscriminator':
        raise CheckpointValidationError(
            'checkpoint.architecture.discriminator_class must be BigJointDiscriminator.'
        )
    for key in ('image_size', 'image_channels', 'latent_dim', 'num_factors'):
        value = architecture[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CheckpointValidationError(
                'checkpoint.architecture.{} must be a positive integer.'.format(key)
            )
    if architecture['image_size'] not in (64, 96, 128):
        raise CheckpointValidationError(
            'checkpoint.architecture.image_size must be one of 64, 96, 128.'
        )
    if architecture['image_channels'] != 3:
        raise CheckpointValidationError('checkpoint.architecture.image_channels must be 3.')
    encoder = _require_mapping(architecture, 'encoder', location='checkpoint.architecture')
    decoder = _require_mapping(architecture, 'decoder', location='checkpoint.architecture')
    discriminator_arch = _require_mapping(
        architecture, 'discriminator', location='checkpoint.architecture'
    )
    _require_keys(
        encoder,
        {'architecture', 'distribution', 'fc_size', 'noise_dim'},
        location='checkpoint.architecture.encoder',
    )
    _require_keys(
        decoder,
        {'architecture', 'distribution', 'base_channels'},
        location='checkpoint.architecture.decoder',
    )
    _require_keys(
        discriminator_arch,
        {'architecture', 'base_channels', 'fc_size', 'extra_downsample_128'},
        location='checkpoint.architecture.discriminator',
    )
    if encoder['architecture'] not in ('resnet', 'resnet18'):
        raise CheckpointValidationError('Unsupported checkpoint encoder architecture.')
    if encoder['distribution'] not in ('deterministic', 'gaussian', 'implicit'):
        raise CheckpointValidationError('Unsupported checkpoint encoder distribution.')
    if (
        isinstance(encoder['fc_size'], bool) or not isinstance(encoder['fc_size'], int)
        or encoder['fc_size'] <= 0
    ):
        raise CheckpointValidationError('checkpoint encoder fc_size must be positive.')
    if (
        isinstance(encoder['noise_dim'], bool) or not isinstance(encoder['noise_dim'], int)
        or encoder['noise_dim'] <= 0
    ):
        raise CheckpointValidationError('checkpoint encoder noise_dim must be positive.')
    if decoder['architecture'] != 'sagan':
        raise CheckpointValidationError('checkpoint decoder architecture must be sagan.')
    if decoder['distribution'] not in ('deterministic', 'implicit'):
        raise CheckpointValidationError('Unsupported checkpoint decoder distribution.')
    if (
        isinstance(decoder['base_channels'], bool)
        or not isinstance(decoder['base_channels'], int)
        or decoder['base_channels'] <= 0
    ):
        raise CheckpointValidationError('checkpoint decoder base_channels must be positive.')
    if architecture['prior'] not in ('linscm', 'nlrscm'):
        raise CheckpointValidationError('checkpoint prior must be linscm or nlrscm.')
    if discriminator_arch['architecture'] != 'big-joint-discriminator':
        raise CheckpointValidationError(
            'checkpoint discriminator architecture must be big-joint-discriminator.'
        )
    for key in ('base_channels', 'fc_size'):
        value = discriminator_arch[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CheckpointValidationError(
                'checkpoint discriminator {} must be positive.'.format(key)
            )
    downsample = discriminator_arch['extra_downsample_128']
    if downsample not in ('learned', 'avgpool'):
        raise CheckpointValidationError('Unsupported checkpoint discriminator downsampling.')
    if downsample == 'avgpool' and architecture['image_size'] != 128:
        raise CheckpointValidationError('avgpool discriminator downsampling requires 128 px.')

    normalization = _require_mapping(checkpoint, 'normalization')
    _require_keys(
        normalization,
        {
            'id', 'normalize_real_images', 'raw_image_domain', 'real_training_domain',
            'generator_output_domain', 'generator_activation', 'domains_match', 'affine',
            'resize',
        },
        location='checkpoint.normalization',
    )
    if normalization['id'] not in (NORMALIZATION_ID, LEGACY_ZERO_ONE_NORMALIZATION_ID):
        raise CheckpointValidationError(
            'Unsupported normalization contract {!r}.'.format(normalization['id'])
        )
    for domain_key in ('raw_image_domain', 'real_training_domain', 'generator_output_domain'):
        _validate_domain(
            normalization[domain_key], location='checkpoint.normalization.' + domain_key
        )
    expected_normalization = _normalization_metadata(
        normalization_id=normalization['id']
    )
    for key in (
        'normalize_real_images', 'raw_image_domain', 'real_training_domain',
        'generator_output_domain', 'generator_activation', 'domains_match', 'affine',
    ):
        if normalization[key] != expected_normalization[key]:
            raise CheckpointValidationError(
                'checkpoint.normalization.{} contradicts contract {!r}.'.format(
                    key, normalization['id']
                )
            )
    domains_match = normalization['real_training_domain'] == normalization['generator_output_domain']
    if bool(normalization['domains_match']) != domains_match:
        raise CheckpointValidationError(
            'checkpoint.normalization.domains_match contradicts the recorded domains.'
        )
    inference_only = checkpoint['inference_only']
    if not isinstance(inference_only, bool):
        raise CheckpointValidationError('checkpoint.inference_only must be boolean.')
    if not domains_match and not (inference_only and isinstance(checkpoint.get('conversion'), Mapping)):
        raise CheckpointValidationError(
            'Real and generated training domains differ; only an explicitly converted, '
            'inference-only legacy checkpoint may record this limitation.'
        )
    if normalization['id'] == NORMALIZATION_ID:
        if normalization['normalize_real_images'] is not True or not domains_match:
            raise CheckpointValidationError(
                '{} requires normalized, matching [-1,1] domains.'.format(NORMALIZATION_ID)
            )
    resize = _require_mapping(normalization, 'resize', location='checkpoint.normalization')
    _require_keys(
        resize, {'method', 'antialias'}, location='checkpoint.normalization.resize'
    )
    if resize['method'] != 'bilinear':
        raise CheckpointValidationError(
            'checkpoint.normalization.resize.method must be bilinear.'
        )
    if resize['antialias'] is not True:
        raise CheckpointValidationError(
            'checkpoint.normalization.resize.antialias must be true.'
        )

    causal = _require_mapping(checkpoint, 'causal')
    _require_keys(
        causal, {'prior', 'num_factors', 'graph_semantics'}, location='checkpoint.causal'
    )
    if causal['graph_semantics'] != GRAPH_SEMANTICS:
        raise CheckpointValidationError(
            'checkpoint.causal.graph_semantics must be {!r}.'.format(GRAPH_SEMANTICS)
        )
    factors = checkpoint['factors']
    if not isinstance(factors, Sequence) or isinstance(factors, (str, bytes)):
        raise CheckpointValidationError('checkpoint.factors must be an ordered sequence.')
    factors = list(factors)
    if not factors or any(not isinstance(name, str) or not name for name in factors):
        raise CheckpointValidationError('checkpoint.factors must contain non-empty strings.')
    if len(set(factors)) != len(factors):
        raise CheckpointValidationError('checkpoint.factors must be unique.')
    if causal['num_factors'] != len(factors) or architecture['num_factors'] != len(factors):
        raise CheckpointValidationError(
            'Factor count disagrees across architecture, causal metadata, and factors.'
        )
    if architecture['latent_dim'] < len(factors):
        raise CheckpointValidationError(
            'Checkpoint latent_dim must be at least the number of causal factors.'
        )
    if causal['prior'] != architecture['prior']:
        raise CheckpointValidationError('Causal prior disagrees with architecture prior.')
    graph = _require_mapping(checkpoint, 'graph')
    _require_keys(graph, {'type', 'constraint', 'adjacency'}, location='checkpoint.graph')
    if graph['type'] != 'directed-adjacency':
        raise CheckpointValidationError('checkpoint.graph.type must be directed-adjacency.')
    adjacency = graph['adjacency']
    is_scm = 'scm' in str(causal['prior'])
    if adjacency is None:
        if graph['constraint'] != 'unconstrained':
            raise CheckpointValidationError('A null adjacency requires constraint=unconstrained.')
        if is_scm:
            raise CheckpointValidationError('SCM checkpoints require an explicit adjacency.')
    else:
        if graph['constraint'] != 'allowed-edges':
            raise CheckpointValidationError('An adjacency matrix requires constraint=allowed-edges.')
        if not isinstance(adjacency, Sequence) or len(adjacency) != len(factors):
            raise CheckpointValidationError('Checkpoint graph has the wrong number of rows.')
        for row in adjacency:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != len(factors):
                raise CheckpointValidationError('Checkpoint graph must be a square factor matrix.')
            for value in row:
                try:
                    number = float(value)
                    finite = math.isfinite(number)
                except (TypeError, ValueError):
                    finite = False
                if not finite:
                    raise CheckpointValidationError('Checkpoint graph entries must be finite numbers.')
                if number not in (0.0, 1.0):
                    raise CheckpointValidationError(
                        'Checkpoint allowed-edge graph entries must be exactly 0 or 1.'
                    )
        _validate_adjacency_dag(adjacency)
        if not is_scm:
            raise CheckpointValidationError(
                'Non-SCM checkpoints cannot declare a causal adjacency.'
            )

    seeds = _require_mapping(checkpoint, 'seeds')
    _require_keys(seeds, {'mode', 'training_seed', 'components'}, location='checkpoint.seeds')
    if seeds['components'] is not None and not isinstance(seeds['components'], Mapping):
        raise CheckpointValidationError('checkpoint.seeds.components must be a mapping or null.')
    seed_mode = seeds['mode']
    allowed_seed_modes = ('derived', 'explicit_separate', 'legacy_shared', 'unknown')
    if seed_mode not in allowed_seed_modes:
        raise CheckpointValidationError(
            'checkpoint.seeds.mode must be one of {}.'.format(allowed_seed_modes)
        )
    components = seeds['components']
    if seed_mode in ('derived', 'explicit_separate'):
        if not isinstance(components, Mapping) or set(components) != set(COMPONENT_SEED_NAMES):
            raise CheckpointValidationError(
                'checkpoint.seeds.components must contain all six named seeds in {} mode.'.format(
                    seed_mode
                )
            )
        for name, value in components.items():
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2 ** 63:
                raise CheckpointValidationError(
                    'checkpoint.seeds.components.{} must lie in [0, 2**63).'.format(name)
                )
        if len(set(components.values())) != len(COMPONENT_SEED_NAMES):
            raise CheckpointValidationError('Checkpoint component seeds must be distinct.')
        if seed_mode == 'derived':
            training_seed = seeds['training_seed']
            if isinstance(training_seed, bool) or not isinstance(training_seed, int):
                raise CheckpointValidationError(
                    'Derived seed mode requires an integer training_seed.'
                )
            expected_components = {
                name: derive_component_seed(training_seed, name)
                for name in COMPONENT_SEED_NAMES
            }
            if dict(components) != expected_components:
                raise CheckpointValidationError(
                    'Derived component seeds contradict checkpoint training_seed.'
                )
    elif components is not None:
        raise CheckpointValidationError(
            'checkpoint.seeds.components must be null in {} mode.'.format(seed_mode)
        )
    if seed_mode == 'legacy_shared' and not inference_only:
        raise CheckpointValidationError(
            'Native training checkpoints require explicit derived or separate component seeds.'
        )
    if seed_mode == 'unknown' and not (
        inference_only and isinstance(checkpoint.get('conversion'), Mapping)
    ):
        raise CheckpointValidationError(
            'Unknown seed provenance is only allowed for an explicit inference-only conversion.'
        )
    training = _require_mapping(checkpoint, 'training')
    _require_keys(
        training,
        {
            'epoch', 'next_epoch', 'global_update', 'images_presented',
            'deterministic_training', 'deterministic_algorithms_enabled',
        },
        location='checkpoint.training',
    )
    if not inference_only:
        for key in ('epoch', 'next_epoch', 'global_update', 'images_presented'):
            value = training[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CheckpointValidationError(
                    'checkpoint.training.{} must be a non-negative integer.'.format(key)
                )
        if training['next_epoch'] != training['epoch'] + 1:
            raise CheckpointValidationError('checkpoint.training.next_epoch must equal epoch + 1.')
    if not isinstance(checkpoint['config'], Mapping):
        raise CheckpointValidationError('checkpoint.config must be a mapping.')
    if not isinstance(checkpoint['model'], Mapping):
        raise CheckpointValidationError('checkpoint.model must be a state-dict mapping.')
    if not isinstance(checkpoint['discriminator'], Mapping):
        raise CheckpointValidationError('checkpoint.discriminator must be a state-dict mapping.')
    if is_scm:
        learned_adjacency = checkpoint['model'].get('prior.A')
        if not torch.is_tensor(learned_adjacency):
            raise CheckpointValidationError('SCM checkpoint model state is missing prior.A.')
        if tuple(learned_adjacency.shape) != (len(factors), len(factors)):
            raise CheckpointValidationError('SCM learned adjacency has the wrong shape.')
        if not torch.isfinite(learned_adjacency).all().item():
            raise CheckpointValidationError('SCM learned adjacency must be finite.')
        allowed = torch.as_tensor(adjacency, dtype=torch.bool)
        if learned_adjacency.detach().cpu().masked_select(~allowed).ne(0).any().item():
            raise CheckpointValidationError(
                'SCM learned adjacency contains a nonzero forbidden edge.'
            )

    conversion = checkpoint.get('conversion')
    if conversion is not None:
        if not isinstance(conversion, Mapping):
            raise CheckpointValidationError('checkpoint.conversion must be a mapping.')
        _require_keys(
            conversion,
            {'legacy_format', 'source_sha256', 'declared_normalization', 'limitations'},
            location='checkpoint.conversion',
        )
        if not inference_only:
            raise CheckpointValidationError(
                'A converted checkpoint must be marked inference_only.'
            )
        if conversion['legacy_format'] not in SUPPORTED_LEGACY_FORMATS:
            raise CheckpointValidationError(
                'checkpoint.conversion.legacy_format must be one of {}.'.format(
                    SUPPORTED_LEGACY_FORMATS
                )
            )
        declared_normalization = conversion['declared_normalization']
        expected_normalization_id = LEGACY_NORMALIZATION_IDS.get(declared_normalization)
        if expected_normalization_id is None:
            raise CheckpointValidationError(
                'checkpoint.conversion.declared_normalization must be one of {}.'.format(
                    tuple(LEGACY_NORMALIZATION_IDS)
                )
            )
        if normalization['id'] != expected_normalization_id:
            raise CheckpointValidationError(
                'checkpoint.conversion.declared_normalization contradicts '
                'checkpoint.normalization.id.'
            )
        if seeds['mode'] != 'unknown' or seeds['components'] is not None:
            raise CheckpointValidationError(
                'Converted checkpoints must record unknown component-seed provenance.'
            )
        digest = conversion['source_sha256']
        if not isinstance(digest, str) or len(digest) != 64:
            raise CheckpointValidationError(
                'checkpoint.conversion.source_sha256 must be a 64-character hex digest.'
            )
        try:
            int(digest, 16)
        except ValueError as exc:
            raise CheckpointValidationError(
                'checkpoint.conversion.source_sha256 must be hexadecimal.'
            ) from exc
        limitations = conversion['limitations']
        if not isinstance(limitations, Sequence) or isinstance(limitations, (str, bytes)):
            raise CheckpointValidationError('checkpoint.conversion.limitations must be a sequence.')
        if any(not isinstance(item, str) or not item for item in limitations):
            raise CheckpointValidationError(
                'checkpoint.conversion.limitations must contain non-empty strings.'
            )

    compatibility_fields = {
        'epoch': training['epoch'],
        'global_update': training['global_update'],
        'images_presented': training['images_presented'],
        'component_seeds': seeds['components'],
        'component_seed_mode': seeds['mode'],
        'discriminator_128_extra_downsample': discriminator_arch['extra_downsample_128'],
        'deterministic_training': training['deterministic_training'],
        'deterministic_algorithms_enabled': training['deterministic_algorithms_enabled'],
    }
    for key, canonical_value in compatibility_fields.items():
        if key in checkpoint and checkpoint[key] != canonical_value:
            raise CheckpointValidationError(
                'Legacy compatibility field checkpoint.{} contradicts canonical metadata.'.format(
                    key
                )
            )
    return checkpoint


def save_checkpoint_atomic(path, payload):
    """Write via a temp file + os.replace so a crash mid-write can't corrupt an existing checkpoint."""
    validate_checkpoint_metadata(payload, path=path)
    path = str(path)
    tmp_path = path + '.tmp'
    try:
        torch.save(payload, tmp_path, _use_new_zipfile_serialization=False)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def checkpoint_payload(
    model, discriminator, epoch, component_seeds, args, *, global_update,
    images_presented, inference_only=False,
):
    """Return a validated native version 2 checkpoint payload."""
    metadata = _checkpoint_metadata(
        model,
        discriminator,
        epoch,
        component_seeds,
        args,
        global_update=global_update,
        images_presented=images_presented,
    )
    payload = {
        'kind': CHECKPOINT_KIND,
        'format_version': CHECKPOINT_FORMAT_VERSION,
        **metadata,
        'inference_only': bool(inference_only),
        'model': unwrap_model(model).state_dict(),
        'discriminator': unwrap_model(discriminator).state_dict(),
        'epoch': int(epoch),
        'global_update': int(global_update),
        'images_presented': int(images_presented),
        'component_seeds': dict(component_seeds) if component_seeds is not None else None,
        'component_seed_mode': _get_arg(args, 'component_seed_mode', 'legacy_shared'),
        'discriminator_128_extra_downsample': _get_arg(
            args, 'discriminator_128_extra_downsample', 'learned'
        ),
        'joint_discriminator_parameter_count': sum(
            parameter.numel() for parameter in unwrap_model(discriminator).parameters()
        ),
        'deterministic_training': bool(_get_arg(args, 'deterministic_training', False)),
        'deterministic_algorithms_enabled': bool(
            _get_arg(args, 'deterministic_algorithms_enabled', False)
        ),
        'config': dict(vars(args)),
    }
    validate_checkpoint_metadata(payload)
    return payload


def read_checkpoint(path, *, map_location='cpu'):
    """Read and validate a v2 checkpoint exactly once, without loading weights."""
    checkpoint = torch.load(path, map_location=map_location)
    return validate_checkpoint_metadata(checkpoint, path=path)


def _validate_target_metadata(checkpoint, model, discriminator):
    architecture = checkpoint['architecture']
    target_model = unwrap_model(model)
    comparisons = {
        'model_class': type(target_model).__name__,
        'image_size': getattr(target_model, 'image_size', None),
        'latent_dim': getattr(target_model, 'latent_dim', None),
        'num_factors': getattr(target_model, 'num_label', None),
        'prior': getattr(target_model, 'prior_dist', None),
    }
    for key, actual in comparisons.items():
        if architecture[key] != actual:
            raise CheckpointValidationError(
                'Target model {}={!r} does not match checkpoint {!r}.'.format(
                    key, actual, architecture[key]
                )
            )
    expected_graph = checkpoint['graph']['adjacency']
    target_prior = getattr(target_model, 'prior', None)
    target_graph = _plain_adjacency(getattr(target_prior, 'A_given', None))
    if expected_graph != target_graph:
        raise CheckpointValidationError(
            'Target model causal graph {!r} does not match checkpoint {!r}.'.format(
                target_graph, expected_graph
            )
        )
    encoder = getattr(target_model, 'encoder', None)
    decoder = getattr(target_model, 'decoder', None)
    generator = getattr(decoder, 'decoder', None)
    target_encoder_metadata = {
        'distribution': getattr(encoder, 'dist', None),
        'noise_dim': getattr(encoder, 'noise_dim', None),
    }
    for key, actual in target_encoder_metadata.items():
        expected = architecture['encoder'][key]
        if expected != actual:
            raise CheckpointValidationError(
                'Target encoder {}={!r} does not match checkpoint {!r}.'.format(
                    key, actual, expected
                )
            )
    target_decoder_metadata = {
        'distribution': getattr(decoder, 'dist', None),
        'base_channels': getattr(generator, 'conv_dim', None),
    }
    for key, actual in target_decoder_metadata.items():
        expected = architecture['decoder'][key]
        if expected != actual:
            raise CheckpointValidationError(
                'Target decoder {}={!r} does not match checkpoint {!r}.'.format(
                    key, actual, expected
                )
            )
    if discriminator is not None:
        target_discriminator = unwrap_model(discriminator)
        if architecture['discriminator_class'] != type(target_discriminator).__name__:
            raise CheckpointValidationError(
                'Target discriminator class {!r} does not match checkpoint {!r}.'.format(
                    type(target_discriminator).__name__, architecture['discriminator_class']
                )
            )
        image_discriminator = getattr(target_discriminator, 'discriminator', None)
        if image_discriminator is not None:
            expected_channels = architecture['discriminator']['base_channels']
            actual_channels = getattr(image_discriminator, 'conv_dim', None)
            if expected_channels != actual_channels:
                raise CheckpointValidationError(
                    'Target discriminator base_channels={!r} does not match checkpoint {!r}.'.format(
                        actual_channels, expected_channels
                    )
                )
            expected_image_size = architecture['image_size']
            actual_image_size = getattr(image_discriminator, 'image_size', None)
            if expected_image_size != actual_image_size:
                raise CheckpointValidationError(
                    'Target discriminator image_size={!r} does not match checkpoint {!r}.'.format(
                        actual_image_size, expected_image_size
                    )
                )
            expected = architecture['discriminator']['extra_downsample_128']
            actual = getattr(image_discriminator, 'discriminator_128_extra_downsample', None)
            if expected != actual:
                raise CheckpointValidationError(
                    'Target discriminator downsampling {!r} does not match checkpoint {!r}.'.format(
                        actual, expected
                    )
                )


def load_checkpoint_state(checkpoint, model, discriminator=None, *, allow_inference_only=False):
    """Validate metadata, then strictly load already-read checkpoint state."""
    validate_checkpoint_metadata(checkpoint)
    if checkpoint['inference_only'] and not allow_inference_only:
        raise CheckpointValidationError(
            'This converted checkpoint is inference-only and cannot be used as a training '
            'state source. Use load_checkpoint_for_inference for explicit inference.'
        )
    _validate_target_metadata(checkpoint, model, discriminator)
    unwrap_model(model).load_state_dict(checkpoint['model'], strict=True)
    if discriminator is not None:
        unwrap_model(discriminator).load_state_dict(checkpoint['discriminator'], strict=True)
    return checkpoint


def load_checkpoint(path, model, discriminator=None, *, map_location='cpu'):
    """Read a native checkpoint once and strictly load its model state."""
    checkpoint = read_checkpoint(path, map_location=map_location)
    return load_checkpoint_state(checkpoint, model, discriminator, allow_inference_only=False)


def load_checkpoint_for_inference(path, model, discriminator=None, *, map_location='cpu'):
    """Explicitly load native or converted inference-only state after v2 validation."""
    checkpoint = read_checkpoint(path, map_location=map_location)
    return load_checkpoint_state(checkpoint, model, discriminator, allow_inference_only=True)


def config_from_checkpoint(checkpoint):
    """Build an inference namespace from canonical metadata, not filename guesses.

    Dataset-location and non-architectural options come from the provenance
    config, while every model-, graph-, factor-, resize-, and domain-changing
    value is overwritten from validated v2 metadata.
    """
    validate_checkpoint_metadata(checkpoint)
    values = dict(checkpoint['config'])
    architecture = checkpoint['architecture']
    encoder = architecture['encoder']
    decoder = architecture['decoder']
    discriminator = architecture['discriminator']
    factors = list(checkpoint['factors'])
    values.update({
        'architecture_id': architecture['revision'],
        'image_size': architecture['image_size'],
        'latent_dim': architecture['latent_dim'],
        'factor_names': factors,
        'graph': checkpoint['graph']['adjacency'] or [],
        'enc_arch': encoder['architecture'],
        'enc_dist': encoder['distribution'],
        'enc_fc_size': encoder['fc_size'],
        'enc_noise_dim': encoder['noise_dim'],
        'dec_dist': decoder['distribution'],
        'g_conv_dim': decoder['base_channels'],
        'prior': architecture['prior'],
        'd_conv_dim': discriminator['base_channels'],
        'dis_fc_size': discriminator['fc_size'],
        'discriminator_128_extra_downsample': discriminator['extra_downsample_128'],
        'normalize_images': checkpoint['normalization']['normalize_real_images'],
        'resize_method': checkpoint['normalization']['resize']['method'],
        'resize_antialias': checkpoint['normalization']['resize']['antialias'],
        'component_seed_mode': checkpoint['seeds']['mode'],
    })
    return Namespace(**values)


def construct_from_checkpoint(checkpoint, *, load_discriminator=True):
    """Construct and strictly populate the architecture declared by a v2 payload."""
    config = config_from_checkpoint(checkpoint)
    num_label = len(checkpoint['factors'])
    adjacency = checkpoint['graph']['adjacency']
    A = torch.tensor(adjacency, dtype=torch.float32) if adjacency is not None else None
    component_seeds = checkpoint['seeds']['components']
    # State loading overwrites every initialized tensor. The outer fork also
    # prevents construction of converted checkpoints with unknown historical
    # seeds from consuming the caller's CPU RNG stream.
    with seeded_torch_rng(0):
        model = build_model(config, num_label, A, component_seeds)
        discriminator = (
            build_discriminator(config, component_seeds) if load_discriminator else None
        )
    load_checkpoint_state(
        checkpoint,
        model,
        discriminator if load_discriminator else None,
        allow_inference_only=True,
    )
    return model, (discriminator if load_discriminator else None), config


def load_inference_bundle(path, *, map_location='cpu', device=None, load_discriminator=False):
    """Read once, validate, construct, and load a native or converted checkpoint."""
    checkpoint = read_checkpoint(path, map_location=map_location)
    model, discriminator, config = construct_from_checkpoint(
        checkpoint, load_discriminator=load_discriminator
    )
    if device is not None:
        model = model.to(device)
        if discriminator is not None:
            discriminator = discriminator.to(device)
    model.eval()
    if discriminator is not None:
        discriminator.eval()
    return checkpoint, model, discriminator, config
