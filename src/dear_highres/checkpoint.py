"""Checkpoint construction, strict loading, and output-directory lifecycle.

Every run saves the exact hyperparameters needed to reconstruct its model
(`checkpoint_payload`'s `config` field), and loading always uses strict
`state_dict` matching so a checkpoint that no longer matches the current
model definition fails loudly instead of silently dropping parameters.
"""
import os
from pathlib import Path

import torch
from torch import optim

from .bgm import BGM, BigJointDiscriminator
from .seeds import seeded_torch_rng


def prepare_output_dir(path, *, resume):
    """Create the run's output directory.

    Fails if the directory already exists, unless `resume` is set (the
    caller explicitly asked to continue an existing run).
    """
    output_path = Path(path).expanduser().resolve()
    if resume:
        output_path.mkdir(parents=True, exist_ok=True)
        return output_path
    try:
        output_path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            'Refusing to overwrite existing output directory: {}. '
            'Pass --resume <checkpoint path> to continue a run there.'.format(output_path)
        ) from exc
    return output_path


def resolve_labels(args):
    """Return (label_idx, num_label) for the configured dataset."""
    if 'pendulum' in args.dataset:
        label_idx = list(range(4))
    elif args.dataset in ('satellite', 'xview', 'xView_1'):
        label_idx = [
            index for index, name in enumerate(args.satellite_attrs.split(','))
            if name.strip()
        ]
    elif args.labels == 'smile':
        label_idx = [31, 20, 19, 21, 23, 13]
    elif args.labels == 'age':
        label_idx = [39, 20, 28, 18, 13, 3]
    else:
        raise NotImplementedError('Not supported structure.')
    return label_idx, len(label_idx)


def default_adjacency(labels, num_label):
    """Structural adjacency for the SCM prior, and its ground-truth export.

    Only meaningful for the label sets this repository trains and tests
    (Pendulum `pend`, satellite `bcr`); `smile`/`age` are inherited from
    upstream DEAR's CelebA support (experimental here, see README). Returns
    `None` (unconstrained prior) for anything else.
    """
    A = torch.zeros((num_label, num_label))
    if labels == 'smile':
        A[0, 2:6] = 1
        A[1, 4] = 1
    elif labels == 'age':
        A[0, 2:6] = 1
        A[1, 2:4] = 1
    elif labels == 'pend':
        A[0, 2:4] = 1
        A[1, 2:4] = 1
    elif labels == 'bcr':
        A[0, 1:3] = 1
        A[1, 2] = 1
    else:
        return None
    return A


def factor_names_for_labels(labels, num_label):
    """Human-readable factor names for matrix exports (see logging_utils.py)."""
    if labels == 'pend' and num_label == 4:
        return PENDULUM_MATRIX_NAMES
    if labels == 'bcr' and num_label == 3:
        return SATELLITE_MATRIX_NAMES
    return ['factor_{}'.format(i) for i in range(num_label)]


PENDULUM_MATRIX_NAMES = ['angle', 'light', 'shadow_length', 'shadow_position']
SATELLITE_MATRIX_NAMES = ['buildings', 'roads', 'cars']


def build_model_and_discriminator(args, num_label, A, component_seeds):
    """Construct BGM + BigJointDiscriminator with explicit, checkpointed seeds."""
    model = BGM(
        args.latent_dim, args.g_conv_dim, args.image_size,
        args.enc_dist, args.enc_arch, args.enc_fc_size, args.enc_noise_dim, args.dec_dist,
        args.prior, num_label, A,
        encoder_seed=(component_seeds or {}).get('encoder_seed'),
        decoder_seed=(component_seeds or {}).get('decoder_seed'),
        scm_seed=(component_seeds or {}).get('scm_seed'),
    )
    with seeded_torch_rng((component_seeds or {}).get('discriminator_seed')):
        discriminator = BigJointDiscriminator(
            args.latent_dim, args.d_conv_dim, args.image_size, args.dis_fc_size,
            discriminator_128_extra_downsample=args.discriminator_128_extra_downsample,
        )
    return model, discriminator


def build_optimizers(model, discriminator, args):
    if 'scm' in args.prior:
        enc_param = model.encoder.parameters()
        dec_param = list(model.decoder.parameters())
        prior_param = list(model.prior.parameters())
        a_optimizer = optim.Adam(prior_param[0:1], lr=args.lr_a)
        prior_optimizer = optim.Adam(prior_param[1:], lr=args.lr_p, betas=(args.beta1, args.beta2))
    else:
        enc_param = model.encoder.parameters()
        dec_param = model.decoder.parameters()
        a_optimizer = None
        prior_optimizer = None
    encoder_optimizer = optim.Adam(enc_param, lr=args.lr_e, betas=(args.beta1, args.beta2))
    decoder_optimizer = optim.Adam(dec_param, lr=args.lr_g, betas=(args.beta1, args.beta2))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))
    return encoder_optimizer, decoder_optimizer, d_optimizer, prior_optimizer, a_optimizer


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def save_checkpoint_atomic(path, payload):
    """Write via a temp file + os.replace so a crash mid-write can't corrupt an existing checkpoint."""
    path = str(path)
    tmp_path = path + '.tmp'
    try:
        torch.save(payload, tmp_path, _use_new_zipfile_serialization=False)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def checkpoint_payload(model, discriminator, epoch, component_seeds, args, *, global_update, images_presented):
    return {
        'model': unwrap_model(model).state_dict(),
        'discriminator': unwrap_model(discriminator).state_dict(),
        'epoch': int(epoch),
        'global_update': global_update,
        'images_presented': images_presented,
        'component_seeds': component_seeds,
        'component_seed_mode': args.component_seed_mode,
        'discriminator_128_extra_downsample': args.discriminator_128_extra_downsample,
        'joint_discriminator_parameter_count': sum(
            parameter.numel() for parameter in unwrap_model(discriminator).parameters()
        ),
        'deterministic_training': bool(args.deterministic_training),
        'deterministic_algorithms_enabled': bool(args.deterministic_algorithms_enabled),
        'config': vars(args),
    }


def load_checkpoint(path, model, discriminator, *, map_location='cpu'):
    """Load a checkpoint with strict state-dict matching (no silent partial loads)."""
    checkpoint = torch.load(path, map_location=map_location)
    unwrap_model(model).load_state_dict(checkpoint['model'], strict=True)
    unwrap_model(discriminator).load_state_dict(checkpoint['discriminator'], strict=True)
    return checkpoint
