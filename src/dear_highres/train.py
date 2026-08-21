"""DEAR training entry point, derived from and substantially modifying upstream.

    python -m dear_highres.train --config configs/pendulum_64.yaml

CLI flags override values loaded from `--config`. See docs/reproducibility.md
for seed derivation and docs/checkpoints.md for the checkpoint format.
See ``UPSTREAM.md`` for pinned xwshen51/DEAR source lineage.
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn, optim

from . import checkpoint as ckpt
from . import configuration
from . import datasets
from . import logging_utils
from . import seeds as seed_lib
from .evaluate import run_periodic_evaluation
from .image_domain import assert_model_domain


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('1', 'true', 'yes', 'y', 'on'):
        return True
    if value in ('0', 'false', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError('boolean value expected')


def build_argparser():
    parser = argparse.ArgumentParser(description='Disentangled Generative Causal Representation (DEAR)')

    parser.add_argument('--config', type=str, default='',
                        help='JSON/YAML file of argument defaults; explicit CLI flags override its values')

    # Data settings
    parser.add_argument('--image-size', '--image_size', dest='image_size', type=int, default=64)
    parser.add_argument('--dataset', type=str, default='pendulum', choices=['pendulum', 'satellite'])
    parser.add_argument('--data_dir', type=str, default='', help='data directory')
    parser.add_argument('--label_file', type=str, default='labels.csv', help='label CSV for satellite datasets')
    parser.add_argument('--satellite_split', type=str, default='train',
                        help='satellite split to select when labels.csv contains a split column')
    parser.add_argument('--satellite_fully_labelled_only', type=str2bool, default=False,
                        help='drop satellite rows containing -1 labels instead of retaining semi-supervised rows')
    parser.add_argument('--satellite_require_exact_resolution', type=str2bool, default=False,
                        help='reject satellite images whose native dimensions differ from image_size')
    parser.add_argument('--satellite_expected_row_count', type=int, default=0,
                        help='expected satellite rows after split and label filtering; 0 disables the check')
    parser.add_argument('--satellite_expected_label_sha256', type=str, default='',
                        help='expected SHA-256 for the selected satellite label file')
    parser.add_argument('--normalize_images', type=str2bool, default=True,
                        help='required: normalize real images to the tanh generator domain [-1,1]')
    parser.add_argument('--resize-method', '--resize_method', dest='resize_method',
                        choices=['bilinear'], default='bilinear',
                        help='public preprocessing contract; only explicit RGB bilinear resize is supported')
    parser.add_argument('--resize-antialias', '--resize_antialias', dest='resize_antialias',
                        type=str2bool, default=True,
                        help='recorded preprocessing contract (Pillow bilinear downsizing is antialiased)')
    parser.add_argument('--strict-native-resolution', '--strict_native_resolution',
                        dest='strict_native_resolution', type=str2bool, default=False,
                        help='reject Pendulum PNGs whose native dimensions differ from image_size')
    parser.add_argument('--pendulum-manifest', '--pendulum_manifest',
                        dest='pendulum_manifest', type=str, default='',
                        help='frozen Pendulum factorial dataset manifest')
    parser.add_argument(
        '--pendulum-normalization-manifest', '--pendulum_normalization_manifest',
        dest='pendulum_normalization_manifest', type=str, default='',
        help='Pendulum manifest that supplies label means and standard deviations; '
             'defaults to pendulum_manifest',
    )

    # Training settings
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    parser.add_argument('--lr_g', type=float, default=5e-5)
    parser.add_argument('--lr_e', type=float, default=5e-5)
    parser.add_argument('--lr_d', type=float, default=1e-4)
    parser.add_argument('--lr_p', type=float, default=5e-5, help='lr of SCM prior network')
    parser.add_argument('--lr_a', type=float, default=1e-3, help='lr of adjacency matrix')
    parser.add_argument('--beta1', type=float, default=0.0)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--d_steps_per_iter', type=int, default=1, help='how many D updates per iteration')
    parser.add_argument('--g_steps_per_iter', type=int, default=1, help='how many G updates per iteration')
    parser.add_argument('--n_epochs', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=51, help='user-facing training seed (see --seed-mode)')
    parser.add_argument('--seed-mode', '--seed_mode', dest='seed_mode',
                        choices=('derived', 'explicit_separate'), default='derived',
                        help='derived: independent component seeds from --seed (default); '
                             'explicit_separate: every --<component>-seed flag is required')
    parser.add_argument('--encoder-seed', '--encoder_seed', dest='encoder_seed', type=int,
                        help='only used with --seed-mode explicit_separate')
    parser.add_argument('--decoder-seed', '--decoder_seed', dest='decoder_seed', type=int)
    parser.add_argument('--scm-seed', '--scm_seed', dest='scm_seed', type=int)
    parser.add_argument('--discriminator-seed', '--discriminator_seed',
                        dest='discriminator_seed', type=int)
    parser.add_argument('--data-order-seed', '--data_order_seed', dest='data_order_seed', type=int)
    parser.add_argument('--training-noise-seed', '--training_noise_seed',
                        dest='training_noise_seed', type=int)
    parser.add_argument('--deterministic-training', '--deterministic_training',
                        dest='deterministic_training', type=str2bool, default=False,
                        help='request deterministic Torch and cuDNN operations')
    parser.add_argument('--max-batches-per-epoch', '--max_batches_per_epoch',
                        dest='max_batches_per_epoch', type=int, default=0,
                        help='cap batches per epoch, e.g. for smoke runs; 0 disables the cap')

    # Model settings
    parser.add_argument('--latent_dim', type=int, default=64)
    parser.add_argument('--sup_coef', type=float, default=1, help='coefficient of the supervised regularizer')
    parser.add_argument('--sup_prop', type=float, default=1, help='proportion of supervised labels')
    parser.add_argument('--sup_type', type=str, default='ce', choices=['ce', 'l2'])
    parser.add_argument('--factor-names', '--factor_names', dest='factor_names', default=None,
                        help='ordered comma-separated factors; configs may use a YAML/JSON list')
    parser.add_argument('--graph', default=None,
                        help='explicit row-source/column-child 0/1 DAG matrix as JSON; configs may use a matrix')
    parser.add_argument('--architecture-id', '--architecture_id', dest='architecture_id',
                        default=configuration.ARCHITECTURE_ID)

    # Prior settings
    parser.add_argument('--prior', type=str, default='linscm', choices=['linscm', 'nlrscm'],
                        help='latent prior p_z')

    # Encoder settings
    parser.add_argument('--enc_arch', type=str, default='resnet', choices=['resnet', 'resnet18'],
                        help='encoder architecture')
    parser.add_argument('--enc_dist', type=str, default='gaussian', choices=['deterministic', 'gaussian', 'implicit'],
                        help='encoder distribution')
    parser.add_argument('--enc_fc_size', type=int, default=1024, help='number of nodes in fc layer of resnet')
    parser.add_argument('--enc_noise_dim', type=int, default=128)
    # Generator settings (always SAGAN; see bgm.BigDecoder)
    parser.add_argument('--dec_dist', type=str, default='implicit', choices=['deterministic', 'implicit'],
                        help='generator distribution')
    parser.add_argument('--g_conv_dim', type=int, default=32, help='base number of channels in encoder and generator')
    # Discriminator settings
    parser.add_argument('--dis_fc_size', type=int, default=512, help='number of nodes in fc layer of joint discriminator')
    parser.add_argument('--d_conv_dim', type=int, default=32, help='base number of channels in discriminator')
    parser.add_argument(
        '--discriminator-128-extra-downsample', '--discriminator_128_extra_downsample',
        dest='discriminator_128_extra_downsample',
        choices=('learned', 'avgpool'),
        default='learned',
        help='128 px implementation of the final 8x8 to 4x4 discriminator reduction',
    )

    # Output and save
    parser.add_argument('--print_every', type=int, default=500)
    parser.add_argument('--sample_every_epoch', type=int, default=1,
                        help='save diagnostic images every N epochs; 0 disables them')
    parser.add_argument('--save_model_every', type=int, default=5)
    parser.add_argument('--keep_periodic_checkpoints', type=str2bool, default=True,
                        help='retain periodic checkpoints; the terminal checkpoint is always saved')
    parser.add_argument('--save_name', type=str, default='')
    parser.add_argument('--output-dir', '--output_dir', dest='output_dir', type=str, default='',
                        help='exact output directory; the run fails if it already exists')
    parser.add_argument('--save_n_samples', type=int, default=64)
    parser.add_argument('--save_n_recons', type=int, default=32)
    parser.add_argument('--nrow', type=int, default=8)
    parser.add_argument('--matrix_threshold', type=float, default=0.3,
                        help='absolute-value threshold used only for learned-matrix analysis artifacts')

    return parser


def parse_args(argv=None):
    parser = build_argparser()
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument('--config', default='')
    pre_args, _ = pre_parser.parse_known_args(argv)
    if pre_args.config:
        config_values = configuration.load_config(pre_args.config)
        valid_dests = {action.dest for action in parser._actions}
        unknown = sorted(set(config_values) - valid_dests)
        if unknown:
            raise ValueError('Unknown keys in {}: {}'.format(pre_args.config, unknown))
        parser.set_defaults(**config_values)
    args = parser.parse_args(argv)
    for action in parser._actions:
        if action.choices is None:
            continue
        value = getattr(args, action.dest, None)
        if value not in action.choices:
            raise ValueError(
                '{} must be one of {}; got {!r}'.format(
                    action.dest, tuple(action.choices), value
                )
            )
    return args


def validate_image_domain(args):
    if args.normalize_images is not True:
        raise ValueError(
            'DEAR training requires --normalize_images true because the '
            'tanh generator emits images in [-1,1].'
        )


def validate_scientific_config(args):
    """Resolve the explicit dataset/factor/graph contract used by all workflows."""
    return configuration.resolve_scientific_config(args)


def resolve_pendulum_manifests(args):
    data_manifest = getattr(args, 'pendulum_manifest', '')
    normalization_manifest = getattr(args, 'pendulum_normalization_manifest', '')
    if (data_manifest or normalization_manifest) and 'pendulum' not in args.dataset:
        raise ValueError('Pendulum manifests are only valid for the Pendulum dataset')
    if data_manifest:
        data_manifest = str(Path(data_manifest).expanduser().resolve())
    if normalization_manifest:
        normalization_manifest = str(Path(normalization_manifest).expanduser().resolve())
    elif data_manifest:
        normalization_manifest = data_manifest
    args.pendulum_manifest = data_manifest
    args.pendulum_normalization_manifest = normalization_manifest


def configure_deterministic_training(args):
    import os
    enabled = bool(getattr(args, 'deterministic_training', False))
    if enabled:
        uses_cuda = args.device in ('auto', 'cuda') and torch.cuda.is_available()
        workspace_config = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
        if uses_cuda and workspace_config not in (':16:8', ':4096:8'):
            raise ValueError(
                '--deterministic-training on CUDA requires '
                'CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 before Python starts'
            )
        if not hasattr(torch, 'use_deterministic_algorithms'):
            raise RuntimeError('--deterministic-training requires a newer Torch build')
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, 'cudnn'):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    are_enabled = getattr(torch, 'are_deterministic_algorithms_enabled', None)
    args.deterministic_algorithms_enabled = bool(are_enabled()) if are_enabled else False
    args.cudnn_deterministic = bool(getattr(torch.backends.cudnn, 'deterministic', False))
    args.cudnn_benchmark = bool(getattr(torch.backends.cudnn, 'benchmark', False))


def seed_training_randomness(seed, fold_numpy_seed=False):
    import random
    import numpy as np
    seed = int(seed)
    random.seed(seed)
    numpy_seed = [seed % (2 ** 32), seed // (2 ** 32)] if fold_numpy_seed else seed
    np.random.seed(numpy_seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        if fold_numpy_seed:
            torch.cuda.manual_seed_all(seed)
        else:
            torch.cuda.manual_seed(seed)


def seed_runtime_operation(args, global_update, phase, repetition=0):
    """Reset one stochastic operation independently of resolution-sized draws."""
    if getattr(args, 'component_seed_mode', 'legacy_shared') == 'legacy_shared':
        return None
    seed = seed_lib.derive_runtime_seed(
        args.training_noise_seed, int(global_update), phase, int(repetition)
    )
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    mps = getattr(torch, 'mps', None)
    if mps is not None and hasattr(mps, 'manual_seed'):
        try:
            mps.manual_seed(seed)
        except RuntimeError:
            pass
    return seed


def make_fixed_diagnostic_inputs(args, run_device):
    if args.sample_every_epoch == 0:
        return None, None
    fixed_noise = torch.randn(args.save_n_samples, args.latent_dim, device=run_device)
    fixed_zeros = torch.zeros(1, args.latent_dim, device=run_device)
    return fixed_noise, fixed_zeros


def build_optimizers(model, discriminator, args):
    """Build the trainer-owned optimizers for the public SCM model stack."""
    encoder_optimizer = optim.Adam(
        model.encoder.parameters(), lr=args.lr_e, betas=(args.beta1, args.beta2)
    )
    decoder_optimizer = optim.Adam(
        model.decoder.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2)
    )
    prior_parameters = list(model.prior.parameters())
    a_optimizer = optim.Adam(prior_parameters[0:1], lr=args.lr_a)
    prior_optimizer = optim.Adam(
        prior_parameters[1:], lr=args.lr_p, betas=(args.beta1, args.beta2)
    )
    discriminator_optimizer = optim.Adam(
        discriminator.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2)
    )
    return (
        encoder_optimizer,
        decoder_optimizer,
        discriminator_optimizer,
        prior_optimizer,
        a_optimizer,
    )


def resolve_device(name):
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA but torch.cuda.is_available() is false.')
    return device


def build_save_dir(args, run_name):
    if args.output_dir:
        return str(Path(args.output_dir).expanduser())
    return './runs/{}/{}'.format(args.dataset, run_name)


def effective_batches_per_epoch(train_loader, max_batches_per_epoch):
    available = len(train_loader)
    limit = int(max_batches_per_epoch)
    return min(available, limit) if limit > 0 else available


def get_scale():
    """Min/max of the raw Pendulum training labels, for --sup_type ce normalization."""
    return torch.tensor([datasets.PENDULUM_FACTOR_MIN, datasets.PENDULUM_FACTOR_MAX])


def get_stats(args):
    """Mean/std of the raw Pendulum training labels, for --sup_type l2 normalization."""
    if getattr(args, 'pendulum_normalization_manifest', ''):
        means = getattr(args, 'pendulum_l2_means', ())
        stds = getattr(args, 'pendulum_l2_stds', ())
        if len(means) != 4 or len(stds) != 4:
            raise RuntimeError('Pendulum L2 statistics were not loaded from the normalization manifest')
        return torch.tensor(means, dtype=torch.float32), torch.tensor(stds, dtype=torch.float32)
    mm = torch.tensor(datasets.PENDULUM_L2_MEAN)
    ss = torch.tensor(datasets.PENDULUM_L2_STD)
    return mm, ss


class TrainingCounters:
    """Mutable run-wide counters threaded through the epoch loop."""

    def __init__(self):
        self.global_update = 0
        self.images_presented = 0


def main(argv=None):
    args = parse_args(argv)
    validate_image_domain(args)
    factor_names, graph = validate_scientific_config(args)

    component_seeds = seed_lib.resolve_component_seeds(args)
    resolve_pendulum_manifests(args)
    configure_deterministic_training(args)

    if args.max_batches_per_epoch < 0:
        raise ValueError('--max-batches-per-epoch must be non-negative')
    if args.sample_every_epoch < 0:
        raise ValueError('--sample_every_epoch must be non-negative')
    if args.d_steps_per_iter <= 0:
        raise ValueError('--d_steps_per_iter must be positive')
    if args.g_steps_per_iter <= 0:
        raise ValueError('--g_steps_per_iter must be positive')
    if args.print_every <= 0:
        raise ValueError('--print_every must be positive')
    if args.save_model_every <= 0:
        raise ValueError('--save_model_every must be positive')
    if (
        'pendulum' in args.dataset
        and args.sup_type == 'l2'
        and args.strict_native_resolution
        and not args.pendulum_manifest
    ):
        raise ValueError(
            'Strict native Pendulum L2 training requires --pendulum-manifest; '
            'legacy hard-coded label statistics are not allowed in formal mode.'
        )
    args.pendulum_l2_means = []
    args.pendulum_l2_stds = []
    if (
        'pendulum' in args.dataset
        and args.sup_type == 'l2'
        and args.pendulum_normalization_manifest
    ):
        means, stds = datasets.load_pendulum_l2_stats(args.pendulum_normalization_manifest)
        args.pendulum_l2_means = means.tolist()
        args.pendulum_l2_stds = stds.tolist()

    label_idx = list(range(len(factor_names)))
    num_label = len(label_idx)

    if args.save_name:
        run_name = args.save_name
    else:
        run_name = '{}_dear_{}_sup{}_res{}'.format(
            args.dataset, args.prior, str(args.sup_type), args.image_size
        )
    if 'res{}'.format(args.image_size) not in run_name:
        run_name = '{}_res{}'.format(run_name, args.image_size)

    save_dir = build_save_dir(args, run_name)
    save_path = ckpt.prepare_output_dir(save_dir)
    save_dir = str(save_path) + '/'

    device = resolve_device(args.device)
    celoss = nn.BCEWithLogitsLoss()

    training_seed = (
        component_seeds['training_noise_seed'] if component_seeds is not None else args.seed
    )
    seed_training_randomness(training_seed, fold_numpy_seed=component_seeds is not None)

    train_loader, _test_loader = datasets.make_dataloader(args)
    if component_seeds is not None:
        # Dataset setup must not move the explicit training-noise stream.
        seed_training_randomness(training_seed, fold_numpy_seed=True)

    logging_utils.write_run_metadata(save_dir, args, device=device)
    log_file_path = Path(save_dir) / 'log.txt'
    log_file = log_file_path.open('wt')

    A = configuration.graph_tensor(graph) if 'scm' in args.prior else None

    print('Build models...')
    model, discriminator = ckpt.build_model_and_discriminator(args, num_label, A, component_seeds)
    encoder_optimizer, decoder_optimizer, d_optimizer, prior_optimizer, a_optimizer = (
        build_optimizers(model, discriminator, args)
    )

    model = model.to(device)
    discriminator = discriminator.to(device)
    if device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        discriminator = nn.DataParallel(discriminator)
    logging_utils.export_learned_matrices(
        model, save_dir, 0, factor_names, graph, args.matrix_threshold, reason='initial'
    )

    fixed_noise, fixed_zeros = make_fixed_diagnostic_inputs(args, device)
    if component_seeds is not None:
        # Start the explicit training stream after all setup and diagnostic fixtures.
        seed_training_randomness(training_seed, fold_numpy_seed=True)

    counters = TrainingCounters()
    progress_csv_path = Path(save_dir) / 'training_progress.csv'
    epoch_csv_path = Path(save_dir) / 'epoch_summary.csv'
    run_start_time = time.perf_counter()
    print('Start training...')
    for epoch in range(1, args.n_epochs + 1):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = time.perf_counter()
        train_stats = train_one_epoch(
            epoch, model, discriminator, encoder_optimizer, decoder_optimizer, d_optimizer,
            train_loader, label_idx, args, device, celoss, counters, save_dir, log_file,
            progress_csv_path, prior_optimizer, a_optimizer, fixed_noise, fixed_zeros,
        )
        epoch_sec = time.perf_counter() - epoch_start
        if args.keep_periodic_checkpoints and epoch % args.save_model_every == 0:
            ckpt.save_checkpoint_atomic(
                save_dir + 'model' + str(epoch) + '.sav',
                ckpt.checkpoint_payload(
                    model, discriminator, epoch, component_seeds, args,
                    global_update=counters.global_update, images_presented=counters.images_presented,
                ),
            )
            logging_utils.export_learned_matrices(
                model, save_dir, epoch, factor_names, graph, args.matrix_threshold,
                reason='checkpoint'
            )
        epoch_row = {
            'epoch': epoch,
            'epoch_sec': epoch_sec,
            'epoch_min': epoch_sec / 60.0,
            'total_elapsed_sec': time.perf_counter() - run_start_time,
            'num_batches': train_stats.get('num_batches', 0),
            'nan_batches': train_stats.get('nan_batches', 0),
            'instability_detected': bool(train_stats.get('nan_batches', 0)),
            'global_update': counters.global_update,
            'images_presented': counters.images_presented,
            **logging_utils.gpu_memory_stats(device),
        }
        logging_utils.append_csv_row(epoch_csv_path, [
            'epoch', 'epoch_sec', 'epoch_min', 'total_elapsed_sec', 'num_batches',
            'nan_batches', 'instability_detected', 'global_update', 'images_presented',
            'gpu_memory_allocated_mb', 'gpu_memory_reserved_mb', 'gpu_memory_max_allocated_mb',
        ], epoch_row)

    final_epoch = args.n_epochs
    ckpt.save_checkpoint_atomic(
        save_dir + 'model' + str(final_epoch) + '.sav',
        ckpt.checkpoint_payload(
            model, discriminator, final_epoch, component_seeds, args,
            global_update=counters.global_update, images_presented=counters.images_presented,
        ),
    )
    if not args.keep_periodic_checkpoints or final_epoch % args.save_model_every != 0:
        logging_utils.export_learned_matrices(
            model, save_dir, final_epoch, factor_names, graph, args.matrix_threshold,
            reason='final'
        )
    log_file.close()


def train_one_epoch(
    epoch, model, discriminator, encoder_optimizer, decoder_optimizer, d_optimizer,
    train_loader, label_idx, args, device, celoss, counters, save_dir, log_file,
    progress_csv_path, prior_optimizer, a_optimizer, fixed_noise, fixed_zeros,
):
    model.train()
    discriminator.train()
    stats = {'num_batches': 0, 'nan_batches': 0}
    num_batches = effective_batches_per_epoch(train_loader, args.max_batches_per_epoch)
    if num_batches <= 0:
        raise RuntimeError('Training loader has no complete batches')

    for batch_idx, (x, label) in enumerate(train_loader):
        if batch_idx >= num_batches:
            break
        batch_start = time.perf_counter()
        x = x.to(device)
        if batch_idx == 0:
            assert_model_domain(x, name='real images')
        sup_flag = (label[:, label_idx] != -1).all(dim=1)
        if sup_flag.sum() > 0:
            label = label[sup_flag, :][:, label_idx].float()
        if 'pendulum' in args.dataset:
            if args.sup_type == 'ce':
                scale = get_scale()
                label = (label - scale[0]) / (scale[1] - scale[0])
            else:
                mm, ss = get_stats(args)
                label = (label - mm) / ss
        num_labels = len(label_idx)
        label = label.to(device)

        # ================== TRAIN DISCRIMINATOR ================== #
        for d_step in range(args.d_steps_per_iter):
            discriminator.zero_grad()

            seed_runtime_operation(args, counters.global_update, 'discriminator', d_step)

            z = torch.randn(x.size(0), args.latent_dim, device=x.device)

            if 'scm' in args.prior:
                z_fake, x_fake, z, _ = model(x, z)
            else:
                z_fake, x_fake, _ = model(x, z)
            if batch_idx == 0 and d_step == 0:
                assert_model_domain(x_fake, name='generated images')

            encoder_score = discriminator(x, z_fake.detach())
            decoder_score = discriminator(x_fake.detach(), z.detach())
            del z_fake
            del x_fake

            loss_d = F.softplus(decoder_score).mean() + F.softplus(-encoder_score).mean()

            loss_d.backward()
            d_optimizer.step()

        for g_step in range(args.g_steps_per_iter):
            seed_runtime_operation(args, counters.global_update, 'generator', g_step)
            z = torch.randn(x.size(0), args.latent_dim, device=x.device)
            if 'scm' in args.prior:
                z_fake, x_fake, z, z_fake_mean = model(x, z)
            else:
                z_fake, x_fake, z_fake_mean = model(x, z)

            # ================== TRAIN ENCODER ================== #
            model.zero_grad()
            encoder_score = discriminator(x, z_fake)
            loss_encoder = encoder_score.mean()

            if sup_flag.sum() > 0:
                label_z = z_fake_mean[sup_flag, :num_labels]
                if 'pendulum' in args.dataset:
                    if args.sup_type == 'ce':
                        sup_loss = celoss(label_z, label)
                    else:
                        sup_loss = nn.MSELoss()(label_z, label)
                else:
                    sup_loss = celoss(label_z, label)
            else:
                sup_loss = torch.zeros([1], device=device)
            loss_encoder = loss_encoder + sup_loss * args.sup_coef

            loss_encoder.backward()
            encoder_optimizer.step()
            if 'scm' in args.prior:
                prior_optimizer.step()

            # ================== TRAIN GENERATOR ================== #
            model.zero_grad()

            decoder_score = discriminator(x_fake, z)
            # Clip the importance-sampling ratio for stabilization.
            r_decoder = torch.exp(decoder_score.detach())
            s_decoder = r_decoder.clamp(0.5, 2)
            loss_decoder = -(s_decoder * decoder_score).mean()

            loss_decoder.backward()
            decoder_optimizer.step()
            if 'scm' in args.prior:
                ckpt.unwrap_model(model).prior.set_zero_grad()
                a_optimizer.step()
                prior_optimizer.step()

        stats['num_batches'] += 1
        counters.global_update += 1
        counters.images_presented += int(x.size(0))
        losses = [loss_d, loss_encoder, loss_decoder, sup_loss]
        has_nan = any(not torch.isfinite(loss.detach()).all().item() for loss in losses)
        stats['nan_batches'] += int(has_nan)

        should_log = batch_idx == 0 or (batch_idx + 1) % args.print_every == 0 or batch_idx == num_batches - 1
        if should_log:
            objective_sum = loss_d.detach() + loss_encoder.detach() + loss_decoder.detach()
            log = ('Train Epoch: {} ({:.0f}%)\tD loss: {:.4f}, Encoder loss: {:.4f}, Decoder loss: {:.4f}, '
                   'Sup loss: {:.4f}, E_score: {:.4f}, D score: {:.4f}'.format(
                epoch, 100. * (batch_idx + 1) / num_batches,
                loss_d.item(), loss_encoder.item(), loss_decoder.item(), sup_loss.item(),
                encoder_score.mean().item(), decoder_score.mean().item()))
            print(log)
            log_file.write(log + '\n')
            log_file.flush()
            progress_row = {
                'epoch': epoch,
                'batch_idx': batch_idx,
                'step_in_epoch': batch_idx + 1,
                'num_batches': num_batches,
                'progress_pct': 100.0 * (batch_idx + 1) / num_batches,
                'global_update': counters.global_update,
                'images_presented': counters.images_presented,
                'd_loss': loss_d.item(),
                'encoder_loss': loss_encoder.item(),
                'decoder_loss': loss_decoder.item(),
                'supervised_loss': sup_loss.item(),
                'objective_sum': objective_sum.item(),
                'e_score': encoder_score.mean().item(),
                'd_score': decoder_score.mean().item(),
                'batch_sec': time.perf_counter() - batch_start,
                'nan_detected': has_nan,
                **logging_utils.gpu_memory_stats(device),
            }
            model_for_matrix = ckpt.unwrap_model(model)
            if 'scm' in args.prior and hasattr(model_for_matrix, 'prior') and hasattr(model_for_matrix.prior, 'A'):
                matrix = model_for_matrix.prior.A.detach()
                progress_row['matrix_l1'] = matrix.abs().sum().item()
                progress_row['matrix_l2'] = torch.sqrt((matrix * matrix).sum()).item()
            else:
                progress_row['matrix_l1'] = ''
                progress_row['matrix_l2'] = ''
            logging_utils.append_csv_row(progress_csv_path, [
                'epoch', 'batch_idx', 'step_in_epoch', 'num_batches', 'progress_pct',
                'global_update', 'images_presented',
                'd_loss', 'encoder_loss', 'decoder_loss', 'supervised_loss',
                'objective_sum', 'e_score', 'd_score', 'batch_sec',
                'nan_detected', 'gpu_memory_allocated_mb', 'gpu_memory_reserved_mb',
                'gpu_memory_max_allocated_mb', 'matrix_l1', 'matrix_l2',
            ], progress_row)

        if (
            args.sample_every_epoch > 0
            and (epoch == 1 or epoch % args.sample_every_epoch == 0)
            and batch_idx == num_batches - 1
        ):
            run_periodic_evaluation(
                epoch, batch_idx + 1, model, x[:args.save_n_recons], save_dir,
                fixed_noise=fixed_noise, fixed_zeros=fixed_zeros, nrow=args.nrow, device=device,
                seed=seed_lib.derive_runtime_seed(
                    args.training_noise_seed
                    if getattr(args, 'training_noise_seed', None) is not None
                    else args.seed,
                    epoch,
                    'diagnostics',
                ),
            )
    return stats


if __name__ == '__main__':
    main()
