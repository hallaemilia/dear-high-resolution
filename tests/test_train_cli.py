"""CLI parsing, YAML/JSON config loading, and scientific validation."""
import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from dear_highres import train


class ArgParsingTest(unittest.TestCase):
    def test_defaults(self):
        args = train.parse_args([])
        self.assertTrue(args.normalize_images)
        self.assertEqual(args.seed_mode, 'derived')
        self.assertEqual(args.discriminator_128_extra_downsample, 'learned')

    def test_hyphenated_aliases_parse_to_expected_dest_names(self):
        args = train.parse_args([
            '--strict-native-resolution', 'true',
            '--pendulum-manifest', '/tmp/manifest.json',
            '--output-dir', '/tmp/exact-run',
            '--max-batches-per-epoch', '1',
            '--deterministic-training', 'true',
        ])
        self.assertTrue(args.strict_native_resolution)
        self.assertEqual(args.pendulum_manifest, '/tmp/manifest.json')
        self.assertEqual(args.output_dir, '/tmp/exact-run')
        self.assertEqual(args.max_batches_per_epoch, 1)
        self.assertTrue(args.deterministic_training)


class ConfigFileTest(unittest.TestCase):
    def test_config_file_supplies_defaults_that_cli_flags_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'config.json'
            config_path.write_text(json.dumps({'image_size': 96, 'batch_size': 32, 'seed': 7}))
            args = train.parse_args(['--config', str(config_path)])
            self.assertEqual(args.image_size, 96)
            self.assertEqual(args.batch_size, 32)
            self.assertEqual(args.seed, 7)

            overridden = train.parse_args(['--config', str(config_path), '--image_size', '128'])
            self.assertEqual(overridden.image_size, 128)
            self.assertEqual(overridden.batch_size, 32)

    def test_unknown_config_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'config.json'
            config_path.write_text(json.dumps({'not_a_real_flag': 1}))
            with self.assertRaisesRegex(ValueError, 'Unknown keys'):
                train.parse_args(['--config', str(config_path)])

    def test_config_cannot_bypass_parser_choices(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'config.yaml'
            config_path.write_text('prior: gaussian\nenc_dist: made-up\n')
            with self.assertRaisesRegex(ValueError, 'must be one of'):
                train.parse_args(['--config', str(config_path)])

    def test_shipped_example_configs_load_without_error(self):
        configs_dir = Path(__file__).resolve().parent.parent / 'configs'
        config_paths = sorted(configs_dir.glob('*.yaml'))
        self.assertEqual(len(config_paths), 6)
        for config_path in config_paths:
            with self.subTest(config=config_path.name):
                args = train.parse_args(['--config', str(config_path)])
                factors, graph = train.validate_scientific_config(args)
                self.assertIn(args.image_size, (64, 96, 128))
                self.assertEqual(len(graph), len(factors))

    def test_yaml_config_loads_and_cli_overrides_it(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'config.yaml'
            config_path.write_text('image_size: 96\nbatch_size: 32\nseed: 7\n')
            args = train.parse_args(['--config', str(config_path), '--image-size', '128'])
            self.assertEqual(args.image_size, 128)
            self.assertEqual(args.batch_size, 32)


class ImageDomainValidationTest(unittest.TestCase):
    def test_normalize_images_false_is_rejected(self):
        train.validate_image_domain(Namespace(normalize_images=True))
        with self.assertRaisesRegex(ValueError, 'normalize_images true'):
            train.validate_image_domain(Namespace(normalize_images=False))


class TrainingControlValidationTest(unittest.TestCase):
    def test_zero_update_or_logging_intervals_fail_before_run_creation(self):
        scientific_args = [
            '--factor-names', 'angle,light,shadow_length,shadow_position',
            '--graph', '[[0,0,1,1],[0,0,1,1],[0,0,0,0],[0,0,0,0]]',
        ]
        for flag in ('--d_steps_per_iter', '--g_steps_per_iter', '--print_every'):
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(ValueError, 'must be positive'):
                    train.main([*scientific_args, flag, '0'])


class ScientificConfigValidationTest(unittest.TestCase):
    @staticmethod
    def _args(**overrides):
        values = dict(
            dataset='pendulum', image_size=64, normalize_images=True,
            resize_method='bilinear', resize_antialias=True,
            dec_dist='implicit', prior='linscm', latent_dim=6, sup_type='l2',
            architecture_id='dear-highres-sagan-v2',
            factor_names=['angle', 'light', 'shadow_length', 'shadow_position'],
            graph=[[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
        )
        values.update(overrides)
        return Namespace(**values)

    def test_requires_explicit_ordered_factors_and_graph(self):
        with self.assertRaisesRegex(ValueError, 'factor_names'):
            train.validate_scientific_config(self._args(factor_names=None))
        with self.assertRaisesRegex(ValueError, 'explicit graph'):
            train.validate_scientific_config(self._args(graph=None))

    def test_rejects_cycles_and_unadvertised_resolutions(self):
        cyclic = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        with self.assertRaisesRegex(ValueError, 'acyclic'):
            train.validate_scientific_config(self._args(graph=cyclic))
        with self.assertRaisesRegex(ValueError, 'one of'):
            train.validate_scientific_config(self._args(image_size=256))

    def test_rejects_decoder_samples_that_can_leave_tanh_domain(self):
        with self.assertRaisesRegex(ValueError, 'gaussian decoder'):
            train.validate_scientific_config(self._args(dec_dist='gaussian'))

    def test_rejects_wrong_architecture_and_satellite_l2(self):
        with self.assertRaisesRegex(ValueError, 'architecture_id'):
            train.validate_scientific_config(self._args(architecture_id='old'))
        with self.assertRaisesRegex(ValueError, 'sup_type=ce'):
            train.validate_scientific_config(self._args(
                dataset='satellite', sup_type='l2', latent_dim=3,
                factor_names=['buildings', 'roads', 'cars'],
                graph=[[0, 1, 1], [0, 0, 1], [0, 0, 0]],
            ))


class HelpTest(unittest.TestCase):
    def test_module_help_runs_and_exits_zero(self):
        result = subprocess.run(
            [sys.executable, '-m', 'dear_highres.train', '--help'],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--config', result.stdout)


if __name__ == '__main__':
    unittest.main()
