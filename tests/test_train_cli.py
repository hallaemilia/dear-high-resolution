"""CLI parsing, JSON config loading, and configuration validation."""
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


class JsonConfigTest(unittest.TestCase):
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

    def test_shipped_example_configs_load_without_error(self):
        configs_dir = Path(__file__).resolve().parent.parent / 'configs'
        for config_path in sorted(configs_dir.glob('*.json')):
            with self.subTest(config=config_path.name):
                args = train.parse_args(['--config', str(config_path)])
                self.assertEqual(args.image_size in (64, 96, 128), True)


class ImageDomainValidationTest(unittest.TestCase):
    def test_normalize_images_false_is_rejected(self):
        train.validate_image_domain(Namespace(normalize_images=True))
        with self.assertRaisesRegex(ValueError, 'normalize_images true'):
            train.validate_image_domain(Namespace(normalize_images=False))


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
