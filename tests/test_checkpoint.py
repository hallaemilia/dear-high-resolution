"""Checkpoint v2 validation, conversion, round trips, and output lifecycle."""
import copy
import hashlib
import json
import re
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import torch

from dear_highres import checkpoint as ckpt
from dear_highres import convert_checkpoint
from dear_highres.seeds import COMPONENT_SEED_NAMES, derive_component_seed


def _component_seeds(training_seed=51):
    return {
        name: derive_component_seed(training_seed, name)
        for name in COMPONENT_SEED_NAMES
    }


def _tiny_args(**overrides):
    values = dict(
        dataset='pendulum',
        latent_dim=4, g_conv_dim=8, image_size=64,
        enc_dist='gaussian', enc_arch='resnet18', enc_fc_size=16, enc_noise_dim=8,
        dec_dist='implicit', prior='linscm', d_conv_dim=8, dis_fc_size=16,
        discriminator_128_extra_downsample='learned',
        architecture_id='dear-highres-sagan-v2',
        normalize_images=True, seed=51,
        resize_method='bilinear', resize_antialias=True,
        factor_names=['angle', 'light', 'shadow_length', 'shadow_position'],
        graph=[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        component_seed_mode='derived', deterministic_training=False,
        deterministic_algorithms_enabled=False,
    )
    values.update(overrides)
    return Namespace(**values)


class CheckpointRoundTripTest(unittest.TestCase):
    def test_save_and_strict_load_round_trip(self):
        args = _tiny_args()
        num_label = 4
        A = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(
            args, num_label, A, _component_seeds()
        )
        payload = ckpt.checkpoint_payload(
            model, discriminator, epoch=3, component_seeds=_component_seeds(), args=args,
            global_update=10, images_presented=100,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model3.sav'
            ckpt.save_checkpoint_atomic(path, payload)
            self.assertTrue(path.exists())
            self.assertFalse(Path(str(path) + '.tmp').exists())

            fresh_model, fresh_discriminator = ckpt.build_model_and_discriminator(
                args, num_label, A, _component_seeds()
            )
            loaded = ckpt.load_checkpoint(path, fresh_model, fresh_discriminator)

        self.assertEqual(loaded['epoch'], 3)
        self.assertEqual(loaded['global_update'], 10)
        self.assertEqual(loaded['kind'], ckpt.CHECKPOINT_KIND)
        self.assertEqual(loaded['format_version'], 2)
        self.assertEqual(loaded['normalization']['id'], ckpt.NORMALIZATION_ID)
        self.assertTrue(loaded['normalization']['domains_match'])
        self.assertEqual(
            loaded['factors'],
            ['angle', 'light', 'shadow_length', 'shadow_position'],
        )
        self.assertEqual(loaded['graph']['adjacency'], A.tolist())
        self.assertEqual(loaded['training']['next_epoch'], 4)
        self.assertEqual(loaded['architecture']['image_size'], 64)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, fresh_model.state_dict()[key]), key)
        for key, value in discriminator.state_dict().items():
            self.assertTrue(torch.equal(value, fresh_discriminator.state_dict()[key]), key)

    def test_strict_load_rejects_a_mismatched_architecture(self):
        args = _tiny_args()
        A = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(args, 4, A, _component_seeds())
        payload = ckpt.checkpoint_payload(
            model, discriminator, epoch=1, component_seeds=_component_seeds(), args=args,
            global_update=1, images_presented=1,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model1.sav'
            ckpt.save_checkpoint_atomic(path, payload)

            mismatched_args = _tiny_args(g_conv_dim=12)
            mismatched_model, mismatched_discriminator = ckpt.build_model_and_discriminator(
                mismatched_args, 4, A, _component_seeds()
            )
            with self.assertRaises(ckpt.CheckpointValidationError):
                ckpt.load_checkpoint(path, mismatched_model, mismatched_discriminator)

    def test_load_reads_the_checkpoint_only_once(self):
        args = _tiny_args()
        adjacency = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(
            args, 4, adjacency, _component_seeds()
        )
        payload = ckpt.checkpoint_payload(
            model, discriminator, epoch=1, component_seeds=_component_seeds(), args=args,
            global_update=1, images_presented=2,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model.sav'
            ckpt.save_checkpoint_atomic(path, payload)
            fresh_model, fresh_discriminator = ckpt.build_model_and_discriminator(
                args, 4, adjacency, _component_seeds()
            )
            with mock.patch.object(ckpt.torch, 'load', wraps=torch.load) as wrapped_load:
                ckpt.load_checkpoint(path, fresh_model, fresh_discriminator)
            self.assertEqual(wrapped_load.call_count, 1)

    def test_inference_bundle_constructs_from_canonical_metadata(self):
        args = _tiny_args()
        adjacency = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(
            args, 4, adjacency, _component_seeds()
        )
        payload = ckpt.checkpoint_payload(
            model, discriminator, epoch=1, component_seeds=_component_seeds(), args=args,
            global_update=1, images_presented=2,
        )
        # Provenance config is not authoritative for architecture construction.
        payload['config']['image_size'] = 128
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model.sav'
            ckpt.save_checkpoint_atomic(path, payload)
            loaded, fresh_model, _unused_discriminator, config = ckpt.load_inference_bundle(path)
        self.assertEqual(loaded['format_version'], 2)
        self.assertEqual(config.image_size, 64)
        self.assertEqual(fresh_model.image_size, 64)
        self.assertEqual(config.factor_names, args.factor_names)

    def test_inference_construction_preserves_the_callers_cpu_rng(self):
        args = _tiny_args()
        adjacency = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(
            args, 4, adjacency, _component_seeds()
        )
        payload = ckpt.checkpoint_payload(
            model, discriminator, epoch=1, component_seeds=_component_seeds(), args=args,
            global_update=1, images_presented=2,
        )
        torch.manual_seed(991)
        expected = torch.rand(5)
        torch.manual_seed(991)
        ckpt.construct_from_checkpoint(payload, load_discriminator=True)
        actual = torch.rand(5)
        self.assertTrue(torch.equal(actual, expected))

    def test_graph_metadata_is_checked_before_weights_are_loaded(self):
        args = _tiny_args()
        adjacency = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(
            args, 4, adjacency, _component_seeds()
        )
        payload = ckpt.checkpoint_payload(
            model, discriminator, epoch=1, component_seeds=_component_seeds(), args=args,
            global_update=1, images_presented=2,
        )
        mismatched = adjacency.clone()
        mismatched[0, 2] = 1
        target_model, target_discriminator = ckpt.build_model_and_discriminator(
            args, 4, mismatched, _component_seeds()
        )
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'causal graph'):
            ckpt.load_checkpoint_state(payload, target_model, target_discriminator)


class CheckpointMetadataValidationTest(unittest.TestCase):
    def _payload(self):
        args = _tiny_args()
        adjacency = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(
            args, 4, adjacency, _component_seeds()
        )
        return ckpt.checkpoint_payload(
            model, discriminator, epoch=2, component_seeds=_component_seeds(), args=args,
            global_update=3, images_presented=6,
        ), model, discriminator

    def test_missing_and_unknown_versions_require_explicit_conversion(self):
        payload, model, discriminator = self._payload()
        for version in (None, 999):
            with self.subTest(version=version):
                candidate = copy.deepcopy(payload)
                if version is None:
                    candidate.pop('format_version')
                else:
                    candidate['format_version'] = version
                with tempfile.TemporaryDirectory() as temp_dir:
                    path = Path(temp_dir) / 'legacy.sav'
                    torch.save(candidate, path)
                    with self.assertRaisesRegex(
                        ckpt.LegacyCheckpointError, 'dear_highres.convert_checkpoint'
                    ):
                        ckpt.load_checkpoint(path, model, discriminator)

    def test_invalid_normalization_is_rejected_before_state_loading(self):
        payload, model, discriminator = self._payload()
        payload['normalization']['real_training_domain'] = [0.0, 1.0]
        payload['normalization']['domains_match'] = False
        model_state_before = {
            key: value.clone() for key, value in model.state_dict().items()
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'invalid.sav'
            torch.save(payload, path)
            with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'contradicts contract'):
                ckpt.load_checkpoint(path, model, discriminator)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, model_state_before[key]), key)

    def test_native_payload_refuses_real_fake_domain_mismatch(self):
        args = _tiny_args(normalize_images=False)
        adjacency = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(
            args, 4, adjacency, _component_seeds()
        )
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'cannot be saved'):
            ckpt.checkpoint_payload(
                model, discriminator, epoch=1, component_seeds=_component_seeds(), args=args,
                global_update=1, images_presented=2,
            )

    def test_derived_seeds_are_verified_and_must_be_distinct(self):
        payload, _model, _discriminator = self._payload()
        payload['seeds']['components']['decoder_seed'] = payload['seeds']['components']['encoder_seed']
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'distinct'):
            ckpt.validate_checkpoint_metadata(payload)

        payload, _model, _discriminator = self._payload()
        payload['seeds']['components']['decoder_seed'] += 8
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'training_seed'):
            ckpt.validate_checkpoint_metadata(payload)

    def test_forbidden_or_nonfinite_learned_edges_are_rejected(self):
        payload, _model, _discriminator = self._payload()
        payload['model']['prior.A'] = payload['model']['prior.A'].clone()
        payload['model']['prior.A'][0, 1] = 0.25
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'forbidden edge'):
            ckpt.validate_checkpoint_metadata(payload)

        payload, _model, _discriminator = self._payload()
        payload['model']['prior.A'] = payload['model']['prior.A'].clone()
        payload['model']['prior.A'][0, 0] = float('nan')
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'finite'):
            ckpt.validate_checkpoint_metadata(payload)

    def test_architecture_semantics_are_validated_before_construction(self):
        payload, _model, _discriminator = self._payload()
        payload['architecture']['image_size'] = 256
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, '64, 96, 128'):
            ckpt.validate_checkpoint_metadata(payload)

    def test_graph_orientation_and_compatibility_fields_cannot_contradict_metadata(self):
        payload, _model, _discriminator = self._payload()
        payload['causal']['graph_semantics'] = 'rows are targets; columns are sources'
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'graph_semantics'):
            ckpt.validate_checkpoint_metadata(payload)

        payload, _model, _discriminator = self._payload()
        payload['component_seed_mode'] = 'explicit_separate'
        with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'canonical metadata'):
            ckpt.validate_checkpoint_metadata(payload)


class LegacyConversionTest(unittest.TestCase):
    @staticmethod
    def _as_upstream_64_state(state, state_name):
        block_indices = {
            int(match.group(1))
            for key in state
            for match in [re.match(r'^discriminator\.blocks\.([0-9]+)\.', key)]
            if match
        }
        discriminator_block_count = max(block_indices) + 1 if block_indices else 0
        converted = {}
        for current_key, value in state.items():
            upstream_key = current_key
            if state_name == 'model':
                match = re.match(
                    r'^(decoder\.decoder)\.blocks\.([0-9]+)\.(.+)$', current_key
                )
                if match:
                    upstream_key = '{}.block{}.{}'.format(
                        match.group(1), int(match.group(2)) + 1, match.group(3)
                    )
            else:
                match = re.match(
                    r'^(discriminator)\.blocks\.([0-9]+)\.(.+)$', current_key
                )
                if match:
                    upstream_key = '{}.block{}.{}'.format(
                        match.group(1), int(match.group(2)) + 1, match.group(3)
                    )
                match = re.match(
                    r'^(discriminator)\.final_block\.(.+)$', current_key
                )
                if match:
                    upstream_key = '{}.block{}.{}'.format(
                        match.group(1), discriminator_block_count + 1, match.group(2)
                    )
            converted[upstream_key] = value
        return converted

    @staticmethod
    def _write_legacy_and_config(
        root, *, config_overrides=None, legacy_format='dear-highres-v1'
    ):
        root = Path(root)
        args = _tiny_args()
        adjacency = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(
            args, 4, adjacency, _component_seeds()
        )
        model_state = model.state_dict()
        discriminator_state = discriminator.state_dict()
        if legacy_format == 'upstream-dear-v1':
            model_state = LegacyConversionTest._as_upstream_64_state(model_state, 'model')
            discriminator_state = LegacyConversionTest._as_upstream_64_state(
                discriminator_state, 'discriminator'
            )
        legacy = {
            'model': model_state,
            'discriminator': discriminator_state,
            'epoch': 7,
        }
        legacy_path = root / 'legacy.sav'
        torch.save(legacy, legacy_path)
        config = vars(args).copy()
        if config_overrides:
            config.update(config_overrides)
        config_path = root / 'config.json'
        config_path.write_text(json.dumps(config))
        return legacy_path, config_path, args, model, discriminator

    def test_explicit_conversion_records_provenance_and_is_inference_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_path, config_path, args, model, discriminator = (
                self._write_legacy_and_config(temp_dir)
            )
            output_path = Path(temp_dir) / 'converted.sav'
            payload = convert_checkpoint.convert_checkpoint(
                legacy_path,
                output_path,
                legacy_format='dear-highres-v1',
                normalization='minus-one-one',
                config_path=config_path,
            )
            expected_hash = hashlib.sha256(legacy_path.read_bytes()).hexdigest()
            self.assertTrue(payload['inference_only'])
            self.assertEqual(payload['conversion']['source_sha256'], expected_hash)
            self.assertEqual(payload['conversion']['legacy_format'], 'dear-highres-v1')
            self.assertEqual(payload['component_seed_mode'], payload['seeds']['mode'])
            self.assertEqual(payload['component_seeds'], payload['seeds']['components'])
            self.assertEqual(payload['training']['epoch'], 7)
            self.assertIsNone(payload['training']['global_update'])

            fresh_model, fresh_discriminator = ckpt.build_model_and_discriminator(
                args, 4, torch.zeros(4, 4), _component_seeds()
            )
            with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'inference-only'):
                ckpt.load_checkpoint(output_path, fresh_model, fresh_discriminator)
            ckpt.load_checkpoint_for_inference(
                output_path, fresh_model, fresh_discriminator
            )
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, fresh_model.state_dict()[key]), key)

            candidate = copy.deepcopy(payload)
            candidate['conversion']['legacy_format'] = 'guessed-from-shapes'
            with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'legacy_format'):
                ckpt.validate_checkpoint_metadata(candidate)

            candidate = copy.deepcopy(payload)
            candidate['conversion']['declared_normalization'] = 'zero-one'
            with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'contradicts'):
                ckpt.validate_checkpoint_metadata(candidate)

    def test_conversion_rejects_state_shapes_that_disagree_with_declared_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_path, config_path, _args, _model, _discriminator = (
                self._write_legacy_and_config(temp_dir, config_overrides={'g_conv_dim': 12})
            )
            with self.assertRaisesRegex(convert_checkpoint.LegacyConversionError, 'exactly compatible'):
                convert_checkpoint.convert_checkpoint(
                    legacy_path,
                    Path(temp_dir) / 'converted.sav',
                    legacy_format='dear-highres-v1',
                    normalization='minus-one-one',
                    config_path=config_path,
                )

    def test_zero_one_legacy_domain_is_explicit_and_never_resumable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_path, config_path, args, _model, _discriminator = (
                self._write_legacy_and_config(
                    temp_dir, config_overrides={'normalize_images': False},
                    legacy_format='upstream-dear-v1',
                )
            )
            output_path = Path(temp_dir) / 'converted.sav'
            payload = convert_checkpoint.convert_checkpoint(
                legacy_path,
                output_path,
                legacy_format='upstream-dear-v1',
                normalization='zero-one',
                config_path=config_path,
            )
            self.assertFalse(payload['normalization']['domains_match'])
            self.assertEqual(
                payload['normalization']['id'], ckpt.LEGACY_ZERO_ONE_NORMALIZATION_ID
            )
            fresh_model, fresh_discriminator = ckpt.build_model_and_discriminator(
                args, 4, torch.zeros(4, 4), _component_seeds()
            )
            with self.assertRaisesRegex(ckpt.CheckpointValidationError, 'inference-only'):
                ckpt.load_checkpoint(output_path, fresh_model, fresh_discriminator)

    def test_upstream_128_is_rejected_as_architecturally_incompatible(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_path, config_path, _args, _model, _discriminator = (
                self._write_legacy_and_config(
                    temp_dir, config_overrides={'image_size': 128},
                    legacy_format='upstream-dear-v1',
                )
            )
            with self.assertRaisesRegex(convert_checkpoint.LegacyConversionError, 'only.*64px'):
                convert_checkpoint.convert_checkpoint(
                    legacy_path, Path(temp_dir) / 'converted.sav',
                    legacy_format='upstream-dear-v1', normalization='minus-one-one',
                    config_path=config_path,
                )

    def test_conversion_requires_explicit_supported_resize_contract(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy_path, config_path, _args, _model, _discriminator = (
                self._write_legacy_and_config(temp_dir)
            )
            config = json.loads(config_path.read_text())
            config.pop('resize_method')
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(convert_checkpoint.LegacyConversionError, 'missing.*resize_method'):
                convert_checkpoint.convert_checkpoint(
                    legacy_path, Path(temp_dir) / 'missing-resize.sav',
                    legacy_format='dear-highres-v1', normalization='minus-one-one',
                    config_path=config_path,
                )

            config['resize_method'] = 'bilinear'
            config['resize_antialias'] = False
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(convert_checkpoint.LegacyConversionError, 'explicitly be true'):
                convert_checkpoint.convert_checkpoint(
                    legacy_path, Path(temp_dir) / 'bad-antialias.sav',
                    legacy_format='dear-highres-v1', normalization='minus-one-one',
                    config_path=config_path,
                )


class OutputDirLifecycleTest(unittest.TestCase):
    def test_fails_if_output_dir_already_exists(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / 'run'
            ckpt.prepare_output_dir(target)
            with self.assertRaises(FileExistsError):
                ckpt.prepare_output_dir(target)

    def test_existing_directory_has_no_reuse_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / 'run'
            ckpt.prepare_output_dir(target)
            with self.assertRaises(FileExistsError):
                ckpt.prepare_output_dir(target)


if __name__ == '__main__':
    unittest.main()
