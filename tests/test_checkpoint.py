"""Checkpoint save/load round trip, strict loading, and output-directory lifecycle."""
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from dear_highres import checkpoint as ckpt
from dear_highres.bgm import BGM, BigJointDiscriminator


def _tiny_args(**overrides):
    values = dict(
        latent_dim=4, g_conv_dim=8, image_size=64,
        enc_dist='gaussian', enc_arch='resnet18', enc_fc_size=16, enc_noise_dim=8,
        dec_dist='implicit', prior='linscm', d_conv_dim=8, dis_fc_size=16,
        discriminator_128_extra_downsample='learned',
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
        model, discriminator = ckpt.build_model_and_discriminator(args, num_label, A, None)
        payload = ckpt.checkpoint_payload(
            model, discriminator, epoch=3, component_seeds=None, args=args,
            global_update=10, images_presented=100,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model3.sav'
            ckpt.save_checkpoint_atomic(path, payload)
            self.assertTrue(path.exists())
            self.assertFalse(Path(str(path) + '.tmp').exists())

            fresh_model, fresh_discriminator = ckpt.build_model_and_discriminator(args, num_label, A, None)
            loaded = ckpt.load_checkpoint(path, fresh_model, fresh_discriminator)

        self.assertEqual(loaded['epoch'], 3)
        self.assertEqual(loaded['global_update'], 10)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, fresh_model.state_dict()[key]), key)
        for key, value in discriminator.state_dict().items():
            self.assertTrue(torch.equal(value, fresh_discriminator.state_dict()[key]), key)

    def test_strict_load_rejects_a_mismatched_architecture(self):
        args = _tiny_args()
        A = torch.zeros(4, 4)
        model, discriminator = ckpt.build_model_and_discriminator(args, 4, A, None)
        payload = ckpt.checkpoint_payload(
            model, discriminator, epoch=1, component_seeds=None, args=args,
            global_update=1, images_presented=1,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model1.sav'
            ckpt.save_checkpoint_atomic(path, payload)

            mismatched_args = _tiny_args(g_conv_dim=12)
            mismatched_model, mismatched_discriminator = ckpt.build_model_and_discriminator(
                mismatched_args, 4, A, None
            )
            with self.assertRaises(RuntimeError):
                ckpt.load_checkpoint(path, mismatched_model, mismatched_discriminator)


class OutputDirLifecycleTest(unittest.TestCase):
    def test_fails_if_output_dir_already_exists(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / 'run'
            ckpt.prepare_output_dir(target, resume=False)
            with self.assertRaises(FileExistsError):
                ckpt.prepare_output_dir(target, resume=False)

    def test_resume_allows_reusing_an_existing_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / 'run'
            ckpt.prepare_output_dir(target, resume=False)
            # Should not raise even though the directory already exists.
            ckpt.prepare_output_dir(target, resume=True)


if __name__ == '__main__':
    unittest.main()
