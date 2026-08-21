"""Deterministic reconstruction, sampling, and counterfactual acceptance tests."""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from PIL import Image

from dear_highres import checkpoint as ckpt
from dear_highres import counterfactuals, evaluate, reconstruct, sample
from dear_highres.causal_model import SCM
from dear_highres.seeds import COMPONENT_SEED_NAMES, derive_component_seed
from dear_highres.inference import (
    counterfactual_batch,
    reconstruct_batch,
    sample_batch,
)


class _ToyCounterfactualModel(torch.nn.Module):
    enc_dist = 'deterministic'

    def __init__(self):
        super().__init__()
        graph = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
        self.prior = SCM(2, graph, scm_type='linscm')
        with torch.no_grad():
            self.prior.A.copy_(torch.tensor([[0.0, 0.5], [0.0, 0.0]]))
            for index in range(2):
                getattr(self.prior, 'prior_net{}'.format(index)).p.copy_(
                    torch.tensor([1.0, 0.0])
                )

    def encode(self, images, mean=False):
        return images.mean(dim=(2, 3))[:, :2]

    def decode(self, latents, mean=True):
        signal = latents[:, :1, None, None].expand(-1, 3, 8, 8)
        return torch.tanh(signal + torch.randn_like(signal) * 0.05)


class DeterministicCounterfactualTest(unittest.TestCase):
    def test_no_op_is_exact_and_does_not_advance_outer_rng(self):
        model = _ToyCounterfactualModel().eval()
        images = torch.zeros(2, 3, 8, 8)
        images[:, 0] = 0.2
        images[:, 1] = 0.4
        torch.manual_seed(77)
        before = torch.get_rng_state().clone()
        result = counterfactual_batch(model, images, {}, ['root', 'child'], seed=19)
        self.assertTrue(torch.equal(result.factual_reconstruction, result.counterfactual))
        self.assertTrue(torch.equal(result.factual_latent, result.counterfactual_latent))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_actual_intervention_is_paired_repeatable_and_changes_target(self):
        model = _ToyCounterfactualModel().eval()
        images = torch.zeros(1, 3, 8, 8)
        images[:, 0] = 0.2
        images[:, 1] = 0.4
        first = counterfactual_batch(
            model, images, {'root': 0.8}, ['root', 'child'], seed=23
        )
        second = counterfactual_batch(
            model, images, {'root': 0.8}, ['root', 'child'], seed=23
        )
        self.assertAlmostEqual(first.counterfactual_latent[0, 0].item(), 0.8)
        self.assertNotEqual(
            first.counterfactual_latent[0, 1].item(), first.factual_latent[0, 1].item()
        )
        self.assertFalse(torch.equal(first.factual_reconstruction, first.counterfactual))
        torch.testing.assert_close(first.factual_reconstruction, second.factual_reconstruction)
        torch.testing.assert_close(first.counterfactual, second.counterfactual)

    def test_reconstruction_is_repeatable_for_stochastic_decoder(self):
        model = _ToyCounterfactualModel().eval()
        images = torch.rand(1, 3, 8, 8)
        first, first_latent = reconstruct_batch(model, images, seed=5)
        second, second_latent = reconstruct_batch(model, images, seed=5)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(first_latent, second_latent, rtol=0, atol=0)


class _ToySamplingModel(torch.nn.Module):
    def decode(self, exogenous, mean=True):
        return exogenous

    def forward(self, x=None, z=None):
        if x is not None or z is None:
            raise AssertionError('sampling must call the generation path')
        return z + 7.0


class CausalSamplingTest(unittest.TestCase):
    def test_sampling_uses_model_generation_path_not_direct_decode(self):
        model = _ToySamplingModel()
        generated, exogenous = sample_batch(
            model, 3, prior='gaussian', latent_dim=2, seed=9
        )
        torch.testing.assert_close(generated, exogenous + 7.0, rtol=0, atol=0)
        self.assertFalse(torch.equal(generated, model.decode(exogenous)))

    def test_sampling_is_repeatable_and_preserves_outer_rng(self):
        model = _ToySamplingModel()
        torch.manual_seed(17)
        before = torch.get_rng_state().clone()
        first = sample_batch(model, 2, prior='gaussian', latent_dim=3, seed=11)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        second = sample_batch(model, 2, prior='gaussian', latent_dim=3, seed=11)
        torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
        torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)


def _tiny_args(data_dir):
    return Namespace(
        dataset='pendulum', data_dir=str(data_dir), label_file='labels.csv',
        satellite_split='train', satellite_fully_labelled_only=False,
        satellite_require_exact_resolution=False, satellite_expected_row_count=0,
        satellite_expected_label_sha256='', strict_native_resolution=True,
        pendulum_manifest='', pendulum_normalization_manifest='',
        sup_prop=1.0, normalize_images=True, resize_method='bilinear',
        resize_antialias=True, batch_size=1, num_workers=0,
        latent_dim=4, g_conv_dim=4, image_size=64,
        enc_dist='gaussian', enc_arch='resnet18', enc_fc_size=8, enc_noise_dim=2,
        dec_dist='deterministic', prior='linscm', d_conv_dim=4, dis_fc_size=8,
        discriminator_128_extra_downsample='learned',
        factor_names=['angle', 'light', 'shadow_length', 'shadow_position'],
        graph=[[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
        architecture_id='dear-highres-sagan-v2', sup_type='ce',
        component_seed_mode='derived', seed=4,
        deterministic_training=False, deterministic_algorithms_enabled=False,
    )


class PublicInferenceCliSmokeTest(unittest.TestCase):
    def test_sample_reconstruct_and_counterfactual_commands(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / 'data'
            train_dir = data_dir / 'train'
            train_dir.mkdir(parents=True)
            Image.new('RGB', (64, 64), (40, 80, 120)).save(
                train_dir / 'x_10_60_5_6.png'
            )
            args = _tiny_args(data_dir)
            adjacency = torch.tensor(args.graph, dtype=torch.float32)
            component_seeds = {
                name: derive_component_seed(args.seed, name)
                for name in COMPONENT_SEED_NAMES
            }
            model, discriminator = ckpt.build_model_and_discriminator(
                args, 4, adjacency, component_seeds
            )
            payload = ckpt.checkpoint_payload(
                model, discriminator, epoch=1, component_seeds=component_seeds, args=args,
                global_update=1, images_presented=1,
            )
            checkpoint_path = root / 'model1.sav'
            ckpt.save_checkpoint_atomic(checkpoint_path, payload)

            sample_dir = root / 'sample'
            self.assertEqual(sample.main([
                '--checkpoint', str(checkpoint_path), '--output-dir', str(sample_dir),
                '--n-samples', '1', '--device', 'cpu',
            ]), 0)
            self.assertTrue((sample_dir / 'samples.png').is_file())

            reconstruct_dir = root / 'reconstruct'
            self.assertEqual(reconstruct.main([
                '--checkpoint', str(checkpoint_path), '--output-dir', str(reconstruct_dir),
                '--n-images', '1', '--device', 'cpu',
            ]), 0)
            self.assertTrue((reconstruct_dir / 'reconstruction.png').is_file())

            no_op_dir = root / 'counterfactual_noop'
            self.assertEqual(counterfactuals.main([
                '--checkpoint', str(checkpoint_path), '--output-dir', str(no_op_dir),
                '--n-images', '1', '--no-op', '--device', 'cpu',
            ]), 0)
            no_op_metadata = json.loads((no_op_dir / 'metadata.json').read_text())
            self.assertTrue(no_op_metadata['no_op'])

            intervention_dir = root / 'counterfactual_actual'
            self.assertEqual(counterfactuals.main([
                '--checkpoint', str(checkpoint_path), '--output-dir', str(intervention_dir),
                '--n-images', '1', '--factor', 'angle', '--value', '0.5',
                '--device', 'cpu',
            ]), 0)
            actual_metadata = json.loads((intervention_dir / 'metadata.json').read_text())
            self.assertEqual(actual_metadata['interventions_model_space'], {'angle': 0.5})

            evaluate_dir = root / 'evaluate'
            self.assertEqual(evaluate.main([
                '--checkpoint', str(checkpoint_path), '--output-dir', str(evaluate_dir),
                '--data-dir', str(data_dir), '--n-samples', '1', '--n-recons', '1',
                '--max-batches', '1', '--device', 'cpu',
            ]), 0)
            evaluation_metadata = json.loads((evaluate_dir / 'metadata.json').read_text())
            self.assertEqual(evaluation_metadata['metrics']['images'], 1)
            self.assertTrue((evaluate_dir / 'recon.png').is_file())

if __name__ == '__main__':
    unittest.main()
