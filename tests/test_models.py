"""Discriminator output shape, generator resolution construction, and component-seed isolation."""
import unittest

import torch

from dear_highres.bgm import BGM, BigJointDiscriminator
from dear_highres.causal_model import SCM
from dear_highres.sagan import Discriminator, Generator
from dear_highres.seeds import seeded_torch_rng


class DiscriminatorShapeTest(unittest.TestCase):
    """Every discriminator branch must return exactly one [B, 1] score per sample."""

    def test_joint_discriminator_returns_b_by_1_for_several_batch_sizes(self):
        for batch_size in (1, 2, 8):
            with self.subTest(batch_size=batch_size):
                torch.manual_seed(0)
                discriminator = BigJointDiscriminator(latent_dim=4, conv_dim=8, image_size=64, fc_size=16)
                x = torch.randn(batch_size, 3, 64, 64)
                z = torch.randn(batch_size, 4)
                score = discriminator(x, z)
                self.assertEqual(tuple(score.shape), (batch_size, 1))

    def test_image_discriminator_head_returns_b_by_1(self):
        for batch_size in (1, 2, 8):
            with self.subTest(batch_size=batch_size):
                discriminator = Discriminator(conv_dim=8, image_size=64, out_feature=True)
                score, feature = discriminator(torch.randn(batch_size, 3, 64, 64))
                self.assertEqual(tuple(score.shape), (batch_size, 1))
                self.assertEqual(feature.shape[0], batch_size)

    def test_no_cross_sample_broadcasting(self):
        """A [B]-vs-[B,1] broadcasting bug would mix scores across samples in a batch."""
        torch.manual_seed(0)
        discriminator = BigJointDiscriminator(latent_dim=4, conv_dim=8, image_size=64, fc_size=16)
        discriminator.eval()
        x = torch.randn(3, 3, 64, 64)
        z = torch.randn(3, 4)
        with torch.no_grad():
            batched = discriminator(x, z)
            singles = torch.cat(
                [discriminator(x[i:i + 1], z[i:i + 1]) for i in range(3)], dim=0
            )
        self.assertEqual(tuple(batched.shape), (3, 1))
        torch.testing.assert_close(batched, singles, atol=1e-5, rtol=1e-4)

    def test_avgpool_rejects_non_128_resolution(self):
        with self.assertRaisesRegex(ValueError, 'only valid at 128 px'):
            Discriminator(conv_dim=8, image_size=96, discriminator_128_extra_downsample='avgpool')


class DiscriminatorDownsampleAblationTest(unittest.TestCase):
    def test_default_model_matches_explicit_learned_model(self):
        torch.manual_seed(903)
        default = BigJointDiscriminator(latent_dim=6, conv_dim=8, image_size=128, fc_size=16)
        torch.manual_seed(903)
        learned = BigJointDiscriminator(
            latent_dim=6, conv_dim=8, image_size=128, fc_size=16,
            discriminator_128_extra_downsample='learned',
        )
        for key, value in default.state_dict().items():
            self.assertTrue(torch.equal(value, learned.state_dict()[key]), key)

    def test_parameter_counts_match_the_paired_design(self):
        learned = BigJointDiscriminator(
            latent_dim=6, conv_dim=32, image_size=128, fc_size=512,
            discriminator_128_extra_downsample='learned',
        )
        self.assertEqual(sum(p.numel() for p in learned.parameters()), 18_528_820)

        avgpool = BigJointDiscriminator(
            latent_dim=6, conv_dim=32, image_size=128, fc_size=512,
            discriminator_128_extra_downsample='avgpool',
        )
        self.assertEqual(sum(p.numel() for p in avgpool.parameters()), 13_546_548)

    def test_avgpool_preserves_shared_initialization_and_final_shape(self):
        constructor = lambda mode: BigJointDiscriminator(
            latent_dim=6, conv_dim=8, image_size=128, fc_size=16,
            discriminator_128_extra_downsample=mode,
        )
        torch.manual_seed(904)
        learned = constructor('learned')
        torch.manual_seed(904)
        avgpool = constructor('avgpool')

        self.assertIsInstance(avgpool.discriminator.blocks[-1], torch.nn.AvgPool2d)
        shared_keys = set(learned.state_dict()).intersection(avgpool.state_dict())
        self.assertTrue(shared_keys)
        for key in shared_keys:
            self.assertTrue(torch.equal(learned.state_dict()[key], avgpool.state_dict()[key]), key)

        score, feature = avgpool.discriminator(torch.randn(2, 3, 128, 128))
        self.assertEqual(tuple(score.shape), (2, 1))
        self.assertEqual(tuple(feature.shape), (2, 128))
        (score.sum() + feature.sum()).backward()
        self.assertTrue(all(
            p.grad is None or torch.isfinite(p.grad).all() for p in avgpool.parameters()
        ))


class GeneratorResolutionTest(unittest.TestCase):
    """64/96/128 px must all construct and place self-attention consistently."""

    def test_generator_constructs_and_forwards_at_each_resolution(self):
        for resolution in (64, 96, 128):
            with self.subTest(resolution=resolution):
                generator = Generator(latent_dim=6, conv_dim=8, image_size=resolution, add_noise=True, attn=True)
                out = generator(torch.randn(2, 6))
                self.assertEqual(tuple(out.shape), (2, 3, resolution, resolution))
                self.assertEqual(generator.blocks[generator.attn_index].noise1.weight.shape[-1], resolution // 2)

    def test_generator_output_is_in_tanh_domain(self):
        generator = Generator(latent_dim=6, conv_dim=8, image_size=64)
        out = generator(torch.randn(2, 6))
        self.assertGreaterEqual(out.min().item(), -1.0 - 1e-5)
        self.assertLessEqual(out.max().item(), 1.0 + 1e-5)


class BatchSizeOneTrainingTest(unittest.TestCase):
    def test_model_training_forward_and_backward_accept_one_image(self):
        torch.manual_seed(1201)
        adjacency = torch.zeros(3, 3)
        adjacency[0, 1] = 1
        adjacency[1, 2] = 1
        model = BGM(
            latent_dim=4, conv_dim=4, image_size=64,
            enc_dist='gaussian', enc_arch='resnet18', enc_fc_size=8, enc_noise_dim=2,
            dec_dist='deterministic', prior='linscm', num_label=3, A=adjacency,
            encoder_seed=11, decoder_seed=12, scm_seed=13,
        )
        model.train()
        z_fake, x_fake, z_prior, representation = model(
            torch.randn(1, 3, 64, 64), torch.randn(1, 4)
        )
        self.assertEqual(tuple(z_fake.shape), (1, 4))
        self.assertEqual(tuple(x_fake.shape), (1, 3, 64, 64))
        self.assertEqual(tuple(z_prior.shape), (1, 4))
        self.assertEqual(tuple(representation.shape), (1, 4))

        loss = z_fake.square().mean() + x_fake.square().mean() + representation.square().mean()
        loss.backward()
        encoder_grads = [parameter.grad for parameter in model.encoder.parameters()]
        decoder_grads = [parameter.grad for parameter in model.decoder.parameters()]
        self.assertTrue(any(gradient is not None for gradient in encoder_grads))
        self.assertTrue(any(gradient is not None for gradient in decoder_grads))
        self.assertTrue(all(
            gradient is None or torch.isfinite(gradient).all().item()
            for gradient in encoder_grads + decoder_grads
        ))


class BGMModeContractTest(unittest.TestCase):
    @staticmethod
    def _model(enc_dist, prior):
        adjacency = torch.zeros(3, 3) if 'scm' in prior else None
        return BGM(
            latent_dim=4, conv_dim=4, image_size=64,
            enc_dist=enc_dist, enc_arch='resnet18', enc_fc_size=8, enc_noise_dim=2,
            dec_dist='deterministic', prior=prior,
            num_label=3 if adjacency is not None else None, A=adjacency,
            encoder_seed=21, decoder_seed=22, scm_seed=23,
        )

    def test_deterministic_non_scm_forward_returns_its_representation(self):
        model = self._model('deterministic', 'gaussian')
        model.eval()
        with torch.no_grad():
            z_fake, x_fake, representation = model(
                torch.randn(1, 3, 64, 64), torch.randn(1, 4)
            )
        self.assertIs(representation, z_fake)
        self.assertEqual(tuple(x_fake.shape), (1, 3, 64, 64))

    def test_implicit_scm_forward_returns_its_representation(self):
        model = self._model('implicit', 'linscm')
        model.eval()
        with torch.no_grad():
            z_fake, x_fake, _z_prior, representation = model(
                torch.randn(1, 3, 64, 64), torch.randn(1, 4)
            )
        self.assertIs(representation, z_fake)
        self.assertEqual(tuple(x_fake.shape), (1, 3, 64, 64))

    def test_gaussian_decode_mean_uses_supported_keyword(self):
        model = BGM(
            latent_dim=4, conv_dim=4, image_size=64,
            enc_arch='resnet18', enc_fc_size=8,
            dec_dist='gaussian', prior='gaussian',
        )
        model.eval()
        with torch.no_grad():
            decoded_mean = model.decode(torch.randn(1, 4), mean=True)
        self.assertEqual(tuple(decoded_mean.shape), (1, 3, 64, 64))


class SCMCounterfactualTest(unittest.TestCase):
    @staticmethod
    def _chain_scm():
        # 0 --0.5--> 1 --2.0--> 2, in row-source/column-child orientation.
        graph = torch.zeros(3, 3)
        graph[0, 1] = 1
        graph[1, 2] = 1
        scm = SCM(3, graph, scm_type='linscm')
        with torch.no_grad():
            scm.A.copy_(torch.tensor([
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 2.0],
                [0.0, 0.0, 0.0],
            ]))
            for index in range(3):
                getattr(scm, 'prior_net{}'.format(index)).p.copy_(torch.tensor([1.0, 0.0]))
        return scm

    def test_no_op_is_an_exact_clone_and_repeat_is_deterministic(self):
        scm = self._chain_scm()
        factual = scm(eps=torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 0.5]]))
        first = scm.counterfactual(factual, [], None)
        second = scm.counterfactual(factual, [], [])
        same_value_action = scm.counterfactual(factual, [1], factual[:, 1:2])
        self.assertTrue(torch.equal(first, factual))
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(same_value_action, factual))
        self.assertNotEqual(first.data_ptr(), factual.data_ptr())
        self.assertNotEqual(same_value_action.data_ptr(), factual.data_ptr())

    def test_root_intervention_stays_fixed_and_recomputes_all_descendants(self):
        scm = self._chain_scm()
        factual = scm(eps=torch.tensor([[1.0, 2.0, 3.0]]))
        result = scm.counterfactual(factual, [0], [3.0])
        torch.testing.assert_close(factual, torch.tensor([[1.0, 2.5, 8.0]]))
        torch.testing.assert_close(result, torch.tensor([[3.0, 3.5, 10.0]]))
        self.assertEqual(result[0, 0].item(), 3.0)
        torch.testing.assert_close(result, scm.counterfactual(factual, [0], [3.0]))

    def test_leaf_intervention_stays_fixed_without_changing_ancestors(self):
        scm = self._chain_scm()
        factual = scm(eps=torch.tensor([[1.0, 2.0, 3.0]]))
        result = scm.do_intervention(factual, [2], [-4.0])
        torch.testing.assert_close(result, torch.tensor([[1.0, 2.5, -4.0]]))
        self.assertEqual(result[0, 2].item(), -4.0)

    def test_ordered_multi_target_values_and_validation(self):
        scm = self._chain_scm()
        factual = scm(eps=torch.tensor([[1.0, 2.0, 3.0]]))
        result = scm.counterfactual(factual, [2, 0], [-4.0, 3.0])
        torch.testing.assert_close(result, torch.tensor([[3.0, 3.5, -4.0]]))
        with self.assertRaisesRegex(ValueError, 'duplicates'):
            scm.counterfactual(factual, [0, 0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, 'shape'):
            scm.counterfactual(factual, [0, 1], torch.zeros(3, 2))
        with self.assertRaisesRegex(ValueError, 'DAG'):
            SCM(2, torch.tensor([[0.0, 1.0], [1.0, 0.0]]), scm_type='linscm')


class ComponentSeedIndependenceTest(unittest.TestCase):
    @staticmethod
    def _full_stack(outer_seed):
        torch.manual_seed(outer_seed)
        adjacency = torch.tensor([
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ])
        model = BGM(
            latent_dim=4, conv_dim=4, image_size=64,
            enc_dist='gaussian', enc_arch='resnet18', enc_fc_size=8,
            enc_noise_dim=2, dec_dist='implicit', prior='linscm',
            num_label=3, A=adjacency, encoder_seed=101, decoder_seed=102,
            scm_seed=103,
        )
        with seeded_torch_rng(104):
            discriminator = BigJointDiscriminator(
                latent_dim=4, conv_dim=4, image_size=64, fc_size=8
            )
        return model, discriminator

    def test_all_named_model_components_are_repeatable_despite_outer_rng(self):
        first_model, first_discriminator = self._full_stack(1)
        second_model, second_discriminator = self._full_stack(9999)
        for key, value in first_model.state_dict().items():
            self.assertTrue(torch.equal(value, second_model.state_dict()[key]), key)
        for key, value in first_discriminator.state_dict().items():
            self.assertTrue(
                torch.equal(value, second_discriminator.state_dict()[key]), key
            )

    def test_encoder_and_scm_do_not_depend_on_decoder_width(self):
        adjacency = torch.zeros(4, 4)
        common = dict(
            latent_dim=6, image_size=64, enc_arch='resnet18', enc_fc_size=16, enc_noise_dim=8,
            prior='linscm', num_label=4, A=adjacency,
            encoder_seed=41, decoder_seed=42, scm_seed=43,
        )
        narrow = BGM(conv_dim=8, **common)
        wide = BGM(conv_dim=12, **common)
        for left, right in zip(narrow.encoder.state_dict().values(), wide.encoder.state_dict().values()):
            self.assertTrue(torch.equal(left, right))
        for left, right in zip(narrow.prior.state_dict().values(), wide.prior.state_dict().values()):
            self.assertTrue(torch.equal(left, right))

    def test_resolution_does_not_perturb_encoder_or_scm(self):
        adjacency = torch.zeros(4, 4)
        common = dict(
            latent_dim=6, enc_arch='resnet18', enc_fc_size=16, enc_noise_dim=8,
            prior='linscm', num_label=4, A=adjacency,
            encoder_seed=41, decoder_seed=42, scm_seed=43, conv_dim=8,
        )
        reference = BGM(image_size=64, **common)
        for resolution in (96, 128):
            with self.subTest(resolution=resolution):
                paired = BGM(image_size=resolution, **common)
                for left, right in zip(reference.encoder.state_dict().values(), paired.encoder.state_dict().values()):
                    self.assertTrue(torch.equal(left, right))
                for left, right in zip(reference.prior.state_dict().values(), paired.prior.state_dict().values()):
                    self.assertTrue(torch.equal(left, right))


if __name__ == '__main__':
    unittest.main()
