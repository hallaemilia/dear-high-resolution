"""Discriminator output shape, generator resolution construction, and component-seed isolation."""
import unittest

import torch

from dear_highres.bgm import BGM, BigJointDiscriminator
from dear_highres.sagan import Discriminator, Generator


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


class ComponentSeedIndependenceTest(unittest.TestCase):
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
        model_64 = BGM(image_size=64, **common)
        model_128 = BGM(image_size=128, **common)
        for left, right in zip(model_64.encoder.state_dict().values(), model_128.encoder.state_dict().values()):
            self.assertTrue(torch.equal(left, right))
        for left, right in zip(model_64.prior.state_dict().values(), model_128.prior.state_dict().values()):
            self.assertTrue(torch.equal(left, right))


if __name__ == '__main__':
    unittest.main()
