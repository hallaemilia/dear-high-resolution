"""Component-seed derivation, collision-freedom, and RNG isolation."""
import unittest
from argparse import Namespace

import torch

from dear_highres.seeds import (
    COMPONENT_SEED_NAMES,
    derive_component_seed,
    resolve_component_seeds,
    seeded_torch_rng,
)


class DerivedSeedCollisionTest(unittest.TestCase):
    def test_derived_seeds_are_pairwise_distinct_within_one_training_seed(self):
        for training_seed in (0, 1, 51, 12345, 2 ** 40):
            seeds = [derive_component_seed(training_seed, name) for name in COMPONENT_SEED_NAMES]
            self.assertEqual(len(set(seeds)), len(seeds), msg=training_seed)

    def test_derived_seeds_never_collide_across_distinct_training_seeds(self):
        seen = {}
        for training_seed in range(0, 200):
            for name in COMPONENT_SEED_NAMES:
                value = derive_component_seed(training_seed, name)
                self.assertNotIn(value, seen, msg=(training_seed, name, seen.get(value)))
                seen[value] = (training_seed, name)

    def test_out_of_range_training_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            derive_component_seed(-1, 'encoder_seed')
        with self.assertRaises(ValueError):
            derive_component_seed(2 ** 62, 'encoder_seed')


class ResolveComponentSeedsTest(unittest.TestCase):
    @staticmethod
    def _args(seed_mode, seed=51, **overrides):
        values = {name: None for name in COMPONENT_SEED_NAMES}
        values.update(overrides)
        return Namespace(seed_mode=seed_mode, seed=seed, **values)

    def test_derived_mode_is_default_and_produces_six_distinct_seeds(self):
        args = self._args('derived', seed=51)
        seeds = resolve_component_seeds(args)
        self.assertEqual(set(seeds), set(COMPONENT_SEED_NAMES))
        self.assertEqual(len(set(seeds.values())), 6)
        self.assertEqual(args.component_seed_mode, 'derived')
        for name in COMPONENT_SEED_NAMES:
            self.assertEqual(getattr(args, name), seeds[name])

    def test_legacy_shared_mode_returns_none(self):
        args = self._args('legacy_shared')
        self.assertIsNone(resolve_component_seeds(args))
        self.assertEqual(args.component_seed_mode, 'legacy_shared')

    def test_explicit_separate_requires_all_six_and_rejects_duplicates(self):
        partial = self._args('explicit_separate', encoder_seed=1)
        with self.assertRaisesRegex(ValueError, 'requires all of'):
            resolve_component_seeds(partial)

        duplicate = self._args(
            'explicit_separate',
            **{name: index for index, name in enumerate(COMPONENT_SEED_NAMES)},
        )
        duplicate.decoder_seed = duplicate.encoder_seed
        with self.assertRaisesRegex(ValueError, 'must be distinct'):
            resolve_component_seeds(duplicate)

        explicit = self._args(
            'explicit_separate',
            **{name: index + 10 for index, name in enumerate(COMPONENT_SEED_NAMES)},
        )
        resolved = resolve_component_seeds(explicit)
        self.assertEqual(tuple(resolved), COMPONENT_SEED_NAMES)
        self.assertEqual(explicit.component_seed_mode, 'explicit_separate')

    def test_unknown_seed_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_component_seeds(self._args('bogus'))


class SeededTorchRngIsolationTest(unittest.TestCase):
    def test_component_initialization_does_not_move_outer_torch_stream(self):
        torch.manual_seed(901)
        before = torch.get_rng_state().clone()
        with seeded_torch_rng(123):
            first = torch.rand(4)
        after = torch.get_rng_state()
        with seeded_torch_rng(123):
            second = torch.rand(4)
        self.assertTrue(torch.equal(before, after))
        self.assertTrue(torch.equal(first, second))

    def test_none_seed_is_a_no_op(self):
        torch.manual_seed(5)
        before = torch.get_rng_state().clone()
        with seeded_torch_rng(None):
            pass
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
