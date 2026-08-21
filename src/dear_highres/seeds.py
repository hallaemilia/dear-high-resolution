"""Component-seed resolution for DEAR training.

DEAR initializes five independent stochastic components (encoder, decoder,
causal-model prior, discriminator, data ordering) plus a training-noise
stream. Driving all of them from one shared global seed made runs sensitive
to unrelated architecture changes: a wider decoder consumes a different
number of random draws during construction, which could silently shift the
data order or noise stream of a run that otherwise looked identical.

`resolve_component_seeds` derives six independent, collision-free seeds from
one user-facing training seed by default (`seed_mode="derived"`). Public
training also accepts manually explicit separate seeds. The internal resolver
retains one historical mode for checkpoint conversion/tests:

- `legacy_shared`: historical provenance only; not a public training choice.
- `explicit_separate`: every component seed must be supplied manually.

See docs/reproducibility.md for the derivation formula and why it cannot
collide.
"""
import hashlib

import torch

COMPONENT_SEED_NAMES = (
    "encoder_seed",
    "decoder_seed",
    "scm_seed",
    "discriminator_seed",
    "data_order_seed",
    "training_noise_seed",
)

_COMPONENT_INDEX = {name: index for index, name in enumerate(COMPONENT_SEED_NAMES)}

# component_seed = (training_seed << _DERIVED_SEED_SHIFT) | component_index.
# 3 bits index the 6 components; keeping the packed value under 2**63 bounds
# the training seed to 2**60.
_DERIVED_SEED_SHIFT = 3
MAX_DERIVED_TRAINING_SEED = 2 ** (63 - _DERIVED_SEED_SHIFT)

SEED_MODES = ("derived", "legacy_shared", "explicit_separate")


def derive_runtime_seed(training_noise_seed, *coordinates):
    """Derive a stable per-operation seed from a training-noise seed.

    Training resets stochastic model operations at semantic boundaries using
    this seed. Consequently, a 128px decoder consuming more random numbers
    cannot shift the next batch's latent/encoder draws relative to a paired
    64px run. ``coordinates`` are counters/phase names, never tensor shapes.
    """
    payload = ":".join([str(int(training_noise_seed)), *map(str, coordinates)]).encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8, person=b"dear-run").digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def derive_component_seed(training_seed, component_name):
    """Deterministically derive one component seed from a training seed.

    Collision-free by construction: two components under the same training
    seed differ in the low `_DERIVED_SEED_SHIFT` bits, and two distinct
    training seeds occupy disjoint 8-wide ranges
    (``[seed * 8, seed * 8 + 5]``), so no two ``(training_seed, component)``
    pairs can ever produce the same component seed.
    """
    training_seed = int(training_seed)
    if not 0 <= training_seed < MAX_DERIVED_TRAINING_SEED:
        raise ValueError(
            "seed must lie in [0, {}) for derived component seeding".format(
                MAX_DERIVED_TRAINING_SEED
            )
        )
    return (training_seed << _DERIVED_SEED_SHIFT) | _COMPONENT_INDEX[component_name]


def resolve_component_seeds(args):
    """Resolve the six component seeds for one run from `args`.

    Reads `args.seed_mode` together with `args.seed` (derived mode) or the
    six `--<component>-seed` overrides (explicit_separate mode). Returns a
    dict of six seeds, or `None` for internal legacy provenance. Sets
    `args.component_seed_mode` for provenance and, in `derived` and
    `explicit_separate` modes, writes the resolved values back onto `args`.
    """
    mode = getattr(args, "seed_mode", "derived")
    if mode not in SEED_MODES:
        raise ValueError("seed_mode must be one of {}".format(SEED_MODES))

    if mode == "legacy_shared":
        args.component_seed_mode = "legacy_shared"
        return None

    if mode == "derived":
        training_seed = int(args.seed)
        seeds = {
            name: derive_component_seed(training_seed, name)
            for name in COMPONENT_SEED_NAMES
        }
        for name, value in seeds.items():
            setattr(args, name, value)
        args.component_seed_mode = "derived"
        return seeds

    # explicit_separate: every component seed must be supplied and distinct.
    values = {name: getattr(args, name, None) for name in COMPONENT_SEED_NAMES}
    missing = sorted(name for name, value in values.items() if value is None)
    if missing:
        raise ValueError(
            "seed_mode=explicit_separate requires all of {}; missing {}".format(
                COMPONENT_SEED_NAMES, missing
            )
        )
    normalized = {}
    for name, value in values.items():
        value = int(value)
        if not 0 <= value < 2 ** 63:
            raise ValueError("{} must lie in [0, 2**63)".format(name))
        normalized[name] = value
        setattr(args, name, value)
    if len(set(normalized.values())) != len(normalized):
        raise ValueError("Separate component seeds must be distinct")
    args.component_seed_mode = "explicit_separate"
    return normalized


class seeded_torch_rng:
    """Build one component from an isolated CPU Torch random stream.

    Forking the CPU default generator means seeding one component's
    initialization can never perturb the outer stream used for data
    ordering or training noise, no matter how many parameters that
    component happens to construct (e.g. more generator blocks at a
    higher resolution).
    """

    def __init__(self, seed=None):
        self.seed = seed
        self.context = None

    def __enter__(self):
        if self.seed is None:
            return None
        self.context = torch.random.fork_rng(devices=[])
        self.context.__enter__()
        torch.default_generator.manual_seed(int(self.seed))
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        if self.context is None:
            return False
        return self.context.__exit__(exc_type, exc_value, traceback)
