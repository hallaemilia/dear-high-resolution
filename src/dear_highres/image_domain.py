"""Conversion between the model's [-1,1] domain and the public [0,1] domain.

DEAR's generator ends in `tanh`, so native training and inference consume and
produce images in [-1,1]; training requires `normalize_images` so real/fake
discriminator inputs and reconstruction/evaluation comparisons share a domain.
Explicitly converted legacy checkpoints may record a historical [0,1]
real-image mismatch, but that path is inference-only. Anything crossing the package boundary (raw loaded images
before normalization, samples written to disk) uses the more common [0,1]
convention instead. `denorm` is the one place that generator-output boundary
conversion happens.
"""

MODEL_RANGE = (-1.0, 1.0)
PUBLIC_RANGE = (0.0, 1.0)
NORMALIZATION_METADATA = {
    "name": "tanh-minus-one-one-v1",
    "raw_range": [0.0, 1.0],
    "model_range": [-1.0, 1.0],
    "affine": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "generator_activation": "tanh",
}


def denorm(x):
    """Map a [-1,1] tensor to [0,1] with a fixed affine map, not per-image min/max.

    Per-image min/max rescaling (as used for plain visualization) distorts
    absolute pixel intensities; this is the exact inverse of the
    normalization applied when images are loaded for training.
    """
    return ((x + 1) / 2).clamp_(0, 1)


def assert_model_domain(images, *, name="images", tolerance=1e-5):
    """Fail loudly if a real or generated batch is outside ``[-1,1]``."""
    import torch

    if not torch.is_floating_point(images):
        raise TypeError("{} must be a floating-point tensor".format(name))
    if not torch.isfinite(images).all().item():
        raise ValueError("{} contains non-finite values".format(name))
    minimum = float(images.detach().min().item())
    maximum = float(images.detach().max().item())
    if minimum < MODEL_RANGE[0] - tolerance or maximum > MODEL_RANGE[1] + tolerance:
        raise ValueError(
            "{} must use the tanh model domain [-1,1], got [{:.6g},{:.6g}]".format(
                name, minimum, maximum
            )
        )
    return images
