"""Conversion between the model's [-1,1] domain and the public [0,1] domain.

DEAR's generator ends in `tanh`, so every image the model produces or
consumes internally lives in [-1,1]; training requires `normalize_images`
because the discriminator and reconstruction loss assume it. Anything
crossing the package boundary (raw loaded images before normalization,
samples written to disk) uses the more common [0,1] convention instead.
`denorm` is the one place that boundary conversion happens.
"""


def denorm(x):
    """Map a [-1,1] tensor to [0,1] with a fixed affine map, not per-image min/max.

    Per-image min/max rescaling (as used for plain visualization) distorts
    absolute pixel intensities; this is the exact inverse of the
    normalization applied when images are loaded for training.
    """
    return ((x + 1) / 2).clamp_(0, 1)
