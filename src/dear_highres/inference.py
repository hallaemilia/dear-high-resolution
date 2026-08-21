"""Shared, deterministic inference primitives for DEAR high-resolution.

Reconstruction, sampling, counterfactual generation, and lightweight
evaluation call this module rather than maintaining dataset-specific copies.
Model tensors stay in ``[-1, 1]``; only image-writing helpers cross to the
public ``[0, 1]`` domain.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .image_domain import denorm
from .seeds import derive_runtime_seed

@contextmanager
def isolated_torch_rng(seed, device=None):
    """Seed an operation and restore every available Torch RNG afterwards."""
    seed = int(seed)
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps_state = None
    mps = getattr(torch, "mps", None)
    if mps is not None and hasattr(mps, "get_rng_state"):
        try:
            mps_state = mps.get_rng_state()
        except RuntimeError:
            mps_state = None
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if mps is not None and hasattr(mps, "manual_seed"):
            try:
                mps.manual_seed(seed)
            except RuntimeError:
                pass
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        if mps_state is not None and hasattr(mps, "set_rng_state"):
            mps.set_rng_state(mps_state)


def encode_deterministic(model, images, *, seed=0):
    """Encode once, using a mean for Gaussian encoders and a seeded draw otherwise."""
    model = model.module if isinstance(model, torch.nn.DataParallel) else model
    with isolated_torch_rng(seed, images.device):
        if getattr(model, "enc_dist", None) == "gaussian":
            return model.encode(images, mean=True)
        return model.encode(images)


def decode_deterministic(model, latents, *, seed=0):
    """Decode under an isolated seed, important for implicit noise injection."""
    model = model.module if isinstance(model, torch.nn.DataParallel) else model
    with isolated_torch_rng(seed, latents.device):
        return model.decode(latents)


def reconstruct_batch(model, images, *, seed=0):
    """Return deterministic reconstructions without perturbing the caller's RNG."""
    encode_seed = derive_runtime_seed(seed, "inference", "reconstruct", "encode")
    decode_seed = derive_runtime_seed(seed, "inference", "reconstruct", "decode")
    latents = encode_deterministic(model, images, seed=encode_seed)
    return decode_deterministic(model, latents, seed=decode_seed), latents


def sample_latents(prior, count, latent_dim, *, seed=0, device="cpu"):
    with isolated_torch_rng(seed, device):
        if prior == "uniform":
            return torch.rand(count, latent_dim, device=device) * 2 - 1
        return torch.randn(count, latent_dim, device=device)


def generate_deterministic(model, exogenous, *, seed=0):
    """Generate through the configured prior, including the learned SCM transform."""
    model = model.module if isinstance(model, torch.nn.DataParallel) else model
    with isolated_torch_rng(seed, exogenous.device):
        return model(z=exogenous)


def sample_batch(model, count, *, prior, latent_dim, seed=0, device="cpu"):
    exogenous_seed = derive_runtime_seed(seed, "inference", "sample", "exogenous")
    generator_seed = derive_runtime_seed(seed, "inference", "sample", "generator")
    exogenous = sample_latents(
        prior, count, latent_dim, seed=exogenous_seed, device=device
    )
    return generate_deterministic(model, exogenous, seed=generator_seed), exogenous


@dataclass(frozen=True)
class CounterfactualResult:
    factual_reconstruction: torch.Tensor
    counterfactual: torch.Tensor
    factual_latent: torch.Tensor
    counterfactual_latent: torch.Tensor
    interventions: dict


def counterfactual_batch(model, images, interventions, factor_names, *, seed=0):
    """Generate paired counterfactuals with abduction-action-prediction.

    ``interventions`` maps configured factor names to scalar values in learned
    latent coordinates. The input is encoded exactly once. Baseline and
    intervention decodes reuse the same isolated decoder seed, so differences
    cannot be caused by implicit generator noise. An empty mapping is an exact
    no-op and returns a clone of the factual reconstruction.
    """
    model = model.module if isinstance(model, torch.nn.DataParallel) else model
    factor_names = tuple(factor_names)
    unknown = sorted(set(interventions) - set(factor_names))
    if unknown:
        raise ValueError("Unknown intervention factors: {}".format(unknown))
    encode_seed = derive_runtime_seed(seed, "inference", "counterfactual", "encode")
    paired_decode_seed = derive_runtime_seed(
        seed, "inference", "counterfactual", "paired-decode"
    )
    latents = encode_deterministic(model, images, seed=encode_seed)
    factual = decode_deterministic(model, latents, seed=paired_decode_seed)
    if not interventions:
        return CounterfactualResult(
            factual, factual.clone(), latents, latents.clone(), {}
        )

    causal_dim = len(factor_names)
    causal = latents[:, :causal_dim]
    indexed = [(factor_names.index(name), value) for name, value in interventions.items()]
    if hasattr(model, "prior") and hasattr(model.prior, "counterfactual"):
        causal_cf = model.prior.counterfactual(
            causal,
            [index for index, _value in indexed],
            [value for _index, value in indexed],
        )
    else:
        causal_cf = causal.clone()
        for index, value in indexed:
            causal_cf[:, index] = torch.as_tensor(
                value, dtype=causal_cf.dtype, device=causal_cf.device
            )
    latent_cf = torch.cat((causal_cf, latents[:, causal_dim:]), dim=1)
    counterfactual = decode_deterministic(
        model, latent_cf, seed=paired_decode_seed
    )
    return CounterfactualResult(
        factual, counterfactual, latents, latent_cf, dict(interventions)
    )


def reconstruction_metrics(model, loader, *, device="cpu", seed=0, max_batches=0):
    """Compute lightweight reconstruction MAE/MSE/PSNR in the public [0,1] domain."""
    absolute_sum = 0.0
    squared_sum = 0.0
    element_count = 0
    image_count = 0
    with torch.no_grad():
        for batch_index, (images, _labels) in enumerate(loader):
            if max_batches and batch_index >= int(max_batches):
                break
            images = images.to(device)
            reconstructed, _ = reconstruct_batch(model, images, seed=int(seed) + batch_index)
            error_01 = (reconstructed - images) / 2.0
            absolute_sum += error_01.abs().sum().item()
            squared_sum += error_01.square().sum().item()
            element_count += error_01.numel()
            image_count += images.shape[0]
    if element_count == 0:
        raise ValueError("Evaluation loader yielded no images")
    mae = absolute_sum / element_count
    mse = squared_sum / element_count
    psnr = float("inf") if mse == 0 else -10.0 * float(np.log10(mse))
    return {
        "images": int(image_count),
        "elements": int(element_count),
        "mae_01": float(mae),
        "mse_01": float(mse),
        "psnr_db": psnr,
    }


def interleave_recon_grid(images, reconstructions):
    """Interleave real and reconstructed tensors so adjacent columns form pairs."""
    if images.shape != reconstructions.shape:
        raise ValueError("real and reconstructed image batches must have identical shapes")
    paired = torch.empty(
        images.shape[0] * 2, *images.shape[1:], dtype=images.dtype, device=images.device
    )
    paired[0::2] = images
    paired[1::2] = reconstructions
    return paired


def counterfactual_grid(images, factual, counterfactual):
    """Return input/factual-reconstruction/counterfactual triplets."""
    if images.shape != factual.shape or images.shape != counterfactual.shape:
        raise ValueError("counterfactual grid batches must have identical shapes")
    result = torch.empty(
        images.shape[0] * 3, *images.shape[1:], dtype=images.dtype, device=images.device
    )
    result[0::3] = images
    result[1::3] = factual
    result[2::3] = counterfactual
    return result


def save_grid_01(images_01, path, nrow=8):
    """Save public-domain `[0,1]` images with one deterministic Pillow writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = images_01.clamp(0, 1)
    if data.ndim == 3:
        data = data.unsqueeze(0)
    n_images, channels, height, width = data.shape
    nrow = max(1, min(int(nrow), n_images))
    ncol = int(np.ceil(n_images / nrow))
    if channels == 1:
        grid = np.zeros((ncol * height, nrow * width), dtype=np.uint8)
    else:
        grid = np.zeros((ncol * height, nrow * width, 3), dtype=np.uint8)
    for index, image in enumerate(data):
        row, column = divmod(index, nrow)
        tile = (image * 255).round().to(torch.uint8).numpy()
        tile = tile[0] if channels == 1 else np.transpose(tile[:3], (1, 2, 0))
        grid[row * height:(row + 1) * height,
             column * width:(column + 1) * width] = tile
    Image.fromarray(grid).save(path)
    return path


def save_grid(model_domain_images, path, nrow=8):
    """Save model-domain images after the fixed affine denormalization."""
    images_01 = denorm(model_domain_images.detach().cpu().float())
    return save_grid_01(images_01, path, nrow=nrow)
