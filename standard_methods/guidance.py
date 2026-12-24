"""Library and literature based 14-term objective for one 512px RGB field."""
from pathlib import Path

import cv2
import numpy as np
import torch
from kornia.color import rgb_to_grayscale
from kornia.filters import spatial_gradient
from monai.losses.cldice import soft_erode, soft_skel
from torch.nn import functional as F
from torchvision.transforms.functional import pad

from structural import clean_latents, match_key

ORDER = (
    "area_fraction edge_density mean_intensity std_intensity skew kurtosis "
    "mean_thickness mean_local_std std_local_std fractal_dim fft_energy "
    "mean_eccentricity skeleton_length max_thickness"
).split()
VERSION = "library14-v1"
ROOT = Path(__file__).resolve().parent
MIN_MASS = 1.0


def octagonal_distance(mask):
    """Rosenfeld-Pfaltz alternating 4/8 neighborhoods, extended to soft sets."""
    depth = layer = mask
    for step in range(72):
        if step % 2 == 0:
            layer = soft_erode(layer)
        else:
            layer = -F.max_pool2d(-layer, 3, 1, 1)
        depth = depth + layer
    return depth


def eccentricity(core):
    """OpenCV labels are fixed for backward. Weighted spatial moments carry gradients."""
    binary = (core[0, 0].detach() > 0.5).cpu().numpy().astype(np.uint8)
    count, labels = cv2.connectedComponents(binary, connectivity=8)
    if count == 1:
        return core.sum() * 0, False
    y, x = np.nonzero(labels)
    indexes = torch.as_tensor(labels[y, x] - 1, device=core.device, dtype=torch.long)
    y = torch.as_tensor(y, device=core.device)
    x = torch.as_tensor(x, device=core.device)
    weights = core[0, 0, y, x]

    def sums(v):
        return torch.zeros(count - 1, device=core.device).scatter_add_(0, indexes, v)

    masses = sums(weights)
    dx = x - (sums(weights * x) / masses)[indexes]
    dy = y - (sums(weights * y) / masses)[indexes]
    xx, yy, xy = sums(weights * dx.square()), sums(weights * dy.square()), sums(weights * dx * dy)
    # Eigenvalue difference of a symmetric 2x2 inertia tensor. vector_norm
    # uses a zero subgradient for isotropic components, including singletons.
    delta = torch.linalg.vector_norm(torch.stack([xx - yy, 2 * xy]), dim=0)
    ratio = (2 * delta / (xx + yy + delta).clamp_min(1e-8)).clamp(0, 1)
    values = torch.where(ratio > 0, ratio.clamp_min(1e-12).sqrt(), 0.0)
    return values.mean(), (xx + yy > 1e-3).any()


def soft_moments(gray, mask):
    # Normalize first. Empty and near-empty sets cannot define conditional moments.
    mass = mask.sum()
    weights = mask / mass.clamp_min(MIN_MASS)
    mean = (gray * weights).sum()
    residual = gray - mean
    variance = (weights * residual.square()).sum()
    sd = variance.clamp_min(1e-8).sqrt()
    standardized = residual / sd
    usable = mass >= MIN_MASS
    varying = usable & (variance > 1e-8)
    return (
        torch.where(usable, mean, 0.0),
        torch.where(varying, sd, 0.0),
        torch.where(varying, (weights * standardized.pow(3)).sum(), 0.0),
        torch.where(varying, (weights * standardized.pow(4)).sum() - 3, 0.0),
    ), usable, varying


def local_statistics(gray):
    # Symmetric padding includes the edge pixel, like OpenCV BORDER_REFLECT.
    window = pad(gray.double(), [7, 7, 7, 7], padding_mode="symmetric")
    first, second = F.avg_pool2d(torch.cat([window, window.square()], 1), 15, 1).unbind(1)
    variance = (second - first.square()).clamp_min(0)
    local = torch.where(variance > 1e-10, variance.clamp_min(1e-10).sqrt(), 0.0)
    return local.mean().float(), local.std(correction=0).float()


def soft_box_slope(mask):
    scales = (2, 4, 8, 16, 32)
    counts = torch.stack([F.max_pool2d(mask, size).sum() for size in scales])
    x = mask.new_tensor(scales).log()
    centered = x - x.mean()
    return -(centered * counts.clamp_min(1e-8).log()).sum() / centered.square().sum()


def features(rgb):
    """Input shape [1,3,512,512], RGB [0,255]. Return values and validity mask."""
    if rgb.shape != (1, 3, 512, 512):
        raise ValueError("Expected one 512 x 512 RGB field")
    gray = rgb_to_grayscale(rgb.float())
    mask = torch.sigmoid((99.5 - gray) * 0.5)
    core = torch.sigmoid((49.5 - gray) * 0.5)
    moments, usable, varying = soft_moments(gray, mask)
    ecc, valid_core = eccentricity(core)
    distance = octagonal_distance(mask)
    gradient = spatial_gradient(gray, mode="sobel", normalized=False)
    magnitude = torch.linalg.vector_norm(gradient, dim=2)
    density = torch.sigmoid((magnitude - 30) * 0.2).mean()
    mean_depth = (mask * distance).sum() / mask.sum().clamp_min(MIN_MASS)
    local_mean, local_sd = local_statistics(gray)
    spectrum = torch.fft.fft2(gray).abs().log1p().mean()
    skeleton = soft_skel(mask, iter_=32).sum()
    values = torch.stack([mask.mean(), density, *moments, mean_depth, local_mean,
                          local_sd, soft_box_slope(mask), spectrum, ecc, skeleton, distance.max()])
    valid = torch.ones_like(values, dtype=torch.bool)
    valid[2:4] = usable
    valid[4:6] = varying
    valid[6] = valid[9] = valid[12] = valid[13] = usable
    valid[11] = valid_core
    return torch.where(valid, values, 0.0), valid


def penalty(values, valid, profile):
    if profile.get("version") != VERSION:
        raise ValueError("Incompatible profile. Calibrate this objective before use.")
    stats = values.new_tensor([[profile[name]["mean"], profile[name]["std"]] for name in ORDER])
    mu, sd = stats.T
    use = valid & (sd >= 1e-5)
    z2 = F.relu(((values - mu) / sd.clamp_min(1e-5)).abs() - 1).square()
    tail = 16 + ((z2 - 16).clamp_min(0) + 1e-6).sqrt()
    terms = torch.where(z2 <= 16, z2, tail)
    return torch.where(use, terms, 0.0).sum() / use.sum().clamp_min(1)


def loss(vae, sched, noisy, pred, t, captions, profiles, maximum, *, hinge, mode):
    if not hinge or len(t) != 1 or mode != "B" or maximum != 200:
        raise ValueError("Expected single-image Model B with the one-SD hinge and t < 200")
    key = match_key(captions[0], profiles)
    if t.item() >= maximum:
        return pred.new_zeros((), dtype=torch.float32)
    alpha = sched.alphas_cumprod.to(t.device)[t].float().view(-1, 1, 1, 1)
    latent = clean_latents(noisy.float(), pred.float(), alpha, sched.config.prediction_type)
    decoded = vae.decode((latent / vae.config.scaling_factor).to(vae.dtype)).sample
    rgb = ((decoded.float() + 1) * 127.5).clamp(0, 255)
    return penalty(*features(rgb), profiles[key])
