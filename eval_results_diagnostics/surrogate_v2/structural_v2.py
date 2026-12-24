"""Model A (validated 11-feature) and Model B (corrected 16-feature) differentiable surrogates.

Leaves the original structural.py untouched for full reproducibility.
"""

import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from structural import clean_latents, match_key

ORDER_A = (
    "area_fraction edge_density mean_intensity std_intensity "
    "skew kurtosis mean_thickness mean_local_std std_local_std "
    "fractal_dim fft_energy"
).split()

ORDER_B = (
    "area_fraction edge_density mean_eccentricity mean_intensity std_intensity "
    "skew kurtosis skeleton_length skeleton_branches skeleton_endpoints "
    "mean_thickness max_thickness mean_local_std std_local_std fractal_dim fft_energy"
).split()


def _soft_erode_cross(x):
    return torch.min(
        -F.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0)),
        -F.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1)),
    )


def _soft_dilate_cross(x):
    return torch.max(
        F.max_pool2d(x, (3, 1), stride=1, padding=(1, 0)),
        F.max_pool2d(x, (1, 3), stride=1, padding=(0, 1)),
    )


def _soft_erode_sq(x):
    return -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)


def _soft_dilate_sq(x):
    return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)


def _soft_skeleton_oct(mask, iters=32):
    """Differentiable morphological skeletonization via alternating octagonal openings."""
    img = mask
    skel = torch.zeros_like(mask)
    for i in range(iters):
        if i % 2 == 0:
            er = _soft_erode_cross(img)
            op = _soft_dilate_cross(er)
        else:
            er = _soft_erode_sq(img)
            op = _soft_dilate_sq(er)
        delta = F.relu(img - op)
        skel = skel + F.relu(delta - skel * delta)
        img = er
    return skel


def _soft_dist_oct(mask, iters=72):
    """Differentiable octagonal distance transform (approximates Euclidean distance up to iters+1 px)."""
    dist = mask.clone()
    temp = mask
    for i in range(iters):
        temp = _soft_erode_cross(temp) if i % 2 == 0 else _soft_erode_sq(temp)
        dist = dist + temp
    return dist


def _component_eccentricity(mask_high):
    """Differentiable per-component eccentricity using soft-mask moments over 8-connected components.

    Component partition is extracted from (mask_high > 0.5); gradients flow continuously
    through the soft mask_high pixel weights inside every component's second central moments.
    """
    _, _, H, W = mask_high.shape
    device = mask_high.device
    hard = (mask_high[0, 0].detach() > 0.5).cpu().numpy().astype(np.uint8)
    count, labels = cv2.connectedComponents(hard, connectivity=8)
    num = count - 1
    if num <= 0:
        return mask_high.sum() * 0.0

    ys, xs = np.nonzero(labels)
    ids = torch.from_numpy(labels[ys, xs] - 1).to(device=device, dtype=torch.long)
    y_t = torch.from_numpy(ys).to(device=device, dtype=torch.float32)
    x_t = torch.from_numpy(xs).to(device=device, dtype=torch.float32)
    w = mask_high[0, 0, y_t.long(), x_t.long()]

    def scatter_sum(val):
        out = torch.zeros(num, device=device, dtype=torch.float32)
        return out.scatter_add_(0, ids, val)

    n = scatter_sum(w).clamp_min(1e-6)
    mx = scatter_sum(w * x_t) / n
    my = scatter_sum(w * y_t) / n
    dx = x_t - mx[ids]
    dy = y_t - my[ids]
    a = scatter_sum(w * dx * dx)
    b = scatter_sum(w * dy * dy)
    c = scatter_sum(w * dx * dy)
    delta = torch.sqrt((a - b) ** 2 + 4.0 * c * c + 1e-12)
    # 1-pixel components have a=b=0; smallest 2-pixel component has a+b >= 0.25.
    valid = (a + b) > 1e-3
    safe_ratio = (2.0 * delta / (a + b + delta + 1e-6)).clamp(0.0, 1.0)
    ecc = torch.where(valid, torch.sqrt(safe_ratio + 1e-12), torch.zeros_like(safe_ratio))
    return ecc.mean()


def _extract_shared_11(img, mask_low, dist_map, device):
    _, _, H, W = img.shape
    total_pixels = H * W
    eps = 1e-5

    area_fraction = torch.sum(mask_low) / total_pixels

    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device
    ).view(1, 1, 3, 3)
    grad_x = F.conv2d(img, sobel_x, padding=1)
    grad_y = F.conv2d(img, sobel_y, padding=1)
    edge_magnitude = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
    edge_density = torch.sum(torch.sigmoid((edge_magnitude - 30.0) * 0.2)) / total_pixels

    sum_mask = torch.sum(mask_low) + eps
    mean_intensity = torch.sum(img * mask_low) / sum_mask
    variance_intensity = torch.sum(((img - mean_intensity) ** 2) * mask_low) / sum_mask
    std_intensity = torch.sqrt(variance_intensity + eps)
    skew_intensity = (
        torch.sum(((img - mean_intensity) / std_intensity) ** 3 * mask_low) / sum_mask
    )
    kurt_intensity = (
        torch.sum(((img - mean_intensity) / std_intensity) ** 4 * mask_low) / sum_mask
        - 3.0
    )

    if dist_map is None:
        # Original 7-step soft distance transform for Model A (exact match to structural.py)
        dm = torch.zeros_like(img)
        temp = mask_low
        for _ in range(1, 8):
            temp = -F.max_pool2d(-temp, kernel_size=3, stride=1, padding=1)
            dm = dm + temp
        mean_thickness = 1.0 + torch.sum(dm * mask_low) / sum_mask
    else:
        mean_thickness = torch.sum(dist_map * mask_low) / sum_mask

    mean_kernel_15 = torch.ones((1, 1, 15, 15), device=device) / 225.0
    local_mean = F.conv2d(img, mean_kernel_15, padding=7)
    local_sq_mean = F.conv2d(img**2, mean_kernel_15, padding=7)
    local_std = torch.sqrt(torch.clamp(local_sq_mean - local_mean**2, min=1e-8))
    mean_local_std = torch.mean(local_std)
    std_local_std = torch.std(local_std)

    counts = []
    sizes = [2, 4, 8, 16, 32]
    for size in sizes:
        counts.append(torch.sum(F.max_pool2d(mask_low, size, stride=size)))
    x_log = torch.tensor([math.log(s) for s in sizes], device=device)
    y_log = torch.stack([torch.log(c + 1e-5) for c in counts])
    x_mean = torch.mean(x_log)
    y_mean = torch.mean(y_log)
    fractal_dim = -torch.sum((x_log - x_mean) * (y_log - y_mean)) / torch.sum(
        (x_log - x_mean) ** 2
    )

    fft_dims = torch.fft.fft2(img.squeeze(1))
    fft_shifted = torch.fft.fftshift(fft_dims)
    fft_energy = torch.mean(torch.log(torch.abs(fft_shifted) + 1.0))

    return dict(
        area_fraction=area_fraction,
        edge_density=edge_density,
        mean_intensity=mean_intensity,
        std_intensity=std_intensity,
        skew=skew_intensity,
        kurtosis=kurt_intensity,
        mean_thickness=mean_thickness,
        mean_local_std=mean_local_std,
        std_local_std=std_local_std,
        fractal_dim=fractal_dim,
        fft_energy=fft_energy,
    )


def rgb_to_luminance(rgb_bchw):
    """Differentiable BT.601 luminance matching PIL Image.convert('L'). Expects [B, 3, H, W]."""
    return (
        0.299 * rgb_bchw[:, 0:1]
        + 0.587 * rgb_bchw[:, 1:2]
        + 0.114 * rgb_bchw[:, 2:3]
    )


def extract_model_a(img_tensor, device="cuda"):
    """Model A: 11 validated descriptors (exact formulas from structural.py)."""
    img = img_tensor.to(device).float()
    mask_low = torch.sigmoid((100.0 - img) * 0.5)
    feats = _extract_shared_11(img, mask_low, None, device)
    return torch.stack([feats[k] for k in ORDER_A])


def extract_model_b(img_tensor, device="cuda"):
    """Model B: 11 validated descriptors + 5 corrected morphological descriptors.

    Uses 99.5 / 49.5 threshold midpoints to match strict uint8 (<100, <50) masks.
    When called via structural_loss_v2(..., mode='B'), input is BT.601 luminance.
    """
    img = img_tensor.to(device).float()
    mask_low = torch.sigmoid((99.5 - img) * 0.5)
    mask_high = torch.sigmoid((49.5 - img) * 0.5)

    dist_map = _soft_dist_oct(mask_low, iters=72)
    feats = _extract_shared_11(img, mask_low, dist_map, device)

    feats["mean_eccentricity"] = _component_eccentricity(mask_high)
    feats["max_thickness"] = torch.max(dist_map)

    skel = _soft_skeleton_oct(mask_low, iters=32)
    neighbor_kernel = torch.ones((1, 1, 3, 3), device=device)
    neighbor_kernel[0, 0, 1, 1] = 0.0
    neighbor_count = F.conv2d(skel, neighbor_kernel, padding=1) * skel
    feats["skeleton_length"] = torch.sum(skel)
    feats["skeleton_endpoints"] = torch.sum(
        skel * torch.exp(-(((neighbor_count - 1.0) / 0.35) ** 2))
    )
    feats["skeleton_branches"] = torch.sum(
        skel * torch.sigmoid((neighbor_count - 2.5) * 16.0)
    )

    return torch.stack([feats[k] for k in ORDER_B])


def structural_loss_v2(
    vae,
    scheduler,
    noisy,
    prediction,
    steps,
    captions,
    profiles,
    maximum,
    *,
    mode="B",
    hinge=True,
):
    """Drop-in replacement for structural.structural_loss supporting mode='A' (11) or 'B' (16)."""
    order = ORDER_A if mode == "A" else ORDER_B
    extractor = extract_model_a if mode == "A" else extract_model_b
    keys = [match_key(c, profiles) for c in captions]
    idx = (steps < maximum).nonzero().flatten()
    if not len(idx):
        return prediction.new_zeros((), dtype=torch.float32)
    alpha = (
        scheduler.alphas_cumprod.to(steps.device)[steps[idx]].float().view(-1, 1, 1, 1)
    )
    z = clean_latents(
        noisy[idx].float(),
        prediction[idx].float(),
        alpha,
        scheduler.config.prediction_type,
    )
    decoded = vae.decode((z / vae.config.scaling_factor).to(vae.dtype)).sample
    rgb = ((decoded.float() + 1) * 127.5).clamp(0, 255)
    gray = rgb.mean(1, keepdim=True) if mode == "A" else rgb_to_luminance(rgb)
    values = torch.stack([extractor(im[None], im.device) for im in gray])
    targets = values.new_tensor(
        [
            [
                [profiles[keys[i]][name][field] for field in ("mean", "std")]
                for name in order
            ]
            for i in idx.tolist()
        ]
    )
    deviation = (values - targets[:, :, 0]) / targets[:, :, 1].clamp_min(1e-5)
    squared_z = (torch.relu(deviation.abs() - 1.0) if hinge else deviation).square()
    tail = 16.0 + torch.sqrt((squared_z - 16.0).clamp_min(0) + 1e-6)
    valid = targets[:, :, 1] >= 1e-5
    terms = torch.where(squared_z <= 16, squared_z, tail)
    return ((terms * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()
