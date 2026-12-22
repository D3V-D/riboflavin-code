import math

import torch
import torch.nn.functional as F


def extract_differentiable_features(img_tensor, device="cuda"):
    """
    Expects input shape: [1, 1, H, W], values normalized between 0.0 and 255.0.
    Gradients flow back uninterruptedly through all features.
    """
    img = img_tensor.to(device).float()
    _, _, H, W = img.shape
    total_pixels = H * W
    k = 0.5  # Sigmoid sharpness for soft thresholds

    # 1. Soft Thresholding Masks
    mask_low = torch.sigmoid((100.0 - img) * k)
    mask_high = torch.sigmoid((50.0 - img) * k)

    # 2. Area & Edge Features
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
    soft_edges = torch.sigmoid((edge_magnitude - 30.0) * 0.2)
    edge_density = torch.sum(soft_edges) / total_pixels

    x_coords = torch.linspace(-1, 1, W, device=device).view(1, 1, 1, -1).expand_as(img)
    y_coords = torch.linspace(-1, 1, H, device=device).view(1, 1, -1, 1).expand_as(img)
    mu_x = torch.sum(mask_high * x_coords) / (torch.sum(mask_high) + 1e-5)
    mu_y = torch.sum(mask_high * y_coords) / (torch.sum(mask_high) + 1e-5)
    m20 = torch.sum(mask_high * (x_coords - mu_x) ** 2)
    m02 = torch.sum(mask_high * (y_coords - mu_y) ** 2)
    m11 = torch.sum(mask_high * (x_coords - mu_x) * (y_coords - mu_y))
    common_term = torch.sqrt((m20 - m02) ** 2 + 4 * m11**2 + 1e-8)
    mean_eccentricity = common_term / (m20 + m02 + common_term + 1e-8)

    # 4. Intensity Statistics
    eps = 1e-5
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

    # 5. Skeletonization (Soft Min Pooling)
    thinned = mask_low
    for _ in range(3):
        thinned = -F.max_pool2d(-thinned, kernel_size=3, stride=1, padding=1)
    skeleton_length = torch.sum(thinned)
    neighbor_kernel = torch.ones((1, 1, 3, 3), device=device)
    neighbor_kernel[0, 0, 1, 1] = 0.0
    neighbor_count = F.conv2d(thinned, neighbor_kernel, padding=1) * thinned
    num_endpoints = torch.sum(
        thinned * torch.sigmoid((1.5 - torch.abs(neighbor_count - 1.0)) * 5.0)
    )
    num_branches = torch.sum(torch.sigmoid((neighbor_count - 2.5) * 5.0))

    # 6. Distance Transform (Soft Multi-scale Erosion)
    dist_map = torch.zeros_like(img)
    temp = mask_low
    for _ in range(1, 8):
        temp = -F.max_pool2d(-temp, kernel_size=3, stride=1, padding=1)
        dist_map += temp
    mean_thickness = 1.0 + torch.sum(dist_map * mask_low) / sum_mask
    max_thickness = torch.max(dist_map)

    # 7. Local Variance Texture Filter
    mean_kernel_15 = torch.ones((1, 1, 15, 15), device=device) / 225.0
    local_mean = F.conv2d(img, mean_kernel_15, padding=7)
    local_sq_mean = F.conv2d(img**2, mean_kernel_15, padding=7)
    local_std = torch.sqrt(torch.clamp(local_sq_mean - local_mean**2, min=1e-8))
    mean_local_std = torch.mean(local_std)
    std_local_std = torch.std(local_std)

    # 8. Box-Counting Fractal Dimension
    counts = []
    sizes = [2, 4, 8, 16, 32]
    for size in sizes:
        downsampled = F.max_pool2d(mask_low, size, stride=size)
        counts.append(torch.sum(downsampled))
    x_log = torch.tensor([math.log(s) for s in sizes], device=device)
    y_log = torch.stack([torch.log(c + 1e-5) for c in counts])
    x_mean = torch.mean(x_log)
    y_mean = torch.mean(y_log)
    slope = torch.sum((x_log - x_mean) * (y_log - y_mean)) / torch.sum(
        (x_log - x_mean) ** 2
    )
    fractal_dim = -slope

    # 9. FFT Frequency Spectrum
    fft_dims = torch.fft.fft2(img.squeeze(1))
    fft_shifted = torch.fft.fftshift(fft_dims)
    fft_magnitude = torch.log(torch.abs(fft_shifted) + 1.0)
    fft_energy = torch.mean(fft_magnitude)

    # Assemble Output Tensors
    core_features = torch.stack(
        [
            area_fraction,
            edge_density,
            mean_eccentricity,
            mean_intensity,
            std_intensity,
            skew_intensity,
            kurt_intensity,
            skeleton_length,
            num_branches,
            num_endpoints,
            mean_thickness,
            max_thickness,
            mean_local_std,
            std_local_std,
            fractal_dim,
            fft_energy,
        ]
    )
    return core_features


ORDER = (
    "area_fraction edge_density mean_eccentricity mean_intensity std_intensity "
    "skew kurtosis skeleton_length skeleton_branches skeleton_endpoints "
    "mean_thickness max_thickness mean_local_std std_local_std fractal_dim fft_energy"
).split()


def match_key(caption, profiles):
    import re

    # CLIP splits digits and punctuation into separate tokens.
    compact = re.sub(r"\s+", "", caption.lower())
    m = re.search(r"concentration(\d+(?:\.\d+)?)", compact)
    t = re.search(r"type_?(\d+)", compact)
    if not m or ("type" in compact and not t):
        raise ValueError(f"Malformed caption {caption!r}")
    key = f"{float(m[1]):g}" + (f"_type_{int(t[1])}" if t else "")
    if key not in profiles:
        raise ValueError(f"No baseline for {key} in {caption!r}")
    return key


def clean_latents(noisy, prediction, alpha, kind):
    a, b = alpha.sqrt(), (1 - alpha).sqrt()
    if kind == "epsilon":
        return (noisy - b * prediction) / a
    if kind == "v_prediction":
        return a * noisy - b * prediction
    raise ValueError(kind)


def structural_loss(
    vae, scheduler, noisy, prediction, steps, captions, profiles, maximum, *, hinge=False
):
    keys = [match_key(c, profiles) for c in captions]
    idx = (steps < maximum).nonzero().flatten()
    if not len(idx):
        return prediction.new_zeros(2, dtype=torch.float32)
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

    with torch.autocast('cuda',enabled=False):
        rgb=((decoded.float()+1)*127.5).clamp(0,255)
        lum=(rgb*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1)
        lum=lum+(lum.round()-lum).detach()
        penalties=[]
        for im,i in zip(lum,idx.tolist()):
            values=sp.calc(im)
            mu,sd=values.new_tensor(targets_ph[keys[i]])
            z=(values-mu)/sd.clamp_min(1e-8)
            terms=(1+z.square()).sqrt()-1
            penalties.append(torch.stack([terms[ids].mean() for ids in families]).mean())
        phys=torch.stack(penalties).mean()
    if os.environ['PILOT_ARM']=='physics':
        return torch.stack([phys,phys.new_zeros(())])
    gray = ((decoded.float() + 1) * 127.5).clamp(0, 255).mean(1, keepdim=True)
    values = torch.stack(
        [extract_differentiable_features(im[None], im.device) for im in gray]
    )
    targets = values.new_tensor(
        [
            [
                [profiles[keys[i]][name][field] for field in ("mean", "std")]
                for name in ORDER
            ]
            for i in idx.tolist()
        ]
    )
    deviation = (
        (values - targets[:, :, 0]) / targets[:, :, 1].clamp_min(1e-5)
    )
    squared_z = (torch.relu(deviation.abs() - 1.0) if hinge else deviation).square()
    # Both branches of torch.where are evaluated.
    tail = 16.0 + torch.sqrt((squared_z - 16.0).clamp_min(0) + 1e-6)
    # Saturated max_thickness has effectively zero variance in some cohorts.
    valid = targets[:, :, 1] >= 1e-5
    terms = torch.where(squared_z <= 16, squared_z, tail)
    feat=((terms * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()
    return torch.stack([phys,feat])

import os,json,spatial_gpu as sp
from pathlib import Path
targets_ph=json.loads(Path(__file__).with_name('targets.json').read_text())
families=[[sp.names.index(v) for v in sp.groups[g]] for g in ['direction','spectrum','curvature']]
for attr in ['iy','ix','overlap','wt','bins']:
    setattr(sp,attr,getattr(sp,attr).cuda())
