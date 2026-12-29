"""Versioned evaluation of one prepared RGB field. See METHODS.md for units and sources."""
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage, stats
from skimage import measure, morphology
from skimage.feature import graycomatrix, graycoprops

from features import CORE_THRES, THRES, NAMES as LEGACY_NAMES, gabor_kernels, prepare

# Keep the historical squared-log spectrum distinct from fractional Fourier power.
NAMES = ["high_freq_power_fraction" if f == "high_freq_fft_ratio" else f for f in LEGACY_NAMES]
ORIGINAL_61, HELDOUT_10 = NAMES[:61], NAMES[61:]
REDUCED_63 = [f for f in NAMES if not (f.startswith("gabor_") and f.endswith("_mean"))]
assert len(REDUCED_63) == 63


def component_features(mask):
    labels = measure.label(mask, connectivity=2)
    if not labels.max():
        return 0.0, 0.0, 0.0
    props = measure.regionprops_table(
        labels, properties=("area", "solidity", "axis_major_length", "axis_minor_length")
    )
    aspect = props["axis_major_length"] / np.maximum(props["axis_minor_length"], 1.0)
    return props["solidity"].mean(), aspect.mean(), props["area"].max() / mask.sum()


def box_features(mask):
    if not mask.any():
        return 0.0, 0.0
    scales = (2, 4, 8, 16, 32)
    counts, lacunarity = [], []
    for scale in scales:
        mass = measure.block_reduce(mask, (scale, scale), func=np.sum).astype(float)
        counts.append(np.count_nonzero(mass))
        if scale >= 8:
            lacunarity.append(np.mean(mass ** 2) / mass.mean() ** 2)
    slope = stats.linregress(np.log(scales), np.log(counts)).slope
    return float(np.clip(-slope, 0, 2)), np.mean(lacunarity)


def orientation_coherence(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    xx, yy, xy = [cv2.GaussianBlur(v, (0, 0), 1.5) for v in (gx * gx, gy * gy, gx * gy)]
    return np.mean(np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-8))


def fourier(gray):
    amplitude = np.abs(np.fft.fft2(gray))
    power = amplitude ** 2
    fy, fx = (np.fft.fftfreq(n) for n in gray.shape)
    high = np.hypot(fy[:, None], fx[None, :]) > 0.25
    fraction = power[high].sum() / power.sum() if power.any() else 0.0
    return np.log1p(amplitude).mean(), fraction


def extract(path):
    return extract_prepared(prepare(Path(path)))


def extract_prepared(rgb, masks=None, *, final_schema=False):
    """Allow cached 512-pixel decodes and external residual masks without changing historical callers."""
    gray = np.array(rgb.convert("L"))
    image = gray.astype(float)
    mask, dense = (gray < THRES, gray < CORE_THRES) if masks is None else masks
    core = measure.label(dense, connectivity=2)
    components = measure.regionprops_table(core, properties=("area", "eccentricity"))
    count = len(components["area"])
    foreground = image[mask]
    sd = foreground.std() if foreground.size else 0.0

    skeleton = morphology.skeletonize(mask, method="zhang")
    neighbors = ndimage.generate_binary_structure(2, 2).astype(np.uint8)
    neighbors[1, 1] = 0
    degree = ndimage.convolve(skeleton.astype(np.uint8), neighbors, mode="constant")[skeleton]
    junctions = np.count_nonzero(degree >= 3)
    length = len(degree)
    distance = ndimage.distance_transform_edt(mask)[mask]
    glcm = graycomatrix(gray, [1], [0], levels=256, symmetric=True, normed=True)
    local_mean = cv2.blur(image, (15, 15), borderType=cv2.BORDER_REFLECT)
    local_second = cv2.blur(image ** 2, (15, 15), borderType=cv2.BORDER_REFLECT)
    local_sd = np.sqrt(np.maximum(local_second - local_mean ** 2, 0))
    dimension, lacunarity = box_features(mask)
    log_amplitude, high_fraction = fourier(gray)
    values = [
        mask.mean(), np.mean(cv2.Canny(gray, 50, 150) > 0), count,
        components["area"].mean() if count else 0.0,
        components["eccentricity"].mean() if count else 0.0,
        foreground.mean() if foreground.size else 0.0, sd,
        stats.skew(foreground) if sd else 0.0,
        stats.kurtosis(foreground, fisher=True) if sd else 0.0,
        length, junctions, np.count_nonzero(degree == 1),
        distance.mean() if distance.size else 0.0, distance.max() if distance.size else 0.0,
        *[graycoprops(glcm, prop).item() for prop in ("contrast", "energy", "correlation")],
        local_sd.mean(), local_sd.std(), dimension, log_amplitude,
    ]
    for kernel in gabor_kernels:
        response = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT)
        deviation = response.std()
        values.extend([response.mean(), deviation, np.mean(response ** 2), response.max(),
                       stats.skew(response.ravel()) if deviation > 1e-12 else 0.0])
    lab_b = cv2.cvtColor(np.asarray(rgb, np.float32) / 255, cv2.COLOR_RGB2LAB)[:, :, 2]
    values.extend([
        *component_features(mask), measure.euler_number(mask, connectivity=2),
        junctions / max(length, 1), lacunarity, orientation_coherence(gray),
        cv2.Laplacian(gray, cv2.CV_64F).var(), high_fraction,
        (lab_b[mask] if mask.any() else lab_b).mean(dtype=float),
    ])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite descriptor in prepared image")
    result = dict(zip(NAMES, values, strict=True))
    if final_schema:
        nodes = np.zeros_like(gray)
        nodes[skeleton] = degree >= 3
        count = cv2.connectedComponents(nodes, connectivity=8)[0] - 1
        del result["branch_density"]
        result["junctions_per_1000px"] = 1000 * count / max(length, 1)
        result["mean_log_fft_magnitude"] = result.pop("fft_energy")
    return result
