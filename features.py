"""Shared 512-pixel real and synthetic image descriptors."""

# =========================
# IMPORT LIBRARIES
# =========================
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2  # OpenCV for image reading and processing
import numpy as np  # numerical operations (arrays, math)
import pandas as pd  # storing results in table form (CSV output)
from PIL import Image
from scipy.ndimage import (
    convolve,
    distance_transform_edt,  # local filters and distances
)
from scipy.stats import kurtosis, skew  # statistical descriptors
from skimage import measure  # connected components and region properties
from skimage.feature import graycomatrix, graycoprops  # texture (GLCM)

# gabor
from skimage.filters import gabor_kernel
from skimage.morphology import skeletonize  # skeleton extraction
from tqdm import tqdm  # progress bar library

# =========================
# PARAMETERS
# =========================

THRES = 100  # threshold for detecting general riboflavin structure (pixels BELOW this value)
CORE_THRES = 50  # threshold for detecting darker structures

# =========================
# GABOR FILTER PARAMETERS
# =========================
gabor_kernels = []
for theta in [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]:
    for frequency in [0.1, 0.3]:
        kernel = np.real(gabor_kernel(frequency, theta=theta))
        gabor_kernels.append(kernel)


# =========================
# INPUT FOLDER (Updated for Clean Structure)
# =========================


ROOTS = dict(ds1="New_Riboflavin_Data", ds2="Riboflavin_NAOH_Water_Dilution")
CSV = dict(ds1="features_ds1_naoh_512.csv", ds2="features_ds2_water_512.csv")
LABELS = {"1": 1.0, "6": 6.25, "12.5": 12.5, "25": 25.0, "50": 50.0, "100": 100.0}
NAMES = [
    "area_fraction",
    "edge_density",
    "num_clusters",
    "mean_cluster_area",
    "mean_eccentricity",
    "mean_intensity",
    "std_intensity",
    "skew",
    "kurtosis",
    "skeleton_length",
    "skeleton_branches",
    "skeleton_endpoints",
    "mean_thickness",
    "max_thickness",
    "contrast",
    "energy",
    "correlation",
    "mean_local_std",
    "std_local_std",
    "fractal_dim",
    "fft_energy",
] + [
    f"gabor_ang{a}_f{f}_{stat}"
    for a in (0, 45, 90, 135)
    for f in (0.1, 0.3)
    for stat in ("mean", "std", "energy", "max", "skew")
]
cv2.setNumThreads(1)


def prepare(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size == (512, 512):
            return im
        if im.size != (1024, 768):
            raise ValueError(path)
        return im.crop((128, 0, 896, 768)).resize((512, 512), Image.Resampling.BICUBIC)


def fractal_dimension(img):
    mask = img < THRES
    if not mask.any():
        return 0.0
    sizes = [2, 4, 8, 16, 32]
    counts = []
    for k in sizes:
        blocks = mask.reshape(mask.shape[0] // k, k, mask.shape[1] // k, k)
        counts.append(blocks.any(axis=(1, 3)).sum())
    return np.clip(-np.polyfit(np.log(sizes), np.log(counts), 1)[0], 0, 2)


def box(x):
    return cv2.blur(x, (15, 15), borderType=cv2.BORDER_REFLECT)


def extract(path):
    img = np.array(prepare(path).convert("L"))
    floating = img.astype(float)
    imgLow = img < THRES  # binary mask: all riboflavin structures
    imgHigh = img < CORE_THRES  # binary mask: only brightest regions

    # =========================
    # BASIC AREA FEATURES
    # =========================

    total_pixels = img.size  # total number of pixels in image

    area_fraction = (
        np.sum(imgLow) / total_pixels
    )  # fraction of image covered by structure

    # =========================
    # EDGE FEATURES
    # =========================

    edges = cv2.Canny(img, 50, 150)  # detect edges using Canny algorithm

    edge_density = np.sum(edges > 0) / total_pixels  # fraction of pixels that are edges

    # =========================
    # CONNECTED COMPONENTS
    # =========================

    # Vectorized second central moments reproduce regionprops eccentricity.
    labels, num_clusters = measure.label(imgHigh, return_num=True)
    mean_cluster_area = mean_eccentricity = 0.0
    if num_clusters:
        y, x = np.nonzero(labels)
        ids = labels[y, x]

        def sums(v):
            return np.bincount(ids, weights=v)[1:]

        n = sums(np.ones_like(x))
        mean_cluster_area = n.mean()
        x = x - (sums(x) / n)[ids - 1]
        y = y - (sums(y) / n)[ids - 1]
        a, b, c = sums(x * x), sums(y * y), sums(x * y)
        delta = np.hypot(a - b, 2 * c)
        mean_eccentricity = np.sqrt(2 * delta / np.maximum(a + b + delta, 1e-15)).mean()

    pixels_crystal = img[img < THRES]  # select pixels belonging to structure

    mean_intensity = (
        np.mean(pixels_crystal) if len(pixels_crystal) else 0
    )  # average brightness

    std_intensity = (
        np.std(pixels_crystal) if len(pixels_crystal) else 0
    )  # intensity variation

    skew_intensity = skew(pixels_crystal) if std_intensity else 0  # asymmetry

    kurt_intensity = kurtosis(pixels_crystal) if std_intensity else 0  # peakedness

    # =========================
    # SKELETON FEATURES
    # =========================

    skel = skeletonize(imgLow)  # reduce structure to 1-pixel-wide skeleton

    skeleton_length = np.sum(skel)  # total length of skeleton

    skel_uint8 = skel.astype(np.uint8)

    kernel_3x3 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)

    neighbor_count = convolve(skel_uint8, kernel_3x3, mode="constant", cval=0)

    skeleton_neighbors = neighbor_count * skel_uint8

    num_endpoints = np.sum(skeleton_neighbors == 1)

    num_branches = np.sum(skeleton_neighbors >= 3)

    # =========================
    # DISTANCE TRANSFORM
    # =========================

    dist_map = distance_transform_edt(imgLow)  # distance to nearest background pixel

    mean_thickness = (
        np.mean(dist_map[imgLow]) if np.sum(imgLow) > 0 else 0
    )  # average thickness
    max_thickness = np.max(dist_map) if np.sum(imgLow) > 0 else 0  # thickest region

    # =========================
    # TEXTURE (GLCM)
    # =========================

    glcm = graycomatrix(
        img, [1], [0], symmetric=True, normed=True
    )  # co-occurrence matrix

    contrast = graycoprops(glcm, "contrast")[0, 0]  # texture contrast

    energy = graycoprops(glcm, "energy")[0, 0]  # uniformity

    correlation = graycoprops(glcm, "correlation")[0, 0]  # pixel dependency

    # =========================
    # LOCAL TEXTURE (STD FILTER)
    # =========================

    local_std = np.sqrt(
        np.maximum(box(floating**2) - box(floating) ** 2, 0)
    )  # local std in 15x15 window

    mean_local_std = np.mean(local_std)  # average local variation

    std_local_std = np.std(local_std)  # variation of variation

    # =========================
    # FRACTAL DIMENSION
    # =========================

    fractal_dim = fractal_dimension(img)  # compute fractal dimension

    # =========================
    # FFT FEATURES (FREQUENCY DOMAIN)
    # =========================

    f = np.fft.fft2(img)  # compute 2D Fourier transform

    fshift = np.fft.fftshift(f)  # shift zero frequency to center

    magnitude = np.log(np.abs(fshift) + 1)  # magnitude spectrum

    fft_energy = np.mean(magnitude)  # average frequency energy

    # =========================
    # GABOR TEXTURE FEATURES
    # =========================
    gabor_features = []
    for i, kernel in enumerate(gabor_kernels):
        filtered = cv2.filter2D(floating, -1, kernel, borderType=cv2.BORDER_REFLECT)

        gabor_features.append(np.mean(filtered))
        gabor_features.append(np.std(filtered))
        gabor_features.append(np.mean(filtered**2))  # Energy
        gabor_features.append(np.max(filtered))  # Peak response
        gabor_features.append(
            skew(filtered.ravel()) if filtered.std() > 1e-12 else 0
        )  # Distribution shape

    # =========================
    # STORE FEATURES
    # =========================

    feature_vector = [
        area_fraction,
        edge_density,
        num_clusters,
        mean_cluster_area,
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
        contrast,
        energy,
        correlation,
        mean_local_std,
        std_local_std,
        fractal_dim,
        fft_energy,
    ]

    feature_vector.extend(gabor_features)

    if not np.isfinite(feature_vector).all():
        raise ValueError(path)
    return dict(zip(NAMES, feature_vector, strict=True))


def row(path):
    number = int(re.fullmatch(r"Capture_(\d+)\.bmp", path.name, re.I)[1])
    return dict(
        filename=path.name,
        capture_num=number,
        label=LABELS[path.parent.name],
        **extract(path),
    )


def main():
    with ProcessPoolExecutor(14) as pool:
        for ds, root in ROOTS.items():
            paths = [
                p
                for folder in LABELS
                for p in sorted((Path(root) / folder).glob("*.bmp"))
            ]
            assert len(paths) == dict(ds1=3108, ds2=5154)[ds]
            df = pd.DataFrame(
                list(tqdm(pool.map(row, paths, chunksize=4), total=len(paths)))
            )
            df.sort_values(["label", "capture_num"]).to_csv(CSV[ds], index=False)
            print(ds, df.fractal_dim.agg(["min", "max"]))


if __name__ == "__main__":
    main()
