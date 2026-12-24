# Descriptor selection before retraining

## Decisions

Use the name **mean log FFT magnitude** for the existing Fourier summary.
Keep that term for comparability in Model B. Carry spectral entropy as an
evaluation-only alternative until a controlled comparison can test replacing
the Fourier term. Prefer merged junctions per 1,000 skeleton pixels as a
measure of apparent junction density. Retain the historical junction-pixel
fraction under its literal name for reproducibility.

Foreground Lab b* is the strongest candidate for a single additional term.
Keep orientation coherence and lacunarity in evaluation. An equal-weight
orientation term could dominate the other gradients. These are recommendations
from diagnostic data. No candidate has been tested in a new optimization run.

## Scope

8,262 real fields from all 18 cohorts, 10,800 archived Dynamic and
Unconstrained images (18 cohorts × 3 training seeds × 2 arms × 100),
and 1,200 A/B images (six cohorts × one training seed × two arms × 100).
Archived B predates the proposed corrections. One DS1 unconstrained 12.5_type_0
image used retry seed 147 for slot 47. Distributional analyses retain it.
No seed-paired inference is made. Measurement selection on these data is
exploratory. Capture order is an imperfect proxy for independent crystals.

## Measurements

The current mean of log(1 + FFT magnitude) was reproduced within 8e−15
on all images. Power is squared magnitude of the unwindowed 2D grayscale FFT.
AC excludes zero frequency. Entropy is the Shannon entropy of normalized
AC power divided by log(512² − 1). Centroid is the AC-power-weighted mean
radial frequency in cycles per pixel. High-frequency power uses a radius
above 0.25 cycles/pixel and divides by either all power or AC power.
For a constant image the zero-AC convention gives zero. These differences
in definition make the quantities complementary.

A junction pixel has at least three neighbors on the 8-connected Zhang
skeleton. Group neighboring junction pixels using 8-connectivity, following
the [AnalyzeSkeleton convention](https://imagej.net/plugins/analyze-skeleton/index).
Report count divided by skeleton pixel count × 1,000. All ten bars had zero
merged junctions, and ten crosses had one each despite five junction pixels.
The median real junction-pixel count per merged junction was 4.46 among
fields with junctions. Adjacent branch points can merge. A projected crossing
can appear connected. This metric cannot establish actual crystal branching.

## Controlled perturbations

Median absolute change in units of each real cohort's sample SD, across
12 fields per cohort (216 fields, 864 changes). Images were rounded and
clipped to 8 bits after intensity multiplication, Gaussian blur with one-pixel
SD or additive grayscale Gaussian noise with SD 3 shared across RGB.

| Measurement | −10% | +10% | Blur | Noise | DS1 concentration ρ | DS2 concentration ρ |
|---|---:|---:|---:|---:|---:|---:|
| Mean log FFT magnitude | .499 | .484 | 7.585 | 1.368 | −.641 | −.496 |
| Spectral entropy | .001 | .001 | .861 | .078 | −.441 | −.817 |
| Spectral centroid | .002 | .001 | 1.400 | .285 | −.381 | −.876 |
| High power / all | .003 | .001 | 1.856 | .554 | −.684 | −.128 |
| High power / AC | .004 | .001 | 1.924 | .676 | −.278 | −.885 |
| Orientation coherence | .015 | .008 | 2.748 | .844 | −.654 | .770 |
| Lacunarity | .135 | .150 | .351 | .002 | .644 | −.654 |
| Foreground Lab b* | .183 | .172 | .540 | .005 | .519 | .905 |

Spearman correlations use individual real fields within each dataset.
A strong association can reflect acquisition conditions. Sensitivity to
blur can be useful for detecting a texture deficit, while noise sensitivity
can reward microscope artifacts. No candidate wins on all criteria.

## Redundancy and generated-image discrepancies

Within each cohort, a standardized ridge regression (α=1) predicts each
candidate from the 14 hard B measurements, omitting mean log FFT magnitude
for all spectral comparisons. Five contiguous capture-order folds supply
out-of-fold residuals for real fields. Average the five predictions for
each generated field. Compare residual distributions by Wasserstein distance
divided by the real residual SD. This tests departures from a linear relationship,
and can also reflect extrapolation or model error. High residual distance
does not imply a causal improvement from adding a loss. Scores below are
medians within their respective sets. The six B cohorts are a selected subset.

| Measurement | Real blocked R² | B direct W* | B residual W* |
|---|---:|---:|---:|
| Mean log FFT magnitude | .767 | 1.047 | .590 |
| Spectral entropy | .589 | .472 | .407 |
| Spectral centroid | .673 | .628 | .343 |
| High power / all | .831 | .832 | .447 |
| High power / AC | .647 | .873 | .427 |
| Foreground Lab b* | .551 | .616 | .986 |
| Orientation coherence | .603 | .675 | .902 |
| Lacunarity | .619 | .350 | .486 |
| Merged junction density | .713 | .499 | .782 |

The B residual discrepancy for Lab b* reached 2.60 at DS2 12.5 and 1.94
at DS2 50. Orientation coherence reached 2.10 at DS1 12.5_type_0.
Lacunarity reached 2.63 at DS2 12.5 despite its lower median. See
conditional.csv for all 120 arm/cohort/training-seed combinations per feature.
No cross-arm ranking should be drawn without matching coverage.

## Differentiability

Agreement uses hard measurements on Pillow grayscale and differentiable
ones on Kornia continuous grayscale. Candidate implementations use torch.fft,
Kornia RGB-to-Lab with soft foreground weights, soft box mass moments,
and reflected Sobel structure tensors with Gaussian smoothing. Worst real
within-cohort rank correlation across the eight candidates was 0.9978.
No empty foreground fields occurred. Six uniform controls passed finite
forward and backward checks.

Four fields per available cohort and arm, pooled over training seeds,
gave 264 fields and 2,112 finite nonzero derivatives of standardized values.
Compute gradients with respect to RGB. The comparison uses the proposed
revised B terms (linked edges and float64 covariance), calibrated on real
fields. For a spectral term compare against the sum of the other 13 hinge
terms. For a spatial or color addition compare against all 14. Ratios use
only fields on which both gradients are nonzero, prior to the global cap.

| Candidate | Active pairs | Median norm ratio | Median cosine |
|---|---:|---:|---:|
| Mean log FFT magnitude | 113 | 1.422 | .0067 |
| Entropy | 58 | .015 | .0083 |
| Centroid | 72 | .031 | .0126 |
| High power / all | 80 | .085 | .0406 |
| High power / AC | 89 | .077 | .0088 |
| Orientation | 92 | 2.373 | −.0002 |
| Lacunarity | 39 | .011 | −.0025 |
| Lab b* | 66 | .085 | .0090 |

Near-zero cosine indicates weak directional alignment. Ratios can spike
when the denominator approaches zero. Medians condition on different
active subsets. The joint eight-candidate forward pass took a median 2.31 ms
and individual backward passes through that joint graph took 2.36–3.33 ms
on the local GPU. These are image-space diagnostics. Actual LoRA gradient
alignment and generation outcomes remain untested for these substitutions.

## Reproduction

Use the environment and prior real calibration and comparison outputs
in ../METHODS.md and ../comparison/README.md. Run from /workspace in order.

```sh
python -B -m standard_methods.selection.measure
python -B -m standard_methods.selection.soft
python -B -m standard_methods.selection.report
python -B -m standard_methods.selection.verify
```

All 14 CSV files passed finite and missing-value checks. Archived features,
training scripts and baselines are unchanged. The renamed Fourier quantity
and both junction measures are available side by side in images.csv.
