# Model B measurement comparison

This is a diagnostic on the calibration images. No model weights, existing
profiles or production feature code were changed. All choices below are
recommendations for a future version.

## Agreement with the evaluation measurements

Results give the median and minimum within-cohort Spearman correlation for
18 cohorts, equally weighted. The last column is median recall among reference
values beyond one sample SD, requiring a prediction outside one SD in the
same direction. Each measurement is standardized separately within its cohort.
See summary.csv for precision and standardized absolute error and by_cohort.csv
for all results. The reference set has 8,262 images. Eccentricity uses the
8,017 with a usable core under the existing validity rule.

| Measurement | Method | Median | Minimum | Recall |
|---|---|---:|---:|---:|
| Component eccentricity | Original float32 | .9844 | .9730 | .9150 |
| Component eccentricity | Double covariance, eigvalsh | .9979 | .9834 | .9762 |
| Component eccentricity | Single whole-field ellipse | −.0303 | −.2669 | .1020 |
| Edge density | Original Sobel | .9320 | .7237 | .8060 |
| Edge density | Kornia suppressed magnitude, soft linking | .9714 | .8285 | .8856 |
| Mean foreground distance | Erosion | .9957 | .9402 | .9791 |
| Mean foreground distance | Kornia 7 × 7 | .9816 | .4072 | .8929 |
| Maximum foreground distance | Erosion | .9808 | .9589 | .9629 |
| Maximum foreground distance | Kornia 7 × 7 | .9056 | .0323 | .6724 |
| Box-counting slope | Max pooling | .9996 | .9962 | .9856 |
| Box-counting slope | Probability of any occupancy | .9995 | .9526 | .9830 |

## Decisions and limitations

* Use [weighted covariance (eq. 16)](https://link.springer.com/article/10.1007/s44163-026-02434-2)
  with torch.linalg.eigvalsh in float64 per fixed OpenCV component. The
  component averaging matches the evaluation target. A single ellipse over
  the entire image instead measures the spatial arrangement of crystals.
  The previous float32 centroid division can give a singleton nonzero
  variance. The old and revised values differ by more than 0.01 on 5,751
  valid images. Maximum absolute disagreement with an independent NumPy
  weighted covariance/eigvalsh implementation on the gradient test cases
  was 2.91e−8 for the revised function. Membership remains discrete.
* Prefer Kornia 0.8.2 Canny nonmaximum-suppressed magnitude with no added
  blur and sigmoid gates at 50 and 150 (slope parameter 0.2), followed by eight
  iterations of 3 × 3 max propagation limited by weak-edge membership.
  This is a study-specific, piecewise differentiable approximation to
  [Canny hysteresis](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html).
  Orientation bins and suppression decisions remain discrete. The two
  thresholds and finite propagation differ from exact OpenCV edge tracing.
  Rank agreement improved over Sobel in 16 cohorts. Median forward plus
  backward time increased from 0.51 to 2.85 ms per grayscale field.
* Keep the current alternating erosion approximation. The [Pham-style
  convolutional distance transform](https://kornia.readthedocs.io/en/v0.7.0/community/bibliography.html)
  in installed Kornia 0.8.2 was tested with 3 and 7 pixel kernels and
  default h=0.35 on the continuous background membership. Soft background
  values inside objects can act as distance sources. These results apply
  to this soft input and configuration. The two depth summaries share a
  distance map in training, so timing each separately overstates combined cost.
* Keep max pooling. [SDA-SwinNet, section 3.8.2](https://www.mdpi.com/1424-8220/26/15/4899)
  describes soft occupancy over multiple scales. The exact reduction is a
  study choice. The comparator assumes independent pixel occupancy and uses
  one minus the product of background probabilities in each box.

## Gradient and runtime tests

Five randomly selected real fields per cohort (seed 42), 34 shape controls
and seven flat fields. The 17 measurement-method pairs produced finite
values and 1,530 finite real-field gradients. Six control cases for the
Kornia distance transforms returned constants without a gradient path.
See the connected column in gradients.csv. A disconnected result is recorded
with norm zero. Component covariance had nonzero derivatives on 81/90
real fields, with four invalid cores and five valid zero gradients.
Zero gradients can arise when component shape is invariant under reweighting.
The timing includes one forward and backward pass per scalar, with a warmup,
CUDA synchronization and randomized method order. normalized_gradients.csv
divides the image-gradient norm by the corresponding valid cohort SD.
The largest normalized edge gradient rose from .00367 to .01737.
These checks do not establish LoRA gradient stability or generative quality.
Recalibration and an end-to-end gradient check are needed before a new run.

## Reproduction

Use the container and dependencies from ../METHODS.md. Run from /workspace.

```sh
python -B -m standard_methods.compare
python -B -m standard_methods.compare_stats
python -B -m standard_methods.compare_grad
```

The scripts only write comparison files. The historical columns are retained
in values.csv for pairing. Raw candidate values on invalid fields are excluded
from the reported cohort metrics. This comparison informs method selection
and is not independent test-set validation.
