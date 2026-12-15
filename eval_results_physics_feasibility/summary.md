# Static spatial feasibility study

The evidence supports a small physics-inspired morphology pilot. It does not identify a crystal growth equation. Images represent different locations at similar times, and adjacent views may be from a common crystal. All measurements are unitless or in pixels. The soft intensity mask is an image proxy, not a calibrated phase field.

## Design

The study used all 8,262 real views and 9,000 synthetic images in five per-cohort arms, with the existing 512 px preprocessing. Use sigmoid((100 - grayscale)/4) as the soft mask. The 35 outputs include normalized centered two-point covariance (columns s2, not raw joint probabilities), angular SD over 32 rounded lattice directions at seven lags, eight fractions of non-DC power, positive integrated normalized covariance through 128 px, gradient and double-well proxies, four interface-weighted curvature summaries, second and fourth angular moments of normals and four multiscale interface densities. The energy proxies are not in joules. The autocorrelation uses zero padding and valid overlap. Angular sampling on a square grid can bias short lags. The radial and spectral views overlap mathematically.

Each W value is a mean of one-dimensional Wasserstein distances scaled by real within-cohort sample SD, then averaged equally across descriptors in a family and cohorts in a dataset. The capture reference compares the earliest and latest disjoint sets of up to 100 views in each cohort. It is sensitive to spatial drift and acquisition order. Illumination entries are paired absolute changes in SD units averaged over both signs of a global multiplicative shift and 20 real images per cohort. They are not Wasserstein distances.

## Results

|Dataset|Family|Real blocked W|Control .05 W|Dynamic .05 W|5% shift|Median R2 from 71|RF accuracy %|
|---|---|---:|---:|---:|---:|---:|---:|
|ds1|anisotropy|0.323|0.684|0.725|0.178|0.726|33.85|
|ds1|curvature|0.359|0.985|1.027|0.192|0.883|48.11|
|ds1|direction|0.310|0.538|0.542|0.085|0.665|52.84|
|ds1|energy|0.375|0.757|0.823|0.208|0.978|47.01|
|ds1|interface|0.371|0.794|0.974|0.238|0.985|63.68|
|ds1|length|0.392|0.549|0.529|0.088|0.847|23.82|
|ds1|radial|0.398|0.607|0.575|0.086|0.891|59.97|
|ds1|spectrum|0.381|0.816|0.797|0.122|0.874|65.63|
|ds2|anisotropy|0.377|0.437|0.435|0.122|0.717|47.25|
|ds2|curvature|0.639|0.839|0.749|0.192|0.894|68.86|
|ds2|direction|0.682|0.572|0.552|0.128|0.787|83.43|
|ds2|energy|0.516|0.605|0.533|0.155|0.957|68.20|
|ds2|interface|0.637|0.562|0.486|0.126|0.959|69.07|
|ds2|length|0.747|0.673|0.617|0.133|0.975|52.37|
|ds2|radial|0.746|0.655|0.613|0.150|0.990|78.66|
|ds2|spectrum|0.733|0.643|0.623|0.158|0.979|87.87|

## Interpretation and limits

A 150-tree RF without filtering compared the same five concentration-stratified capture-order blocks. The 71 to 106 descriptor change was 92.25 to 92.73 percent for DS1 and 94.84 to 95.09 for DS2. These are exploratory view-level results, not crystal-independent estimates. A 120-tree multioutput ExtraTrees regressor predicted standardized spatial targets from the 71 original descriptors with out-of-fold predictions. Lower R2 is a signal of possible additional information or noise. Residual W compares out-of-fold real residuals to synthetic residuals averaged over five models, scaled by real residual SD. Small residual SD and extrapolation can inflate this diagnostic.

A local image-gradient check used a smooth robust penalty sqrt(1+z^2)-1 per descriptor, averaged by family. A normalized step of 0.05 in full-image grayscale L2 reduced all 288 losses (two offset 0.05 images per cohort across eight families). These are image gradients only. Flat images at gray 0, 100 and 255 gave finite zero gradients for the sum of measurements. One real image per cohort was compared to 90-degree rotation, flat gray 220 and 9x9 mean blur. The largest rotation change was below 0.00002 real SD. Length alone rewarded blur in 11 of 18 cases. Energy and interface density each rewarded blank images in two cases.

Prioritize directional correlation, with curvature or spectrum as a complementary constraint. Validate the choice against smoothing, mask threshold, flat images and independent crystals before training. Avoid adding all measurements to the primary evaluation or using them both to select and independently validate a generator. Test distribution matching rather than penalizing every individual deviation from a cohort mean.

## Reproduction

From the repository root with PYTHONPATH set to the root and CUDA_VISIBLE_DEVICES=-1, run spatial.py, check_light.py, evaluate.py, gradient.py, controls.py, then report.py from this directory in that order. All inputs must be present locally.
