# Riboflavin measurements and Model B guidance

This file documents the intermediate library14-v1 baseline. For the final
16-term objective and scored schema see [Final methods](FINAL_METHODS.md).

Use `standard_methods.evaluation.extract` for both real and generated fields and
`standard_methods.train` for the library14-v1 Model B objective. Historical
scripts retain their original definitions. The external microscopy experiments
have separate segmentation conventions and are outside this version.

## Evaluation crosswalk

An RGB field is center-cropped to a square and resized bicubically to 512 × 512
using the shared preparation routine. Pillow converts RGB to 8-bit L.
Foreground is L < 100 and dark core is L < 50. Both use 8-connectivity.
All lengths are in image pixels. Thresholds, window sizes, aggregation,
connectivity, scales and cutoffs are study choices. The references document
the underlying algorithms. They do not validate those choices for riboflavin.

| Columns (71 total) | Operational definition and implementation |
|---|---|
| area_fraction | NumPy mean of the foreground indicator |
| edge_density | Fraction of nonzero pixels in OpenCV [Canny](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html) with thresholds 50 and 150 on L |
| num_clusters, mean_cluster_area, mean_eccentricity | Count, mean pixel area and mean equivalent-ellipse eccentricity of dark-core components. [scikit-image label and regionprops_table](https://scikit-image.org/docs/stable/api/skimage.measure.html). Each component has equal weight. |
| mean_intensity, std_intensity, skew, kurtosis | Foreground L, population mean and SD, [SciPy skew](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.skew.html) and [Fisher excess kurtosis](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html) using biased moments |
| skeleton_length, skeleton_branches, skeleton_endpoints | Count pixels on the [scikit-image Zhang skeleton](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.skeletonize), then count pixels with at least three or exactly one skeleton neighbor, respectively. SciPy convolution with the central pixel omitted, zero exterior. [AnalyzeSkeleton pixel classification](https://imagej.net/imagej-wiki-static/AnalyzeSkeleton). Adjacent junction pixels can belong to a single fork. No graph branch count or arc length is inferred. |
| mean_thickness, max_thickness | Mean and maximum foreground distance to background from [SciPy Euclidean distance transform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html). Report as distance, without interpreting either as a diameter. |
| contrast, energy, correlation | [scikit-image graycomatrix and graycoprops](https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops), 256 levels, normalized symmetric horizontal pairs one pixel apart |
| mean_local_std, std_local_std | Mean and population SD of the 15 × 15 local population SD map from [OpenCV box filtering](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html) of L and L² with symmetric borders |
| fractal_dim | Fixed-grid box-counting estimate. [block_reduce](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.block_reduce) on the foreground, side lengths 2, 4, 8, 16 and 32. Negative SciPy linear regression slope of log occupied count on log side length, bounded to [0,2]. A finite-scale summary. |
| fft_energy | Mean of [log(1 + Fourier amplitude)](https://docs.opencv.org/3.4.10/d8/d01/tutorial_discrete_fourier_transform.html) using NumPy fft2 on L. Use “mean log Fourier amplitude” in prose. The historical column name is retained for indexing. |
| gabor_ang{0,45,90,135}_f{0.1,0.3}_{mean,std,energy,max,skew} (40) | [scikit-image gabor_kernel](https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.gabor_kernel), real part, angles in degrees and frequencies in cycles/pixel. OpenCV filter2D with symmetric borders, NumPy mean, population SD, mean square, maximum and SciPy skewness. The reduced 63 omit the eight means. |
| solidity, aspect_ratio, lcc_fraction | Foreground [region properties](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops_table). Mean solidity, mean major/minor axis ratio with minor axis floored at 1 pixel, and fraction of foreground in the largest component. |
| euler_number, branch_density | [Euler number](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.euler_number) with connectivity 2 and fraction of skeleton pixels classified as junctions |
| lacunarity | [Box mass moment ratio](https://www2.die.upm.es/im/papers/MICCAI2015.pdf) E[M²]/E[M]² including empty boxes. Average over 8, 16 and 32 pixel nonoverlapping boxes anchored at top left. The fixed grid differs from gliding-box sampling. |
| orientation_coherence | Mean [structure tensor coherence](https://docs.opencv.org/3.4.5/d4/d70/tutorial_anisotropic_image_segmentation_by_a_gst.html) with OpenCV Sobel derivatives, Gaussian-smoothed products (σ = 1.5) and 1e−8 added to the trace denominator |
| laplacian_variance | Population variance of [OpenCV Laplacian](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html) on L with float64 output |
| high_freq_power_fraction | [Normalized high-frequency spectral power](https://doi.org/10.1002/aisy.202400491). Fraction of total squared Fourier amplitude at radial frequencies above 0.25 cycles/pixel. DC enters the denominator. This is sensitive to overall intensity. |
| lab_b_mean | [OpenCV RGB to CIELAB](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html) on float RGB in [0,1], mean b* over foreground, full image if empty |

Empty sets give zero for mask-dependent statistics except the Lab fallback.
Zero variance gives zero skew and excess kurtosis. Constant GLCM correlation
follows scikit-image. A zero spectrum gives zero high-frequency fraction.
The separate brightness metadata is the whole-field grayscale mean.

## Where Model B requires differentiable code

The 14 training terms are calibrated individually against real fields using
the very same training functions. Each cohort stores the sample mean and
sample SD of valid values. Hard evaluation uses the measurements above.

* [Kornia grayscale](https://kornia.readthedocs.io/en/stable/color.grayscale.html)
  is continuous. Logistic masks centered at 99.5 and 49.5 with slope parameter
  0.5 replace hard threshold decisions. Area and the four foreground intensity
  moments use soft weights. Mass below one pixel disables conditional statistics
  and the mask geometry terms. Variance ≤ 1e−8 disables skew and kurtosis.
* Edge guidance uses [Kornia Sobel](https://kornia.readthedocs.io/en/latest/filters.edge_detection.html)
  magnitude and a smooth threshold at 30 with slope parameter 0.2. It omits
  Canny thinning and hysteresis. It has the weakest measured rank agreement.
* Skeleton mass uses MONAI soft_skel directly, 32 iterations of the
  [clDice soft skeleton](https://openaccess.thecvf.com/content/CVPR2021/papers/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.pdf).
  Only the skeleton operator is used. The loss compares mass to cohort statistics.
* Mean and maximum depth use a soft extension of [Rosenfeld and Pfaltz
  alternating neighborhoods](https://www.pageperso.lif.univ-mrs.fr/~edouard.thiel/rech/1968-rosenfeld-pfaltz.pdf).
  Sum the mask and 72 alternating cross/square erosions using MONAI and PyTorch.
  This approximates distance with a 73-pixel ceiling.
* Eccentricity uses OpenCV component labels held fixed in the backward pass
  and PyTorch weighted second central moments for the equivalent ellipse.
  Membership changes have no gradient. Fields without a component of nonzero
  spatial extent are excluded from that term (245 of 8,262 real fields).
* PyTorch pooling and symmetric torchvision padding implement the two local
  SD summaries. Soft box counts sum block maxima before a log–log slope.
  torch.fft implements mean log amplitude directly.

The soft masks, validity rules, weighted reductions, distance approximation,
box-count relaxation and auxiliary objective are study-specific adaptations.
They permit backpropagation through measurements with discrete operations.
The pilot guard retains the one-SD dead zone, t < 200, 5% loss target,
0.01 multiplier limit and 10% gradient-norm ceiling.

## Reproduction and compatibility

From /workspace in the prepared ribo_training container, use the following
commands. The last two commands only parse and validate configurations.

```sh
python -m pip install --no-deps --target /tmp/ribo_standard_deps -r standard_methods/requirements.txt
export PYTHONPATH=/tmp/ribo_standard_deps:. OMP_NUM_THREADS=4
python -m standard_methods.extract --workers 16
python -m standard_methods.calibrate
python -m standard_methods.checks
python -m standard_methods.train ds1 12.5_type_0
python -m standard_methods.train ds2 50
```

The real indices, shape controls and guarded trainer are local inputs in
eval_results_diagnostics. The calibration comparison uses its archived hard
columns, verified against the fresh extraction within 1e−6 for all 14.
See results/summary.csv for within-cohort Spearman agreement on valid fields,
results/correspondence.csv for each cohort and results/image_gradients.csv
for derivatives on one field per cohort. The gate check uses an identity
decoder. No optimizer steps are part of these checks.

The previous high_freq_fft_ratio used squared log magnitudes. Lacunarity
previously included a denominator stabilizer even for nonempty masks. Refresh
both real and generated inputs before recomputing affected analyses. For an
indexed generated set, use `python -m standard_methods.extract --index INDEX.csv --name UNIQUE_NAME`
with a unique path column. Historical training runs retain their own identities.
Only models trained with this version can support claims about its objective.
