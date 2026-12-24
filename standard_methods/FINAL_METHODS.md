# Descriptor definitions and validation for the three-seed replication

Model F is the selected descriptor-regularized LoRA protocol. The control uses
the same training schedule without the auxiliary loss. F denotes a protocol
applied to 18 cohorts with three training seeds, yielding 54 adapters per arm.
The central measurement question is how well each differentiable quantity
tracks its independently computed conventional image descriptor. Distributional
agreement between generated and real images is a separate experiment.

## Check the measurements first

From the repository root with NumPy and pandas, run

```sh
python standard_methods/replicate_f/audit_tables.py
```

This reads committed tables only. It reconstructs all 288 calibration targets,
checks their means and sample SDs against both profile files, reproduces the
[validation table](../eval_results_replication_F/analysis/feature_validation.csv),
and checks paired counts and aggregate metrics. The table names the source
file and column of each training quantity. Spearman correlations and mean
absolute differences of standardized scores are computed within cohort on
the same valid fields. Each side is standardized by its own sample mean and
sample SD. This measures association and standardized agreement in the
calibration sample. It does not establish equivalence of gradients, accuracy
of physical units, or generalization to independent experiments.

## Which implementation is authoritative?

1. [Base image measurements and their references](METHODS.md) and
   [evaluation.py](evaluation.py) describe the 71 initial measurements.
   [pilot/score.py](pilot/score.py) defines the final column mapping.
   [selection/measure.py](selection/measure.py) computes the merged junction
   metric and the final spectral and spatial summaries.
2. [pilot/objective_v3.py](pilot/objective_v3.py) defines the actual F objective.
   It calls [guidance.py](guidance.py), **replaces** its two interim edge
   and eccentricity outputs with [compare.py](compare.py) functions and
   adds [selection/soft.py](selection/soft.py) measurements. Running
   `standard_methods.train` alone would select the earlier 14-term baseline.
3. [replicate_f/verify.py](replicate_f/verify.py) calibrates on the full
   real cohort assigned in the frozen manifests. The [DS1](../eval_results_replication_F/ds1_F.json)
   and [DS2](../eval_results_replication_F/ds2_F.json) arrays contain
   [mean, sample SD]. The numerical values are soft training targets.
   The reference images are also training images. These fidelity estimates
   compare distributions within the training population.

### Inputs and conventions

Center-crop the original 1024 × 768 RGB field to 768 × 768 and bicubically
resize to 512 × 512. Native 512 × 512 generations are unchanged. The
reference uses Pillow 8-bit luminance L. The foreground is L < 100 and
the dark core is L < 50. Both use 8-connectivity. The training image is
the one-step decoded clean prediction, mapped to [0,255] and clipped.
Let g be continuous Kornia RGB luminance, m = sigmoid((99.5 − g)/2)
and c = sigmoid((49.5 − g)/2). M is the sum of m. Distances are in resized
pixels. Component areas are in pixels squared. No microscope calibration
or crystal growth rates are inferred.

### Sixteen terms

| Training key | Evaluated quantity and training adaptation |
|---|---|
| area_fraction | Foreground fraction. Training uses mean(m). |
| edge_density | Fraction of nonzero OpenCV Canny pixels at 50/150. Training uses Kornia Canny suppressed magnitude A on g/255, rescaled by 255, kernel size 1 and hard hysteresis disabled. Set weak = sigmoid((A−50)/5), strong = sigmoid((A−150)/5). Repeat strong = min(weak, 3 × 3 max-pool(strong)) eight times at stride one with unit padding. Use mean(strong). Suppression and orientation decisions remain discrete. |
| mean_intensity | Mean foreground grayscale value. Training weights pixels by m/M for usable masks. |
| std_intensity | Population SD about the weighted mean. |
| skew | Weighted third central moment divided by SD cubed. |
| kurtosis | Weighted fourth central moment divided by SD to the fourth power, minus 3. |
| mean_thickness | Mean foreground distance to background, a radius-like image statistic. Reference uses Euclidean distance. Training uses sum(mD)/M with D defined below. |
| mean_local_std | Whole-field mean of local population SD over 15 × 15 symmetric windows, including the boundary pixel in reflection. Training uses float64 pooled first and second moments and sets local variance ≤ 1e−10 to zero. |
| std_local_std | Whole-field population SD of the same local SD map. |
| fractal_dim | Finite-scale box-counting estimate on the foreground. Fit the negative slope of log occupied box count against log side length at 2, 4, 8, 16 and 32 pixels. Training substitutes sums of nonoverlapping block maxima of m and floors counts at 1e−8 before taking logs. |
| fft_energy | Compatibility key for **mean_log_fft_magnitude**. Mean of log(1 + abs(FFT2(g))) over all bins with unnormalized forward transform, including DC, no window. This study-defined summary is sensitive to noise and contrast. It is distinct from squared spectral amplitude. |
| mean_eccentricity | Unweighted mean of equivalent-ellipse eccentricities over dark-core components. Training uses detached OpenCV labels on c > 0.5 and float64 weighted coordinate covariance within each label. For eigenvalues lo ≤ hi, use sqrt(1 − lo/hi), with zero for hi ≤ 1e−12 or ratio ≤ 1e−12, where ratio denotes 1 − lo/hi. Membership changes do not receive gradients. |
| skeleton_length | Count of foreground pixels on the Zhang skeleton. Training sums the MONAI soft skeleton after 32 iterations. This is a raster count, without diagonal arc-length correction. |
| max_thickness | Maximum foreground distance to background. Training uses max(D). |
| lab_b_mean | Mean CIELAB b* in foreground. Reference uses OpenCV on RGB/255. Training uses the m-weighted Kornia b* mean on RGB/255. Empty hard masks and soft masks with M < 1 use the whole image. |
| lacunarity | Average of E[B²]/E[B]² over box sides 8, 16 and 32 with a fixed origin, nonoverlapping boxes and zeros included. B is foreground box mass. Training uses soft box means, equivalent under this ratio, and returns zero for M < 1. |

D is m plus 72 successive erosion layers, alternating cross and square
neighborhoods starting with the cross. Its ceiling is 73 pixels. This soft
distance approximation and the finite edge-linking rule are study choices.
The [comparison report](comparison/README.md) documents the alternatives
tested, including the covariance formulation, and their limitations. The
[selection report](selection/summary.md) describes the additional terms.

For M < 1 the loss omits conditional intensity moments, both distance terms,
skeleton mass and box slope. Skew and kurtosis also require variance > 1e−8.
The core eccentricity validity gate requires a component with nontrivial
spatial extent. It comes from the original guidance function even though
the final value comes from the float64 replacement. This excludes 245 of
8,262 calibration images for that term. Singletons contribute zero within
otherwise eligible fields. The [calibration table](../eval_results_replication_F/analysis/feature_validation.csv)
records all exclusions. Undefined quantities are never silently assigned
another cohort's profile.

### Evaluation-only definitions and aggregation

The historical skeleton_branches column counts junction **pixels** with
at least three skeleton neighbors. For junctions_per_1000px, merge adjacent
junction pixels using 8-connectivity and multiply their component count by
1,000 divided by max(skeleton pixel count, 1). This replaces branch_density
in the scored 71. It follows the [ImageJ AnalyzeSkeleton convention](https://imagej.net/plugins/analyze-skeleton/index)
for merging. A projected crossing can appear as a junction. The [shape controls](selection/junction_controls.csv)
test bars and crosses. The normalized high-frequency power fraction replaces
the historical squared-log ratio. The cutoff is >0.25 cycles/pixel and total
power includes DC. Spectral entropy, spectral centroid, AC-only fraction
and the unmerged junction fraction are supplementary columns outside the 71.

The reduced set excludes eight Gabor means. Of the remaining 63, 16 are
supervised and 47 are outside F's objective. The **46** common pilot
measurements also exclude orientation coherence, used by arm D.
These sets can contain correlated features. W* is the one-dimensional
Wasserstein distance divided by the real cohort sample SD for that feature.
W_family first averages within morphology (13), topology (5), intensity (4),
color (1), Gabor (32) and other texture/frequency (8), then averages the
six families equally. W46_balanced averages only the four represented
families. MAZ71 averages absolute standardized differences in means.
Diversity is the ratio of median within-set pairwise Euclidean distances
in real-SD-scaled 63-space. The area SD ratio uses synthetic SD over real SD.

### Objective and inference

For t < 200 compute each valid standardized deviation z. Let q =
max(abs(z) − 1, 0)². Use q up to 16 and 16 + sqrt(q − 16 + 1e−6)
above that. Average over valid terms to obtain Laux. The detached scalar
weight is min(0.01, 0.05 Ldiffusion / (Laux + 1e−5)). The [gradient guard](../eval_results_diagnostics/harmonized_pilot/guard.py)
further limits the applied auxiliary LoRA gradient norm to 10% of the
denoising gradient norm before global clipping. At higher timesteps only
denoising applies. See [trainer](../eval_results_diagnostics/harmonized_pilot/trainer.py)
and [per-run checks](../eval_results_replication_F/analysis/training_checks.csv).

Each arm uses 1,500 steps, rank 64, batch size 1, constant learning rate
5e−5, offset noise 0.05, eight rotations/reflections and training seeds
42, 123 and 456. Inference uses 30 steps, guidance 7.5, 512 × 512 and
generation slots 42–141. The matched view excludes a slot from both arms
if either actual generation seed differs from its slot. Two slots were
excluded, leaving 5,398 images per arm. Each cohort contributes equally
within a training seed. Report sample SD across the three seed means.
The 12 cohorts outside the six-cohort selection pilot are reported separately.
They share the acquisition system and are not independent external validation.

## Results and scope

* [Effect sizes](../eval_results_replication_F/analysis/effects.csv) and
  [paired differences](../eval_results_replication_F/F_minus_control.csv)
  show a small pooled reduction in family-balanced error, essentially
  unchanged average error on the 47 descriptors outside the loss, and
  lower pooled diversity. Correctness of a feature implementation is a
  separate question from whether training against it improves generation.
* [Concentration sensitivity](../eval_results_replication_F/analysis/level_sensitivity.csv)
  resamples six concentration levels after averaging seeds. This is a
  descriptive sensitivity check. Consecutive fields may share crystals.
* [Replication code](replicate_f/) and [full tables](../eval_results_replication_F/)
  include image-level numeric measurements and model provenance.
  [Pilot results](../eval_results_diagnostics/descriptor_pilot_v3/results_BCDEFG/)
  are exploratory. The earlier surrogate audits document superseded choices.

Only the table audit is designed for a lightweight checkout. Image extraction,
training, generation and full artifact verification require local data, weights
and the GPU environment. The run records contain original container paths
and byte hashes, which can change with checkout line endings. Weight files,
microscopy images, generated images and checkpoints are excluded from this
release. Historical run completion records refer to those offline artifacts.
Use a separate output root for new runs. The code uses the repository's
existing training environment plus [additional packages](requirements.txt).
The original 14-term guide's checks use the shapes generated by
`eval_results_diagnostics/surrogate_fidelity/shapes.py`.
