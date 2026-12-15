# Supplementary microscopy reports

The links below point to compact results. References in individual reports to scripts, local galleries, source images and model directories describe the original analysis workspace. Those artifacts are outside this report release.

- [Physics feasibility](eval_results_physics_feasibility/summary.md), [scalar pilot](eval_results_physics_pilot/summary.csv), [gradient contributions](eval_results_physics_pilot/grad_diag/summary.csv), [gradient-balanced comparison](eval_results_physics_pilot/grad_balanced/summary.csv) and [local morphology audit](eval_results_physics_pilot/local_audit/summary.md).
- [OpenCrystalData sources, attribution and screening](external_inspection/REPORT.md) and [classification benchmarks](external_inspection/screened/benchmark.csv). The initial bright-detail segmentation was revised for generative evaluation. See the [mask comparison](external_phase2/mask_check.csv).
- [Cross-material analysis methods](external_phase2/analysis/README.md), [matched and all-image results](external_phase2/analysis/summary.csv) and [descriptor-level results](external_phase2/analysis/descriptors.csv).
- [Polarity comparisons](polarity_pilot/audit_comparison.csv), [family errors](polarity_pilot/families.csv) and [paired intervals](polarity_pilot/seed_intervals.csv). The legacy zero-offset run consumed different random draws. Intervals resample generation seeds with trained adapters fixed. Inversion improved fidelity against matched controls, while the legacy run had lower mean error.
- [Frozen VAE controls](external_phase2/anchors/summary.csv), [cohort comparisons](external_phase2/anchors/cohorts.csv) and [frequency sensitivity](external_phase2/anchors/sensitivity.csv).

## Interpreting the VAE controls

Each of eight external cohorts contributed 100 randomly selected real fields. The frozen SD 1.5 VAE encoded each 512-pixel field using the latent mode and decoded it without denoising. VAE_paired compares those reconstructions with their source set. VAE_full and source_full compare each set with its full cohort. Random uses five repetitions of five folds. Ordered uses five contiguous filename blocks within each acquisition series. Both compare held-out fields with remaining fields. All distances use full-cohort standard deviations and equal weights for five descriptor families.

| Family-balanced standardized Wasserstein distance | Needle fields | Cephalexin |
|---|---:|---:|
| Real random split | 0.150 | 0.177 |
| Real ordered split | 0.154 | 0.349 |
| VAE versus source | 1.776 | 1.040 |
| VAE versus full cohort | 1.758 | 1.053 |

These reference values quantify reconstruction distortion and sampling variation. They do not establish a lower bound for generated images or independence between crystals.
