# Riboflavin replication and controls

The primary experiment covers both training objectives at noise offset 0.05, 18 cohorts and three training seeds. Each adapter ran for 1,500 constant-rate steps at 5e-5. The 36 seed-42 adapters came from the earlier offset study. Seeds 123 and 456 add 72 adapters. The cosine and physics studies have separate protocols.

## Reading the tables

- [Seed-level estimates](three_seed/seed.csv) and [mean and sample SD](three_seed/overall_mean_sd.csv) average cohort distances equally within each dataset and training seed. RF accuracy is a fraction. Regression errors use percentage points of nominal stock.
- [Paired comparisons](three_seed/paired_differences.csv) subtract unconstrained scores from guided scores within cohort and seed. The bootstrap resamples cohort means conditional on the three seeds. DS1 subtypes can share preparation conditions. Use these intervals descriptively.
- [Family scores](three_seed/family_seed.csv), [individual descriptors](three_seed/descriptors.csv), [neighbors](three_seed/neighbors.csv) and [synthetic transfer](three_seed/transfer_predictions.csv) cover the complete replication. In ds1_unconstrained, training seed 123 and 12.5_type_0, generation slot 47 used seed 147 after screening.
- [Blocked CV](controls/buffered_summary.csv) reports means over folds. Pooled out-of-fold scores can differ in the last digit. Reconstruction pixel metrics use saved DS1 and DS2 images or a fresh CPU decode for the external data. Descriptor differences use cached reconstruction measurements. The small external CPU/GPU brightness differences are recorded per image.
- [Single-seed sensitivity](sensitivity/seed.csv) covers five original arms. The replicated comparison is limited to the two offset-0.05 arms.

## Reproduction

Run scripts from the root with the root on PYTHONPATH. The archived Python scripts include exploratory runs which require their original inputs and local paths. Install compatible repository dependencies. The analysis environment used scikit-learn 1.10.0, pandas 3.0.2, scipy 1.17.1, numpy 2.1.0 and scikit-image 0.26.0.

1. Run `python jcim_revision/check_results.py` to recompute all 108 primary distances from the published CSVs, check the nearest-neighbor flags and assess sensitivity to the replacement seed. No image files or GPU are required.
2. Run `python jcim_revision/predict.py` to refit the real-trained RF models and verify the synthetic predictions. The figure script uses the [pi-figures gallery](https://github.com/D3V-D/riboflavin-code/tree/pi-figures/sample_images) and locally stored external images for microscopy panels.
3. The original GPU sequence is implemented in run_and_eval_offset005.py, final_replicate.py and final_metrics.py. The replication runner verifies existing seed-42 artifacts before launching. The original offset runner expects the four pilot outputs. The GPU environment used NVIDIA PyTorch 26.04, diffusers 0.43.0, peft 0.22.0 and bitsandbytes 0.51.0.
4. final_controls.py performs buffered validation and paired image controls using the original image workspace. Original BMPs, complete generated image libraries, checkpoints and weights are excluded. External field sources and preprocessing are documented in [the screening report](../external_inspection/REPORT.md). External data derivatives retain the source attribution and CC BY-SA 4.0 license.

The published analysis files permit numerical cross-checks. Repeating image processing or training requires additional local data. Use a separate output workspace when rerunning archived experimental scripts.

