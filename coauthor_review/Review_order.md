# Code review order

Project revision [7a48ec16185f](https://github.com/D3V-D/riboflavin-code/tree/7a48ec16185f8bbcf52db0eb0991e591fba14050). Start with the laboratory records and raw fields. Use the workbook to assign reviews and record checks. This order is a proposed scientific review workflow, not an ACS requirement.

Read scripts statically first. Some execute jobs or write results on import. Rerun selected checks in a disposable copy. No raw acquisition data, full generation directories, model weights or environments are included. Local items are in the archive under sources/.

Before code review, check sample preparation, stock fractions, image scale, repeated fields, file provenance and slide or crystal identifiers against laboratory records. Capture order alone cannot identify distinct crystals.

Link each retained number to its CSV row, function, configuration, denominator and original input. Check any older DS1 offset-zero control against original run logs because the current tree does not establish every historical command. Check the manuscript and SI .tex files after reviewing the scripts.


## 01  Images  /  Core

- [ ] 001  [features.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/features.py) — L50–197. Check 6 to 6.25, 12.5 unchanged, crop, resize, thresholds and block counts. L198–414. Hand-check 71 outputs on one real and one synthetic image.
- [ ] 002  [eval_results_diagnostics/brightness.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/brightness.py) — Verify grayscale mean and the label + filename join. Compare 3,108 DS1 and 5,154 DS2 rows with the acquisition record.

## 02  Real RF  /  Core

- [ ] 003  [run_ml_benchmarks.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/run_ml_benchmarks.py) — L34–68. Recreate one blocked fold. Verify training-only outlier filtering and scaling. L69 onward. Check targets, RF seeds, MAE units, ablation and permutation scoring.
- [ ] 004  [eval_results_diagnostics/common.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/common.py) — Trace 71, 64 and 63 feature definitions and pooled out-of-fold predictions. Check brightness changes occur on validation images only.
- [ ] 005  [eval_results_diagnostics/blocked.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/blocked.py) — Trace 71, 64 and 63 feature definitions and pooled out-of-fold predictions. Check brightness changes occur on validation images only.
- [ ] 006  [final_controls.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/final_controls.py) — L20–43. Inspect buffer exclusion within label and missing crystal IDs. L44 onward. Check VAE pair joins, image scaling, masks and similarity metrics.

## 03  Cohorts  /  Core

- [ ] 007  [structural.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/structural.py) — L7–140. Compare the 16 soft targets with hard measurements. L141 onward. Test caption matching, prediction types, timestep gate and dead zone.
- [ ] 008  [calibrate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/calibrate.py) — Check ORIGINAL_61, standardization, silhouette rule, cluster labels and sample SD. Match each cohort CSV to its baseline JSON. Confirm where all images were used.

## 04  Training  /  Core

- [ ] 009  [run_all_24_loras.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/run_all_24_loras.py) — Inspect shared argument builder, prompts, eight transforms, optimizer, rank, step count, constant LR and training seed. Separate legacy defaults from actual overrides.
- [ ] 010  [train_text_to_image_lora.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/train_text_to_image_lora.py) — L434–452, 540–560, 709–729, 890–980. Check trainable layers, actual interpolation, noise draw order, timestep gate, detached loss scaling and cap against logged settings.

## 05  Generation  /  Core

- [ ] 011  [evaluate_synthetic.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/evaluate_synthetic.py) — Start at screened_sample. Verify seed replacement and logging. Distinguish the early statistical audit and augmentation from later final_metrics.py results.
- [ ] 012  [run_and_eval_v2.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/run_and_eval_v2.py) — Trace the Dynamic V2 command, reused adapter, seeds, checkpoint selection and offset-zero comparison.
- [ ] 013  [eval_results_diagnostics/noise_offset_005_pilot/pilot.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/noise_offset_005_pilot/pilot.py) — Check the four reused seed-42 Dynamic adapters and generation settings against the other 32 jobs.
- [ ] 014  [run_and_eval_offset005.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/run_and_eval_offset005.py) — L17–144. Trace six disjoint families, image preparation, 0.05 offset, both arms, reuse, saved slots, seeds and retries.

## 06  Replication  /  Core

- [ ] 015  [final_replicate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/final_replicate.py) — Trace seed 42 reuse and the 72 jobs for seeds 123 and 456. Reconcile jobs.json and output keys, settings and slots.
- [ ] 016  [final_metrics.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/final_metrics.py) — L17–33. Verify joins. L35–86. Recalculate one descriptor distance, spread, neighbor and transfer score. L87–127. Reproduce aggregation, paired direction and cohort resampling.

## 07  Controls  /  Core

- [ ] 017  [eval_results_diagnostics/vae.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/vae.py) — Confirm deterministic encoder, latent scaling, paired images, reconstruction and absence of denoising.
- [ ] 018  [eval_results_final_audit/audit.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_final_audit/audit.py) — Check real random and blocked reference splits, VAE denominators, arm mapping, historical nearest neighbors and reporting units. Keep older estimates separate.
- [ ] 019  [eval_results_final_audit/neighbors.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_final_audit/neighbors.py) — Check real random and blocked reference splits, VAE denominators, arm mapping, historical nearest neighbors and reporting units. Keep older estimates separate.
- [ ] 020  [eval_results_final_audit/report.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_final_audit/report.py) — Check real random and blocked reference splits, VAE denominators, arm mapping, historical nearest neighbors and reporting units. Keep older estimates separate.

## 08  Checks  /  Core

- [ ] 021  [check_pipeline.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/check_pipeline.py) — Identify which earlier 24-model checks are covered. This script alone does not validate the later three-seed suite.
- [ ] 022  [jcim_revision/check_results.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/jcim_revision/check_results.py) — Recompute selected distances from exported descriptors in a scratch copy. Compare checked_distances.csv. Confirm the check covers the metrics you cite.

## 09  External  /  External

- [ ] 023  [external_inspection/listing.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/listing.py) — Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.
- [ ] 024  [external_inspection/download.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/download.py) — Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.
- [ ] 025  [external_inspection/crc_scan.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/crc_scan.py) — Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.
- [ ] 026  [external_inspection/audit.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/audit.py) — Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.
- [ ] 027  [external_inspection/check.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/check.py) — Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.
- [ ] 028  [external_inspection/sample.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/sample.py) — Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.
- [ ] 029  [external_inspection/field_features.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/field_features.py) — Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.
- [ ] 030  [external_inspection/bench.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/bench.py) — Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.
- [ ] 031  [external_inspection/examples.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/examples.py) — Check visualization and class mapping against the screened index.
- [ ] 032  [external_inspection/maps.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_inspection/maps.py) — Check visualization and class mapping against the screened index.

## 10  External  /  External

- [ ] 033  [external_phase2/config_external.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/config_external.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 034  [external_phase2/fields.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/fields.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 035  [external_phase2/detail_loss.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/detail_loss.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 036  [external_phase2/calibrate_fields.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/calibrate_fields.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 037  [external_phase2/run.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/run.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 038  [external_phase2/train.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/train.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 039  [external_phase2/check.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/check.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 040  [external_phase2/analysis/analyze.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/analysis/analyze.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 041  [external_phase2/analysis/checks.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/analysis/checks.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 042  [external_phase2/anchors/reconstruct.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/anchors/reconstruct.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 043  [external_phase2/anchors/score.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/anchors/score.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 044  [external_phase2/anchors/sensitivity.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/anchors/sensitivity.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 045  [external_phase2/anchors/examples.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/anchors/examples.py) — Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.
- [ ] 046  [external_phase2/overlays.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/external_phase2/overlays.py) — Check masks and image normalization against raw fields.

## 11  Exhibits  /  Core

- [ ] 047  [sample_images/select_samples.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/sample_images/select_samples.py) — Trace selection ranks and image hashes, real versus generated labels, row-normalized confusion matrices, regression lines, aggregation and any hard-coded plot values. Cross-check TeX.
- [ ] 048  [jcim_revision/predict.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/jcim_revision/predict.py) — Trace selection ranks and image hashes, real versus generated labels, row-normalized confusion matrices, regression lines, aggregation and any hard-coded plot values. Cross-check TeX.
- [ ] 049  [jcim_revision/tables.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/jcim_revision/tables.py) — Trace selection ranks and image hashes, real versus generated labels, row-normalized confusion matrices, regression lines, aggregation and any hard-coded plot values. Cross-check TeX.
- [ ] 050  [jcim_revision/figures.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/jcim_revision/figures.py) — Trace selection ranks and image hashes, real versus generated labels, row-normalized confusion matrices, regression lines, aggregation and any hard-coded plot values. Cross-check TeX.

## 12  Sensitivity  /  Post hoc

- [ ] 051  [jcim_review/verify_dilution.py](sources/jcim_review/verify_dilution.py) — Local only. Inspect subtype weighting, sampling and threshold grid before citing either table.
- [ ] 052  [jcim_review/verify_threshold.py](sources/jcim_review/verify_threshold.py) — Local only. Inspect subtype weighting, sampling and threshold grid before citing either table.

## 13  Diagnostics  /  Conditional

- [ ] 053  [eval_results_diagnostics/cfg_sweep/analyze.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/cfg_sweep/analyze.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 054  [eval_results_diagnostics/cfg_sweep/generate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/cfg_sweep/generate.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 055  [eval_results_diagnostics/ds1_offset_shift/diagnose.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/ds1_offset_shift/diagnose.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 056  [eval_results_diagnostics/light.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/light.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 057  [eval_results_diagnostics/noise_offset_005_pilot/compare.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/noise_offset_005_pilot/compare.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 058  [eval_results_diagnostics/noise_offset_pilot/compare.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/noise_offset_pilot/compare.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 059  [eval_results_diagnostics/noise_offset_pilot/pilot.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/noise_offset_pilot/pilot.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 060  [eval_results_diagnostics/overnight_phase2/train_phase2.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/overnight_phase2/train_phase2.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 061  [eval_results_diagnostics/phase1_rng_ckpt_scale/analyze.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/phase1_rng_ckpt_scale/analyze.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 062  [eval_results_diagnostics/phase1_rng_ckpt_scale/generate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/phase1_rng_ckpt_scale/generate.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 063  [eval_results_diagnostics/phase1_rng_ckpt_scale/train.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/phase1_rng_ckpt_scale/train.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 064  [eval_results_diagnostics/phase1_rng_ckpt_scale/train_matched.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/phase1_rng_ckpt_scale/train_matched.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 065  [eval_results_diagnostics/reference.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/reference.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 066  [eval_results_diagnostics/report.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/report.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 067  [eval_results_diagnostics/summary.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/summary.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 068  [eval_results_diagnostics/transfer.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_diagnostics/transfer.py) — Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.
- [ ] 069  [run_and_eval_offset0025_pilot.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/run_and_eval_offset0025_pilot.py) — Check selected cohorts, matched slots and distinction from full coverage.
- [ ] 070  [run_overnight_phase2.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/run_overnight_phase2.py) — Verify schedule, accumulation, subsets, reuse across stages and seed counts.

## 14  Physics  /  Conditional

- [ ] 071  [eval_results_physics_feasibility/check_light.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_feasibility/check_light.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 072  [eval_results_physics_feasibility/controls.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_feasibility/controls.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 073  [eval_results_physics_feasibility/evaluate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_feasibility/evaluate.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 074  [eval_results_physics_feasibility/gradient.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_feasibility/gradient.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 075  [eval_results_physics_feasibility/report.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_feasibility/report.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 076  [eval_results_physics_feasibility/spatial.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_feasibility/spatial.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 077  [eval_results_physics_pilot/evaluate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/evaluate.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 078  [eval_results_physics_pilot/generate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/generate.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 079  [eval_results_physics_pilot/grad_balanced/analysis/analyze.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_balanced/analysis/analyze.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 080  [eval_results_physics_pilot/grad_balanced/balance.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_balanced/balance.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 081  [eval_results_physics_pilot/grad_balanced/components.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_balanced/components.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 082  [eval_results_physics_pilot/grad_balanced/evaluate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_balanced/evaluate.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 083  [eval_results_physics_pilot/grad_balanced/generate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_balanced/generate.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 084  [eval_results_physics_pilot/grad_balanced/run.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_balanced/run.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 085  [eval_results_physics_pilot/grad_balanced/spatial_gpu.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_balanced/spatial_gpu.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 086  [eval_results_physics_pilot/grad_balanced/trainer.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_balanced/trainer.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 087  [eval_results_physics_pilot/grad_diag/probe.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_diag/probe.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 088  [eval_results_physics_pilot/grad_diag/summary.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/grad_diag/summary.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 089  [eval_results_physics_pilot/local_audit/extract_local.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/local_audit/extract_local.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 090  [eval_results_physics_pilot/local_audit/maps.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/local_audit/maps.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 091  [eval_results_physics_pilot/local_audit/score.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/local_audit/score.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 092  [eval_results_physics_pilot/physics_aux.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/physics_aux.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 093  [eval_results_physics_pilot/run.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/run.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 094  [eval_results_physics_pilot/spatial_gpu.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/spatial_gpu.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 095  [eval_results_physics_pilot/trainer.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/trainer.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.
- [ ] 096  [eval_results_physics_pilot/visual_review/sample.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/eval_results_physics_pilot/visual_review/sample.py) — Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.

## 15  Polarity  /  Conditional

- [ ] 097  [polarity_pilot/audit.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/polarity_pilot/audit.py) — Verify inversion before training and after generation, matched seeds and legacy arm.
- [ ] 098  [polarity_pilot/evaluate.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/polarity_pilot/evaluate.py) — Verify inversion before training and after generation, matched seeds and legacy arm.
- [ ] 099  [polarity_pilot/pilot.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/polarity_pilot/pilot.py) — Verify inversion before training and after generation, matched seeds and legacy arm.
- [ ] 100  [polarity_pilot/trainer.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/polarity_pilot/trainer.py) — Verify inversion before training and after generation, matched seeds and legacy arm.

## 16  Slides  /  Conditional

- [ ] 101  [pi_figures/build.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/pi_figures/build.py) — Verify plotted source, fit, labels and units only if these slides are reused.
- [ ] 102  [pi_figures/package.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/pi_figures/package.py) — Verify plotted source, fit, labels and units only if these slides are reused.
- [ ] 103  [pi_figures/predict.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/pi_figures/predict.py) — Verify plotted source, fit, labels and units only if these slides are reused.

## 17  Archive  /  Archive

- [ ] 104  [temp_render_script.py](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/temp_render_script.py) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 105  [CNN-GPU.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/CNN-GPU.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 106  [FNO.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/FNO.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 107  [clusters.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/clusters.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 108  [cnn.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/cnn.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 109  [correlations.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/correlations.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 110  [diffusion.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/diffusion.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 111  [garden.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/garden.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 112  [gpu.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/gpu.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 113  [images.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/images.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 114  [main.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/main.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 115  [md-sim.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/md-sim.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
- [ ] 116  [transformers.ipynb](https://github.com/D3V-D/riboflavin-code/blob/7a48ec16185f8bbcf52db0eb0991e591fba14050/transformers.ipynb) — Historical notebook or unrelated rendering utility. Only trace if you reuse an output.
