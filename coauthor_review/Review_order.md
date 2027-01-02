# Code review order for the Model F replication

Study snapshot [b6dd3ab](https://github.com/D3V-D/riboflavin-code/tree/b6dd3abcc60e2af172ccb241b63d013243e19a04). Read the report first and use the Code review worksheet to record evidence, open issues and decisions. This is a suggested sequence for scientific review.

Pages 29–33 cover OpenCrystalData. Use the [interactive comparison](../external_phase2/corrected_schema/comparison.html) and the external workbook sheets. Earlier external measurements are retained for comparison. Use the corrected scores for current tables.

Pages 23–28 and the local benchmark and control scripts supplement the frozen study. Extract the entire packet before opening relative links. Use standard_methods/benchmarks and standard_methods/controls for corrected results. Older scripts and CSVs are historical.

## Before opening the code

- Confirm stock fractions of 1, 6.25, 12.5, 25, 50 and 100 percent against the lab notebook. Confirm the dilution media and the meaning of each concentration unit.
- Identify slide, droplet and crystal grouping if records permit. Multiple fields may share one crystal. Capture blocking cannot establish independent experimental replicates.
- Check calibration before using physical units. All reported image lengths are in resized pixels. Projected junctions need not represent physical branching.
- Assign a reviewer for each section. Record the evidence inspected, any disagreement and the person resolving it. An automated pass is only one part of review.

## Quick reproducibility check

From the branch root, or from the full archive’s sources directory, run the following with Python, pandas and NumPy.

```sh
python standard_methods/replicate_f/audit_tables.py
```

Expected output includes 288 target checks, 10,800 indexed fields and 5,398 matched images per arm. The compact packet links to GitHub. The full archive includes the indexed sources. Read other scripts before executing them. Some run computations or write outputs on import. Use a disposable copy for reruns.

## Scope

- [ ] 01  [standard_methods/FINAL_METHODS.md](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/FINAL_METHODS.md) — Identify the final F protocol. Confirm 18 cohorts, 16 auxiliary terms, and the two evaluation-only denominators. Check the stated units and exclusions.

## Data

- [ ] 02  [features.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/features.py) — Read prepare and label parsing. Confirm the 768-pixel center square and bicubic 512 conversion. Check folders 6 and 12.5 against the lab record.

- [ ] 03  [calibrate.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/calibrate.py) — Trace how the original DS1 clustering used the frozen 61 inputs. Confirm cluster assignment and the silhouette criterion. Record use of the complete real dataset.

- [ ] 04  [cohorts_ds1.csv](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/cohorts_ds1.csv) — Check the 3,108 field paths and cohort keys. Look for repeated fields of the same crystal and reconcile any available slide IDs.

- [ ] 05  [cohorts_ds2.csv](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/cohorts_ds2.csv) — Check the 5,154 field paths and cohort keys. Look for repeated fields of the same crystal and reconcile any available slide IDs.

## Measures

- [ ] 06  [standard_methods/evaluation.py](../standard_methods/evaluation.py) — Audit masks, connected components, Zhang skeleton, neighbor counts, Euclidean distances, GLCM, local windows and spectral power. Check empty-field behavior.

- [ ] 07  [standard_methods/selection/measure.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/selection/measure.py) — Verify 8-connected merging of adjacent junction pixels. Check the 1,000-pixel denominator, FFT normalization, DC treatment and Lab conversion.

- [ ] 08  [standard_methods/pilot/score.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/pilot/score.py) — Read RENAME, red, families and common. Trace the three final schema changes. Verify 71, 63 and the 46 descriptors unused in every pilot.

- [ ] 09  [coauthor_review/tables/schema.csv](tables/schema.csv) — Review all scored columns and the precise meaning of pixel counts. Check the 47 outside F against the 46 outside every pilot.

## Guidance

- [ ] 10  [standard_methods/guidance.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/guidance.py) — Check continuous masks, normalized moments, low-mass and low-variance gates, alternating erosions, local SD, box slope and MONAI skeleton mass. Two outputs are replaced later.

- [ ] 11  [standard_methods/compare.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/compare.py) — Check edge(linked) and ecc(covariance). Follow eight rounds of edge linking and the fixed component labels, float64 eigensolver and zero convention for singletons.

- [ ] 12  [standard_methods/selection/soft.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/selection/soft.py) — Verify the soft Lab mean and box mass ratios, including fallback behavior. Follow the hinge and its tail at 16.

- [ ] 13  [standard_methods/pilot/objective_v3.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/pilot/objective_v3.py) — Read names(F), measurements, penalty and loss. Verify replacement order, the inherited validity gates, 16 terms, t < 200 and the one-step reconstruction.

- [ ] 14  [structural.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/structural.py) — Trace only match_key and clean_latents for this protocol. Check epsilon and velocity reconstruction and the scaling factor before decoding.

## Validation

- [ ] 15  [standard_methods/replicate_f/verify.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/replicate_f/verify.py) — Check manifest identity, training-only control compatibility, cohort calibration means and sample SDs, and whether sampled gradient checks cover the claimed scope.

- [ ] 16  [standard_methods/replicate_f/audit_tables.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/replicate_f/audit_tables.py) — Run the CPU audit from the repository root. Independently reproduce one profile row and compare the arithmetic with the two JSON files.

- [ ] 17  [eval_results_replication_F/analysis/feature_validation.csv](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/eval_results_replication_F/analysis/feature_validation.csv) — Examine the weakest cohorts as well as medians. Review 245 exclusions for eccentricity and whether the differences in standardized values matter.

## Training

- [ ] 18  [run_all_24_loras.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/run_all_24_loras.py) — Inspect cohort_dataset, caption and training_command for sample reuse, augmentation and batch settings.

- [ ] 19  [run_and_eval_offset005.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/run_and_eval_offset005.py) — Verify the command overrides, offset noise, base model, inference settings and deterministic generation slots.

- [ ] 20  [train_text_to_image_lora.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/train_text_to_image_lora.py) — Review the unconstrained path with zero auxiliary weight. Compare optimizer, augmentation, noise draw order and timesteps with the guided trainer.

- [ ] 21  [eval_results_diagnostics/harmonized_pilot/trainer.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/eval_results_diagnostics/harmonized_pilot/trainer.py) — Check data transforms, LoRA-only updates, seed initialization, prediction target, detached multiplier and gradient handling.

- [ ] 22  [eval_results_diagnostics/harmonized_pilot/guard.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/eval_results_diagnostics/harmonized_pilot/guard.py) — Reconcile the 10% LoRA gradient ceiling before global clipping with the logged applied ratios. Distinguish image-space diagnostics from parameter gradients.

- [ ] 23  [standard_methods/pilot/run.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/pilot/run.py) — Verify the six reused seed-42 adapters and the separation of pilot selection from replication.

- [ ] 24  [standard_methods/replicate_f/plan.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/replicate_f/plan.py) — Confirm 18 times 3 runs per arm, the six reused adapters, 48 new jobs and the prior control index.

- [ ] 25  [standard_methods/replicate_f/run.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/replicate_f/run.py) — Check step counts, manifests, guard conditions and output locations. Requires local raw data and GPU resources to rerun.

## Pairing

- [ ] 26  [evaluate_synthetic.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/evaluate_synthetic.py) — Read screened_sample. Trace the two changed generation slots and confirm exclusion of both arms from the original-slot analysis.

- [ ] 27  [standard_methods/replicate_f/score.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/replicate_f/score.py) — Verify shared feature extraction, per-cohort standardization, Wasserstein and diversity calculations, matched exclusion and equal cohort weighting.

## RF

- [ ] 28  [run_ml_benchmarks.py](../run_ml_benchmarks.py) — Check corrected() against the F reference. Verify the path join, concentration labels, junction counts per 1,000 px, fractional Fourier power and all 71 column names.

- [ ] 29  [run_ml_benchmarks.py](../run_ml_benchmarks.py) — Review splits and fit. Verify training-only 6-SD filtering and scaling, 300 trees, seed 42 and numerical concentration units.

- [ ] 30  [run_ml_benchmarks.py](../run_ml_benchmarks.py) — Check linear and HGB baselines, eight blocked feature subsets and ten held-out shuffles per column. Distinguish importance from causal effects.

- [ ] 31  [coauthor_review/compare_rf.py](compare_rf.py) — Match both descriptor versions on filename, label and capture number. Check the historical RF-71 folds and paired changes for both RF sizes.

- [ ] 32  [coauthor_review/real_reference.py](real_reference.py) — Review the corrected-schema five-fold real-image comparison. Check that real validation and synthetic transfer have different denominators.

## Analysis

- [ ] 33  [standard_methods/replicate_f/analysis.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/replicate_f/analysis.py) — Verify paired seed differences, concentration resampling, the 16/47 split and the use of sample SD across three training seeds.

- [ ] 34  [eval_results_replication_F/analysis/effects.csv](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/eval_results_replication_F/analysis/effects.csv) — Check full, pilot and remaining subsets separately. Reproduce the direction of the fidelity and diversity changes for each dataset.

## Controls

- [ ] 35  [final_controls.py](../final_controls.py) — Check blocked() uses corrected RF-63. Compare the zero-gap row in each dataset with the paired benchmark and verify buffers remove only training rows.

- [ ] 36  [standard_methods/reference_controls.py](../standard_methods/reference_controls.py) — Check first versus last blocks, 20 random splits, cohort SDs and equal family weights. Check all 5,400 F fields against prepared RGB hashes and the within-cohort leave-one-out threshold.

- [ ] 37  [standard_methods/cache_external_vae.py](../standard_methods/cache_external_vae.py) — Verify source pixel hashes and decoded brightness on all 800 external fields. Check deterministic latent mode and archive order.

- [ ] 38  [standard_methods/control_fields.py](../standard_methods/control_fields.py) — Check real and reconstructed fields use the same descriptor definitions and masks within each modality. Distinguish full-cohort and paired reference W* from paired absolute standardized differences.

## OpenCrystalData

- [ ] 39  [external_phase2/corrected_schema/extract.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/external_phase2/corrected_schema/extract.py) — Check archive hashes, grayscale pixels, residual masks above 12 and 24, and final_schema=True. Verify 3,335 real, 800 decoded and 3,179 generated fields.

- [ ] 40  [external_phase2/detail_loss.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/external_phase2/detail_loss.py) — Identify the original external training terms. The corrected descriptors enter evaluation only. These four arms are separate from riboflavin Model F.

- [ ] 41  [external_phase2/corrected_schema/score.py](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/external_phase2/corrected_schema/score.py) — Verify the five family means, cohort SDs, 100 paired sources per cohort and ordered versus shuffled series splits. Reconcile VAE results with page 28.

- [ ] 42  [external_phase2/corrected_schema/availability.csv](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/external_phase2/corrected_schema/availability.csv) — Check 21 exhausted generation slots at needle_5 and zero missing saved images. Review the seed intersection and the sensitivity analysis excluding this cohort.

- [ ] 43  [external_phase2/corrected_schema/analysis/compare_cohorts.csv](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/external_phase2/corrected_schema/analysis/compare_cohorts.csv) — Compare all images and paired seeds. Examine changes in W, topology, texture and each redefined measurement. Check the sign of the offset effect within each cohort.

- [ ] 44  [external_phase2/corrected_schema/descriptor_audit.csv](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/external_phase2/corrected_schema/descriptor_audit.csv) — Distinguish changes in raw values from changes in distances. Confirm that only junctions and high-frequency power differ beyond 1e-6 in any frame.

## Reporting

- [ ] 45  [coauthor_review/build_final.py](build_final.py) — Check field selection, confusion-matrix denominators, regression fits, units, captions, source links and rounding in Results.pdf.

## Additional checks for retained claims

Use the [source guide](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/METHODS.md) to check each cited method. For implementation comparisons, read the [alternative measurements](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/comparison/README.md) and [selection diagnostics](https://github.com/D3V-D/riboflavin-code/blob/b6dd3abcc60e2af172ccb241b63d013243e19a04/standard_methods/selection/summary.md). The original 14-term guide describes an intermediate stage.

The [previous packet](https://github.com/D3V-D/riboflavin-code/tree/def061858610f778ee8fa96ffcd42ffeaac7dd22/coauthor_review) covers earlier real-image benchmarks, VAE controls, illumination, external microscopy and exploratory work. It uses earlier scoring definitions. If an older result is retained, review its original calculation and label the schema separately.

## Final decisions

- [ ] Confirm what each supervised quantity measures and where the hard and soft versions diverge.
- [ ] Review calibration validity separately from generation performance. Check the control, the twelve cohorts outside selection, and the spread across seeds.
- [ ] Reconcile every number cited in the manuscript with a workbook or source row. Record claims that lack supporting evidence or require qualification.
- [ ] Document each author’s contributions, remaining limitations, data access and journal disclosures.
