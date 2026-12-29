# Corrected controls for Model F

These versioned tables leave the older controls in eval_results_replication and eval_results_final_audit intact. Run from the repository root inside the original project environment. The descriptor set is the same 63-column list used in standard_methods/pilot/score.py, with junctions per 1,000 skeleton pixels, high-frequency Fourier power fraction and mean log Fourier magnitude.

## Reproduction

~~~sh
python final_controls.py blocked
python -m standard_methods.reference_controls floors neighbors
python -m standard_methods.cache_external_vae
python -m standard_methods.control_fields
python -m standard_methods.reference_controls vae
~~~

The first command runs only the buffered CPU RF check. The reference splits need only the real tables. The copying screen needs all original images and the generated paths in eval_results_replication_F/synthetic_features.csv. The external VAE cache command needs the local /root/sd15 weights, a GPU and the 800 paired OpenCrystalData originals. It repeats the original frozen latent-mode inference with batches of four and checks source pixel hashes and the archived grayscale brightness of each decode. This checks image alignment without asserting bitwise identity to unavailable external reconstructions. CPU extraction uses the temporary external cache, all 3,335 external real fields and the existing 1,800 riboflavin reconstructions in eval_results_diagnostics/decoded.npy. The final command reads temporary tables from /tmp/jcim_control_fields in the same container. No diffusion training is involved.

## Estimands and limitations

- Buffered RF-63 uses five contiguous blocks per concentration. For each fold discard up to 0, 5, 10 or 20 immediately adjacent training captures on either side within each label. Training counts precede fold-specific six-SD filtering. Refit both forests with seed 42. Average scores over folds with equal weight. The zero-gap check compares all four mean scores with the corrected RF-63 rows in coauthor_review/tables/rf_comparison.csv. Capture order is a proxy for proximity, with no guarantee of crystal independence.
- Real references use the historical split design. Within each cohort take the smaller of 100 and half the cohort size rounded down per side. Compare the first and last sets in capture order or after each of 20 random permutations using NumPy seed 42. Standardize each univariate Wasserstein distance by the full real cohort sample SD. Average within each family, then equally across families, random repeats and cohorts. Model F uses the full real cohort for comparison. Real split values are contextual references.
- Hash prepared 512 × 512 RGB bytes against the pooled real collection. Measure Euclidean distance in the 63 descriptors scaled by real sample SDs within each cohort and separately within each dataset. Exclude each real query from its candidate neighbors. Compare all 300 F images per cohort with the first percentile of real within-cohort leave-one-out distances using a strict less-than test. Report the median across cohorts of the ratio of generated and real median distances. The audit includes all 5,400 F slots, including replacements. A negative screen cannot exclude memorization after transformations or copying localized structures.
- The frozen VAE is evaluated against the full cohort and against its 100 paired originals separately. W_source_full measures sampling differences between those originals and the full cohort. Paired absolute standardized error is the mean absolute decoded-minus-original difference divided by the full real cohort sample SD per descriptor, averaged equally over descriptors, pairs and cohorts. All Wasserstein summaries weight families equally. External grayscale fields retain the original residual masks above 12 and 24 and omit Lab color, giving 62 descriptors in five families. Riboflavin uses dark foreground and core thresholds below 100 and 50 with all six families. These comparisons do not establish a causal decomposition of generation error.

The historical brightness perturbation diagnostic is outside this packet. Its older descriptor estimates should not be labeled as corrected.
