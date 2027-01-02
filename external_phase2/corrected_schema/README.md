# OpenCrystalData descriptor re-extraction

This CPU-only analysis uses the extractors and input files from `0f77340`. It rescored existing images. No adapter, VAE, masks, captions, or training configuration were changed. Run from the repository root inside the original container with the external source archives, prepared fields, generation directories and verified decoded VAE array available.

~~~sh
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B external_phase2/corrected_schema/extract.py
python -B external_phase2/corrected_schema/score.py
python -B external_phase2/corrected_schema/report.py
python -B standard_methods/replicate_f/audit_tables.py
~~~

The default VAE input is `/tmp/ocd_vae_f_verified.npy` in the original running container. Set `VAE_CACHE` to another copy of that array if necessary. The archive of descriptors alone cannot reproduce the extraction. The scoring and reporting steps can reuse the CSVs. The end-of-run completion-file integrity check requires the original local study workspace.

## Measurement definitions

- Real fields use the archive source member, byte SHA-256, 1504 × 1504 BGRA check, OpenCV grayscale conversion, 512 × 512 bicubic resize and pixel SHA-256 from the original fields pipeline. Also compare those pixels with the cached real PNG. The original PNGs can produce libpng warnings for the ancillary mtAc metadata chunk. Decoded grayscale pixels must pass both checks.
- All fields use the external intensity residual above 12 for foreground and above 24 for the core. The residual is gray minus a 49 × 49 Gaussian blur with sigma 8 and reflected borders. The reconstruction array uses the original sampled path order. Brightness and fixed-mask coverage are checked against each archived row.
- Call `standard_methods.evaluation.extract_prepared(..., final_schema=True)`. Keep the 63 Model F columns from `standard_methods.pilot.score.red` except Lab b*. Brightness and pixel hashes are metadata. No Gabor means enter the 62.
- `junctions_per_1000px` uses the Zhang skeleton, counts neighbors in an eight-connected neighborhood and groups adjacent junction pixels (at least three neighbors) into eight-connected components. Return 1,000 times the number of components divided by the skeleton pixel count floored at one. Legacy `branch_density` divides junction pixels by skeleton pixels without merging or scaling.
- `high_freq_power_fraction` divides squared FFT magnitude above 0.25 cycles per pixel by total squared magnitude including DC. The old `high_freq_fft_ratio` squared log magnitudes. Zero total power returns zero.
- `mean_log_fft_magnitude` averages log(1 + absolute unnormalized FFT) including DC. Legacy `fft_energy` used the same mathematical statistic with shifted bins and explicit log addition.
- Also checked all remaining columns. Corrected lacunarity uses the second moment divided by squared mean mass and returns zero on empty masks. The earlier variance form added a denominator stabilizer. Component eccentricity, solidity, aspect ratio and largest component fraction now use scikit-image region properties. The earlier code used direct moment and convex hull calculations. Box counting uses block_reduce and linregress in place of reshaping and polyfit. The measured differences for every column and image population are in `descriptor_audit.csv`.
- `external_phase2/detail_loss.py` retains historical supervision, including soft skeleton branch pixels and the `fft_energy` term. The merged-node density and high-frequency power fraction are evaluation measures. Scores reflect a change of measurement definitions only.

## Tables

Open `comparison.html` for the filterable table, or `comparison.csv` for legacy / corrected pairs. Per-descriptor entries are standardized one-dimensional Wasserstein distances. They are not raw feature means. Each schema uses its own real cohort sample SD. The paired legacy and corrected columns for junctions and high-frequency content compare different measurements. `anchors/compare_*.csv` and `analysis/compare_*.csv` retain full precision including corrected minus legacy deltas. Group means give each cohort equal weight. The extra needle_no5 summary omits the highest loading.

The five equal-weight families are geometry, topology, intensity, Gabor and other texture. Compute the mean standardized distance within each family before averaging families. For VAE_full use the full real cohort. For VAE_paired use the decoded images and their original fields. For source_full compare those originals with the entire cohort. The ordered reference splits by frame order within series. The random reference repeats five shuffled five-fold splits. In all cases use full-cohort SDs. Paired absolute z error averages absolute differences in real SD units across the 62 descriptors, then fields and cohorts. Check against the original control tables in `vae_crosscheck.csv` and `vae_summary.csv`.

Model rows are either all saved images or the intersection of actual seeds 42–141 across the four arms. This matches the original external analysis. The original random forest transfer diagnostic is refit on real fields for each schema as part of CPU scoring. Diffusion models are never trained. The legacy scorer checks the archived external rows before comparing them. Synthetic coverage and retry records are in `slots.csv` and `availability.csv`. A retry-exhausted slot has no reference image to remeasure. The three unavailable groups are all needle_5 and account for 21 slots. No saved PNG was missing.
