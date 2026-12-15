# OpenCrystalData feasibility audit

Reviewed 18,322 PNGs across three archives. All decoded, none constant. All ZIP member checks and image-data CRCs passed. An ancillary mtAc checksum failed in 4,538 fields (all agrochemical and cephalexin raw PNGs). Do not rely on embedded acquisition metadata. No annotation ground truth for the field masks has been verified.

## Decisions

- Start with the 2,688 Validation needle fields. Label means solids loading in a slurry. Use Long and Short as independent batch challenges at six overlapping levels. No evidence of independent repetitions within a loading series. Avoid inferring a crystallization mechanism. Quarantine all 100 Long images in 1.5 and 2.0 wt% because each file occurs under both labels.
- Cephalexin is exploratory only. Keep 449 negative and 198 positive fields. Three positive files repeat. Only the positive series uses IMG filenames. Negative series are Exp1 and Exp2. Impurity and acquisition series cannot be separated. Of 650 files, 199 have nonopaque pixels and RGB differences. An opaque-only sensitivity analysis leaves 69 positives and 379 negatives. Separate particle crops have no verified linkage to source fields. Do not mix them with whole fields.
- Wollastonite supports probe transfer as a small stress test. Glutamic acid has 10 fields per probe at one loading, useful for visual checks only.

## Classification results

RF with 300 trees, seed 42. All features computed per field. Values are mean accuracy in percent. Ordered folds use contiguous filename numbers within label and series. These are not verified timestamps, crystal IDs or independent experiments.

| Task | Classes | Stratified | Ordered | Ordered morphology | Ordered brightness only |
|---|---:|---:|---:|---:|---:|
| Validation |6|99.89|99.78|96.43|63.27|
| Long |11|98.73|98.36|94.73|56.91|
| Short |11|93.45|93.09|86.18|46.73|
| Cephalexin |2|91.35|87.83|85.03|60.29|
| Wollastonite |5|100|100|100|88|

Held-out series, six shared loadings, gray62 accuracy by test series Long 33.0%, Short 43.67%, Validation 69.12%. Unweighted mean 48.60%. Brightness alone 43.38%, morphology 28.30%. Probe transfer on Wollastonite gave 42% and 60%, mean 51%, versus brightness 60%. Cephalexin ordered balanced accuracy 83.79%, dropping to 74.04% for opaque fields only. No independent impurity validation is possible with the supplied series.

## Processing

The scripts preserve the original files. Full fields use center square, full-range uint16 division by 257 where needed, bicubic resize to 512 and grayscale. Raw channels ignore alpha. The isolated feature extractor adapts the repository's 71 descriptors. gray62 excludes Lab b and eight Gabor means, morph16 is the audit subset listed in bench.py. The mask is a local bright-detail proxy. Subtract Gaussian background (sigma 8 px), center residual by its median, threshold above max(10 gray levels, 2.5 robust SD from MAD). Core uses 1.6 times cutoff. Test 0.8 and 1.2 times cutoff for sensitivity. The gallery shows three examples per series and label, including quarantined folders marked as excluded. Field previews use browser interpolation.

Validation 5 wt% mean bright detail coverage changes from 3.9% to 0.6% across thresholds. At the default it falls from 7.2% at 0.1 wt% to 1.6% at 5 wt%. Dense overlapping needles and haze do not separate cleanly. This score measures visible high contrast, not projected particle area. Before structural training, calibrate on manually reviewed real regions across loadings and freeze preprocessing. Do not reuse the riboflavin structural baseline. Pair distributional evaluation with mask-independent grayscale texture. No generative training performed.

## Reproduction and provenance

From repository root set PYTHONPATH to the root and run download.py, audit.py, crc_scan.py, bench.py, maps.py and examples.py in external_inspection with the project Python. Use a fresh output directory for a changed extraction since audit.py reuses existing tables. Use screened/ only for final results. fields0, fields1 and fields2 are unfiltered EasyViewer, cephalexin and agrochemical tables. The morphology column in the table above is a diagnostic feature subset, not the LoRA loss. Median distance in cohorts.csv is Euclidean in the 62 descriptors standardized across all eligible fields for descriptive use only.

OpenCrystalData, Kaggle, CC BY-SA 4.0 as listed by provider. Source metadata, original ZIPs and spreadsheets are local in Data/. Derived tables are processed extracts. Review share-alike requirements before redistribution.

- [Agrochemical](https://www.kaggle.com/datasets/opencrystaldata/agcrystal-images)
- [Cephalexin](https://www.kaggle.com/datasets/opencrystaldata/cephalexin-reactive-crystallization)
- [EasyViewer](https://www.kaggle.com/datasets/opencrystaldata/easyviewer-based-image-characterization)
