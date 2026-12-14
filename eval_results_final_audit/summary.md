# Phase 3 physical fidelity and nearest-neighbor audit

The lowest family-balanced standardized Wasserstein distances among full-coverage generators were 0.769 for DS1 Unconstrained and 0.653 for DS2 Dynamic, both with offset 0.05. Their real capture-order references were 0.386 and 0.574. The DS1 gap remains substantial. The frozen SD 1.5 VAE controls scored 0.211 and 0.249. They reconstruct real inputs and are not independent generators.

In the separate three-seed DS2 pilot, Unconstrained scored 0.645 +/- 0.013 and Dynamic scored 0.743 +/- 0.190. The latter varied strongly at 1% concentration. These selected cohorts and three training seeds do not establish a general advantage for either method. Shared adapters showed much larger errors than per-cohort training under the tested budgets.

## Distributional fidelity

Lower errors are better. W1 is the mean of feature-wise one-dimensional Wasserstein distances divided by each feature's real cohort sample SD. Family scores give each of six families equal weight. Held-out W1 averages ten descriptors absent from the structural penalty. MAZ uses absolute differences of means in the same SD units. Cohorts have equal weight.

The 63-feature correlation errors compare Pearson matrices using the raw Frobenius norm and the mean absolute error over 1,953 distinct off-diagonal pairs. Constant columns have zero off-diagonal correlations by convention. Absolute log-SD error averages absolute natural log ratios within families, with a minimum SD of 1e-8 real SD units. See [descriptor definitions](metric_definitions.json) and the [full table](distributional_fidelity.csv).

|ds|arm|stat|cohorts|W1_family|W1_heldout10|MAZ_family|MAZ71|MAZ63|abs_log_sd|corr_abs|
|---|---|---|---|---|---|---|---|---|---|---|
|ds1|real_random|estimate|12|0.177|0.177|0.116|0.116|0.116|0.135|0.110|
|ds1|real_blocked|estimate|12|0.386|0.394|0.308|0.320|0.314|0.264|0.190|
|ds1|vae|estimate|12|0.211|0.224|0.174|0.189|0.188|0.104|0.083|
|ds1|fixed_0|estimate|12|3.387|1.999|3.320|4.096|3.735|0.827|0.291|
|ds1|unconstrained_0|estimate|12|1.081|0.965|1.003|1.246|0.946|0.596|0.225|
|ds1|dynamic_0|estimate|12|1.193|1.077|1.105|1.328|1.028|0.615|0.225|
|ds1|unconstrained_005|estimate|12|0.769|0.797|0.674|0.691|0.676|0.611|0.223|
|ds1|shared_unconstrained|estimate|12|2.326|1.566|2.244|2.671|2.734|0.758|0.265|
|ds1|dynamic_005|estimate|12|0.783|0.817|0.666|0.742|0.716|0.652|0.235|
|ds1|shared_dynamic|estimate|12|2.086|1.377|2.009|2.390|2.389|0.792|0.278|
|ds1|cosine_0.8|estimate|3|0.571|0.621|0.472|0.444|0.457|0.540|0.238|
|ds1|cosine_1.0|estimate|3|0.645|0.643|0.527|0.451|0.453|0.695|0.242|
|ds2|real_random|estimate|6|0.178|0.180|0.118|0.118|0.117|0.119|0.104|
|ds2|real_blocked|estimate|6|0.574|0.563|0.523|0.521|0.514|0.248|0.174|
|ds2|vae|estimate|6|0.249|0.273|0.218|0.236|0.210|0.105|0.075|
|ds2|fixed_0|estimate|6|3.823|3.337|3.721|4.397|3.895|0.770|0.287|
|ds2|unconstrained_0|estimate|6|0.942|0.937|0.878|1.115|0.754|0.369|0.171|
|ds2|dynamic_0|estimate|6|0.933|0.895|0.858|1.171|0.724|0.404|0.176|
|ds2|unconstrained_005|estimate|6|0.695|0.739|0.625|0.783|0.643|0.377|0.174|
|ds2|shared_unconstrained|estimate|6|1.979|2.183|1.855|1.986|1.782|0.594|0.287|
|ds2|dynamic_005|estimate|6|0.653|0.685|0.576|0.761|0.614|0.361|0.166|
|ds2|shared_dynamic|estimate|6|1.813|1.668|1.694|1.808|1.581|0.565|0.275|
|ds2|cosine_0.8|estimate|1|0.674|0.850|0.640|0.793|0.544|0.239|0.194|
|ds2|cosine_1.0|estimate|1|0.579|0.636|0.503|1.044|0.391|0.370|0.183|
|ds2|multiseed_unconstrained|mean|3|0.645|0.643|0.566|0.634|0.520|0.371|0.165|
|ds2|multiseed_unconstrained|sd|3|0.013|0.083|0.017|0.035|0.015|0.007|0.005|
|ds2|multiseed_dynamic|mean|3|0.743|0.776|0.668|0.829|0.633|0.370|0.174|
|ds2|multiseed_dynamic|sd|3|0.190|0.231|0.202|0.279|0.257|0.039|0.020|

## Coverage and references

- DS1 has 12 concentration/type cohorts and DS2 has six concentration cohorts. Each synthetic condition uses 100 images per cohort. Fixed, Dynamic and Unconstrained suffixes 0 and 005 denote offsets 0 and 0.05. Shared results use 2,500 steps at strength 1.
- For each real cohort, compare two disjoint sets of min(100, floor(N/2)) images. Random results average 20 shuffles with generator seed 42. Blocked results compare earliest and latest capture numbers. Both use the full real cohort SD for scaling. These are within-dataset references, not independent experimental replicates or mathematical lower bounds. Synthetic and reconstructed images are compared with the full real cohort.
- Stage 1 cosine runs use 1,000 steps at the named adapter strength. DS1 covers 12.5, 6.25 and 50 type 0. Average the two 12.5 training seed variants with the other two cohorts fixed. DS2 covers 1% only. Stage 3 uses DS2 1, 6.25 and 50 at 1,000 steps and strength 1. Compute metrics separately per training seed, then mean and sample SD across 42, 123 and 456. Counts are per evaluation. The DS2 1% Dynamic seed 42 run is reused. Pilot metrics cannot be ranked directly against full-dataset metrics.
- RFs use 300 trees and seed 42 with the repository training-only six-SD filter and scaling. Real accuracies and regressions pool five-fold stratified or capture-blocked out-of-fold predictions. Other results use a forest fitted on all real images of that dataset, including the source images for the VAE. R2 is undefined at one concentration. Accuracy is a percentage and MAE is in concentration units. These measures assess transfer, not independent validation on new experimental batches.

## RF transfer

|ds|arm|stat|accuracy63_pct|mae63|r2_63|accuracy71_pct|mae71|r2_71|
|---|---|---|---|---|---|---|---|---|
|ds1|real_random|estimate|93.082|3.505|0.951|95.689|2.365|0.966|
|ds1|real_blocked|estimate|87.548|5.044|0.902|92.246|3.443|0.933|
|ds1|vae|estimate|95.250|5.642|0.895|96.500|4.332|0.898|
|ds1|fixed_0|estimate|23.000|25.984|-0.452|20.000|26.777|-0.520|
|ds1|unconstrained_0|estimate|62.167|12.089|0.676|54.083|11.903|0.645|
|ds1|dynamic_0|estimate|66.583|12.574|0.690|58.083|10.895|0.709|
|ds1|unconstrained_005|estimate|64.083|8.548|0.861|68.250|6.409|0.895|
|ds1|shared_unconstrained|estimate|16.667|25.939|-0.324|17.000|25.856|-0.311|
|ds1|dynamic_005|estimate|61.000|10.260|0.790|68.667|7.092|0.849|
|ds1|shared_dynamic|estimate|16.917|25.675|-0.300|17.333|25.685|-0.295|
|ds1|cosine_0.8|estimate|58.833|5.113|0.804|62.000|3.117|0.921|
|ds1|cosine_1.0|estimate|59.833|5.938|0.702|62.667|2.197|0.964|
|ds2|real_random|estimate|96.411|1.404|0.981|96.663|1.367|0.982|
|ds2|real_blocked|estimate|94.761|2.086|0.967|94.955|1.969|0.969|
|ds2|vae|estimate|97.500|1.469|0.983|97.000|1.382|0.985|
|ds2|fixed_0|estimate|22.167|25.790|-0.454|21.167|26.294|-0.447|
|ds2|unconstrained_0|estimate|81.667|2.951|0.974|79.000|3.466|0.965|
|ds2|dynamic_0|estimate|81.000|3.200|0.972|71.833|3.664|0.964|
|ds2|unconstrained_005|estimate|87.167|3.821|0.935|83.667|4.602|0.918|
|ds2|shared_unconstrained|estimate|16.500|26.055|-0.303|16.833|25.935|-0.291|
|ds2|dynamic_005|estimate|88.667|3.687|0.944|83.000|4.424|0.929|
|ds2|shared_dynamic|estimate|17.000|25.700|-0.263|18.000|25.765|-0.263|
|ds2|cosine_0.8|estimate|100.000|0.075|undefined_single_label|99.000|0.130|undefined_single_label|
|ds2|cosine_1.0|estimate|100.000|0.032|undefined_single_label|99.000|0.215|undefined_single_label|
|ds2|multiseed_unconstrained|mean|95.000|2.320|0.904|94.778|2.665|0.882|
|ds2|multiseed_unconstrained|sd|1.453|0.301|0.018|1.171|0.267|0.018|
|ds2|multiseed_dynamic|mean|92.556|2.587|0.899|87.556|2.919|0.877|
|ds2|multiseed_dynamic|sd|5.092|0.555|0.020|11.909|0.497|0.020|

## Offset 0.05 family breakdown

DS1 skeleton/topology is the closest family in both arms. Its largest discrepancies are intensity for Unconstrained and texture/FFT for Dynamic. DS2 color is closest and texture/FFT has the largest error in both arms. The color family contains only Lab b*. See [cohort-level results](family_errors_by_cohort.csv).

|ds|arm|family|W1|MAZ|
|---|---|---|---|---|
|ds1|dynamic_005|color|0.750|0.515|
|ds1|dynamic_005|gabor|0.812|0.742|
|ds1|dynamic_005|intensity|0.787|0.713|
|ds1|dynamic_005|morphology|0.791|0.693|
|ds1|dynamic_005|skeleton_topology|0.677|0.552|
|ds1|dynamic_005|texture_fft|0.880|0.782|
|ds1|unconstrained_005|color|0.742|0.586|
|ds1|unconstrained_005|gabor|0.726|0.667|
|ds1|unconstrained_005|intensity|0.884|0.842|
|ds1|unconstrained_005|morphology|0.789|0.683|
|ds1|unconstrained_005|skeleton_topology|0.681|0.561|
|ds1|unconstrained_005|texture_fft|0.793|0.702|
|ds2|dynamic_005|color|0.485|0.359|
|ds2|dynamic_005|gabor|0.640|0.614|
|ds2|dynamic_005|intensity|0.732|0.619|
|ds2|dynamic_005|morphology|0.621|0.568|
|ds2|dynamic_005|skeleton_topology|0.608|0.507|
|ds2|dynamic_005|texture_fft|0.830|0.790|
|ds2|unconstrained_005|color|0.552|0.436|
|ds2|unconstrained_005|gabor|0.660|0.628|
|ds2|unconstrained_005|intensity|0.806|0.704|
|ds2|unconstrained_005|morphology|0.666|0.611|
|ds2|unconstrained_005|skeleton_topology|0.667|0.580|
|ds2|unconstrained_005|texture_fft|0.819|0.789|

## Nearest real training examples

For 3,600 synthetic queries and 8,262 real leave-one-out queries, use ordinary Euclidean distance over 63 descriptors divided by the reference sample SD. Primary neighbors use the corresponding training cohort. The dataset-wide columns use every image and SD in the corresponding dataset. Real queries exclude themselves. Real reference rows have a placeholder pixel_match value of 0. Synthetic pixel matches use SHA-256 of 512 by 512 RGB bytes against all prepared real images in that dataset.

No exact RGB match was found. None of the 3,600 synthetic distances fell below its cohort's empirical first percentile of real leave-one-out distances. The table gives the median across cohorts of synthetic median distance divided by real median distance. Larger distances can also indicate poor coverage or distribution shift. Consecutive captures can lower the real reference distances. Neither check rules out transformed copies, partial memorization or reliance on training data. Generalization requires independent experimental samples.

|group|queries|median_ratio|below_p01|exact_rgb|
|---|---|---|---|---|
|ds1_dynamic|1200|1.608|0|0|
|ds1_unconstrained|1200|1.578|0|0|
|ds2_dynamic|600|1.520|0|0|
|ds2_unconstrained|600|1.507|0|0|
