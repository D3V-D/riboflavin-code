# CPU results for 71 descriptors

Means ? sample SD across five folds. Accuracy and Macro-F1 are fractions. MAE is in concentration units. HGB denotes histogram gradient boosting. The linear pair uses logistic regression and Ridge.

## Benchmarks

| Dataset | scheme | Model | Accuracy | Macro-F1 | MAE | R? |
|---|---|---|---:|---:|---:|---:|
| ds1 | stratified | linear | 0.9398 ? 0.0088 | 0.9319 ? 0.0101 | 9.0098 ? 0.3283 | 0.8581 ? 0.0152 |
| ds1 | stratified | HGB | 0.9681 ? 0.0083 | 0.9649 ? 0.0097 | 2.6670 ? 0.3156 | 0.9710 ? 0.0089 |
| ds1 | stratified | RF | 0.9569 ? 0.0070 | 0.9529 ? 0.0081 | 2.3653 ? 0.2992 | 0.9660 ? 0.0115 |
| ds1 | blocked | linear | 0.9167 ? 0.0320 | 0.9056 ? 0.0357 | 9.4990 ? 0.6362 | 0.8370 ? 0.0551 |
| ds1 | blocked | HGB | 0.9202 ? 0.0413 | 0.9106 ? 0.0451 | 3.8500 ? 1.0482 | 0.9317 ? 0.0528 |
| ds1 | blocked | RF | 0.9225 ? 0.0317 | 0.9142 ? 0.0361 | 3.4436 ? 1.1344 | 0.9331 ? 0.0461 |
| ds2 | stratified | linear | 0.9703 ? 0.0050 | 0.9686 ? 0.0051 | 5.0826 ? 0.1568 | 0.9577 ? 0.0032 |
| ds2 | stratified | HGB | 0.9746 ? 0.0046 | 0.9731 ? 0.0046 | 1.5806 ? 0.0423 | 0.9849 ? 0.0018 |
| ds2 | stratified | RF | 0.9666 ? 0.0076 | 0.9651 ? 0.0078 | 1.3674 ? 0.0835 | 0.9822 ? 0.0020 |
| ds2 | blocked | linear | 0.9464 ? 0.0168 | 0.9441 ? 0.0176 | 5.4012 ? 0.5292 | 0.9523 ? 0.0117 |
| ds2 | blocked | HGB | 0.9556 ? 0.0113 | 0.9536 ? 0.0117 | 2.1268 ? 0.3658 | 0.9736 ? 0.0118 |
| ds2 | blocked | RF | 0.9496 ? 0.0099 | 0.9474 ? 0.0100 | 1.9689 ? 0.4226 | 0.9686 ? 0.0163 |

## Blocked ablation

| Dataset | group | Model | Accuracy | Macro-F1 | MAE | R? |
|---|---|---|---:|---:|---:|---:|
| ds1 | morphology_only | HGB | 0.7983 ? 0.0794 | 0.7873 ? 0.0781 | 8.7950 ? 1.9982 | 0.7945 ? 0.0729 |
| ds1 | texture_only | HGB | 0.9179 ? 0.0303 | 0.9074 ? 0.0343 | 5.6605 ? 0.6950 | 0.8826 ? 0.0189 |
| ds1 | spatial_fractal_only | HGB | 0.6210 ? 0.0622 | 0.6062 ? 0.0562 | 14.3562 ? 1.4111 | 0.5564 ? 0.0760 |
| ds1 | frequency_only | HGB | 0.5495 ? 0.0577 | 0.5270 ? 0.0525 | 12.4735 ? 1.2465 | 0.6927 ? 0.0582 |
| ds1 | color_only | HGB | 0.3159 ? 0.0157 | 0.3033 ? 0.0134 | 19.1864 ? 0.9106 | 0.4718 ? 0.0245 |
| ds1 | original_61 | HGB | 0.9163 ? 0.0313 | 0.9058 ? 0.0343 | 5.2523 ? 0.8128 | 0.9010 ? 0.0119 |
| ds1 | new_10_only | HGB | 0.8617 ? 0.0777 | 0.8532 ? 0.0755 | 5.5630 ? 1.4527 | 0.9118 ? 0.0465 |
| ds1 | all_71 | HGB | 0.9202 ? 0.0413 | 0.9106 ? 0.0451 | 3.8500 ? 1.0482 | 0.9317 ? 0.0528 |
| ds1 | morphology_only | RF | 0.7887 ? 0.0658 | 0.7730 ? 0.0677 | 8.2801 ? 1.9883 | 0.7938 ? 0.0717 |
| ds1 | texture_only | RF | 0.9064 ? 0.0346 | 0.8961 ? 0.0385 | 5.0903 ? 1.2254 | 0.8745 ? 0.0489 |
| ds1 | spatial_fractal_only | RF | 0.6471 ? 0.0757 | 0.6273 ? 0.0710 | 13.6719 ? 1.3147 | 0.5736 ? 0.0654 |
| ds1 | frequency_only | RF | 0.5572 ? 0.0513 | 0.5317 ? 0.0490 | 12.5623 ? 1.3883 | 0.6775 ? 0.0646 |
| ds1 | color_only | RF | 0.2790 ? 0.0168 | 0.2789 ? 0.0143 | 20.8341 ? 1.0900 | 0.3118 ? 0.0469 |
| ds1 | original_61 | RF | 0.9122 ? 0.0291 | 0.9026 ? 0.0335 | 4.8190 ? 0.9953 | 0.8957 ? 0.0207 |
| ds1 | new_10_only | RF | 0.8447 ? 0.0743 | 0.8338 ? 0.0727 | 5.2180 ? 1.8216 | 0.8977 ? 0.0663 |
| ds1 | all_71 | RF | 0.9225 ? 0.0317 | 0.9142 ? 0.0361 | 3.4436 ? 1.1344 | 0.9331 ? 0.0461 |
| ds2 | morphology_only | HGB | 0.9249 ? 0.0130 | 0.9219 ? 0.0131 | 4.2345 ? 0.3948 | 0.9297 ? 0.0135 |
| ds2 | texture_only | HGB | 0.9424 ? 0.0170 | 0.9397 ? 0.0179 | 2.9493 ? 0.5744 | 0.9644 ? 0.0161 |
| ds2 | spatial_fractal_only | HGB | 0.7260 ? 0.0341 | 0.7146 ? 0.0331 | 9.3071 ? 0.8516 | 0.7816 ? 0.0416 |
| ds2 | frequency_only | HGB | 0.5724 ? 0.0265 | 0.5758 ? 0.0266 | 15.9258 ? 0.8313 | 0.5311 ? 0.0593 |
| ds2 | color_only | HGB | 0.6232 ? 0.0605 | 0.6210 ? 0.0582 | 7.3212 ? 1.8457 | 0.8866 ? 0.0558 |
| ds2 | original_61 | HGB | 0.9482 ? 0.0112 | 0.9456 ? 0.0119 | 2.6559 ? 0.5323 | 0.9673 ? 0.0162 |
| ds2 | new_10_only | HGB | 0.9338 ? 0.0197 | 0.9309 ? 0.0198 | 2.6220 ? 0.4015 | 0.9694 ? 0.0102 |
| ds2 | all_71 | HGB | 0.9556 ? 0.0113 | 0.9536 ? 0.0117 | 2.1268 ? 0.3658 | 0.9736 ? 0.0118 |
| ds2 | morphology_only | RF | 0.9224 ? 0.0186 | 0.9191 ? 0.0193 | 3.8843 ? 0.4128 | 0.9206 ? 0.0162 |
| ds2 | texture_only | RF | 0.9338 ? 0.0150 | 0.9307 ? 0.0153 | 2.7537 ? 0.7270 | 0.9586 ? 0.0239 |
| ds2 | spatial_fractal_only | RF | 0.7290 ? 0.0329 | 0.7149 ? 0.0296 | 9.0063 ? 0.8497 | 0.7773 ? 0.0414 |
| ds2 | frequency_only | RF | 0.5671 ? 0.0264 | 0.5707 ? 0.0267 | 16.3442 ? 0.8027 | 0.4886 ? 0.0520 |
| ds2 | color_only | RF | 0.5512 ? 0.0543 | 0.5508 ? 0.0503 | 7.9689 ? 1.6669 | 0.8431 ? 0.0551 |
| ds2 | original_61 | RF | 0.9408 ? 0.0066 | 0.9381 ? 0.0072 | 2.5496 ? 0.6080 | 0.9600 ? 0.0226 |
| ds2 | new_10_only | RF | 0.9249 ? 0.0241 | 0.9219 ? 0.0244 | 2.2351 ? 0.3923 | 0.9663 ? 0.0110 |
| ds2 | all_71 | RF | 0.9496 ? 0.0099 | 0.9474 ? 0.0100 | 1.9689 ? 0.4226 | 0.9686 ? 0.0163 |

## Blocked RF permutation importance

Each entry averages ten permutations per held-out fold before aggregation. Positive changes indicate worse performance after shuffling.

### DS1

| Rank | Feature | Macro-F1 drop | Feature | MAE increase |
|---:|---|---:|---|---:|
| 1 | lab_b_mean | 0.01630 ? 0.01156 | lab_b_mean | 8.55706 ? 0.65660 |
| 2 | gabor_ang0_f0.3_skew | 0.00629 ? 0.00622 | contrast | 4.45062 ? 3.03388 |
| 3 | gabor_ang90_f0.3_skew | 0.00588 ? 0.00463 | gabor_ang135_f0.1_mean | 3.01707 ? 1.08360 |
| 4 | mean_local_std | 0.00558 ? 0.00340 | gabor_ang45_f0.1_mean | 2.21507 ? 0.79000 |
| 5 | gabor_ang135_f0.3_skew | 0.00531 ? 0.00140 | laplacian_variance | 2.07641 ? 1.68276 |
| 6 | gabor_ang45_f0.3_skew | 0.00475 ? 0.00279 | energy | 1.80661 ? 0.81817 |
| 7 | gabor_ang0_f0.3_max | 0.00347 ? 0.00302 | mean_local_std | 1.74694 ? 1.16314 |
| 8 | max_thickness | 0.00337 ? 0.00370 | high_freq_fft_ratio | 1.56473 ? 0.54266 |
| 9 | contrast | 0.00328 ? 0.00342 | fft_energy | 1.20250 ? 0.61268 |
| 10 | edge_density | 0.00274 ? 0.00428 | edge_density | 1.19361 ? 1.34834 |
| 11 | energy | 0.00264 ? 0.00337 | gabor_ang135_f0.1_max | 0.91270 ? 0.46194 |
| 12 | orientation_coherence | 0.00259 ? 0.00815 | gabor_ang135_f0.3_mean | 0.79739 ? 0.29732 |
| 13 | std_local_std | 0.00258 ? 0.00094 | orientation_coherence | 0.66951 ? 0.34945 |
| 14 | high_freq_fft_ratio | 0.00256 ? 0.00345 | gabor_ang0_f0.3_skew | 0.66027 ? 0.36347 |
| 15 | mean_cluster_area | 0.00226 ? 0.00273 | gabor_ang45_f0.3_mean | 0.60916 ? 0.15226 |

### DS2

| Rank | Feature | Macro-F1 drop | Feature | MAE increase |
|---:|---|---:|---|---:|
| 1 | lab_b_mean | 0.03653 ? 0.00988 | lab_b_mean | 16.77758 ? 2.00315 |
| 2 | mean_thickness | 0.00556 ? 0.00328 | correlation | 4.68846 ? 0.36288 |
| 3 | mean_intensity | 0.00244 ? 0.00498 | mean_thickness | 1.61583 ? 0.19651 |
| 4 | skew | 0.00201 ? 0.00389 | skeleton_branches | 1.60770 ? 0.35874 |
| 5 | orientation_coherence | 0.00126 ? 0.00295 | orientation_coherence | 1.20054 ? 0.55541 |
| 6 | max_thickness | 0.00089 ? 0.00135 | skeleton_length | 0.96178 ? 0.79961 |
| 7 | skeleton_branches | 0.00055 ? 0.00401 | std_local_std | 0.80673 ? 0.47940 |
| 8 | std_local_std | 0.00054 ? 0.00291 | mean_intensity | 0.57484 ? 0.25037 |
| 9 | area_fraction | 0.00030 ? 0.00154 | contrast | 0.46889 ? 0.17877 |
| 10 | mean_cluster_area | 0.00026 ? 0.00306 | num_clusters | 0.46043 ? 0.22138 |
| 11 | skeleton_length | 0.00025 ? 0.00148 | mean_cluster_area | 0.43892 ? 0.15230 |
| 12 | gabor_ang45_f0.3_skew | 0.00024 ? 0.00081 | lcc_fraction | 0.36855 ? 0.27273 |
| 13 | gabor_ang0_f0.3_std | 0.00022 ? 0.00162 | gabor_ang45_f0.1_mean | 0.35190 ? 0.12235 |
| 14 | gabor_ang135_f0.3_mean | 0.00021 ? 0.00170 | area_fraction | 0.32284 ? 0.16353 |
| 15 | gabor_ang135_f0.3_std | 0.00015 ? 0.00194 | gabor_ang135_f0.1_mean | 0.32017 ? 0.06898 |
