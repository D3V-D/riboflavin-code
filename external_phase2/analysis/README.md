# External validation and cross-material comparison

Offset 0.05 lowered family-weighted error in both riboflavin conditions and raised it in the two external image collections. Dynamic guidance at zero offset performed best for class transfer on cephalexin but showed worse distributional agreement than unconstrained training. These are exploratory comparisons conditional on one training seed.

## Reproduction

Run analyze.py then checks.py from the project root with the repository on PYTHONPATH. All observations are from existing CSVs. No adapter was retrained. Primary comparisons are paired within cohort on original seeds 42–141 present across all four arms. Each cohort has equal weight. The paired external count per arm is 503 needle images plus 200 cephalexin images. The all view includes retries. needle_no5 drops the entire most screened cohort. Shared successful seeds still represent a selected subset.

## Definitions

W is the average of five equally weighted family means of per-descriptor Wasserstein distances divided by real cohort sample SD. MAZ uses absolute mean shifts instead. Geometry, skeleton/topology, intensity, Gabor and other texture use the existing family grouping with Lab removed. Flat gives each descriptor equal weight. Held averages the nine descriptors excluded from the original training loss after removing Lab. Descriptors with negligible real variance are omitted. The mask-independent sensitivity average gives equal weight to eligible grayscale measurements computed without foreground masks.

Diversity is median pairwise Euclidean distance in standardized feature space divided by the real equivalent. Area SD uses the same ratio for foreground coverage variability. nn_ratio compares median nearest real distance with the real leave-one-out median. These are descriptive proxies. The external random real reference uses 10 random splits sized to matched synthetic counts and full-cohort SD. It is not an independent batch reference.

RF is mean per-cohort correct classification for 300-tree seed-42 forests trained on all real fields separately per dataset, using 62 descriptors. DS1 predicts concentration, not type. External tasks are loading and impurity class. Impurity labels are confounded with acquisition series. The 62 names are shared but masks are material specific, and narrow within-cohort real SD can amplify standardized errors. Interpret effects primarily within datasets. Offset settings also change training RNG consumption in this protocol.

## Sensitivity

All saved needle W versus paired, in order unconstrained 0, dynamic 0, unconstrained 0.05, dynamic 0.05: 4.21/4.26, 3.89/3.85, 4.83/4.83, 6.96/6.90. Excluding 5 wt% yields 3.53, 3.34, 4.54, 6.14 paired. The dynamic advantage at zero offset reverses for needles with descriptor rather than family weighting. On mask-independent features, offset 0.05 increases errors for both external materials and slightly increases DS2 errors.
