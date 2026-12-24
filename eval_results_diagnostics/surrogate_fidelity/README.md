# Structural surrogate diagnostic

All 8,262 real fields in the 18 calibration cohorts. No training or changes to study inputs. The same real images define means and SDs and are used to compare measurements. This is an in-sample diagnostic of the measurement functions, not a generalization or gradient test.

## Reproduction

From the project root in ribo_training with PYTHONPATH=. run measure.py, shapes.py, analyze.py and hinge.py in this directory using python -B. Use a fresh output directory containing the four scripts for a rerun. The measurement script refuses to replace existing paired exports.

- measure.py applies the original training function with calibration preprocessing to every field. It verifies path/key membership and all archived evaluation columns against the original feature CSVs by label, capture and filename. Both paired CSVs contain the 16 matching evaluation columns and 16 soft columns.
- shapes.py generates 34 binary controls and measures each with both original functions. These are geometry probes, not real microscopy. Intensity values are 20 and 220 so both masks isolate the same foreground.
- analyze.py verifies the calibration moments against both JSONs. The largest absolute discrepancy across means and SDs was below 1.1e-11. Correlations are calculated separately within each cohort, then summarized by an unweighted median. Inactive terms have calibration SD below 1e-5. Undefined correlations for constant measurements and self-adjustment are blank.
- hinge.py standardizes each measurement by its own cohort mean and sample SD. A hit requires both scores to exceed one SD in the same direction. Recall uses evaluation excursions as denominator. Opposite means both exceeded one SD in opposite tails. This simulates the threshold rule on real fields, not on noisy predictions during optimization.

## Tables

summary.csv and correspondence.csv give matched Pearson and Spearman correlations, ranges, SD and area-adjusted rank correlations. Partial correlations remove a linear fit to the evaluation area rank from both ranks. training_pairs.csv and redundancy.csv cover all 120 surrogate pairs. cross.csv and cross_median.csv compare every surrogate with each evaluation descriptor. saturation.csv uses 6.99999 as the near-cap threshold. Its no_core field denotes zero measured eccentricity, which can also occur for circular components. hinge_summary.csv and hinge_by_cohort.csv report tail agreement. shape_tests.csv contains all controlled measurements.

## Review flags

The median within-cohort Spearman correlation for component eccentricity was -0.086. The three skeleton proxies had median correlations of 0.303 to 0.478 with their namesakes and 0.832 to 0.888 with at least one distance-transform measurement. The length and branch proxies had median mutual rank correlation 0.991. The thickness maximum was inactive in four DS2 cohorts. The remaining eleven proxies had median rank correlations of 0.896 or higher, with some weaker individual cohorts. Association does not establish that the optimized gradients match or that the descriptors measure physical growth.

