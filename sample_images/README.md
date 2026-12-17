# Crystal microscopy · real and generated fields

Each row shows a real field and four independently generated images at a common seed. Click an image for the 512 × 512 PNG. Column numbers give noise offset. Dynamic denotes morphology-informed training. DS1 types are clusters within a concentration. The real field is not an input to the four generations.

[Selection manifest](manifest.csv) · [Selection script](select_samples.py) · [Study reports](../SUPPLEMENTARY_REPORTS.md)

## How the examples were chosen

All 18 riboflavin and eight external cohorts appear here, including cohorts with poor transfer. Within each cohort and arm, we measure each image's mean absolute deviation from descriptor medians in units of the within-group SD. We rank distances separately for geometry, topology, intensity, Gabor and other texture features, then rank the equal-weight mean of the five percentile ranks. The real field is closest to the 50th percentile. The generated quartet minimizes mean squared departure from the 50th percentile across the four arms. Ties use source path or lowest seed. Candidates are original seeds 42 through 141 retained in every arm, excluding retries. The selection uses 62 grayscale descriptors and no classifier scores or visual ratings. Each model is compared with its own distribution. These examples illustrate typicality under this rule, not the full range of variation. Screening reduced the 5 wt% pool to 30 seeds.

Riboflavin fields use the study center crop and bicubic resize. External real fields use the study grayscale preparation. Generated files are original PNGs. Rerunning the script requires the local experimental data and Python environment.

External field credits are OpenCrystalData, [Ag-Crystal Image Characterization](https://www.kaggle.com/datasets/opencrystaldata/agcrystal-images) and [Crystallization impurity detection](https://www.kaggle.com/datasets/opencrystaldata/cephalexin-reactive-crystallization). The adapted external real fields are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original archive filenames are in the manifest.

## Riboflavin · NaOH dilution

**1 · type 0** · seed 71 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 1_type_0 real](ds1/1_type_0/real.png)](ds1/1_type_0/real.png)|[![ds1 1_type_0 unconstrained_0](ds1/1_type_0/unconstrained_0.png)](ds1/1_type_0/unconstrained_0.png)|[![ds1 1_type_0 dynamic_0](ds1/1_type_0/dynamic_0.png)](ds1/1_type_0/dynamic_0.png)|[![ds1 1_type_0 unconstrained_005](ds1/1_type_0/unconstrained_005.png)](ds1/1_type_0/unconstrained_005.png)|[![ds1 1_type_0 dynamic_005](ds1/1_type_0/dynamic_005.png)](ds1/1_type_0/dynamic_005.png)|

**1 · type 1** · seed 129 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 1_type_1 real](ds1/1_type_1/real.png)](ds1/1_type_1/real.png)|[![ds1 1_type_1 unconstrained_0](ds1/1_type_1/unconstrained_0.png)](ds1/1_type_1/unconstrained_0.png)|[![ds1 1_type_1 dynamic_0](ds1/1_type_1/dynamic_0.png)](ds1/1_type_1/dynamic_0.png)|[![ds1 1_type_1 unconstrained_005](ds1/1_type_1/unconstrained_005.png)](ds1/1_type_1/unconstrained_005.png)|[![ds1 1_type_1 dynamic_005](ds1/1_type_1/dynamic_005.png)](ds1/1_type_1/dynamic_005.png)|

**6.25 · type 0** · seed 113 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 6.25_type_0 real](ds1/6.25_type_0/real.png)](ds1/6.25_type_0/real.png)|[![ds1 6.25_type_0 unconstrained_0](ds1/6.25_type_0/unconstrained_0.png)](ds1/6.25_type_0/unconstrained_0.png)|[![ds1 6.25_type_0 dynamic_0](ds1/6.25_type_0/dynamic_0.png)](ds1/6.25_type_0/dynamic_0.png)|[![ds1 6.25_type_0 unconstrained_005](ds1/6.25_type_0/unconstrained_005.png)](ds1/6.25_type_0/unconstrained_005.png)|[![ds1 6.25_type_0 dynamic_005](ds1/6.25_type_0/dynamic_005.png)](ds1/6.25_type_0/dynamic_005.png)|

**6.25 · type 1** · seed 78 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 6.25_type_1 real](ds1/6.25_type_1/real.png)](ds1/6.25_type_1/real.png)|[![ds1 6.25_type_1 unconstrained_0](ds1/6.25_type_1/unconstrained_0.png)](ds1/6.25_type_1/unconstrained_0.png)|[![ds1 6.25_type_1 dynamic_0](ds1/6.25_type_1/dynamic_0.png)](ds1/6.25_type_1/dynamic_0.png)|[![ds1 6.25_type_1 unconstrained_005](ds1/6.25_type_1/unconstrained_005.png)](ds1/6.25_type_1/unconstrained_005.png)|[![ds1 6.25_type_1 dynamic_005](ds1/6.25_type_1/dynamic_005.png)](ds1/6.25_type_1/dynamic_005.png)|

**12.5 · type 0** · seed 103 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 12.5_type_0 real](ds1/12.5_type_0/real.png)](ds1/12.5_type_0/real.png)|[![ds1 12.5_type_0 unconstrained_0](ds1/12.5_type_0/unconstrained_0.png)](ds1/12.5_type_0/unconstrained_0.png)|[![ds1 12.5_type_0 dynamic_0](ds1/12.5_type_0/dynamic_0.png)](ds1/12.5_type_0/dynamic_0.png)|[![ds1 12.5_type_0 unconstrained_005](ds1/12.5_type_0/unconstrained_005.png)](ds1/12.5_type_0/unconstrained_005.png)|[![ds1 12.5_type_0 dynamic_005](ds1/12.5_type_0/dynamic_005.png)](ds1/12.5_type_0/dynamic_005.png)|

**12.5 · type 1** · seed 94 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 12.5_type_1 real](ds1/12.5_type_1/real.png)](ds1/12.5_type_1/real.png)|[![ds1 12.5_type_1 unconstrained_0](ds1/12.5_type_1/unconstrained_0.png)](ds1/12.5_type_1/unconstrained_0.png)|[![ds1 12.5_type_1 dynamic_0](ds1/12.5_type_1/dynamic_0.png)](ds1/12.5_type_1/dynamic_0.png)|[![ds1 12.5_type_1 unconstrained_005](ds1/12.5_type_1/unconstrained_005.png)](ds1/12.5_type_1/unconstrained_005.png)|[![ds1 12.5_type_1 dynamic_005](ds1/12.5_type_1/dynamic_005.png)](ds1/12.5_type_1/dynamic_005.png)|

**25 · type 0** · seed 44 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 25_type_0 real](ds1/25_type_0/real.png)](ds1/25_type_0/real.png)|[![ds1 25_type_0 unconstrained_0](ds1/25_type_0/unconstrained_0.png)](ds1/25_type_0/unconstrained_0.png)|[![ds1 25_type_0 dynamic_0](ds1/25_type_0/dynamic_0.png)](ds1/25_type_0/dynamic_0.png)|[![ds1 25_type_0 unconstrained_005](ds1/25_type_0/unconstrained_005.png)](ds1/25_type_0/unconstrained_005.png)|[![ds1 25_type_0 dynamic_005](ds1/25_type_0/dynamic_005.png)](ds1/25_type_0/dynamic_005.png)|

**25 · type 1** · seed 118 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 25_type_1 real](ds1/25_type_1/real.png)](ds1/25_type_1/real.png)|[![ds1 25_type_1 unconstrained_0](ds1/25_type_1/unconstrained_0.png)](ds1/25_type_1/unconstrained_0.png)|[![ds1 25_type_1 dynamic_0](ds1/25_type_1/dynamic_0.png)](ds1/25_type_1/dynamic_0.png)|[![ds1 25_type_1 unconstrained_005](ds1/25_type_1/unconstrained_005.png)](ds1/25_type_1/unconstrained_005.png)|[![ds1 25_type_1 dynamic_005](ds1/25_type_1/dynamic_005.png)](ds1/25_type_1/dynamic_005.png)|

**50 · type 0** · seed 72 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 50_type_0 real](ds1/50_type_0/real.png)](ds1/50_type_0/real.png)|[![ds1 50_type_0 unconstrained_0](ds1/50_type_0/unconstrained_0.png)](ds1/50_type_0/unconstrained_0.png)|[![ds1 50_type_0 dynamic_0](ds1/50_type_0/dynamic_0.png)](ds1/50_type_0/dynamic_0.png)|[![ds1 50_type_0 unconstrained_005](ds1/50_type_0/unconstrained_005.png)](ds1/50_type_0/unconstrained_005.png)|[![ds1 50_type_0 dynamic_005](ds1/50_type_0/dynamic_005.png)](ds1/50_type_0/dynamic_005.png)|

**50 · type 1** · seed 49 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 50_type_1 real](ds1/50_type_1/real.png)](ds1/50_type_1/real.png)|[![ds1 50_type_1 unconstrained_0](ds1/50_type_1/unconstrained_0.png)](ds1/50_type_1/unconstrained_0.png)|[![ds1 50_type_1 dynamic_0](ds1/50_type_1/dynamic_0.png)](ds1/50_type_1/dynamic_0.png)|[![ds1 50_type_1 unconstrained_005](ds1/50_type_1/unconstrained_005.png)](ds1/50_type_1/unconstrained_005.png)|[![ds1 50_type_1 dynamic_005](ds1/50_type_1/dynamic_005.png)](ds1/50_type_1/dynamic_005.png)|

**100 · type 0** · seed 121 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 100_type_0 real](ds1/100_type_0/real.png)](ds1/100_type_0/real.png)|[![ds1 100_type_0 unconstrained_0](ds1/100_type_0/unconstrained_0.png)](ds1/100_type_0/unconstrained_0.png)|[![ds1 100_type_0 dynamic_0](ds1/100_type_0/dynamic_0.png)](ds1/100_type_0/dynamic_0.png)|[![ds1 100_type_0 unconstrained_005](ds1/100_type_0/unconstrained_005.png)](ds1/100_type_0/unconstrained_005.png)|[![ds1 100_type_0 dynamic_005](ds1/100_type_0/dynamic_005.png)](ds1/100_type_0/dynamic_005.png)|

**100 · type 1** · seed 107 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds1 100_type_1 real](ds1/100_type_1/real.png)](ds1/100_type_1/real.png)|[![ds1 100_type_1 unconstrained_0](ds1/100_type_1/unconstrained_0.png)](ds1/100_type_1/unconstrained_0.png)|[![ds1 100_type_1 dynamic_0](ds1/100_type_1/dynamic_0.png)](ds1/100_type_1/dynamic_0.png)|[![ds1 100_type_1 unconstrained_005](ds1/100_type_1/unconstrained_005.png)](ds1/100_type_1/unconstrained_005.png)|[![ds1 100_type_1 dynamic_005](ds1/100_type_1/dynamic_005.png)](ds1/100_type_1/dynamic_005.png)|

## Riboflavin · DI water dilution

**1** · seed 106 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds2 1 real](ds2/1/real.png)](ds2/1/real.png)|[![ds2 1 unconstrained_0](ds2/1/unconstrained_0.png)](ds2/1/unconstrained_0.png)|[![ds2 1 dynamic_0](ds2/1/dynamic_0.png)](ds2/1/dynamic_0.png)|[![ds2 1 unconstrained_005](ds2/1/unconstrained_005.png)](ds2/1/unconstrained_005.png)|[![ds2 1 dynamic_005](ds2/1/dynamic_005.png)](ds2/1/dynamic_005.png)|

**6.25** · seed 109 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds2 6.25 real](ds2/6.25/real.png)](ds2/6.25/real.png)|[![ds2 6.25 unconstrained_0](ds2/6.25/unconstrained_0.png)](ds2/6.25/unconstrained_0.png)|[![ds2 6.25 dynamic_0](ds2/6.25/dynamic_0.png)](ds2/6.25/dynamic_0.png)|[![ds2 6.25 unconstrained_005](ds2/6.25/unconstrained_005.png)](ds2/6.25/unconstrained_005.png)|[![ds2 6.25 dynamic_005](ds2/6.25/dynamic_005.png)](ds2/6.25/dynamic_005.png)|

**12.5** · seed 56 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds2 12.5 real](ds2/12.5/real.png)](ds2/12.5/real.png)|[![ds2 12.5 unconstrained_0](ds2/12.5/unconstrained_0.png)](ds2/12.5/unconstrained_0.png)|[![ds2 12.5 dynamic_0](ds2/12.5/dynamic_0.png)](ds2/12.5/dynamic_0.png)|[![ds2 12.5 unconstrained_005](ds2/12.5/unconstrained_005.png)](ds2/12.5/unconstrained_005.png)|[![ds2 12.5 dynamic_005](ds2/12.5/dynamic_005.png)](ds2/12.5/dynamic_005.png)|

**25** · seed 88 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds2 25 real](ds2/25/real.png)](ds2/25/real.png)|[![ds2 25 unconstrained_0](ds2/25/unconstrained_0.png)](ds2/25/unconstrained_0.png)|[![ds2 25 dynamic_0](ds2/25/dynamic_0.png)](ds2/25/dynamic_0.png)|[![ds2 25 unconstrained_005](ds2/25/unconstrained_005.png)](ds2/25/unconstrained_005.png)|[![ds2 25 dynamic_005](ds2/25/dynamic_005.png)](ds2/25/dynamic_005.png)|

**50** · seed 99 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds2 50 real](ds2/50/real.png)](ds2/50/real.png)|[![ds2 50 unconstrained_0](ds2/50/unconstrained_0.png)](ds2/50/unconstrained_0.png)|[![ds2 50 dynamic_0](ds2/50/dynamic_0.png)](ds2/50/dynamic_0.png)|[![ds2 50 unconstrained_005](ds2/50/unconstrained_005.png)](ds2/50/unconstrained_005.png)|[![ds2 50 dynamic_005](ds2/50/dynamic_005.png)](ds2/50/dynamic_005.png)|

**100** · seed 109 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![ds2 100 real](ds2/100/real.png)](ds2/100/real.png)|[![ds2 100 unconstrained_0](ds2/100/unconstrained_0.png)](ds2/100/unconstrained_0.png)|[![ds2 100 dynamic_0](ds2/100/dynamic_0.png)](ds2/100/dynamic_0.png)|[![ds2 100 unconstrained_005](ds2/100/unconstrained_005.png)](ds2/100/unconstrained_005.png)|[![ds2 100 dynamic_005](ds2/100/dynamic_005.png)](ds2/100/dynamic_005.png)|

## Agrochemical needles · solid loading

**0.1 wt%** · seed 82 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![needles needle_0.1 real](needles/needle_0.1/real.png)](needles/needle_0.1/real.png)|[![needles needle_0.1 unconstrained_0](needles/needle_0.1/unconstrained_0.png)](needles/needle_0.1/unconstrained_0.png)|[![needles needle_0.1 dynamic_0](needles/needle_0.1/dynamic_0.png)](needles/needle_0.1/dynamic_0.png)|[![needles needle_0.1 unconstrained_005](needles/needle_0.1/unconstrained_005.png)](needles/needle_0.1/unconstrained_005.png)|[![needles needle_0.1 dynamic_005](needles/needle_0.1/dynamic_005.png)](needles/needle_0.1/dynamic_005.png)|

**0.3 wt%** · seed 103 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![needles needle_0.3 real](needles/needle_0.3/real.png)](needles/needle_0.3/real.png)|[![needles needle_0.3 unconstrained_0](needles/needle_0.3/unconstrained_0.png)](needles/needle_0.3/unconstrained_0.png)|[![needles needle_0.3 dynamic_0](needles/needle_0.3/dynamic_0.png)](needles/needle_0.3/dynamic_0.png)|[![needles needle_0.3 unconstrained_005](needles/needle_0.3/unconstrained_005.png)](needles/needle_0.3/unconstrained_005.png)|[![needles needle_0.3 dynamic_005](needles/needle_0.3/dynamic_005.png)](needles/needle_0.3/dynamic_005.png)|

**0.5 wt%** · seed 83 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![needles needle_0.5 real](needles/needle_0.5/real.png)](needles/needle_0.5/real.png)|[![needles needle_0.5 unconstrained_0](needles/needle_0.5/unconstrained_0.png)](needles/needle_0.5/unconstrained_0.png)|[![needles needle_0.5 dynamic_0](needles/needle_0.5/dynamic_0.png)](needles/needle_0.5/dynamic_0.png)|[![needles needle_0.5 unconstrained_005](needles/needle_0.5/unconstrained_005.png)](needles/needle_0.5/unconstrained_005.png)|[![needles needle_0.5 dynamic_005](needles/needle_0.5/dynamic_005.png)](needles/needle_0.5/dynamic_005.png)|

**1 wt%** · seed 79 - 96 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![needles needle_1 real](needles/needle_1/real.png)](needles/needle_1/real.png)|[![needles needle_1 unconstrained_0](needles/needle_1/unconstrained_0.png)](needles/needle_1/unconstrained_0.png)|[![needles needle_1 dynamic_0](needles/needle_1/dynamic_0.png)](needles/needle_1/dynamic_0.png)|[![needles needle_1 unconstrained_005](needles/needle_1/unconstrained_005.png)](needles/needle_1/unconstrained_005.png)|[![needles needle_1 dynamic_005](needles/needle_1/dynamic_005.png)](needles/needle_1/dynamic_005.png)|

**3.5 wt%** · seed 141 - 77 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![needles needle_3.5 real](needles/needle_3.5/real.png)](needles/needle_3.5/real.png)|[![needles needle_3.5 unconstrained_0](needles/needle_3.5/unconstrained_0.png)](needles/needle_3.5/unconstrained_0.png)|[![needles needle_3.5 dynamic_0](needles/needle_3.5/dynamic_0.png)](needles/needle_3.5/dynamic_0.png)|[![needles needle_3.5 unconstrained_005](needles/needle_3.5/unconstrained_005.png)](needles/needle_3.5/unconstrained_005.png)|[![needles needle_3.5 dynamic_005](needles/needle_3.5/dynamic_005.png)](needles/needle_3.5/dynamic_005.png)|

**5 wt%** · seed 128 - 30 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![needles needle_5 real](needles/needle_5/real.png)](needles/needle_5/real.png)|[![needles needle_5 unconstrained_0](needles/needle_5/unconstrained_0.png)](needles/needle_5/unconstrained_0.png)|[![needles needle_5 dynamic_0](needles/needle_5/dynamic_0.png)](needles/needle_5/dynamic_0.png)|[![needles needle_5 unconstrained_005](needles/needle_5/unconstrained_005.png)](needles/needle_5/unconstrained_005.png)|[![needles needle_5 dynamic_005](needles/needle_5/dynamic_005.png)](needles/needle_5/dynamic_005.png)|

## Cephalexin · impurity series

**with impurity** · seed 100 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![cephalexin with_impurity real](cephalexin/with_impurity/real.png)](cephalexin/with_impurity/real.png)|[![cephalexin with_impurity unconstrained_0](cephalexin/with_impurity/unconstrained_0.png)](cephalexin/with_impurity/unconstrained_0.png)|[![cephalexin with_impurity dynamic_0](cephalexin/with_impurity/dynamic_0.png)](cephalexin/with_impurity/dynamic_0.png)|[![cephalexin with_impurity unconstrained_005](cephalexin/with_impurity/unconstrained_005.png)](cephalexin/with_impurity/unconstrained_005.png)|[![cephalexin with_impurity dynamic_005](cephalexin/with_impurity/dynamic_005.png)](cephalexin/with_impurity/dynamic_005.png)|

**without impurity** · seed 56 - 100 shared candidates

| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |
|---|---|---|---|---|
|[![cephalexin without_impurity real](cephalexin/without_impurity/real.png)](cephalexin/without_impurity/real.png)|[![cephalexin without_impurity unconstrained_0](cephalexin/without_impurity/unconstrained_0.png)](cephalexin/without_impurity/unconstrained_0.png)|[![cephalexin without_impurity dynamic_0](cephalexin/without_impurity/dynamic_0.png)](cephalexin/without_impurity/dynamic_0.png)|[![cephalexin without_impurity unconstrained_005](cephalexin/without_impurity/unconstrained_005.png)](cephalexin/without_impurity/unconstrained_005.png)|[![cephalexin without_impurity dynamic_005](cephalexin/without_impurity/dynamic_005.png)](cephalexin/without_impurity/dynamic_005.png)|
