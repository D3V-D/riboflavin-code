import pandas as pd,numpy as np,json
from pathlib import Path
from common import FAMILIES,RED,NAMES
from features import HELDOUT_10
p=Path(__file__).parent
a=pd.read_csv(p/'distributional_fidelity.csv')
a['r2_63']=a.r2_63.astype(object)
a['r2_71']=a.r2_71.astype(object)
a.loc[a.cohorts==1,['r2_63','r2_71']]='undefined_single_label'
a.to_csv(p/'distributional_fidelity.csv',index=False)
(p/'metric_definitions.json').write_text(json.dumps(dict(families=FAMILIES,heldout10=HELDOUT_10,rf63=RED,rf71=NAMES,random_seed=42,random_repeats=20,sd_floor_in_real_units=1e-8),indent=2))
def table(df):
 def fmt(v):return f'{v:.3f}' if isinstance(v,float) else str(v)
 return '\n'.join(['|'+'|'.join(df.columns)+'|','|'+'---|'*len(df.columns)]+['|'+'|'.join(map(fmt,r))+'|' for r in df.itertuples(index=False,name=None)])
lines=['''# Phase 3 physical fidelity and nearest-neighbor audit

The lowest family-balanced standardized Wasserstein distances among full-coverage generators were 0.769 for DS1 Unconstrained and 0.653 for DS2 Dynamic, both with offset 0.05. Their real capture-order references were 0.386 and 0.574. The DS1 gap remains substantial. The frozen SD 1.5 VAE controls scored 0.211 and 0.249. They reconstruct real inputs and are not independent generators.

In the separate three-seed DS2 pilot, Unconstrained scored 0.645 +/- 0.013 and Dynamic scored 0.743 +/- 0.190. The latter varied strongly at 1% concentration. These selected cohorts and three training seeds do not establish a general advantage for either method. Shared adapters showed much larger errors than per-cohort training under the tested budgets.

## Distributional fidelity

Lower errors are better. W1 is the mean of feature-wise one-dimensional Wasserstein distances divided by each feature's real cohort sample SD. Family scores give each of six families equal weight. Held-out W1 averages ten descriptors absent from the structural penalty. MAZ uses absolute differences of means in the same SD units. Cohorts have equal weight.

The 63-feature correlation errors compare Pearson matrices using the raw Frobenius norm and the mean absolute error over 1,953 distinct off-diagonal pairs. Constant columns have zero off-diagonal correlations by convention. Absolute log-SD error averages absolute natural log ratios within families, with a minimum SD of 1e-8 real SD units. See [descriptor definitions](metric_definitions.json) and the [full table](distributional_fidelity.csv).
''',table(a[['ds','arm','stat','cohorts','W1_family','W1_heldout10','MAZ_family','MAZ71','MAZ63','abs_log_sd','corr_abs']]),'''
## Coverage and references

- DS1 has 12 concentration/type cohorts and DS2 has six concentration cohorts. Each synthetic condition uses 100 images per cohort. Fixed, Dynamic and Unconstrained suffixes 0 and 005 denote offsets 0 and 0.05. Shared results use 2,500 steps at strength 1.
- For each real cohort, compare two disjoint sets of min(100, floor(N/2)) images. Random results average 20 shuffles with generator seed 42. Blocked results compare earliest and latest capture numbers. Both use the full real cohort SD for scaling. These are within-dataset references, not independent experimental replicates or mathematical lower bounds. Synthetic and reconstructed images are compared with the full real cohort.
- Stage 1 cosine runs use 1,000 steps at the named adapter strength. DS1 covers 12.5, 6.25 and 50 type 0. Average the two 12.5 training seed variants with the other two cohorts fixed. DS2 covers 1% only. Stage 3 uses DS2 1, 6.25 and 50 at 1,000 steps and strength 1. Compute metrics separately per training seed, then mean and sample SD across 42, 123 and 456. Counts are per evaluation. The DS2 1% Dynamic seed 42 run is reused. Pilot metrics cannot be ranked directly against full-dataset metrics.
- RFs use 300 trees and seed 42 with the repository training-only six-SD filter and scaling. Real accuracies and regressions pool five-fold stratified or capture-blocked out-of-fold predictions. Other results use a forest fitted on all real images of that dataset, including the source images for the VAE. R2 is undefined at one concentration. Accuracy is a percentage and MAE is in concentration units. These measures assess transfer, not independent validation on new experimental batches.

## RF transfer
''',table(a[['ds','arm','stat','accuracy63_pct','mae63','r2_63','accuracy71_pct','mae71','r2_71']]),'''
## Offset 0.05 family breakdown

DS1 skeleton/topology is the closest family in both arms. Its largest discrepancies are intensity for Unconstrained and texture/FFT for Dynamic. DS2 color is closest and texture/FFT has the largest error in both arms. The color family contains only Lab b*. See [cohort-level results](family_errors_by_cohort.csv).
''',table(pd.read_csv(p/'family_errors.csv')),'''
## Nearest real training examples

For 3,600 synthetic queries and 8,262 real leave-one-out queries, use ordinary Euclidean distance over 63 descriptors divided by the reference sample SD. Primary neighbors use the corresponding training cohort. The dataset-wide columns use every image and SD in the corresponding dataset. Real queries exclude themselves. Real reference rows have a placeholder pixel_match value of 0. Synthetic pixel matches use SHA-256 of 512 by 512 RGB bytes against all prepared real images in that dataset.

No exact RGB match was found. None of the 3,600 synthetic distances fell below its cohort's empirical first percentile of real leave-one-out distances. The table gives the median across cohorts of synthetic median distance divided by real median distance. Larger distances can also indicate poor coverage or distribution shift. Consecutive captures can lower the real reference distances. Neither check rules out transformed copies, partial memorization or reliance on training data. Generalization requires independent experimental samples.
''']
m=pd.read_csv(p/'memorization_summary.csv').query("group!='real_loo'")
lines.append(table(m.groupby('group').agg(queries=('n','sum'),median_ratio=('median_ratio','median'),below_p01=('below_real_p01','sum'),exact_rgb=('pixel_matches','sum')).reset_index()))
(p/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
for f in p.glob('*.csv'):
 d=pd.read_csv(f)
 assert not d.isna().any().any()
 for c in d.select_dtypes('number'):assert np.isfinite(d[c]).all()
 for c in d.select_dtypes(exclude='number'):
  if c in ['r2_63','r2_71']:assert np.isfinite(d.loc[d.cohorts>1,c].astype(float)).all()
  assert not d[c].astype(str).str.fullmatch(r'(?i)[+-]?(inf(inity)?|nan)').any()
 print(f.name,len(d))
