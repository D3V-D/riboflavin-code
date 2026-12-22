from pathlib import Path
import pandas as pd, numpy as np
p=Path('external_phase2/analysis')
d=pd.read_csv(p/'descriptors.csv').query("view=='paired' and feature!='brightness'").copy()
d['independent']=d.feature.str.startswith('gabor_')|d.feature.isin(['edge_density','contrast','energy','correlation','mean_local_std','std_local_std','fft_energy','orientation_coherence','laplacian_variance','high_freq_fft_ratio'])
q=d[d.independent].groupby(['dataset','arm','key']).W.mean().reset_index()
print(q.groupby(['dataset','arm']).W.mean().round(3))
q.to_csv(p/'mask_independent.csv',index=False)
c=pd.read_csv(p/'cohorts.csv').query("view=='paired'").pivot(index=['dataset','key'],columns='arm',values='W')
for a in ['dynamic','unconstrained']:
 c[a+'_offset_change']=c[a+'_005']-c[a+'_0']
print(c.groupby(level=0).agg(lambda x:sum(x<0)).iloc[:,-2:])
c.to_csv(p/'changes.csv')
s=pd.read_csv(p/'summary.csv').query("view=='paired'")
print(s.groupby('dataset').closer.max())
g=pd.read_csv(p/'predictions.csv').query("view=='paired' and dataset=='cex'");print(g.groupby(['arm','actual','prediction']).size())
