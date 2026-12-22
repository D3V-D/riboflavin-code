import pandas as pd
from pathlib import Path
p=Path('external_phase2/anchors')
d=pd.read_csv(p/'details.csv');a=pd.read_csv(p/'cohorts.csv').query("arm=='VAE_paired'").copy()
h=d[d.feature=='high_freq_fft_ratio'].set_index('key').W
a['omit_fft_ratio']=a.W+(a.texture-a.key.map(h))/35
print(a[['key','W','omit_fft_ratio']]);print(a.groupby('dataset').omit_fft_ratio.mean())
a.to_csv(p/'sensitivity.csv',index=False)
