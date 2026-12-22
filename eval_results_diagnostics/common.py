from pathlib import Path
import pandas as pd,numpy as np
from features import NAMES,CSV
from run_ml_benchmarks import splits,fit
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error,r2_score
D=Path("eval_results_diagnostics")
GM=[c for c in NAMES if c.startswith('gabor_') and c.endswith('_mean')]
B="brightness"
RED=[c for c in NAMES if c not in GM]
SPECS={"71":NAMES,"64":RED+[B],"63":RED}
ALL=NAMES+[B]
FAMILIES={
 "morphology":NAMES[:5]+NAMES[12:14]+["fractal_dim","solidity","aspect_ratio","lcc_fraction","lacunarity","orientation_coherence"],
 "skeleton_topology":NAMES[9:12]+["euler_number","branch_density"],
 "intensity":NAMES[5:9],
 "color":["lab_b_mean"],
 "gabor":[c for c in RED if c.startswith("gabor_")],
 "texture_fft":NAMES[14:19]+["fft_energy","laplacian_variance","high_freq_fft_ratio"]}
assert sorted(sum(FAMILIES.values(),[]))==sorted(RED) and len(RED)==63
def read(n):return pd.read_csv(D/(n+".csv"),dtype={"key":str})
def predict(model,d,cols):
    sc,c,r=model
    x=sc.transform(d[cols].to_numpy())
    return pd.DataFrame(dict(label=d.label.to_numpy(),key=d.key.to_numpy(),pred=c.predict(x).astype(float),reg=r.predict(x)))
def metrics(d):
    y=d.label
    ans=dict(n=len(d),accuracy=accuracy_score(y.astype(str),d.pred.astype(str)),mae=mean_absolute_error(y,d.reg))
    if y.nunique()>1:ans.update(macro_f1=f1_score(y.astype(str),d.pred.astype(str),average='macro'),r2=r2_score(y,d.reg))
    return ans
def distances(a,b):
    sd=a[ALL].std()
    z=(b[ALL].mean()-a[ALL].mean())/sd.where(sd>0)
    values={}
    for spec,names in {**SPECS,**FAMILIES}.items():
        values['maz_'+spec]=z[names].abs().mean()
        values['rmsz_'+spec]=np.sqrt(z[names].pow(2).mean())
    values['maz_balanced']=np.mean([values['maz_'+k] for k in FAMILIES])
    values['rmsz_balanced']=np.sqrt(np.mean([values['rmsz_'+k]**2 for k in FAMILIES]))
    for k in ['area_fraction',B,GM[0]]:
        values.update({k+'_real':a[k].mean(),k+'_test':b[k].mean(),k+'_z':z[k],k+'_pct':100*(b[k].mean()/a[k].mean()-1)})
    values['undefined_sd']=int(sd.eq(0).sum())
    return values
def summarize_z(data,name):
    df=pd.DataFrame(data)
    df.to_csv(D/(name+'_cohorts.csv'),index=False)
    df.drop(columns='key').groupby('group').mean().to_csv(D/(name+'_summary.csv'))
