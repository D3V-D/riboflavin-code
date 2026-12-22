from pathlib import Path
import pandas as pd,numpy as np,zipfile
from sklearn.metrics import r2_score,mean_absolute_error
p=Path('pi_figures')
d=pd.read_csv('eval_results_offset005/rf_transfer.csv')
stats=[]
for ds in ['ds1','ds2']:
 for k,h in pd.read_csv(p/'data'/(ds+'.csv')).groupby('view'):
  m,b=np.polyfit(h.y,h.reg,1);acc=(h.y==h.pred).mean();err=mean_absolute_error(h.y,h.reg);r=r2_score(h.y,h.reg)
  stats.append([ds,k,len(h),acc,err,r,m,b])
  if '_' in k:
   arm,off=k.split('_');v=d[(d.group==ds+'_'+arm)&(d.spec==71)&(d.noise_offset==(0 if off=='0' else .05))].iloc[0]
   print(ds,k,round(acc-v.accuracy,5),round(err-v.mae,5))
pd.DataFrame(stats,columns=['dataset','view','n','accuracy','mae','r2','slope','intercept']).to_csv(p/'data/regression_summary.csv',index=False)
(p/'README.md').write_text("""# Riboflavin microscopy figures

Compile PI_brief.tex or Riboflavin.tex with pdfLaTeX from this directory. The 13-slide brief is the opening sequence of the 68-slide full deck. All vector figures and microscopy panels are included. No external data is needed for compilation.

data/contents.csv maps slide numbers to titles. data/images.csv lists original workspace paths. data/ds1.csv and ds2.csv contain the plotted predictions. The regression line is the ordinary least squares fit of RF predictions against nominal concentrations. RF R-squared and MAE are computed on pooled predictions. Regression and classification are separately trained estimators. Capture blocks may share crystals. Concentration units were left unspecified pending experimental confirmation.

The Python scripts regenerate the plots only in the original project workspace. The tables/ folder holds supporting result tables. Original training images and model weights are excluded.

External imagery derives from OpenCrystalData, CC BY-SA 4.0, via Kaggle. Real fields are resized and converted to grayscale. VAE panels are reconstructions and model outputs are independent generations. See tables/external_inspection/REPORT.md for attribution and source links. License https://creativecommons.org/licenses/by-sa/4.0/
""",encoding='utf8')
with zipfile.ZipFile(p/'Beamer_source.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for pattern in ['*.tex','*.py','README.md','figures/*.pdf','data/*.csv']:
  for f in p.glob(pattern):z.write(f,f.relative_to(p))
 for pattern in ['benchmark*.csv','ablation*.csv','permutation_importance.csv','eval_results_final_audit/*.csv','eval_results_offset005/*summary.csv','eval_results_offset005/rf*.csv','eval_results_offset005/two_sample.csv','eval_results_full/exploratory_augmentation.csv','eval_results_diagnostics/blocked_pooled.csv','eval_results_diagnostics/cfg_sweep/summary.csv','eval_results_diagnostics/offset0025_pilot/summary.csv','eval_results_diagnostics/phase1_rng_ckpt_scale/*mean.csv','eval_results_diagnostics/overnight_phase2/stage1_cosine/summary.csv','external_inspection/REPORT.md','external_inspection/screened/benchmark.csv','external_inspection/screened/folds.csv','external_phase2/analysis/*.csv','external_phase2/anchors/*.csv','polarity_pilot/audit_comparison.csv','eval_results_physics_pilot/*/summary.csv']:
  for f in Path('.').glob(pattern):z.write(f,'tables/'+f.as_posix())
with zipfile.ZipFile(p/'Beamer_source.zip') as z:assert z.testzip() is None and len([x for x in z.namelist() if x.endswith('.pdf')])==68
