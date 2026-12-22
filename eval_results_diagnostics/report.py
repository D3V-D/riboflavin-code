from common import *
lines=['# Frozen VAE, illumination sensitivity and RF transfer','',
'Accuracy and macro-F1 are fractions except where marked %. MAE uses the original concentration units. Blocked metrics pool out-of-fold predictions. The fold means and SDs are in cv_fold_summary.csv.','']
def table(title,d):
    lines.extend(['## '+title,'','| '+' | '.join(d.columns)+' |','|'+'---|'*len(d.columns)])
    for r in d.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{x:.4f}' if isinstance(x,float) else str(x) for x in r)+' |')
    lines.append('')
table('RF and fidelity by descriptor specification',read('combined'))
lines+=['Real reference distances compare blocked test means with training means in the same cohort. VAE distances compare 100 deterministic reconstructions with their exact 100 originals in each cohort. Synthetic distances compare the 100 generated images to the complete real cohort. These references answer different questions. MAZ/RMSZ are computed per cohort and averaged equally. The six-family balanced metric uses the 63 columns and equal family weights, including a full family for b*. It is a distance, not a fourth RF model. No LBP was available.','']
v=read('vae_z_cohorts')
t=read('vae_rf_cohorts').pivot(index=['group','key'],columns='spec',values='accuracy').reset_index()
t.columns=['group','key','acc63','acc64','acc71']
table('Reconstruction by cohort, full real training set',v[['group','key','maz_71','rmsz_71','maz_63','rmsz_63','brightness_pct','area_fraction_z','brightness_z','gabor_ang0_f0.1_mean_z']].merge(t,on=['group','key']))
lines+=['Full-real RF transfer on reconstructions includes their source images in the training pool. For generalization, compare paired (original) and vae (reconstructed) below. Each prediction uses a model trained outside its source capture block.','']
p=read("blocked_pooled")
table('Blocked source versus reconstruction',p[p.condition.isin(['paired','vae'])])
target=read('target_metrics')
for title,d in [('Overall',p),('DS1 50',target[target.key=='label_50.0']),('DS2 1',target[target.key=='1']),('DS2 6.25',target[target.key=='6.25'])]:
    d=d[~d.condition.isin(['paired','vae'])].copy()
    d['condition']=d.condition.astype(int)
    w=d.pivot(index=['ds','condition'],columns='spec',values=['accuracy','mae'])
    w.columns=[f'{m}_{s}' for m,s in w.columns]
    table(title+' by shift (%)',w.reset_index())
table('Target brightness and dark-mask coverage',read('target_appearance'))
lines+=['## Protocol','','VAE weights SHA-256 a2b5134f4dbc140d9c11f11cba3233099e00af40f262f136c691fb7d38d2194c. SD 1.5, float32, posterior mode, direct decode, no denoising. Seed 42, 100 distinct samples per cohort. Sample order corresponds to decoded.npy. Brightness is the whole-image mean of PIL L. Multiplicative RGB shifts used rounding and uint8 clipping after the center crop and bicubic resize. Zero shift reused the verified real descriptors. Features were extracted once per shift and consumed only when each image was in its test fold. Each specification used train-only six-sigma filtering and scaling, then 300-tree RF classifiers and regressors, seed 42. The 63 features still include intensity and threshold-derived information. See descriptor_sets.json for exact families.','']
(D/'report.md').write_text('\n'.join(lines),encoding='utf8')
