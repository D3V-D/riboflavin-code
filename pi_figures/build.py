from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix,r2_score,mean_absolute_error
from features import prepare
from PIL import Image
P=Path('pi_figures');G=P/'figures';D=Path('eval_results_diagnostics');A=Path('eval_results_final_audit');E=Path('external_phase2');B=E/'analysis'
read=pd.read_csv
navy='#142E40';teal='#007C77';rust='#BB5029';blue='#3565A4';gold='#B78520';slate='#50677B'
colors=[blue,teal,rust,gold]
mpl.rcParams.update({'font.size':13,'axes.titlesize':16,'axes.titleweight':'bold','axes.titlepad':12,'axes.labelsize':13,'axes.labelcolor':navy,'text.color':navy,'xtick.color':slate,'ytick.color':slate,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#BCCDD4','pdf.fonttype':42,'pdf.compression':8,'legend.frameon':False,'figure.max_open_warning':0})
cm=LinearSegmentedColormap.from_list('scale',['#f0f6f6','#a1d8cf',teal,navy])
slides=[];sources=[]
def fig(n=1,m=1,**kw):
 return plt.subplots(n,m,figsize=(15,6.45),layout='constrained',**kw)
def end(f,title,note,sec=None):
 if sec is None:sec=section
 name=f'fig{len(slides)+1:02}'
 f.savefig(G/(name+'.pdf'),dpi=180);plt.close(f)
 slides.append((name,sec,title,note))
 print(name,title,flush=True)
def grid(a):
 a.set_axisbelow(True);a.grid(axis='y',lw=.7,color='#d8e3e8')
def heat(a,array,rows,cols,title='',fmt='.2f',lo=None,hi=None,fs=13):
 x=np.asarray(array,float);assert np.isfinite(x).all()
 lo=x.min() if lo is None else lo;hi=x.max() if hi is None else hi
 a.imshow(x,cmap=cm,aspect='auto',vmin=lo,vmax=hi)
 for (i,j),v in np.ndenumerate(x):
  a.text(j,i,format(v,fmt),ha='center',va='center',fontsize=fs,color='white' if v>lo+.55*(hi-lo) else navy)
 a.set_xticks(range(len(cols)),cols);a.set_yticks(range(len(rows)),rows);a.tick_params(length=0,pad=7,labelsize=fs);a.set_title(title)
 for s in a.spines.values():s.set_visible(False)
def matrix(x,rows,cols,title,note,fmt='.2f',fs=14):
 f,a=fig();heat(a,x,rows,cols,fmt=fmt,fs=fs);end(f,title,note)
ds=['ds1','ds2'];names=['DS1   /   NaOH dilution','DS2   /   DI water dilution']
L=[1,6.25,12.5,25,50,100];labs=[str(i) for i in L]
arms=['unconstrained_0','dynamic_0','unconstrained_005','dynamic_005']
short=['Unconstrained  0','Dynamic  0','Unconstrained  0.05','Dynamic  0.05']
real=[read(D/(d+'_real.csv'),dtype={'key':str}) for d in ds]
syn=[read('eval_results_full/synthetic_features.csv',dtype={'key':str}),read('eval_results_offset005/synthetic_features.csv',dtype={'key':str})]
def med(g):
 return g.loc[(g.area_fraction-g.area_fraction.median()).abs().idxmin(),'path']
def photos(rows,cols,pics,title,note):
 f,aa=plt.subplots(len(rows),len(cols),figsize=(15,6.45),squeeze=False)
 f.subplots_adjust(left=.085,right=.997,bottom=.01,top=.90,wspace=.025,hspace=.05)
 for i,row in enumerate(pics):
  for j,p in enumerate(row):
   a=aa[i,j];im=prepare(p) if p.lower().endswith('bmp') else Image.open(p).convert('RGB')
   assert im.size==(512,512);a.imshow(im,interpolation='none');a.set_xticks([]);a.set_yticks([])
   for sp in a.spines.values():sp.set_visible(False)
   if i==0:a.set_title(cols[j],fontsize=14)
   if j==0:a.set_ylabel(rows[i],rotation=0,labelpad=9,ha='right',va='center',fontsize=13,weight='bold')
   sources.append([len(slides)+1,i+1,j+1,p])
 end(f,title,note)
section='Riboflavin   /   Experimental fields'
photos(['NaOH','DI water'],labs,[[med(r[r.label==l]) for l in L] for r in real],'Riboflavin crystallization across six concentrations','8,262 real fields. Columns show nominal concentration labels. Each field is closest to the median segmented area for its condition.')
f,ax=fig(1,2)
for a,r,t,c in zip(ax,real,names,colors):
 n=r.label.value_counts().reindex(L);bars=a.bar(labs,n,color=c,width=.69);a.bar_label(bars,padding=5);a.set_title(t+f'    (n = {len(r):,})');a.set_ylim(0,1100);a.set_xlabel('Nominal concentration');a.set_ylabel('Microscope fields');grid(a)
end(f,'Experimental coverage by dilution and concentration','Counts refer to fields of view. Consecutive captures may show different regions of the same crystal.')
f,aa=fig(2,3)
for a,v,y in zip(aa.flat,['area_fraction','brightness','mean_local_std','fractal_dim','branch_density','lab_b_mean'],['Area fraction','Gray level','Local intensity SD','Fractal dimension','Branch density','CIELAB b*']):
 for j,r in enumerate(real):
  q=r.groupby('label')[v].quantile([.25,.5,.75]).unstack().reindex(L);x=np.arange(6)
  a.plot(x,q[.5],color=colors[j],lw=2,marker='o',label=['NaOH','DI water'][j]);a.fill_between(x,q[.25],q[.75],color=colors[j],alpha=.14)
 a.set_xticks(x,labs);a.set_title(y,fontsize=14);grid(a)
aa[0,0].legend(fontsize=10)
end(f,'Morphology and intensity vary with dilution','Median and interquartile range across real fields. Nominal concentration labels are equally spaced for display.')
section='Concentration prediction   /   Real fields'
pred=[read(P/'data'/(d+'.csv')) for d in ds]
bench=read('benchmark_summary.csv')
def pair(tag,title,note,which='both'):
 for kind in ['regression','confusion']:
  if which!='both' and which!=kind:continue
  f,ax=fig(1,2)
  for j,(a,r,t) in enumerate(zip(ax,pred,names)):
   h=r[r.view==tag];x=h.y.values;y=h.reg.values;acc=(h.pred==x).mean()
   if tag in ('stratified','blocked'):
    ref=bench.query("dataset==@dsval and scheme==@tag and model=='RF'",local_dict={'dsval':ds[j],'tag':tag}).iloc[0]
    assert abs(ref.accuracy_mean-acc)<.002 and abs(ref.mae_mean-mean_absolute_error(x,y))<.03
   if kind=='regression':
    slope,b=np.polyfit(x,y,1);u=np.array([0,100])
    a.plot(u,u,'--',color=slate,lw=1.7,label='Identity')
    a.scatter(x,y,c=colors[j],alpha=.20,s=19,rasterized=True,linewidth=0)
    a.plot(u,slope*u+b,color=rust,lw=2.6,label=f'OLS   y = {slope:.3f}x {b:+.2f}')
    a.set(xlim=(-3,104),ylim=(-3,104),xlabel='Nominal concentration',ylabel='RF prediction')
    a.legend(loc='upper left',fontsize=12);grid(a);a.set_title(t+f'     R² {r2_score(x,y):.3f}   ·   MAE {mean_absolute_error(x,y):.2f}',fontsize=14)
   else:
    m=confusion_matrix(x.astype(str),h.pred.astype(float).values.astype(str),labels=[str(float(l)) for l in L])
    assert m.sum()==len(x)
    heat(a,100*m/m.sum(1,keepdims=True),labs,labs,t+f'     {acc:.1%} correct','.1f',0,100,14)
    a.set_xlabel('Predicted class');a.set_ylabel('True class')
  end(f,title+('  |  Regression' if kind=='regression' else '  |  Confusion matrices'),note+(' OLS fits use all predictions. R² and MAE score the RF.' if kind=='regression' else ' Cells show row percentages.'))
pair('blocked','Capture-order blocked validation','71 features, five folds, pooled out-of-fold predictions. Capture blocks can share crystals.')
def gallery(d,keys):
 rows=[]
 for k in keys:
  line=[med(real[d][real[d].key==k])]
  for j,src in enumerate(syn):
   for arm in ['unconstrained','dynamic']:
    g=src[(src.group==ds[d]+'_'+arm)&(src.key==k)&(src.seed==42)]
    assert len(g)==1,(d,k,j,arm)
    line.append(g.filename.iloc[0])
  rows.append(line)
 photos([k.replace('_type_','  T') for k in keys],['Real field','Unconstrained  0','Dynamic  0','Unconstrained  0.05','Dynamic  0.05'],rows,names[d]+'  |  Real and generated fields','Real field nearest median coverage. SD 1.5 LoRA, seed 42. Numbers give noise offset. Dynamic uses morphology supervision. T0/T1 are DS1 clusters.')
section='Riboflavin   /   Matched generation'
gallery(0,['6.25_type_0','50_type_0']);gallery(1,['1','50'])
aud=read(A/'distributional_fidelity.csv').query("stat=='estimate'")
def piv(df,y,keys,col='arm',row='ds',idx=ds):return df.pivot(index=row,columns=col,values=y).loc[idx,keys]
full=['real_random','real_blocked','vae','fixed_0']+arms
long=['Random real split','Ordered real split','Frozen VAE','Fixed weight  0']+short
f,ax=fig(1,2)
for a,d,t in zip(ax,ds,names):
 v=piv(aud,'W1_family',full).loc[d];bars=a.barh(long,v,color=['#a2b6c3']*3+[slate]+colors);a.bar_label(bars,fmt='%.3f',padding=5);a.invert_yaxis();a.set_xlim(0,max(v)*1.25);a.set_title(t);a.set_xlabel('Family-balanced Wasserstein error')
end(f,'Distributional fidelity across the full riboflavin study','Lower is better. Six equally weighted families, 63 descriptors. Real splits and frozen reconstructions provide reference values.')
ext=read(B/'summary.csv').query("view=='paired'");systems=['ds1','ds2','needle','cex'];sysnames=['DS1   NaOH','DS2   DI water','Agrochemical needles','Cephalexin']
def cross(metric,title,note,mult=1):
 f,ax=fig(2,2)
 for a,v,t in zip(ax.flat,piv(ext,metric,arms,row='dataset',idx=systems).values*mult,sysnames):
  b=a.bar(np.arange(4),v,color=colors,width=.62);a.bar_label(b,fmt='%.1f' if mult==100 else '%.3f',padding=3);a.set_xticks(range(4),['Unc. 0','Dyn. 0','Unc. 0.05','Dyn. 0.05']);a.set_ylim(0,115 if mult==100 else max(v)*1.28);a.set_title(t,fontsize=15);grid(a)
  if metric=='diversity':a.axhline(1,color=navy,ls='--')
 end(f,title,note)
section='External validation   /   Shared grayscale descriptors'
cross('W','The noise offset effect reverses on external images','Standardized Wasserstein error, lower is better. Five families, 62 descriptors, matched seeds. Panel scales differ.')
cross('RF','Real-trained RF accuracy on synthetic fields (%)','Six classes for riboflavin and needle loading. Two classes for cephalexin, where impurity status and acquisition series overlap.',100)
cross('diversity','Generated diversity relative to real fields','Median pairwise distance ratio in standardized 62-feature space. The dashed line indicates equal diversity. Axis ranges differ.')
ep=json.loads((E/'anchors/visuals/pairs.json').read_text())
for j in [0,2]:
 photos(['0.1 wt%','5 wt%'] if not j else ['With\nimpurity','Without\nimpurity'],['Real field','VAE reconstruction','Unconstrained  0','Dynamic  0','Dynamic  0.05'],[[r[i] for i in [0,1,2,3,5]] for r in ep[j:j+2]],['Agrochemical needles','Cephalexin'][j//2]+'  |  Real, reconstructed and generated','OpenCrystalData (CC BY-SA 4.0). VAE reconstructs the real field. Independent generations use seed 42. Numbers give noise offset.')
section='Appendix   /   Prediction benchmarks'
pair('stratified','Stratified validation','71 features, five folds, pooled out-of-fold predictions.')
for tag,lab in zip(arms,short):pair(tag,lab+' transfer','Real-trained RF, 71 features. DS1 has 1,200 generated fields and DS2 has 600.')

def columns(data,rows,vars,heads,title,note,formats=None):
 f,ax=fig(1,len(vars),gridspec_kw={'width_ratios':[1]*len(vars)})
 for i,(a,v,lab) in enumerate(zip(ax,vars,heads)):
  heat(a,data[[v]],rows if i==0 else ['']*len(rows),[''],lab,(formats or ['.3f']*len(vars))[i],fs=13)
 end(f,title,note)
def metrics(d,rows,title,note):
 columns(d,rows,['accuracy_mean','macro_f1_mean','mae_mean','r2_mean'],['Accuracy','Macro-F1','MAE','R²'],title,note)
metrics(bench,[f"{r.dataset.upper()}   {r.scheme}   {r.model}" for r in bench.itertuples()],'Linear, boosting and random forest baselines','Five-fold means on 71 real-field features. Linear uses logistic classification and Ridge regression. Darker shading marks larger values.')
abl=read('ablation_summary.csv')
for model in ['RF','HGB']:
 t=abl[abl.model==model]
 metrics(t,[d.upper()+'   '+k.replace('_',' ') for d,k in zip(t.dataset,t.group)],model+'   |   Feature group ablation','Capture-order blocked five-fold means. Each column has an independent scale. Lower MAE is better.')
imp=read('permutation_importance.csv')
for v,lab in [('macro_f1_drop','Macro-F1 decrease'),('mae_increase','MAE increase')]:
 f,ax=fig(1,2)
 for a,d,t,c in zip(ax,ds,names,colors):
  w=imp[imp.dataset==d].nlargest(15,v+'_mean').iloc[::-1];a.barh(w.feature.str.replace('_',' '),w[v+'_mean'],xerr=w[v+'_std'],color=c,ecolor=navy,capsize=2);a.set_xlabel(lab);a.set_title(t);a.tick_params(axis='y',labelsize=11)
 end(f,'Top 15 permutation importances  |  '+lab,'Random forest on held-out capture blocks. Ten permutations per descriptor. Error bars show standard deviation across folds.')
f,ax=fig(1,2)
u=read(D/'blocked_pooled.csv');u=u[u.condition.str.match('^-?[0-9]+$')].copy();u['shift']=u.condition.astype(int);u=u.sort_values('shift')
for a,d,t in zip(ax,ds,names):
 for c,(spec,h) in zip(colors,u[u.ds==d].groupby('spec')):
  a.plot(h['shift'],100*h.accuracy,'o-',lw=2,color=c,label=f'{spec} features')
 a.legend(fontsize=11);a.set(xlabel='Brightness change on test fields (%)',ylabel='Accuracy (%)',ylim=(0,105),title=t);grid(a)
end(f,'Sensitivity to changes in illumination','Blocked test images only. 63 removes eight Gabor means. 64 adds whole-image brightness. The 71-feature set retains all descriptors.')
section='Appendix   /   Matched riboflavin fields'
for i in range(2):
 ks=[str(l)+suffix for l in L for suffix in (['_type_0','_type_1'] if i==0 else [''])]
 ks=[k for k in ks if k not in (['6.25_type_0','50_type_0'] if i==0 else ['1','50'])]
 for n in range(0,len(ks),2):gallery(i,ks[n:n+2])
section='Appendix   /   Distributional fidelity'
for d,t in zip(ds,names):
 w=aud[(aud.ds==d)&(aud.arm.isin(full+['shared_unconstrained','shared_dynamic']))].set_index('arm').loc[full+['shared_unconstrained','shared_dynamic']]
 columns(w,long+['Shared unconstrained','Shared dynamic'],['W1_family','W1_heldout10','MAZ_family','abs_log_sd','corr_abs'],['Family W','Held-out W','Family MAZ','|log SD ratio|','Correlation error'],t+'  |  Distributional errors','Lower is better throughout. W is standardized Wasserstein distance. MAZ is mean absolute standardized mean shift. Each column has its own scale.')
ff=read(A/'family_errors.csv');f,ax=fig(1,2)
for a,d,t in zip(ax,ds,names):
 w=ff[ff.ds==d].pivot(index='family',columns='arm',values='W1')
 heat(a,w,w.index.str.replace('_',' '),['Dynamic','Unconstrained'],t,'.3f',0,ff.W1.max())
end(f,'Which physical features differ most at offset 0.05?','Family-specific Wasserstein errors in units of the real cohort SD. Columns use the same training budget.')
co=read(A/'cohort_fidelity.csv',dtype={'key':str});di=read('eval_results_offset005/diversity_summary.csv',dtype={'key':str})
di['ds']=di.group.str[:3];di['arm']=di.group.str[4:]+'_'+np.where(di.noise_offset==0,'0','005')
di['div']=di.synthetic_distance/di.real_distance;di['area']=di.synthetic_area_sd/di.real_area_sd
for data,v,title,note in [(co,'W1_family','Family-balanced error','Lower values indicate closer agreement.'),(di,'div','Multivariate diversity ratio','Median pairwise distance in standardized 63-feature space.'),(di,'area','Area fraction variability','Generated SD divided by real SD.')]:
 f,ax=fig(1,2)
 for a,d,t in zip(ax,ds,names):
  ks=[str(l)+suffix for l in L for suffix in (['_type_0','_type_1'] if d=='ds1' else [''])]
  z=piv(data[(data.ds==d)&data.arm.isin(arms)],v,arms,row='key',idx=ks)
  heat(a,z,[k.replace('_type_',' T') for k in ks],['Unc. 0','Dyn. 0','Unc. .05','Dyn. .05'],t,'.2f',0,data[data.arm.isin(arms)][v].max(),12)
 end(f,title+' by concentration and cohort',note+' T0 and T1 identify clusters within each DS1 concentration.'+(' Ratios target 1.' if v!='W1_family' else ''))
x=read(A/'memorization_summary.csv',dtype={'key':str});x['arm']=x.group.str[4:]
f,ax=fig(1,2)
for a,d,t in zip(ax,ds,names):
 x1=x[(x.ds==d)&(x.group!="real_loo")];ks=sorted(x1.key.unique(),key=lambda s:float(s.split('_')[0]))
 for c,(k,h) in zip(colors,x1.groupby('arm')):
  a.scatter(h.set_index('key').loc[ks].median_ratio,np.arange(len(ks)),label=k.title(),color=c,s=80)
 a.set_yticks(range(len(ks)),[k.replace('_type_',' T') for k in ks]);a.axvline(1,color=slate,ls='--');a.set_xlabel('Synthetic / real median nearest-neighbor distance');a.set_title(t);a.legend(fontsize=11,loc='lower center',bbox_to_anchor=(.5,-.24),ncol=2);a.invert_yaxis();grid(a)
end(f,'Nearest real neighbors in 63-feature space','Offset 0.05. Real distances exclude self-matches. Ratios above one indicate more distant neighbors. This check cannot rule out memorization.')
rf=read('eval_results_offset005/rf_transfer.csv')
for d,t in zip(ds,names):
 w=rf[rf.group.str.startswith(d)].copy()
 rows=[f"{a[4:]}   {o:g}   /   {s}" for a,o,s in zip(w.group,w.noise_offset,w.spec)]
 columns(w,rows,['accuracy','macro_f1','mae','r2'],['Accuracy','Macro-F1','MAE','R²'],t+'  |  RF transfer by descriptor set','Rows give model, offset and feature count. Classifier and regressor trained on real fields. All generated samples included.')
u=read('eval_results_full/exploratory_augmentation.csv')
u['type']=u.method.str.replace('ds1_','').str.replace('ds2_','')
f,ax=fig(1,2)
for a,d,t in zip(ax,ds,names):
 w=u[u.dataset==d].groupby(['scheme','fraction','type']).accuracy.mean().unstack()*100
 heat(a,w,[f'{k}  {q:.0%}' for k,q in w.index],w.columns.str.replace('unconstrained','unc.').str.replace('real_only','real only'),t,'.1f',0,100,12)
end(f,'Exploratory low-data augmentation  |  Accuracy (%)','The generators saw real holdout fields. These results cannot establish independent augmentation benefit.')
section='Appendix   /   Statistical checks'
for d,t in zip(ds,names):
 h=read('eval_results_offset005/feature_set_summary.csv');h=h[h.group.str.startswith(d)]
 h['arm']=h.group.str[4:]+'_'+np.where(h.noise_offset==0,'0','005')
 f,ax=fig(1,2)
 for a,v,lab in zip(ax,['maz','rmsz'],['Mean absolute z','Root mean square z']):
  w=h.pivot_table(index='feature_set',columns='arm',values=v)[arms]
  heat(a,w,w.index.str.replace('_',' '),['Unc. 0','Dyn. 0','Unc. .05','Dyn. .05'],lab,'.2f',0,w.values.max(),12)
 end(f,t+'  |  Standardized mean shifts','Cohort averages. Held-out descriptors were excluded from the loss but may correlate with trained descriptors. Lower is better.')
test=read('eval_results_offset005/two_sample.csv',dtype={'key':str});test['ds']=test.group.str[:3];test['model']=test.group.str[4:]
f,ax=fig(1,2)
for a,d,t in zip(ax,ds,names):
 g=test[test.ds==d].copy();g['Welch']=100*(g.welch_q<.05);g['MWU']=100*(g.mw_q<.05)
 w=g.groupby(['key','model'])[['Welch','MWU']].mean().unstack()
 w=w.loc[sorted(w.index,key=lambda k:float(k.split('_')[0]))]
 heat(a,w,w.index.str.replace('_type_',' T'),['Welch D','Welch U','MWU D','MWU U'],t,'.1f',0,100,12)
end(f,'Descriptors with detectable real–synthetic differences (%)','Offset 0.05. Welch and Mann–Whitney U tests, BH q < 0.05. D = dynamic, U = unconstrained. Correlated fields limit inference.')
section='Appendix   /   Optimization and reproducibility'
for src,xcol,xlab,title,note in [('cfg_sweep','cfg','Guidance scale','Inference guidance sweep','25 matched seeds per setting.'),('offset0025_pilot','offset','Noise offset','Intermediate noise-offset pilot','100 matched seeds per setting.')]:
 g=read(D/src/'summary.csv');f,ax=fig(1,2)
 for a,v,lab in zip(ax,['rf63','balanced'],['RF-63 accuracy (%)','Family MAZ']):
  for c,(k,h) in zip(colors,g.groupby('subset')):
   a.plot(h[xcol],h[v],marker='o',lw=2,color=c,label='Four difficult DS1 cohorts' if k=='failure' else 'Three comparison cohorts')
  a.set_xticks(g[xcol].unique());a.set(xlabel=xlab,ylabel=lab);a.legend(fontsize=12);grid(a)
 end(f,title,note+' Selected cohorts. Lower MAZ indicates better agreement.')
f,ax=fig(1,2)
for a,file,col,lab in zip(ax,['curve','sweep'],['step','scale'],['Training step','Adapter strength']):
 g=read(D/'phase1_rng_ckpt_scale'/(file+'_mean.csv'))
 for c,v,l in zip(colors,['balanced','texture'],['Family MAZ','Texture MAZ']):a.plot(g[col],g[v],marker='o',lw=2,label=l,color=c)
 a.set_xticks(g[col]);a.legend();a.set(xlabel=lab,ylabel='Absolute standardized error');grid(a)
end(f,'Checkpoint and adapter-strength sensitivity','Separate selected-cohort experiments. The checkpoint and strength sweeps use different cohort sets.')
u=read(D/'overnight_phase2/stage1_cosine/summary.csv')
columns(u,[('Constant ref.' if r.source=='constant1500' else 'Cosine')+f'    {r.step} / {r.scale:g}' for r in u.itertuples()],['rf63','balanced','texture','area_sd','diversity'],['RF-63 (%)','Family MAZ','Texture MAZ','Area SD ratio','Diversity'],'Cosine learning rate pilot','Labels give comparison checkpoint and scale. Constant reference is always 1,500 steps at scale 1. Five runs. Budgets and accumulation vary.')
s=read(A/'seed_fidelity.csv')
f,ax=fig(1,3)
for a,v,t in zip(ax,['W1_family','W1_heldout10','accuracy63_pct'],['Family W','Held-out W','RF-63 accuracy (%)']):
 w=s.pivot(index='seed',columns='arm',values=v)[['multiseed_unconstrained','multiseed_dynamic']]
 for c,(seed,h) in zip(colors,w.iterrows()):a.plot([0,1],h,'o-',label=str(seed),color=c,lw=2,ms=8)
 a.set_xticks([0,1],['Unconstrained','Dynamic']);a.set_xlim(-.25,1.25);a.set_title(t);grid(a)
ax[0].legend(title='Training seed',fontsize=11)
end(f,'Training-seed sensitivity on three DS2 cohorts','Concentrations 1, 6.25 and 50. Each point aggregates 300 generations. Cosine schedule, 1,000 steps and offset 0.05.')
section='Appendix   /   Physics-inspired supervision'
ph=Path('eval_results_physics_pilot')
v=read(ph/'grad_diag/summary.csv')
columns(v,v.arm.str.title(),['median','p90','maximum','cos_mean','negative_pct'],['Median ratio','P90 ratio','Max ratio','Cosine','Negative (%)'],'Auxiliary gradient magnitude and alignment','150 sampled low-noise batches per arm. Ratios compare auxiliary and denoising gradient norms. Cosine is mean alignment.')
v=read(ph/'grad_balanced/summary.csv');pn=lambda s:s.replace('gb_','Balanced ').replace('_',' ').title()
columns(v,[pn(k) for k in v.arm],['family_W','heldout_W','curvature_W','spectrum_W','direction_W','diversity'],['Family W','Held-out W','Curvature','Spectrum','Direction','Diversity'],'Physics-inspired loss and gradient balancing','Three selected cohorts. First five columns are standardized distances. Diversity targets 1. Balanced arms cap auxiliary gradients at 10%.')
u=read(ph/'local_audit/summary.csv').query('t==100 and q==99')
f,ax=fig(1,2)
for a,v,t in zip(ax,['per1000','high_image_pct'],['Flags per 1,000 opportunities','High-scoring images (%)']):
 w=u.pivot(index='arm',columns='key',values=v).loc[['real','unconstrained','dynamic','physics','hybrid','gb_dynamic','gb_physics','gb_hybrid'],['12.5_type_0','6.25_type_0','50']]
 heat(a,w,[pn(k) for k in w.index],['12.5 T0','6.25 T0','DS2 50'],t,'.2f')
end(f,'Frequency of unusual local geometry','DS1 uses branch and boundary metrics. DS2 uses boundaries only. Real 99th-percentile exceedances identify unusual geometry, not confirmed defects.')
section='Appendix   /   External validation'
ex=read('external_inspection/screened/benchmark.csv');w=ex[ex.view=='gray62']
columns(w,[f'{r.task}   {r.split}'.replace('_',' ') for r in w.itertuples()],['accuracy','sd','balanced','macro_f1'],['Accuracy','SD','Balanced accuracy','Macro-F1'],'Real microscopy across batches and probes','Transfer holds out a needle batch or Wollastonite probe. Ordered splits follow filename numbers. CEX opaque excludes nonopaque images.')
pr=read('external_inspection/screened/predictions.csv').query("view=='gray62'")
for mode in ['ordered','transfer']:
 f,ax=fig(1,2)
 for a,task in zip(ax,['Validation','Cephalexin'] if mode=='ordered' else ['Agro_shared','Wollastonite']):
  h=pr[(pr.task==task)&(pr.split==mode)]
  labs2=sorted(h.actual.unique(),key=float) if task!='Cephalexin' else ['without_impurity','with_impurity']
  labels=[f'{float(k):g}' for k in labs2] if task!='Cephalexin' else ['Absent','Present']
  m=confusion_matrix(h.actual,h.prediction,labels=labs2);assert m.sum()==len(h)
  heat(a,100*m/m.sum(1,keepdims=True),labels,labels,{'Validation':'Needle loading (wt%)','Cephalexin':'Cephalexin impurity','Agro_shared':'Needle loading (wt%)','Wollastonite':'Wollastonite loading (wt%)'}[task],'.1f',0,100)
  a.set(xlabel='Predicted',ylabel='Actual')
 end(f,'External real-image confusion matrices  |  '+mode.title(),'Pooled row percentages. '+('Impurity class overlaps with acquisition series.' if mode=='ordered' else 'Each field is scored on a held-out batch or probe. Larger series contribute more fields.'))
for met,title in [('W','Family-balanced error'),('RF','RF accuracy (%)')]:
 h=read(B/'cohorts.csv').query("view=='paired' and dataset in ['needle','cex']")
 keys=['needle_'+n for n in ['0.1','0.3','0.5','1','3.5','5']]+['with_impurity','without_impurity']
 z=h.pivot(index='key',columns='arm',values=met).loc[keys,arms]
 matrix(z*(100 if met=='RF' else 1),[k.replace('needle_','Needles  ').replace('_',' ')+f'    (n = {n})' for k,n in zip(keys,h.groupby('key').n.first().loc[keys])],short,title+' by external cohort','n is the number of original seeds shared by all four arms. The 5 wt% comparison retains only 30 of 100 seeds.','.'+('1' if met=='RF' else '2')+'f')
u=read(E/'anchors/cohorts.csv')
w=u.pivot(index='key',columns='arm',values='W').loc[keys,['random','ordered','VAE_paired','VAE_full']]
matrix(w,[k.replace('needle_','Needles  ').replace('_',' ') for k in keys],['Random split','Ordered split','VAE vs source','VAE vs full cohort'],'Real split and VAE reference errors','100 reconstructions per cohort, frozen SD 1.5 VAE, deterministic latent mode. The VAE comparison is a reference, not a bound.','.3f')
h=read('polarity_pilot/audit_comparison.csv').query("view=='paired'")
columns(h,[k.replace('needle_','Needle ').replace('_',' ')+'   /   '+a.replace('_005',' .05').replace('_0',' 0') for k,a in zip(h.key,h.arm)],['W','held','brightness_z','diversity','RF'],['Family W','Held-out W','Brightness z','Diversity','RF accuracy'],'Exploratory intensity inversion pilot','Generated intensity restored before analysis. Legacy uses a different training noise sequence. One training seed per arm.')
h=read(B/'predictions.csv').query("view=='paired'")
for arm,lab in zip(arms,short):
 f,ax=fig(1,2,gridspec_kw={'width_ratios':[1.4,1]})
 for a,d,t in zip(ax,['needle','cex'],['Agrochemical loading (wt%)','Cephalexin impurity']):
  v=h[(h.dataset==d)&(h.arm==arm)]
  ids=keys[:6] if d=='needle' else keys[6:]
  lab2=[k.split('_')[1] for k in ids] if d=='needle' else ['Present','Absent']
  m=confusion_matrix(v.actual,v.prediction,labels=ids);assert m.sum()==len(v)
  heat(a,100*m/m.sum(1,keepdims=True),lab2,lab2,t,'.1f',0,100)
  a.set(xlabel='Predicted',ylabel='Actual')
 end(f,'External RF transfer  |  '+lab,'Paired original seeds, 62 descriptors. Row percentages. Only 30 shared seeds at 5 wt%. Impurity labels overlap with acquisition series.')
pd.DataFrame(sources,columns=['page','row','column','file']).to_csv(P/'data/images.csv',index=False)
pd.DataFrame(slides,columns=['figure','section','title','caption']).to_csv(P/'data/contents.csv',index=False)
def esc(s):
 return s.replace('–','--').replace('%',r'\%').replace('²',r'$^2$').replace('<',r'$<$').replace('_',r'\_').replace('&',r'\&')
header=r"""\documentclass[aspectratio=169,10pt]{beamer}
\usepackage[T1]{fontenc}
\usepackage{graphicx}
\definecolor{ink}{HTML}{142E40}
\definecolor{accent}{HTML}{007C77}
\definecolor{muted}{HTML}{50677B}
\setbeamercolor{normal text}{fg=ink,bg=white}
\setbeamertemplate{navigation symbols}{}
\setbeamersize{text margin left=5mm,text margin right=5mm}
\hypersetup{pdftitle={Riboflavin crystallization | Microscopy and generative fidelity}}
\newcommand{\plate}[4]{%
\begin{frame}[plain,t]
\vspace*{0.6mm}
{\color{accent}\fontsize{7}{8}\selectfont\bfseries #2\hfill #1}\par
\vspace{0.6mm}
\resizebox{!}{3.55mm}{\strut\bfseries #3}\par
\vspace{0.3mm}
\includegraphics[width=\linewidth]{figures/#1.pdf}\par
\vspace{0.25mm}
{\color{muted}\fontsize{6.8}{7.3}\selectfont #4\par}
\end{frame}}
\begin{document}
"""
header=header.replace(r'\resizebox{!}{3.55mm}{\strut\bfseries #3}',r'{\fontsize{12.2}{13}\selectfont\bfseries #3\par}')
for filename,subset in [('Riboflavin',slides),('PI_brief',slides[:13])]:
 content=header
 for name,sec,title,note in subset:
  content+=r'\plate{'+name+'}{'+esc(sec)+'}{'+esc(title)+'}{'+esc(note)+'}\n'
 (P/(filename+'.tex')).write_text(content+'\\end{document}\n',encoding='utf8')
