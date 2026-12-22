"""Run from the project root. Read archived outputs only. No training imports."""
from pathlib import Path
import subprocess as sp, csv, hashlib, io, zipfile, sys, os, re, textwrap
import numpy as np, pandas as pd, xlsxwriter, pymupdf as pdf
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
os.chdir(Path(__file__).resolve().parent.parent)
O=Path('coauthor_review')
def git(*args):return sp.check_output(['git',*args]).decode().strip()
H=git('rev-parse','HEAD')
base='https://github.com/D3V-D/riboflavin-code/blob/'+H+'/'
tracked=set(git('ls-files').splitlines())
loc=['jcim_review/'+x for x in ['verify_threshold.py','verify_dilution.py','threshold_sensitivity.csv','dilution_sensitivity.csv']]
def paths(e):return sorted(p for p in list(tracked)+loc if p.endswith(e))
D='eval_results_diagnostics/'
R='eval_results_replication/'
T=R+'three_seed/'
C=R+'controls/'
F='eval_results_final_audit/'
E='external_phase2/'
P='eval_results_physics_pilot/'
J='jcim_revision/'
def read(p):return pd.read_csv(p,dtype={'key':str},low_memory=False)
def url(p):return base+p if p in tracked else 'external:sources/'+p
files=paths('.py')+paths('.ipynb')
order=[]
def add(phase,items,note,scope='Core'):
 for p in items.split():
  assert p in files,p
  if p not in used():order.append([len(order)+1,scope,phase,p,note,'','Pending',''])
def used():return [r[3] for r in order]
def group(phase,pre,note,scope='Conditional'):
 for p in files:
  if p.startswith(pre) and p not in used():add(phase,p,note,scope)
add('01  Images','features.py','L50–197. Check 6 to 6.25, 12.5 unchanged, crop, resize, thresholds and block counts. L198–414. Hand-check 71 outputs on one real and one synthetic image.')
add('01  Images',D+'brightness.py','Verify grayscale mean and the label + filename join. Compare 3,108 DS1 and 5,154 DS2 rows with the acquisition record.')
add('02  Real RF','run_ml_benchmarks.py','L34–68. Recreate one blocked fold. Verify training-only outlier filtering and scaling. L69 onward. Check targets, RF seeds, MAE units, ablation and permutation scoring.')
add('02  Real RF',D+'common.py '+D+'blocked.py','Trace 71, 64 and 63 feature definitions and pooled out-of-fold predictions. Check brightness changes occur on validation images only.')
add('02  Real RF','final_controls.py','L20–43. Inspect buffer exclusion within label and missing crystal IDs. L44 onward. Check VAE pair joins, image scaling, masks and similarity metrics.')
add('03  Cohorts','structural.py','L7–140. Compare the 16 soft targets with hard measurements. L141 onward. Test caption matching, prediction types, timestep gate and dead zone.')
add('03  Cohorts','calibrate.py','Check ORIGINAL_61, standardization, silhouette rule, cluster labels and sample SD. Match each cohort CSV to its baseline JSON. Confirm where all images were used.')
add('04  Training','run_all_24_loras.py','Inspect shared argument builder, prompts, eight transforms, optimizer, rank, step count, constant LR and training seed. Separate legacy defaults from actual overrides.')
add('04  Training','train_text_to_image_lora.py','L434–452, 540–560, 709–729, 890–980. Check trainable layers, actual interpolation, noise draw order, timestep gate, detached loss scaling and cap against logged settings.')
add('05  Generation','evaluate_synthetic.py','Start at screened_sample. Verify seed replacement and logging. Distinguish the early statistical audit and augmentation from later final_metrics.py results.')
add('05  Generation','run_and_eval_v2.py','Trace the Dynamic V2 command, reused adapter, seeds, checkpoint selection and offset-zero comparison.')
add('05  Generation',D+'noise_offset_005_pilot/pilot.py','Check the four reused seed-42 Dynamic adapters and generation settings against the other 32 jobs.')
add('05  Generation','run_and_eval_offset005.py','L17–144. Trace six disjoint families, image preparation, 0.05 offset, both arms, reuse, saved slots, seeds and retries.')
add('06  Replication','final_replicate.py','Trace seed 42 reuse and the 72 jobs for seeds 123 and 456. Reconcile jobs.json and output keys, settings and slots.')
add('06  Replication','final_metrics.py','L17–33. Verify joins. L35–86. Recalculate one descriptor distance, spread, neighbor and transfer score. L87–127. Reproduce aggregation, paired direction and cohort resampling.')
add('07  Controls',D+'vae.py','Confirm deterministic encoder, latent scaling, paired images, reconstruction and absence of denoising.')
add('07  Controls',F+'audit.py '+F+'neighbors.py '+F+'report.py','Check real random and blocked reference splits, VAE denominators, arm mapping, historical nearest neighbors and reporting units. Keep older estimates separate.')
add('08  Checks','check_pipeline.py','Identify which earlier 24-model checks are covered. This script alone does not validate the later three-seed suite.')
add('08  Checks',J+'check_results.py','Recompute selected distances from exported descriptors in a scratch copy. Compare checked_distances.csv. Confirm the check covers the metrics you cite.')
add('09  External',' '.join('external_inspection/'+x+'.py' for x in 'listing download crc_scan audit check sample field_features bench'.split()),'Verify source, license, batch identity, file screening, label definition, near duplicates, grayscale conversion and split membership.','External')
group('09  External','external_inspection/','Check visualization and class mapping against the screened index.','External')
add('10  External', ' '.join(E+x+'.py' for x in 'config_external fields detail_loss calibrate_fields run train check analysis/analyze analysis/checks anchors/reconstruct anchors/score anchors/sensitivity anchors/examples'.split()),'Follow the grayscale mask and 62 features through targets, training, paired sample selection, RF and VAE comparisons. Check the 5 wt% sample count.','External')
group('10  External',E,'Check masks and image normalization against raw fields.','External')
add('11  Exhibits','sample_images/select_samples.py '+J+'predict.py '+J+'tables.py '+J+'figures.py','Trace selection ranks and image hashes, real versus generated labels, row-normalized confusion matrices, regression lines, aggregation and any hard-coded plot values. Cross-check TeX.')
add('12  Sensitivity','jcim_review/verify_dilution.py jcim_review/verify_threshold.py','Local only. Inspect subtype weighting, sampling and threshold grid before citing either table.','Post hoc')
for stage,pre,note in [
('13  Diagnostics',D,'Review the matching diagnostic if cited. Check image transformations, cohort selection, setting, metric units and RNG.'),
('13  Diagnostics','run_and_eval_offset0025','Check selected cohorts, matched slots and distinction from full coverage.'),
('13  Diagnostics','run_overnight','Verify schedule, accumulation, subsets, reuse across stages and seed counts.'),
('14  Physics','eval_results_physics','Check surrogate equations, scaling, parameter gradients, sampled timesteps, calibration and pilot-only denominators.'),
('15  Polarity','polarity_pilot/','Verify inversion before training and after generation, matched seeds and legacy arm.'),
('16  Slides','pi_figures/','Verify plotted source, fit, labels and units only if these slides are reused.')]:group(stage,pre,note)
for p in files:
 if p not in used():
  assert p.endswith('.ipynb') or p=='temp_render_script.py',p
  add('17  Archive',p,'Historical notebook or unrelated rendering utility. Only trace if you reuse an output.','Archive')
assert len(order)==len(set(files))
head=['Order','Scope','Stage','File','What to verify','Reviewer','Status','Notes']
lines=['# Code review order','',f'Project revision [{H[:12]}]({base.replace("/blob/","/tree/")[:-1]}). Start with the laboratory records and raw fields. Use the workbook to assign reviews and record checks. This order is a proposed scientific review workflow, not an ACS requirement.','',
'Read scripts statically first. Some execute jobs or write results on import. Rerun selected checks in a disposable copy. No raw acquisition data, full generation directories, model weights or environments are included. Local items are in the archive under sources/.','',
'Before code review, check sample preparation, stock fractions, image scale, repeated fields, file provenance and slide or crystal identifiers against laboratory records. Capture order alone cannot identify distinct crystals.','',
'Link each retained number to its CSV row, function, configuration, denominator and original input. Check any older DS1 offset-zero control against original run logs because the current tree does not establish every historical command. Check the manuscript and SI .tex files after reviewing the scripts.','']
last=''
for i,s,phase,p,n,*_ in order:
 if phase!=last:lines+=['','## '+phase+'  /  '+s,''];last=phase
 lines.append(f'- [ ] {i:03}  [{p}]({base+p if p in tracked else "sources/"+p}) — {n}')
(O/'Review_order.md').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
sources=['sample_images/manifest.csv']+paths('.csv')+[p for p in paths('.json') if not p.startswith('.')]+paths('.py')
def category(p):
 if p.startswith('sample_images/manifest'):return 'Local image selection'
 if p in loc:return 'Local post hoc'
 if p.startswith(T):return 'Three seeds'
 if p.startswith(C):return 'Controls'
 if p.startswith(('riboflavin_features','crystallization_','significance_','morphology_validation','concentration_baselines.json')):return 'Legacy only'
 if '/' not in p:return 'Root'
 return p.split('/')[0]
idx=[]
csv.field_size_limit(100000000)
for p in sources+paths('.ipynb'):
 link=p.endswith('.ipynb')
 b=Path(p).read_bytes()
 nr=''
 if p.endswith('.csv'):
  for enc in ['utf-8-sig','cp1252','latin1']:
   try:nr=sum(1 for r in csv.reader(io.StringIO(b.decode(enc),newline='')) if r)-1;break
   except UnicodeDecodeError:pass
 idx.append([category(p),p,nr,len(b),hashlib.sha256(b).hexdigest(),'Link only' if link else 'Included'])
manifest=pd.DataFrame(idx,columns=['Collection','Path','Data records¹','Bytes','SHA256 of workspace file','Archive'])
manifest.to_csv(O/'Source_index.csv',index=False,encoding='utf-8-sig')
print(len(order),'code files',len(sources),'sources',flush=True)



syn=read(T+'synthetic_features.csv')
se=read(T+'seed.csv');co=read(T+'cohort.csv');ov=read(T+'overall_mean_sd.csv')
assert len(syn)==10800 and len(co)==108 and len(se)==12
assert set(syn.training_seed)=={42,123,456}
by=['group','key','training_seed']
assert all(sorted(t.slot)==list(range(42,142)) for _,t in syn.groupby(by))
assert not syn.duplicated(by+['seed']).any()
assert np.isfinite(syn.select_dtypes('number')).all().all()
sub=syn[syn.seed!=syn.slot][by+['slot','seed']]
print(sub.to_string(index=False))
for ds,n in [('ds1',3108),('ds2',5154)]:
 t=read(D+ds+'_real.csv')
 assert len(t)==n and set(t.label)=={1,6.25,12.5,25,50,100}
 assert np.isfinite(t.select_dtypes('number')).all().all()
for r in ov.to_dict('records'):
 h=se[se.group==r['group']]
 assert len(h)==3
 for k in h.select_dtypes('number'):
  if k!='training_seed':
   assert np.allclose([h[k].mean(),h[k].std()],[r[k+'_mean'],r[k+'_std']])
pred=read(T+'transfer_predictions.csv')
assert len(pred)==len(syn)
for r in se.itertuples():
 h=pred[(pred.group==r.group)&(pred.training_seed==r.training_seed)]
 assert np.isclose((h.pred==h.label).mean(),r.accuracy63)
 assert np.isclose(abs(h.estimate-h.label).mean(),r.mae63)
 assert np.isclose(1-((h.estimate-h.label)**2).sum()/((h.label-h.label.mean())**2).sum(),r.r2_63)
 a=co[(co.group==r.group)&(co.training_seed==r.training_seed)]
 assert len(a)==(12 if r.ds=='ds1' else 6) and np.isclose(a.W_family.mean(),r.W_family)
B=read(T+'paired_cohort_bootstrap.csv')
for r in B.itertuples():
 d=se[se.ds==r.ds].groupby('group')[r.metric].mean()
 assert np.isclose(d[r.ds+'_dynamic']-d[r.ds+'_unconstrained'],r.delta)
sm=read('sample_images/manifest.csv')
for r in sm[sm.dataset.isin(['ds1','ds2'])].itertuples():
 assert hashlib.sha256((Path('sample_images')/r.file).read_bytes()).hexdigest()==r.sha256
sheets={'Overall':T+'overall_mean_sd','Seeds':T+'seed','Paired SD':T+'paired_summary','Paired seeds':T+'paired_seed','Bootstrap':T+'paired_cohort_bootstrap','Cohort means':T+'per_cohort_mean_sd','All 108':T+'cohort','Paired cohorts':T+'paired_differences','Families':T+'families_mean_sd','Family seeds':T+'family_seed','Descriptors':T+'descriptors','RF transfer':T+'rf','Real buffers':C+'buffered_summary','Real folds':C+'buffered_folds','ML 71':'benchmark_summary','Ablations':'ablation_summary','Permutation':'permutation_importance','VAE ribo':C+'ribo_cohorts','VAE external':C+'external_cohorts','Prior audit':F+'distributional_fidelity','Prior families':F+'family_errors','Augmentation':'eval_results_full/exploratory_augmentation','Lighting':D+'blocked_pooled','Screening':'external_inspection/screened/benchmark','External':E+'analysis/summary','External anchors':E+'anchors/summary','Polarity':'polarity_pilot/audit_comparison','CFG':D+'cfg_sweep/summary','Offset pilot':D+'offset0025_pilot/summary','Steps':D+'phase1_rng_ckpt_scale/curve_mean','Scale':D+'phase1_rng_ckpt_scale/sweep_mean','Cosine':D+'overnight_phase2/stage1_cosine/summary','Shared':D+'overnight_phase2/stage2_shared_lora/summary','DS2 pilot':D+'overnight_phase2/stage3_multiseed/summary','Physics':P+'grad_balanced/summary','Gradients':P+'grad_diag/summary','Feasibility':'eval_results_physics_feasibility/summary','Dilution local':'jcim_review/dilution_sensitivity','Threshold local':'jcim_review/threshold_sensitivity','Images':'sample_images/manifest'}
sheets={n:p+'.csv' for n,p in sheets.items()}
assert set(sheets.values())<=set(sources),set(sheets.values())-set(sources)
frames={n:read(p) for n,p in sheets.items()}
book=xlsxwriter.Workbook(O/'Review.xlsx',{'strings_to_urls':False,'strings_to_formulas':False})
hdr=book.add_format({'bold':True,'bg_color':'#243C4B','font_color':'white','valign':'vcenter'})
wrap=book.add_format({'valign':'vcenter','text_wrap':True})
link=book.add_format({'valign':'vcenter','text_wrap':True,'underline':1,'font_color':'#145875'})
num=book.add_format({'num_format':'0.0000','valign':'vcenter'})
start=book.add_worksheet('Contents')
def sheet(n,d,ww=None):
 w=book.add_worksheet(n);w.hide_gridlines(2);w.freeze_panes(1,2 if n!='Code review' else 1)
 w.set_row(0,25);w.set_zoom(85);w.write_row(0,0,list(d.columns),hdr)
 w.autofilter(0,0,len(d),len(d.columns)-1)
 for j,c in enumerate(d):
  width=ww[j] if ww else min(55,max(len(str(c))+5,d[c].astype(str).str.len().max()+2,12))
  w.set_column(j,j,width)
 for i,row in enumerate(d.itertuples(index=False,name=None),1):
  if ww:w.set_row(i,58 if n=='Code review' else 32)
  for j,v in enumerate(row):
   if pd.isna(v):continue
   if (n=='Code review' and j==3) or (n=='Source index' and j==1):w.write_url(i,j,url(v),link,v)
   else:w.write(i,j,v,wrap if ww else num if isinstance(v,float) else None)
 if n=='Code review':
  w.data_validation(1,6,len(d),6,{'validate':'list','source':['Pending','In review','Verified','Question','Out of scope']})
 return w
sheet('Code review',pd.DataFrame(order,columns=head),[9,16,20,46,73,18,17,48])
sheet('Source index',manifest,[28,75,19,14,70,14])
start.set_column(0,0,25);start.set_column(1,1,105);start.set_column(2,2,13)
start.freeze_panes(6,0);start.write_row(0,0,['Riboflavin','Internal review    /    '+H,'Rows'],hdr)
for i,t in enumerate(['Use Code review for assignments and notes. Click a sheet name below to open it.','Source paths open the pinned repository. Local links work after extracting the full archive.','Original CSV units vary. RF scores may be fractions or percentages. See the PDF and headers.','¹ Record count excludes one header row. Legacy files are for provenance only. Blank cells retain source missingness.'],1):start.merge_range(i,0,i,2,t)
start.write_row(5,0,['Sheet','Source or purpose','Rows'],hdr)
for i,(n,d) in enumerate([('Code review',order),('Source index',manifest),*frames.items()],6):
 start.write_url(i,0,"internal:'"+n+"'!A1",link,n);start.write(i,2,len(d))
 if n in frames:
  p=sheets[n];start.write_url(i,1,url(p),link,p);sheet(n,d)
 else:start.write(i,1,'Review in order, filtering by scope' if i==6 else 'Source file list with SHA-256 checksums')
book.close()
print('Workbook complete',flush=True)


from reportlab import rl_config
rl_config.useA85=0
W=612;L=42;U=W-2*L
c=canvas.Canvas(str(O/'draft.pdf'),pagesize=(612,792),pageCompression=1)
c.setTitle('Riboflavin microscopy | Internal data review')
ink='#172733';blue='#23556B';gray='#465660'
pages=[];inserts=[]
def txt(x,y,t,size=10,font='Times-Roman',color=ink,align='left'):
 c.setFillColor(HexColor(color));c.setFont(font,size)
 {'left':c.drawString,'right':c.drawRightString,'mid':c.drawCentredString}[align](x,y,str(t))
def rule(y,heavy=False):
 c.setStrokeColor(HexColor(blue if heavy else '#BDCAD0'));c.setLineWidth(.8 if heavy else .35);c.line(L,y,W-L,y)
def page(section,title,desc):
 global y
 if pages:
  assert y>=36,(pages[-1],y)
  c.showPage()
 pages.append((section,title))
 txt(L,758,'RIBOFLAVIN    /    INTERNAL DATA REVIEW',8.5,'Helvetica-Bold',blue)
 txt(W-L,758,section.upper(),8.5,'Helvetica',blue,'right');rule(750,True)
 txt(L,717,title,23,'Times-Bold')
 rule(42);txt(L,27,'Source snapshot   '+H[:12]+'     /     Working copy for author verification',8.5,'Helvetica',gray)
 txt(W-L,27,str(len(pages)),10,'Times-Bold',blue,'right')
 y=694;para(desc)
def para(t,sz=11,face='Times-Roman',col=ink):
 global y
 for row in simpleSplit(t,face,sz,U):
  txt(L,y,row,sz,face,col);y-=sz*1.28
 y-=5
def note(t):para(t,9.6,'Times-Italic',gray)
def h(t):
 global y
 y-=6;txt(L,y,t,14,'Times-Bold',blue);y-=19
def src(*ns):
 global y
 for n in ns:
  p=sheets.get(n,n)
  label=(n+'     /     ' if n in sheets else '')+p
  if p not in tracked:label+='   (local)'
  txt(L,y,label,8.2,'Helvetica',blue)
  if p in tracked:c.linkURL(base+p,(L,y-2,W-L,y+9),relative=0)
  y-=12
 y-=4
def tab(labels,rows,height=17,sz=10,lf=1):
 global y
 rows=[labels.split('|')]+list(rows)
 assert len(set(len(row) for row in rows))==1,(pages[-1],rows[0],rows[1])
 def measure(size):return [max(stringWidth(str(v),'Times-Bold' if i==0 else 'Times-Roman',size) for i,v in enumerate(col))+8 for col in zip(*rows)]
 widths=measure(sz)
 while sum(widths)>U:sz-=.1;widths=measure(sz)
 assert sz>=7.4,(pages[-1],sz)
 widths=[w+(U-sum(widths))/len(widths) for w in widths]
 rule(y+6,True)
 for i,row in enumerate(rows):
  x=L
  for j,v in enumerate(row):
   txt(x+3 if j<lf else x+widths[j]-3,y+6-height*.70,v,sz,'Times-Roman' if i else 'Times-Bold',ink if i else blue,'left' if j<lf else 'right');x+=widths[j]
  y-=height
  if i==0 or i==len(rows)-1 or i%3==0:rule(y+6,i==0)
 y-=10
def exhibit(name,hh):
 global y
 inserts.append((len(pages)-1,name,(L,792-y-4,W-L,792-y+hh)));y-=hh+14
def val(d,k):
 x=d[k]
 if isinstance(x,str):return x
 if k in ['n','cohorts','buffer','step','training_seed','threshold']:return f'{x:g}'
 if k in ['rf63','rf71','accuracy63_pct','accuracy71_pct'] and 'W_family' not in d:return f'{x:.1f}'
 return f'{x:.3f}'
def rr(t,ks):return [[val(d,k) for k in ks.split()] for d in t.to_dict('records')]
def ms(d,k,f=1):
 digits=1 if f==100 else 3
 return f"{f*d[k+'_mean']:.{digits}f} ± {f*d[k+'_std']:.{digits}f}"
def summary(t,ids,ks):return [[str(d[k]) for k in ids.split()]+[ms(d,k.strip('%'),100 if '%' in k else 1) for k in ks.split()] for d in t.to_dict('records')]
a=frames
page('Guide','Riboflavin microscopy','Results and code inventory for the author team. This document organizes existing measurements and figures. The study team should verify the underlying records and decide which comparisons support its claims.')
exhibit('design',151)
h('How to use the material')
para('Start with the real-image measurements. The main generation experiment compares two training objectives within each dataset at noise offset 0.05. Historical arms, external data, smaller pilots and two local checks have separate sections.')
para('Use Review.xlsx to assign code owners and inspect unrounded data. Review_order.md gives the same sequence with direct source links. The full archive includes the numerical exports, original Python scripts and a file inventory. Blue source paths in this PDF link to the pinned repository when available.')
h('Units of observation')
para('DS1 contains 3,108 interior fields with NaOH diluent. DS2 contains 5,154 ring-margin fields with water diluent. Stock levels are 1, 6.25, 12.5, 25, 50 and 100%. Each DS1 level has two descriptor-based subtypes. Their labels T0 and T1 are local to the level.')
para('Successive fields can come from one crystal. The number of images per crystal varies. A capture-order block is a sequence of fields. Independent crystal, droplet and preparation counts require laboratory records.')
h('Source and scope')
para('The PDF selects tables for reading. The workbook and source archive preserve the remaining tabulated results, including earlier versions. Historical feature files marked Legacy only use earlier processing. Keep them separate from the 512-pixel measurements.')
note('AI-assisted compilation for internal review. No new model training, image synthesis or interpretation was performed for this packet. The project team remains responsible for checking code, provenance and conclusions.')
src(J+'figures.py')
page('Guide','Contents and reading order','Click any entry to open that page. The workbook also has a linked contents sheet. Page numbers refer to this PDF.')
toc_y=y
page('Guide','What to verify first','The order below follows data dependencies. Review_order.md includes every tracked Python file and notebook at the snapshot plus two local sensitivity scripts. The workbook has reviewer, status and notes columns.')
for title,body in [
('01   Acquisition and measurements','Check laboratory records, nominal stock fractions, repeated fields and microscope scale. Start with features.py and brightness.py. Reproduce a mask and a descriptor value from an original image.'),
('02   Prediction on real fields','Read run_ml_benchmarks.py, common.py, blocked.py and final_controls.py. Trace one test field through its fold. Verify that training filters and the scaler never use withheld fields.'),
('03   Cohort definitions and targets','Read structural.py and calibrate.py together. Reconcile the 61 clustering features, 16 differentiable targets, ten complementary descriptors and six analysis families. Check each caption against its baseline key.'),
('04–05   Training and generation','Trace run_all_24_loras.py into train_text_to_image_lora.py. Follow evaluate_synthetic.py, run_and_eval_v2.py, the four offset pilots and run_and_eval_offset005.py. Verify actual flags, seeds and reuse.'),
('06   Replication and analysis','Read final_replicate.py and final_metrics.py. Match each generated image to its adapter. Reproduce one cohort, then one seed mean, paired difference, RF prediction and uncertainty estimate.'),
('07–08   Controls and cross-checks','Trace vae.py, the original final audit and the two check scripts. Reconcile saved distances and VAE pair identifiers. The original pipeline check predates the 108-adapter suite.'),
('09–11   External data and figures','Check external source batches, labels, exclusions and the 62-feature mask pipeline. Review selection ranks, regression plots, confusion denominators and every number copied into text.'),
('12–17   Conditional review','Follow local sensitivities, diagnostic, physics, polarity and slide scripts only where their outputs are used. Inspect older notebooks if a figure or number depends on them.')]:
 h(title);para(body,10.5)
note('Read statically first. Some scripts launch jobs or write files on import. Use a disposable copy for reruns. The list is a proposed author workflow.')
page('Real fields','Prediction from real microscopy fields','The first table uses all 71 descriptors. The second uses the 63-feature random forest (RF). Each cell gives the mean ± sample SD across five folds. Accuracy is a percentage. MAE is in percentage points of nominal stock.')
h('Five-fold comparisons   /   71 descriptors')
tab('Data|Split|Model|Accuracy %|Macro-F1|MAE|R²',summary(a['ML 71'],'dataset scheme model','accuracy% macro_f1 mae r2'),18,10,3)
src('ML 71')
h('Capture-order folds   /   RF-63')
tab('Data|Buffer|Accuracy %|Macro-F1|MAE|R²',summary(a['Real buffers'],'ds buffer','accuracy% macro_f1 mae r2'),18)
src('Real buffers')
note('Buffer is the number of neighboring ordered records excluded from training at each edge of the test block within a concentration. Pooled predictions elsewhere weight individual fields and can differ slightly from these fold means.')
page('Real fields','Descriptor ablation','Five capture-order folds. The table reports mean accuracy (%) and MAE (stock percentage points). The workbook also includes SD, macro-F1 and R². HGB denotes histogram gradient boosting.')
for ds in ('ds1','ds2'):
 h(ds.upper())
 z=a['Ablations'].query('dataset==@ds')
 tab('Descriptor set|Model|Accuracy %|Macro-F1|MAE|R²',summary(z,'group model','accuracy% macro_f1 mae r2'),15,9.6,2)
src('Ablations','Permutation')
def plot(name,title,descr,source):
 page('Prediction exhibits',title,descr)
 exhibit(name,405)
 h('Reading the panels')
 para('Top panels show RF-63 regression. Horizontal jitter separates observations drawn at the same nominal value. The fitted line uses the original stock levels. Error bars show within-level SD of predictions. The dashed line is identity.')
 para('Lower panels show classification percentages within each true stock level. Rows give assigned stock levels and columns give predicted classes. A dash marks a zero count. DS1 is on the left and DS2 on the right.')
 src(source,J+'figures.py')
plot('real','Real fields, out-of-fold predictions','Each of the 8,262 real images appears once in the zero-buffer, capture-order test folds. The two models are fitted separately within each dataset.',C+'buffered_predictions.csv')
page('Three-seed study','Main experiment and metric definitions','Each dataset and cohort uses an unconstrained adapter and a Dynamic V2 adapter. Both use noise offset 0.05, 1,500 optimizer steps and a constant learning rate of 0.00005.')
h('Training and generation records')
para('The 36 adapters at training seed 42 were reused. Seeds 123 and 456 add 72 adapters. Each adapter contributed 100 generated fields at 512 × 512 pixels. Identical generation slots were requested across runs, with 30 inference steps and guidance scale 7.5.')
tab('Dataset|Cohorts|Arms|Training seeds|Adapters|Generated fields',[['DS1',12,2,3,72,'7,200'],['DS2',6,2,3,36,'3,600']],19)
para('One slot used a replacement seed. For DS1, unconstrained 12.5_type_0, training seed 123, slot 47 used generation seed 147. The recorded analyses retain the replacement.')
h('Distributional measurements')
para('W* divides each one-dimensional Wasserstein distance by the real within-cohort sample SD. Family W* first averages descriptors in each family and then gives the six families equal weight. MAZ uses absolute differences of means in real SD units with the same family weighting.')
para('The 63-feature set omits the eight Gabor means from the 71 descriptors. The 64-feature view adds explicit grayscale brightness. Held-out W* averages the ten descriptors outside the training objective. These descriptors are measured on the same images.')
para('Area SD is the synthetic-to-real SD ratio of foreground area fraction. Diversity is the corresponding ratio of median within-group pairwise Euclidean distances in 63 dimensions, scaled by real SD. A ratio of one denotes equal spread for that measure.')
h('Aggregation and prediction')
para('Cohorts receive equal weight within a dataset and training seed. RF transfer uses a model trained on real fields from the same dataset and scored on generated images. Training-seed SD describes variation across three fits. It does not quantify repeatability across laboratory preparations.')
src('Seeds','All 108','final_metrics.py')
page('Three-seed study','Dataset summaries','Entries give mean ± sample SD across the three training seeds. In figures, Base denotes unconstrained and Guided denotes Dynamic V2. Here and throughout the main study both use noise offset 0.05.')
for title,lab,ks in [
 ('Distribution and spread','Family W*|Held-out W*|Family MAZ|Area SD|Diversity','W_family W_heldout MAZ area_sd diversity'),
 ('Alternative descriptor weights   /   W*','Flat 63|No color|Structure|All 71','W_flat63 W_without_color W_structure W_71'),
 ('RF-63 transfer','Accuracy %|Macro-F1|MAE|R²','accuracy63% macro_f1_63 mae63 r2_63'),
 ('RF-71 transfer','Accuracy %|Macro-F1|MAE|R²','accuracy71% macro_f1_71 mae71 r2_71')]:
 h(title);tab('Arm|'+lab,summary(ov,'group',ks),17)
note('No color averages five families. Structure averages morphology and topology. Flat 63 and All 71 weight descriptors equally. MAE uses percentage points. Transfer labels denote the requested cohort level.')
src('Overall','RF transfer')
page('Three-seed study','Individual training seeds','One row per dataset, arm and training seed. RF columns give accuracy in percent. Area SD and diversity are ratios. Horizontal marks in the exhibit below denote seed means. Dashed lines are historical real blocked references.')
tab('Arm|Seed|Family W*|Held-out W*|MAZ|Area SD|Diversity|RF-63 %|RF-71 %',[[r.group,r.training_seed,*[f'{x:.3f}' for x in [r.W_family,r.W_heldout,r.MAZ,r.area_sd,r.diversity]],f'{r.accuracy63*100:.1f}',f'{r.accuracy71*100:.1f}'] for r in se.itertuples()],17)
src('Seeds')
exhibit('fidelity',242)
note('The right panel reports family means. Gabor and other texture measurements are separate families. The color family contains only lab_b_mean.')
src('Family seeds',J+'figures.py')
page('Three-seed study','Paired differences','Each difference is Dynamic minus unconstrained for the same cohort and training seed. RF differences are percentage points. Other columns use the metric’s native units.')
h('Across training seeds   /   mean ± SD')
tab('Data|Family W*|Held-out W*|Area SD|Diversity|RF-63 pp|RF-71 pp',summary(a['Paired SD'],'ds','W_family W_heldout area_sd diversity rf63% rf71%'),19)
h('Across cohorts   /   descriptive bootstrap intervals')
tab('Data|Measure|Difference|2.5th percentile|97.5th percentile|Negative cohorts',[[r.ds,r.metric,*[f'{v*(100 if r.metric.startswith("rf") else 1):.3f}' for v in [r.delta,r.cohort_boot_low,r.cohort_boot_high]],f'{r.negative_cohorts} of {r.cohorts}'] for r in B.itertuples()],18,10,2)
note('Each of 10,000 draws resamples cohort means with replacement within dataset. Training-seed pairs stay together. These intervals condition on the three observed training seeds and the available material. Negative cohorts count differences below zero regardless of metric direction.')
src('Paired SD','Bootstrap','Paired cohorts')


page('Three-seed study','Cohort-level comparisons','Dots give the three training-seed differences in family W*. Diamonds show their mean and horizontal lines span their range. Differences are Dynamic minus unconstrained. T0 and T1 denote DS1 subtypes.')
exhibit('paired',358)
note('The next two pages give the arm estimates and RF measures. See the paired cohort sheet for the underlying 54 seed pairs.')
src('Paired cohorts','Cohort means',J+'figures.py')
for ds in ['ds1','ds2']:
 page('Three-seed study',ds.upper()+' by cohort','Each row summarizes three independently seeded fits of the same arm. U denotes unconstrained and D denotes Dynamic V2. Every fit contributed 100 generated fields.')
 m=a['Cohort means'].query('ds==@ds').copy()
 m['stock']=m.key.str.split('_').str[0].astype(float)
 m['arm']=m.group.map(lambda x:'D' if x.endswith('dynamic') else 'U')
 m=m.sort_values(['stock','key','arm'],ascending=[True,True,False])
 m.key=m.key.str.replace('_type_',' T')
 tab('Cohort|Arm|Family W*|Held-out W*|Area SD|Diversity|RF-63 %|RF-71 %',summary(m,'key arm','W_family W_heldout area_sd diversity rf63% rf71%'),19,9.8,2)
 src('Cohort means','All 108')
 if ds=='ds2':
  h('Nearest real images   /   both datasets')
  z=read(T+'neighbors.csv').groupby('group').agg(n=('distance','size'),below=('below','sum'),matches=('pixel_match','sum'),median=('distance','median')).reset_index()
  tab('Arm|Generated|Below 1st pct.|Exact RGB|Median distance',[[r.group,r.n,r.below,r.matches,f'{r.median:.3f}'] for r in z.itertuples()],18)
  note('The distance is Euclidean in 63 real-SD-scaled descriptors within cohort. The cutoff is the first percentile of real leave-one-out nearest distances. Exact RGB matches use all prepared real fields from that dataset. These tests do not exclude near copies or memorization.')
  src(T+'neighbors.csv')
page('Three-seed study','Spread by descriptor family','Each entry is a mean ± SD across three training seeds after averaging cohorts. The SD ratio is the median across descriptors within a family before aggregation. Absolute log error averages absolute natural logarithms of descriptor SD ratios.')
for ds in ['ds1','ds2']:
 h(ds.upper());t=a['Families'].query('ds==@ds').copy();t['arm']=t.group.str[4:]
 tab('Family|Arm|W*|MAZ|SD ratio|Abs. log error',summary(t.sort_values(['family','arm']),'family arm','W MAZ sd_ratio abs_log_sd'),17,10,2)
note('Topology includes skeleton measurements. Gabor excludes filter means. Texture/FFT includes co-occurrence and frequency descriptors. Refer to FAMILIES in run_and_eval_offset005.py for exact membership.')
src('Families','Descriptors')
for name,title in [('unconstrained','Unconstrained'),('dynamic','Dynamic V2')]:
 plot(name,title+' transfer','One real-trained RF-63 per dataset. This exhibit pools generated fields across all three training seeds for the named objective at offset 0.05. DS1 has 3,600 observations and DS2 has 1,800.',T+'transfer_predictions.csv')
for ds,subtype in [('ds1','0'),('ds1','1'),('ds2','')]:
 page('Image plates',ds.upper()+('   /   subtype '+subtype if subtype else '')+'   /   real and generated fields','Columns show real microscopy and four generated examples per stock level. U denotes unconstrained and D denotes Dynamic V2. Numbers in the headings are noise offsets. The last column identifies the generation seed.')
 for j,label in enumerate(['Real','U  0','D  0','U  0.05','D  0.05']):txt(127+89*j,y,label,10,'Times-Bold',blue,'mid')
 txt(554,y,'Seed',9,'Times-Bold',blue,'mid');y-=5
 for k in ['1','6.25','12.5','25','50','100']:
  key=k+('_type_'+subtype if subtype else '')
  z=sm[(sm.dataset==ds)&(sm.cohort==key)]
  assert len(z)==5 and len(z.seed.dropna().unique())==1
  txt(77,y-45,k+'%',10,'Times-Bold',ink,'right');txt(554,y-45,int(z.seed.dropna().iloc[0]),10,'Times-Roman',ink,'mid')
  for j,arm in enumerate(['real','unconstrained_0','dynamic_0','unconstrained_005','dynamic_005']):
   filename=z[z.arm==arm].file.item()
   c.drawImage('sample_images/'+filename,85+j*89,y-84,84,84)
  y-=87
 y-=10
 note('The real field is near the median descriptor-distance rank. The generated quartet uses a common seed selected for joint proximity to the four median ranks. The examples illustrate this selection rule. The real field was selected independently.')
 src('Images','sample_images/select_samples.py')
page('Controls','Earlier comparisons and real references','Rows come from the earlier audit. The 0.05 per-cohort rows overlap the seed-42 portion of the main experiment. The shared and cosine rows have different training designs. RF values are percentages.')
for ds in ('ds1','ds2'):
 h(ds.upper())
 z=a['Prior audit'].query("ds==@ds and stat=='estimate'")
 tab('Arm|Cohorts|n|Family W*|Held W*|MAZ|RF-63 %|MAE-63|RF-71 %',rr(z,'arm cohorts n W1_family W1_heldout10 MAZ_family accuracy63_pct mae63 accuracy71_pct'),15,9.7)
note('For the two real rows, n is the RF test total. Real W* uses up to 100 fields per side within each cohort, split at random 20 times or taken from opposite capture-order ends once. RF scores use five out-of-fold splits. The suffix 005 means offset 0.05. Cosine suffixes denote adapter scale.')
src('Prior audit',F+'audit.py')
page('Controls','Reconstruction and illumination','Frozen VAE reconstruction passes a real image through the encoder and decoder using a deterministic latent. No denoising model is involved. The first table gives means over image pairs. The second uses pooled out-of-fold predictions.')
h('Source and reconstruction pairs')
rows=[]
for p in ['ribo','external']:
 for ds,t in read(C+p+'_pairs.csv').groupby('ds'):
  rows.append([ds,len(t)]+[f'{t[k].mean():.3f}' for k in ['ssim','psnr','pixel_mae','iou','paired_abs_z']])
tab('Data|Pairs|SSIM|PSNR (dB)|Pixel MAE|Mask IoU|Paired abs. z',rows,18)
src(C+'ribo_pairs.csv',C+'external_pairs.csv')
h('Controlled changes on real test images')
z=a['Lighting'];rows=[]
for ds in ('ds1','ds2'):
 for x in ['-20','-10','-5','0','5','10','20','paired','vae']:
  v=z[(z.ds==ds)&(z.condition==x)].sort_values('spec')
  assert len(v)==3
  rows.append([ds,x+'%' if x[0] in '-0125' else x,int(v.n.iloc[0])]+[f'{v:.1f}' for v in v.accuracy*100]+[f'{v:.2f}' for v in v.mae])
tab('Data|Condition|n|Acc. 63 %|Acc. 64 %|Acc. 71 %|MAE 63|MAE 64|MAE 71',rows,16,9.6,2)
note('Paired denotes the unmodified VAE source subset. The VAE row uses those reconstructions. The 0% condition covers the entire dataset. SSIM is structural similarity and IoU is foreground intersection over union.')
src('Lighting')
page('External fields','External classification and generation','External models were fitted separately on OpenCrystalData. The screening tasks below use 62 grayscale features. Transfer denotes the source-defined cross-batch task. Read the original split definitions before comparing tasks.')
h('Screening   /   gray62')
z=a['Screening'].query("view=='gray62'")
tab('Task|Split|Accuracy|SD|Balanced accuracy|Macro-F1',rr(z,'task split accuracy sd balanced macro_f1'),16,10,2)
src('Screening')
h('Generated fields   /   paired view')
z=a['External'].query("view=='paired' and dataset in ['needle','cex','needle_no5']")
tab('Dataset|Arm|Mean n|W*|Held W*|MAZ|Diversity|Area SD|RF',rr(z,'dataset arm n W held MAZ diversity area_sd RF'),16,9.6,2)
note('RF is a fraction. Needle denotes agrochemical loadings, cex denotes cephalexin and needle_no5 excludes 5 wt%. Mean n averages matched seeds per cohort. The 5 wt% cohort has 30 shared seeds. External distances use five grayscale families.')
src('External')
page('External fields','External reference and polarity checks','The first table distinguishes the paired VAE comparison, all-real reference and real splits. The second preserves the polarity pilot arm names. These tables use study-specific masks and feature families.')
tab('Data|Arm|Mean n|Reference n|W*|Held W*|Geometry|Topology|Intensity|Gabor|Texture',rr(a['External anchors'],'dataset arm n reference W held geometry topology intensity gabor texture'),18,9.4,2)
src('External anchors')
h('Polarity pilot   /   matched view')
tab('Condition|Arm|n|W*|Held W*|Brightness z|Area SD|Diversity|RF',rr(a['Polarity'],'key arm n W held brightness_z area_sd diversity RF'),17,9.6,2)
note('VAE_paired compares reconstructions with their own sources. VAE_full compares reconstructions with the full real cohort. Source_full compares the sampled real fields with the full cohort. RF is a fraction. Legacy denotes an earlier run.')
src('Polarity')
page('External fields','External microscopy examples','All four columns use a common grayscale display range. The reconstruction corresponds to the real image at left. The two generated fields use the same starting seed with unconstrained adapters.')
exhibit('external',447)
para('External fields adapted from OpenCrystalData, Barhate et al., Digital Chemical Engineering 11 (2024), 100150. External image panels were converted to grayscale and resized. These adapted panels are distributed under CC BY-SA 4.0.',10)
for label,linkto in [('Dataset article','https://doi.org/10.1016/j.dche.2024.100150'),('Agrochemical','https://www.kaggle.com/datasets/opencrystaldata/agcrystal-images'),('Cephalexin','https://www.kaggle.com/datasets/opencrystaldata/cephalexin-reactive-crystallization'),('License','https://creativecommons.org/licenses/by-sa/4.0/')]:
 txt(L,y,label+'    '+linkto,8.6,'Helvetica',blue);c.linkURL(linkto,(L,y-2,W-L,y+9));y-=12
src(C+'grid_sources.json',J+'figures.py')



page('Exploratory','Guidance, offset and adapter strength','The first two tables use selected failure and guardrail cohorts. They include both objectives. The checkpoint and scale tables use separate Dynamic subsets. RF accuracy is in percent. MAZ uses family weighting.')
for name,title,ks in [('CFG','Guidance scale   /   25 requested seeds','subset cfg'),('Offset pilot','Offset   /   100 requested seeds','subset offset'),('Steps','Matched-RNG checkpoint experiment','step'),('Scale','Adapter scale experiment','scale')]:
 h(title)
 tab(ks.replace(' ','|').title()+'|RF-63 %|RF-71 %|MAZ|Texture MAZ|Area SD|Diversity',rr(a[name],ks+' rf63 rf71 balanced texture area_sd diversity'),12.8,9.5)
 src(name)
page('Exploratory','Schedule and shared-adapter pilots','Phase 2 used a cosine schedule. Stage 1 included selected per-cohort models. Stage 2 used a single adapter per dataset and objective. Stage 3 covered three DS2 levels. These results have their own seed counts and training settings.')
h('Stage 1   /   per-cohort schedule')
tab('Source|Step label|Scale|RF-63 %|RF-71 %|MAZ|Texture MAZ|Area SD|Diversity',rr(a['Cosine'],'source step scale rf63 rf71 balanced texture area_sd diversity'),15,9.5)
note('The constant1500 comparator is a 1,500-step model. Step and scale labels on comparator rows identify the corresponding pilot comparison.')
h('Stage 2   /   shared adapters')
z=a['Shared'].query("source=='phase2'")
tab('Data|Arm|Step|Scale|n|RF-63 %|RF-71 %|MAZ|Area SD|Diversity',rr(z,'ds arm step scale n rf63 rf71 balanced area_sd diversity'),15,9.5,2)
h('Stage 3   /   DS2 across three seeds')
tab('Level|Arm|MAZ|Held MAZ|RF-63 %|RF-71 %|Diversity',summary(a['DS2 pilot'],'key arm','balanced heldout10 rf63 rf71 diversity'),15,9.5,2)
src('Cosine','Shared','DS2 pilot')
page('Exploratory','Auxiliary-loss experiments','The seven-arm pilot covered DS1 12.5 T0, DS1 6.25 T0 and DS2 50. Each adapter contributed 100 images. The gb prefix denotes gradient balancing. Physics refers to the static image surrogates defined in the pilot scripts.')
h('Across three cohorts')
tab('Arm|Family W*|Held W*|MAZ|Texture W*|Area SD|Diversity|RF-63 %|RF-71 %',rr(a['Physics'],'arm family_W heldout_W family_MAZ texture_W area_sd diversity rf63 rf71'),18,9.8)
h('Individual surrogate distances')
tab('Arm|Curvature|Spectrum|Direction|Length|Energy|Anisotropy|Interface',rr(a['Physics'],'arm curvature_W spectrum_W direction_W length_W energy_W anisotropy_W interface_W'),17,9.6)
src('Physics')
h('Gradient diagnostic   /   original auxiliary objectives')
tab('Arm|Batches|Raw median|Applied median|Applied p90|Applied max|Cosine mean|Negative %',rr(a['Gradients'],'arm n raw_median median p90 maximum cos_mean negative_pct'),18)
note('Ratios divide auxiliary by denoising gradient norms. Raw uses unit weight. Applied uses the recorded training rule. The diagnostic sampled active timesteps below 200. These summaries describe static images and model gradients. No growth trajectories were measured.')
src('Gradients','Feasibility')
page('Exploratory','Low-data augmentation','The historical augmentation experiment used generators exposed to the held-out real fields. These rows do not constitute independent validation of augmentation. Values below are unweighted fold means. Accuracy and macro-F1 are fractions.')
z=a['Augmentation']
assert z.loc[z.augmented,'generator_saw_holdout'].all()
for ds in ['ds1','ds2']:
 h(ds.upper())
 g=z[z.dataset==ds].groupby(['scheme','fraction','method'])[['accuracy','macro_f1','mae','r2']].mean().reset_index()
 tab('Split|Fraction|Method|Accuracy|Macro-F1|MAE|R²',rr(g,'scheme fraction method accuracy macro_f1 mae r2'),15,9.7,3)
src('Augmentation')
page('Local checks','Dilution and threshold sensitivity','These two post hoc checks are available locally and included in the archive separately from the pinned study revision. They are provided for independent review. Values give means ± SD across the three training seeds.')
h('Pooling by stock level')
d=a['Dilution local'].groupby(['ds','arm','seed'])[['W','area_sd_ratio']].mean().reset_index()
def agg(t,by,measures):
 z=t.groupby(by)[measures].agg(['mean','std']);z.columns=['_'.join(x) for x in z.columns];return z.reset_index()
tab('Data|Arm|Family W*|Area SD ratio',summary(agg(d,['ds','arm'],['W','area_sd_ratio']),'ds arm','W area_sd_ratio'),20,10.4,2)
note('Within each DS1 level, 100 generated fields were allocated according to real subtype frequencies with rounding, then resampled 100 times. DS2 has one cohort per stock level. Levels receive equal weight within each training seed.')
src('Dilution local','jcim_review/verify_dilution.py')
h('Foreground threshold')
z=a['Threshold local'].groupby(['arm','threshold','seed'])[['real_mean','synthetic_mean','ratio']].mean().reset_index()
tab('Arm|Threshold|Real fraction|Generated fraction|SD ratio',summary(agg(z,['arm','threshold'],['real_mean','synthetic_mean','ratio']),'arm threshold','real_mean synthetic_mean ratio'),18)
note('Means of area fractions and of within-cohort SD ratios are taken across cohorts before summarizing the three seeds. Fractions are reported on a 0 to 1 scale.')
src('Threshold local','jcim_review/verify_threshold.py')
page('Verification','Source coverage and sign-off','Use the code checklist and source inventory to trace every number selected for the manuscript. Save author judgments and decisions separately from the source exports.')
h('Checks performed while compiling')
para('The two joined real tables have the expected row counts and six stock labels. Numeric entries in those tables and the primary synthetic feature export were checked for finiteness. The 108 primary groups each have 100 slots. One replacement is documented on page 7.')
para('The script compared the overall means and sample SDs with the 12 seed records. It checked cohort aggregates for family W*, the signs and values of paired differences, and RF-63 accuracy, MAE and R² against the saved per-image predictions. It verified the 90 riboflavin example file hashes against the selection manifest.')
h('Scope of the archive')
para(f'The source index covers {len(paths(".csv"))} result and data CSVs, one local image manifest, {len(paths(".py"))} Python scripts, selected configuration JSONs and links to {len(paths(".ipynb"))} older notebooks. The workbook has {len(sheets)} data sheets. Full CSVs retain the original headers, measurement units and precision.')
para('This snapshot omits raw microscopy directories, training weights, generated image directories, environments and transient logs. It includes local sensitivity files and the sample manifest. File hashes refer to the local bytes, including line endings. GitHub links use the exact project revision.')
para('These are consistency checks against saved outputs. Raw images, original acquisition records, training logs, independent code review and the validity of study claims remain for the authors to verify. Resolve any historical run with incomplete command provenance before citing it.')
h('Record of review')
for s in ['Acquisition and preprocessing','Model settings and folds','Measurements and uncertainty','Source attribution and figure selection','Outstanding questions']:
 txt(L,y,s,10.5);c.line(L+174,y-1,W-L,y-1);y-=26
note('Archive paths are relative to sources/. Review.xlsx and Review_order.md have links to the original code. The compilation script is included separately.')
assert y>36,y
c.save()
doc=pdf.open(O/'draft.pdf')
for i,name,rect in inserts:
 with pdf.open(J+'figures/'+name+'.pdf') as f:doc[i].show_pdf_page(pdf.Rect(*rect),f,0)
doc.set_toc([[1,t,i+1] for i,(s,t) in enumerate(pages)])
pg=doc[1]
for i,(s,t) in enumerate(pages):
 yy=792-toc_y+3+19.1*i
 assert yy<740,yy
 pg.insert_text((L,yy),f'{i+1:02}',fontsize=10,fontname='hebo',color=(.14,.33,.42))
 pg.insert_text((L+31,yy),t,fontsize=11,fontname='tiro')
 pg.insert_text((440,yy),s,fontsize=9,fontname='helv',color=(.22,.33,.42))
 pg.insert_link({'kind':pdf.LINK_GOTO,'from':pdf.Rect(L,yy-12,W-L,yy+3),'page':i,'to':pdf.Point(0,0)})
doc.save(O/'Results.pdf',garbage=4,deflate=True);doc.close()
(O/'draft.pdf').unlink()
with pdf.open(O/'Results.pdf') as small:
 small[0].insert_text((L,738),'READING COPY    /    Images compressed for circulation. Use the full-resolution PDF or original files for visual review.',fontsize=7.5,fontname='helv',color=(.25,.32,.35))
 small.rewrite_images(dpi_threshold=260,dpi_target=220,quality=91)
 small.save(O/'Reading_copy.pdf',garbage=4,deflate=True)
with zipfile.ZipFile(O/'For_coauthors.zip','w',compression=zipfile.ZIP_DEFLATED) as pack:
 for f in ['Reading_copy.pdf','Review.xlsx','Review_order.md','Source_index.csv']:pack.write(O/f,f)
 for p in loc+['sample_images/manifest.csv']:pack.write(p,'sources/'+p)
print('Pages',len(pages),flush=True)
if 'quick' in sys.argv:sys.exit()
with zipfile.ZipFile(O/'Coauthor_review.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for p in sources:z.write(p,'sources/'+p)
 for f in ['Results.pdf','Review.xlsx','Source_index.csv','Review_order.md','build.py']:z.write(O/f,f)
print('Archive complete')

