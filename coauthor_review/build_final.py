"""Build the coauthor packet from the frozen F tables. Run from repository root in /workspace."""
from pathlib import Path
import csv,hashlib,io,subprocess,zipfile,os,json
import pandas as pd,numpy as np,pymupdf as pdf,xlsxwriter
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit,ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from features import prepare
from standard_methods.pilot.score import all71,red,common,families
O=Path('coauthor_review')
H='b6dd3abcc60e2af172ccb241b63d013243e19a04'
E='external_phase2/corrected_schema/'
base='https://github.com/D3V-D/riboflavin-code/blob/'+H+'/'
R='eval_results_replication_F/'
S='standard_methods/'
T='coauthor_review/tables/'
P='eval_results_diagnostics/descriptor_pilot_v3/'
A=R+'analysis/'
OLD='https://github.com/D3V-D/riboflavin-code/tree/def061858610f778ee8fa96ffcd42ffeaac7dd22/coauthor_review'
def read(p):return pd.read_csv(p,dtype={'key':str})
def save(t,name):
 assert not t.isna().any().any()
 t.to_csv(T+name+'.csv',index=False)

steps=[]
def step(group,path,task):
 steps.append([len(steps)+1,group,path,task])
step('Scope',S+'FINAL_METHODS.md','Identify the final F protocol. Confirm 18 cohorts, 16 auxiliary terms, and the two evaluation-only denominators. Check the stated units and exclusions.')
step('Data','features.py','Read prepare and label parsing. Confirm the 768-pixel center square and bicubic 512 conversion. Check folders 6 and 12.5 against the lab record.')
step('Data','calibrate.py','Trace how the original DS1 clustering used the frozen 61 inputs. Confirm cluster assignment and the silhouette criterion. Record use of the complete real dataset.')
for ds,n in [('ds1',3108),('ds2',5154)]:
 step('Data','cohorts_'+ds+'.csv',f'Check the {n:,} field paths and cohort keys. Look for repeated fields of the same crystal and reconcile any available slide IDs.')
step('Measures',S+'evaluation.py','Audit masks, connected components, Zhang skeleton, neighbor counts, Euclidean distances, GLCM, local windows and spectral power. Check empty-field behavior.')
step('Measures',S+'selection/measure.py','Verify 8-connected merging of adjacent junction pixels. Check the 1,000-pixel denominator, FFT normalization, DC treatment and Lab conversion.')
step('Measures',S+'pilot/score.py','Read RENAME, red, families and common. Trace the three final schema changes. Verify 71, 63 and the 46 descriptors unused in every pilot.')
step('Measures',T+'schema.csv','Review all scored columns and the precise meaning of pixel counts. Check the 47 outside F against the 46 outside every pilot.')
step('Guidance',S+'guidance.py','Check continuous masks, normalized moments, low-mass and low-variance gates, alternating erosions, local SD, box slope and MONAI skeleton mass. Two outputs are replaced later.')
step('Guidance',S+'compare.py','Check edge(linked) and ecc(covariance). Follow eight rounds of edge linking and the fixed component labels, float64 eigensolver and zero convention for singletons.')
step('Guidance',S+'selection/soft.py','Verify the soft Lab mean and box mass ratios, including fallback behavior. Follow the hinge and its tail at 16.')
step('Guidance',S+'pilot/objective_v3.py','Read names(F), measurements, penalty and loss. Verify replacement order, the inherited validity gates, 16 terms, t < 200 and the one-step reconstruction.')
step('Guidance','structural.py','Trace only match_key and clean_latents for this protocol. Check epsilon and velocity reconstruction and the scaling factor before decoding.')
step('Validation',S+'replicate_f/verify.py','Check manifest identity, training-only control compatibility, cohort calibration means and sample SDs, and whether sampled gradient checks cover the claimed scope.')
step('Validation',S+'replicate_f/audit_tables.py','Run the CPU audit from the repository root. Independently reproduce one profile row and compare the arithmetic with the two JSON files.')
step('Validation',A+'feature_validation.csv','Examine the weakest cohorts as well as medians. Review 245 exclusions for eccentricity and whether the differences in standardized values matter.')
step('Training','run_all_24_loras.py','Inspect cohort_dataset, caption and training_command for sample reuse, augmentation and batch settings.')
step('Training','run_and_eval_offset005.py','Verify the command overrides, offset noise, base model, inference settings and deterministic generation slots.')
step('Training','train_text_to_image_lora.py','Review the unconstrained path with zero auxiliary weight. Compare optimizer, augmentation, noise draw order and timesteps with the guided trainer.')
step('Training','eval_results_diagnostics/harmonized_pilot/trainer.py','Check data transforms, LoRA-only updates, seed initialization, prediction target, detached multiplier and gradient handling.')
step('Training','eval_results_diagnostics/harmonized_pilot/guard.py','Reconcile the 10% LoRA gradient ceiling before global clipping with the logged applied ratios. Distinguish image-space diagnostics from parameter gradients.')
step('Training',S+'pilot/run.py','Verify the six reused seed-42 adapters and the separation of pilot selection from replication.')
step('Training',S+'replicate_f/plan.py','Confirm 18 times 3 runs per arm, the six reused adapters, 48 new jobs and the prior control index.')
step('Training',S+'replicate_f/run.py','Check step counts, manifests, guard conditions and output locations. Requires local raw data and GPU resources to rerun.')
step('Pairing','evaluate_synthetic.py','Read screened_sample. Trace the two changed generation slots and confirm exclusion of both arms from the original-slot analysis.')
step('Pairing',S+'replicate_f/score.py','Verify shared feature extraction, per-cohort standardization, Wasserstein and diversity calculations, matched exclusion and equal cohort weighting.')
step('RF','run_ml_benchmarks.py','Check corrected() against the F reference. Verify the path join, concentration labels, junction counts per 1,000 px, fractional Fourier power and all 71 column names.')
step('RF','run_ml_benchmarks.py','Review splits and fit. Verify training-only 6-SD filtering and scaling, 300 trees, seed 42 and numerical concentration units.')
step('RF','run_ml_benchmarks.py','Check linear and HGB baselines, eight blocked feature subsets and ten held-out shuffles per column. Distinguish importance from causal effects.')
step('RF','coauthor_review/compare_rf.py','Match both descriptor versions on filename, label and capture number. Check the historical RF-71 folds and paired changes for both RF sizes.')
step('RF','coauthor_review/real_reference.py','Review the corrected-schema five-fold real-image comparison. Check that real validation and synthetic transfer have different denominators.')
step('Analysis',S+'replicate_f/analysis.py','Verify paired seed differences, concentration resampling, the 16/47 split and the use of sample SD across three training seeds.')
step('Analysis',A+'effects.csv','Check full, pilot and remaining subsets separately. Reproduce the direction of the fidelity and diversity changes for each dataset.')
step('Controls','final_controls.py','Check blocked() uses corrected RF-63. Compare the zero-gap row in each dataset with the paired benchmark and verify buffers remove only training rows.')
step('Controls',S+'reference_controls.py','Check first versus last blocks, 20 random splits, cohort SDs and equal family weights. Check all 5,400 F fields against prepared RGB hashes and the within-cohort leave-one-out threshold.')
step('Controls',S+'cache_external_vae.py','Verify source pixel hashes and decoded brightness on all 800 external fields. Check deterministic latent mode and archive order.')
step('Controls',S+'control_fields.py','Check real and reconstructed fields use the same descriptor definitions and masks within each modality. Distinguish full-cohort and paired reference W* from paired absolute standardized differences.')
step('OpenCrystalData',E+'extract.py','Check archive hashes, grayscale pixels, residual masks above 12 and 24, and final_schema=True. Verify 3,335 real, 800 decoded and 3,179 generated fields.')
step('OpenCrystalData','external_phase2/detail_loss.py','Identify the original external training terms. The corrected descriptors enter evaluation only. These four arms are separate from riboflavin Model F.')
step('OpenCrystalData',E+'score.py','Verify the five family means, cohort SDs, 100 paired sources per cohort and ordered versus shuffled series splits. Reconcile VAE results with page 28.')
step('OpenCrystalData',E+'availability.csv','Check 21 exhausted generation slots at needle_5 and zero missing saved images. Review the seed intersection and the sensitivity analysis excluding this cohort.')
step('OpenCrystalData',E+'analysis/compare_cohorts.csv','Compare all images and paired seeds. Examine changes in W, topology, texture and each redefined measurement. Check the sign of the offset effect within each cohort.')
step('OpenCrystalData',E+'descriptor_audit.csv','Distinguish changes in raw values from changes in distances. Confirm that only junctions and high-frequency power differ beyond 1e-6 in any frame.')
step('Reporting','coauthor_review/build_final.py','Check field selection, confusion-matrix denominators, regression fits, units, captions, source links and rounding in Results.pdf.')
supp=['standard_methods/METHODS.md','standard_methods/comparison/README.md','standard_methods/selection/summary.md',
 'standard_methods/checks.py','standard_methods/extract.py','standard_methods/calibrate.py','standard_methods/compare_stats.py',
 'standard_methods/compare_grad.py','standard_methods/selection/report.py','standard_methods/selection/verify.py',
 'standard_methods/pilot/check.py','standard_methods/pilot/sensitivity.py','standard_methods/requirements.txt',
 'final_replicate.py','eval_results_diagnostics/harmonized_pilot/objective.py','eval_results_diagnostics/surrogate_v2/structural_v2.py']
local_scripts=['run_ml_benchmarks.py','final_controls.py',S+'evaluation.py',S+'reference_controls.py',S+'cache_external_vae.py',S+'control_fields.py']
def link(path):
 if path in local_scripts:return '../'+path
 return path.split('/',1)[1] if path.startswith('coauthor_review/') else base+path
guide=['# Code review order for the Model F replication','',
 'Study snapshot ['+H[:7]+']('+base.replace('/blob/','/tree/')[:-1]+'). Read the report first and use the Code review worksheet to record evidence, open issues and decisions. This is a suggested sequence for scientific review.','',
 'Pages 29–33 cover OpenCrystalData. Use the [interactive comparison](../external_phase2/corrected_schema/comparison.html) and the external workbook sheets. Earlier external measurements are retained for comparison. Use the corrected scores for current tables.','',
 'Pages 23–28 and the local benchmark and control scripts supplement the frozen study. Extract the entire packet before opening relative links. Use standard_methods/benchmarks and standard_methods/controls for corrected results. Older scripts and CSVs are historical.','',
 '## Before opening the code','',
 '- Confirm stock fractions of 1, 6.25, 12.5, 25, 50 and 100 percent against the lab notebook. Confirm the dilution media and the meaning of each concentration unit.',
 '- Identify slide, droplet and crystal grouping if records permit. Multiple fields may share one crystal. Capture blocking cannot establish independent experimental replicates.',
 '- Check calibration before using physical units. All reported image lengths are in resized pixels. Projected junctions need not represent physical branching.',
 '- Assign a reviewer for each section. Record the evidence inspected, any disagreement and the person resolving it. An automated pass is only one part of review.','',
 '## Quick reproducibility check','',
 'From the branch root, or from the full archive’s sources directory, run the following with Python, pandas and NumPy.','',
 '```sh','python standard_methods/replicate_f/audit_tables.py','```','',
 'Expected output includes 288 target checks, 10,800 indexed fields and 5,398 matched images per arm. The compact packet links to GitHub. The full archive includes the indexed sources. Read other scripts before executing them. Some run computations or write outputs on import. Use a disposable copy for reruns.','']
last=''
for i,g,p,t in steps:
 if g!=last:guide+=['## '+g,''];last=g
 guide+=['- [ ] %02d  [%s](%s) — %s'%(i,p,link(p),t),'']
guide+=['## Additional checks for retained claims','',
 'Use the [source guide](%s) to check each cited method. For implementation comparisons, read the [alternative measurements](%s) and [selection diagnostics](%s). The original 14-term guide describes an intermediate stage.'%tuple(base+p for p in supp[:3]),'',
 'The [previous packet]('+OLD+') covers earlier real-image benchmarks, VAE controls, illumination, external microscopy and exploratory work. It uses earlier scoring definitions. If an older result is retained, review its original calculation and label the schema separately.','',
 '## Final decisions','',
 '- [ ] Confirm what each supervised quantity measures and where the hard and soft versions diverge.',
 '- [ ] Review calibration validity separately from generation performance. Check the control, the twelve cohorts outside selection, and the spread across seeds.',
 '- [ ] Reconcile every number cited in the manuscript with a workbook or source row. Record claims that lack supporting evidence or require qualification.',
 '- [ ] Document each author’s contributions, remaining limitations, data access and journal disclosures.']
(O/'Review_order.md').write_text('\n'.join(guide)+'\n',encoding='utf8')
sheets={'Effects':A+'effects.csv','Targets':A+'feature_validation.csv','Schema':T+'schema.csv','Cohorts':R+'cohorts.csv',
 'Cohort deltas':A+'cohort_deltas.csv','Training seeds':R+'per_seed.csv','Paired seeds':R+'F_minus_control.csv',
 'Sensitivity':A+'level_sensitivity.csv','Training checks':A+'training_checks.csv','Feature scores':R+'descriptors.csv',
 'RF folds':T+'real_folds.csv','RF reference':T+'real_predictions.csv','RF transfer':T+'transfer.csv','Examples':T+'examples.csv',
 'Controls':R+'reused.csv','Pilot':P+'results_BCDEFG/summary.csv','Alternatives':S+'comparison/summary.csv',
 'Perturbations':S+'selection/sensitivity.csv','Junction checks':S+'selection/junction_controls.csv'}
B=S+'benchmarks/'
K=S+'controls/'
sheets['VAE descriptors']=K+'vae_descriptors.csv'
sheets.update({'Buffer':K+'buffered_summary.csv','Buffer folds':K+'buffered_folds.csv',
 'Real floor':K+'real_reference.csv','Floor cohorts':K+'real_reference_cohorts.csv',
 'F neighbors':K+'memorization_summary.csv','Neighbor cohorts':K+'memorization_cohorts.csv',
 'VAE':K+'vae_summary.csv','VAE cohorts':K+'vae_cohorts.csv','VAE pairs':K+'vae_pairs.csv'})
sheets.update({'RF comparison':T+'rf_comparison.csv','RF paired folds':T+'rf_paired_folds.csv',
 'Benchmark':B+'benchmark_summary.csv','Benchmark folds':B+'benchmark_folds.csv',
 'Ablation':B+'ablation_summary.csv','Ablation folds':B+'ablation_folds.csv',
 'Importance':B+'permutation_importance.csv','Importance folds':B+'permutation_folds.csv'})
sheets.update({'External arms':E+'analysis/summary.csv','External cohorts':E+'analysis/cohorts.csv',
 'External anchors':E+'anchors/summary.csv','Anchor cohorts':E+'anchors/cohorts.csv',
 'External VAE check':E+'vae_crosscheck.csv','External counts':E+'availability.csv',
 'External measurements':E+'descriptor_audit.csv','External descriptors':E+'analysis/descriptors.csv',
 'External changes':E+'analysis/compare_cohorts.csv','Anchor changes':E+'anchors/compare_cohorts.csv',
 'External comparison':E+'comparison.csv','External examples':T+'external_examples.csv'})
def data(k):return read(sheets[k])
from PIL import Image
ext_arms=['unconstrained_0','dynamic_0','unconstrained_005','dynamic_005']
ext_names=['Unc 0','Dyn 0','Unc 0.05','Dyn 0.05']
ext_keys=['needle_0.1','needle_0.3','needle_0.5','needle_1','needle_3.5','needle_5','with_impurity','without_impurity']
ext_labels=dict(zip(ext_keys,['0.1%','0.3%','0.5%','1%','3.5%','5%','With impurity','Without impurity']))
ext_real,ext_dec,ext_gen=[read(E+k+'.csv') for k in ['real','vae','synthetic']]
ext_cache=np.load(os.environ.get('VAE_CACHE','/tmp/ocd_vae_f_verified.npy'),mmap_mode='r')
assert (len(ext_real),len(ext_dec),len(ext_gen),len(ext_cache))==(3335,800,3179,800)
assert data('External counts').missing.sum()==0 and data('External counts').exhausted.sum()==21
assert data('External VAE check').filter(like='_difference').abs().max().max()<1e-10
ext_examples=[];ext_panels={}
for k in ext_keys:
 a=ext_dec[ext_dec.key==k].sort_values(['series','frame','path'])
 assert len(a)==100
 chosen=a.iloc[49]
 gen=ext_gen[ext_gen.key==k]
 shared=sorted(set.intersection(set(range(42,142)),*(set(gen[gen.arm==arm].seed) for arm in ext_arms)))
 paired=data('External cohorts').query("key==@k and view=='paired'")
 assert len(paired)==4 and paired.n.eq(len(shared)).all()
 selected=shared[0]
 real_row=ext_real[ext_real.path==chosen.path].iloc[0]
 cases=[('real',real_row),('vae',chosen)]+[(arm,gen[(gen.arm==arm)&(gen.seed==selected)].iloc[0]) for arm in ext_arms]
 ext_panels[k]=[]
 for arm,r in cases:
  im=Image.fromarray(ext_cache[r.name]).convert('L') if arm=='vae' else prepare(r.path).convert('L')
  assert hashlib.sha256(im.tobytes()).hexdigest()==r.gray_sha256
  ext_panels[k].append(im)
  ext_examples.append(dict(key=k,arm=arm,path=r.path,gray_sha256=r.gray_sha256,
      frame=chosen.frame if arm in ('real','vae') else '?',generation_seed=selected if arm in ext_arms else '?',
      shared_seeds=len(shared),cache_index=chosen.name if arm=='vae' else '?'))
save(pd.DataFrame(ext_examples),'external_examples')
checks=data('Benchmark folds').query("model == 'RF'").copy()
checks['fold']+=1
checks=checks.rename(columns={'scheme':'split'})
keys=['dataset','split','fold']
metrics_rf=['accuracy','macro_f1','mae','r2']
np.testing.assert_allclose(checks.sort_values(keys)[metrics_rf],
 data('RF folds').query('spec == 71').sort_values(keys)[metrics_rf],atol=1e-10)
for sheet_name,n in [('Benchmark folds',60),('Ablation folds',160),('Importance folds',710),('RF paired folds',40)]:
 frame=data(sheet_name)
 assert len(frame)==n and not frame.isna().any().any() and np.isfinite(frame.select_dtypes('number')).all().all()
effects=data('Effects');valid=data('Targets')
syn=read(R+'synthetic_features.csv')
syn['matched']=~syn.slot.ne(syn.seed).groupby([syn[k] for k in ['ds','key','training_seed','slot']]).transform('any')
assert len(syn)==10800 and syn.matched.sum()==10796
save(syn[['ds','key','label','arm','training_seed','slot','seed','matched','pred63','est63','pred71','est71']],'transfer')
matched=syn[syn.matched]
orig=data('RF reference')
co=data('Cohorts');co=co[co.view=='matched']
order=lambda k:(float(k.split('_')[0]),k)
real={ds:read(S+'results/'+ds+'_real.csv') for ds in ('ds1','ds2')}
terms=json.loads(Path(R+'ds1_F.json').read_text())['1_type_1']
trained={('mean_log_fft_magnitude' if k=='fft_energy' else k):k for k in terms}
groups=dict(zip(['Morphology','Topology','Intensity','Color','Gabor','Other texture'],families))
schema=pd.DataFrame([dict(order=i+1,descriptor=f,family=next((g for g,l in groups.items() if f in l),'Gabor means'),reduced63=f in red,training_key=trained.get(f,'outside F'),common46=f in common) for i,f in enumerate(all71)])
assert len(schema)==71 and schema.common46.sum()==46 and len(trained)==16
save(schema,'schema')
panels=[]
def pick(ds,key,ts):
 a=real[ds];a=a[a.key==key].sort_values('capture_num')
 ex=a.iloc[(len(a)-1)//2]
 b=syn[(syn.ds==ds)&(syn.key==key)&(syn.training_seed==ts)&(syn.slot==42)]
 assert len(b)==2 and b.seed.eq(42).all()
 paths=[ex.path]+[b.loc[b.arm==k,'path'].item() for k in ['unconstrained','F']]
 panels.append(dict(dataset=ds,cohort=key,training_seed=ts,generation_seed=42,capture=int(ex.capture_num),real=paths[0],control=paths[1],F=paths[2]))
 return paths
sets=[]
for ds,typ in [('ds1','0'),('ds1','1'),('ds2','')]:
 sets.append([(k,pick(ds,k,42)) for k in sorted(real[ds].key.unique(),key=order) if k.endswith(typ)])
repeat=[(ts,pick('ds2','12.5',ts)) for ts in [123,456]]
save(pd.DataFrame(panels),'examples')
def metrics(x,y):
 line=np.polyfit(x,y,1)
 return line[0],line[1],np.mean(abs(x-y)),1-np.sum((x-y)**2)/np.sum((x-x.mean())**2)
def getplots():
 for ds in real:
  a=orig[(orig.dataset==ds)&(orig.split=='blocked')&(orig.spec==63)]
  yield ds,'Real OOF',a.label.values,a.predicted.values,a.estimate.values
  for arm in ['unconstrained','F']:
   b=matched[(matched.ds==ds)&(matched.arm==arm)]
   yield ds,arm,b.label.values,b.pred63.values,b.est63.values
save(pd.DataFrame([[d,k,len(x),np.mean(x==p),*metrics(x,y)] for d,k,x,p,y in getplots()],columns=['dataset','population','n','accuracy','slope','intercept','MAE','R2']),'pooled_rf')
sheets['Pooled RF']=T+'pooled_rf.csv'
sources=set(sheets.values())|set(supp)|{r[2] for r in steps}|{R+'synthetic_features.csv',S+'comparison/values.csv',S+'selection/soft.csv',S+'selection/images.csv',R+'verified.json',R+'summary.csv',R+'paired_mean_sd.csv',R+'cohort_mean_sd.csv',P+'results_BCDEFG/cohorts.csv',P+'results_BCDEFG/descriptors.csv','final_metrics.py'}
for ds in real:sources.update([R+ds+'_F.json',S+'results/'+ds+'_real.csv',P+ds+'_F.json'])
sources.update(p.as_posix() for p in Path(R).glob('*/images/generation_log.csv'))
sources.add(P+'images/generation_log.csv')
sources.update(['benchmark_folds.csv','features_ds1_naoh_512.csv','features_ds2_water_512.csv'])
sources.update(p.as_posix() for p in Path(K).glob('*.csv'))
sources.update([K+'README.md','external_phase2/config_external.py'])
sources.update(p.as_posix() for p in Path(E).rglob('*') if p.suffix in {'.csv','.py','.md','.html','.json'})
index=[]
for path in sorted(sources):
 b=Path(path).read_bytes()
 nr=sum(1 for _ in csv.reader(io.StringIO(b.decode('utf-8-sig'))))-1 if path.endswith('.csv') else ''
 index.append([next((name for name,k in sheets.items() if k==path),'Reference'),path,nr,len(b),hashlib.sha256(b).hexdigest(),'Included'])
with (O/'Source_index.csv').open('w',newline='',encoding='utf-8-sig') as f:
 csv.writer(f).writerows([['Collection','Path','Records','Bytes','SHA256','Archive'],*index])
book=xlsxwriter.Workbook(O/'Review.xlsx',{'strings_to_urls':False,'strings_to_formulas':False})
head=book.add_format(dict(bg_color='#163A4A',font_color='white',bold=True,valign='vcenter'))
norm=book.add_format(dict(valign='vcenter',text_wrap=True))
num=book.add_format(dict(num_format='0.00000'))
url=book.add_format(dict(font_color='#185C83',underline=True,valign='vcenter',text_wrap=True))
entry=book.add_format(dict(bg_color='#FFF3CA',text_wrap=True,valign='vcenter'))
toc=book.add_worksheet('Contents')
toc.set_column(0,0,25);toc.set_column(1,1,95)
toc.write_row(0,0,['F replication','Review sequence and source tables   /   '+H[:12]],head)
toc.set_row(0,26);toc.freeze_panes(1,0)
def sheet(name,fields,rows,widths=None,flags=False):
 sh=book.add_worksheet(name)
 sh.freeze_panes(1,2 if len(fields)>5 else 1);sh.set_row(0,26);sh.write_row(0,0,fields,head)
 sh.autofilter(0,0,len(rows),len(fields)-1)
 for j,f in enumerate(fields):
  w=widths[j] if widths else min(64,max(15,len(str(f))+3,max([len(str(row[j]))+2 for row in rows[:200] if isinstance(row[j],str)]+[0])))
  sh.set_column(j,j,w)
 for i,row in enumerate(rows,1):
  if flags:sh.set_row(i,75)
  for j,item in enumerate(row):
   if flags and j==2:sh.write_url(i,j,link(item) if link(item).startswith('https:') else 'external:'+link(item),url,item)
   elif flags and j>=4:sh.write_blank(i,j,None,entry)
   else:sh.write(i,j,item,num if isinstance(item,float) else (norm if flags else None))
 if flags:sh.data_validation(1,5,len(rows),5,{'validate':'list','source':['Open','In review','Question','Verified','Revisit']})
 sh.set_zoom(90)
 return sh
sheet('Code review',['ID','Section','Source','Check','Reviewer','Status','Evidence or question','Resolution'],[row+['']*4 for row in steps],[7,16,43,67,18,17,42,42],True)
sheet('Source index',['Group','Path','Records','Bytes','SHA256','Archive'],index,[22,83,13,14,70,14])
for name,path in sheets.items():
 t=read(path)
 sheet(name,t.columns.tolist(),t.where(t.notna(),'').values.tolist())
for i,(name,info) in enumerate([('Code review','Assign reviewers and enter evidence in yellow cells. Status choices are optional.'),('Source index','Files bundled with the full archive. Compact packet uses study links.')]+list(sheets.items()),1):
 toc.write_url(i,0,"internal:'"+name+"'!A1",url,name);toc.write(i,1,info,norm);toc.set_row(i,24)
book.close()
print('Review workbook built',flush=True)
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
 c.bookmarkPage('p'+str(len(pages)));c.addOutlineEntry(title,'p'+str(len(pages)))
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
  label=(n+'   /   ' if n in sheets else '')+p
  txt(L,y,label,8.5,'Helvetica',blue)
  if not p.startswith(('coauthor_review/',B,K)) and p not in local_scripts:c.linkURL(base+p,(L,y-2,W-L,y+9),relative=0)
  y-=13
 y-=3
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

def metric(key,ds='combined',scope='full'):
 return effects[(effects.metric==key)&(effects.ds==ds)&(effects.scope==scope)].iloc[0]
def pair(key,label,ds='combined',scope='full',factor=1):
 a=metric(key,ds,scope)
 return [label,*[f'{a[v]*factor:.4f} ± {a[v+"_sd"]*factor:.4f}' for v in ['control','F']],f'{factor*a.delta:+.5f}']
def summary(keys,ds='combined',scope='full'):
 tab('Measure|Control ± SD|Model F ± SD|F minus control',[pair(k,n,ds,scope) for k,n in keys],21,10.5)
def signoff(q):
 global y
 h('For independent review')
 para(q)
 y-=8;rule(y);y-=22;rule(y);y-=15
main=[('W_family','Family W*'),('W63','Reduced W*'),('MAZ71','MAZ, 71'),('supervised16','Supervised W*, 16'),('unused47','Outside F, 47'),('W46_balanced','Common balanced, 46'),('area_sd','Area SD ratio'),('diversity','Diversity ratio')]
page('Author review   /   01','Riboflavin crystallization microscopy','Measurement definitions and three-seed replication. This working copy presents the paired data for independent interpretation by the authors.')
h('What the comparison measures')
para('Both arms use one adapter per cohort and training seed. The control uses standard diffusion training. Model F adds an auxiliary loss on 16 image measurements. Both arms are scored with the same corrected reference measurements.')
summary([main[i] for i in [0,3,4,7]])
note('Equal weighting across 18 cohorts. SD is the sample SD of the three training-seed means. Smaller W* indicates closer distributions. A diversity ratio of one matches the real spread.')
h('Reading order')
tab('Pages|Review question|Workbook',[v.split('|') for v in ['2–4|Measurement definitions and validation|Schema, Targets','5–6|Training and paired analysis|Training checks, Paired seeds','7–10|Datasets, seeds, cohorts and uncertainty|Effects, Cohorts','11–13|RF reference and transfer|RF folds, Pooled RF','14–20|Microscopy and seed sensitivity|Examples','21–22|Selection and author decisions|Pilot, Code review','23–26|Corrected real-image benchmarks|Benchmark, Ablation, Importance','27–28|Buffered CV, real references, copying and VAE|Buffer, Real floor, F neighbors, VAE','29?33|OpenCrystalData controls, models and images|External arms, cohorts and examples']],20,10,3)
h('What to record')
para('Use the workbook to assign reviewers and record the source row, check performed and any objections. The guide lists the functions to inspect. The earlier Dynamic V2 report remains available as a separate historical record.')
src('Effects',S+'FINAL_METHODS.md')
page('Measurements','From microscope field to descriptor','DS1 comprises 3,108 NaOH-diluted fields across 12 submorphology cohorts. DS2 comprises 5,154 water-diluted fields across six concentration cohorts. The percentages are nominal dilution labels.')
h('Counts from the frozen cohort manifests')
rows=[]
for val in [1,6.25,12.5,25,50,100]:
 n=[(real['ds1'].key==f'{val}_type_{j}').sum() for j in [0,1]]
 rows.append([str(val)+'%',*n,sum(n),(real['ds2'].label==val).sum()])
tab('Concentration|DS1 type 0|DS1 type 1|DS1 total|DS2 total',rows+[['All',*[sum(r[i] for r in rows) for i in range(1,5)]]],19,10.5)
h('Sampling and image scale')
para('The 1024 × 768 RGB fields were center-cropped to a 768-pixel square and bicubically resized to 512 × 512. Synthetic images were measured at their native 512 × 512 resolution. The foreground uses grayscale values below 100 and dark cores use values below 50. Both masks use eight-connectivity.')
para('A field is one microscope capture. Consecutive captures may come from different locations on the same crystal. Slide and crystal independence cannot be inferred from filename order. Physical length conversion awaits verified calibration.')
h('How the measurement sets overlap')
tab('Set|Count|Definition',[['Full','71','Every scored descriptor, including eight Gabor response means'],['Reduced','63','Full set after removing those eight means'],['Supervised','16','Hard counterparts of the terms in Model F'],['Outside F','47','Reduced set minus the 16 supervised terms'],['Common','46','Also excludes orientation coherence, used in pilot D']],19,10,3)
note('Terms can be correlated. Outside the loss does not imply independence. The workbook lists each descriptor and its membership.')
src('Schema','cohorts_ds1.csv','cohorts_ds2.csv')
page('Measurements','The 16 training quantities','Reference measurements use fixed segmentation. Training requires gradients through decoded images. The soft foreground m and core c use sigmoid((threshold - g)/2) with thresholds 99.5 and 49.5 and continuous grayscale g.')
tab('Quantity|Operational definition in training',[
['Area fraction','Mean of m over the whole image.'],
['Edge density','Suppressed Canny magnitude, smooth 50/150 gates and eight linking steps.'],
['Foreground mean','Grayscale mean with weights m divided by total soft mass.'],
['Foreground SD','Population SD about that weighted mean.'],
['Skewness','Third weighted central moment divided by SD cubed.'],
['Excess kurtosis','Fourth weighted central moment divided by SD to the fourth, minus three.'],
['Mean depth','Mean foreground distance proxy, weighted by m.'],
['Mean local SD','Mean of 15 × 15 population SDs with symmetric borders.'],
['Spread of local SD','Population SD across that same local SD map.'],
['Box-counting slope','Negative log–log slope from block maxima at sides 2, 4, 8, 16 and 32.'],
['Mean log FFT magnitude','Mean log(1 + magnitude) of the unnormalized FFT including DC.'],
['Eccentricity','Mean equivalent-ellipse eccentricity over fixed dark-core components.'],
['Skeleton mass','Sum of the MONAI soft skeleton after 32 iterations.'],
['Maximum depth','Maximum of the foreground distance proxy.'],
['Lab b*','Soft foreground mean of the CIELAB yellow–blue coordinate.'],
['Lacunarity','Mean box mass moment ratio E[M²]/E[M]² over sides 8, 16 and 32.']],20,10,2)
h('Interpretation and exceptions')
para('Both depth terms use the soft mask plus 72 alternating cross and square erosions. The reference is Euclidean distance to background in pixels. These quantities do not estimate a physical diameter.')
para('The eccentricity calculation uses double-precision covariance eigenvalues. Gradients pass through pixel weights with membership fixed. The compatibility key fft_energy denotes mean log magnitude. Spectral power is evaluated separately.')
note('The final methods guide records the validity gates, numerical safeguards, sources and parameter choices. Inspect original citations before using a descriptor name in the manuscript.')
src(S+'FINAL_METHODS.md',S+'pilot/objective_v3.py')
page('Measurement validation','Agreement with reference measurements','Each rank correlation compares the soft and conventional measurements on the same eligible real fields within one cohort. The table summarizes 18 cohorts. Standardized differences use separate within-cohort means and sample SDs for each implementation.')
rows=[]
for f in terms:
 v=valid[valid.feature==f]
 label={'fft_energy':'Mean log FFT magnitude','mean_thickness':'Mean depth','max_thickness':'Maximum depth','lab_b_mean':'Lab b*','skeleton_length':'Skeleton mass'}.get(f,f.replace('_',' ').capitalize())
 rows.append([label,f'{v.valid.sum():,}',f'{v.rho.median():.5f}',f'{v.rho.min():.5f}',f'{v.mean_abs_z_difference.median():.4f}'])
tab('Measurement|Valid fields|Median rho|Lowest rho|Median abs. z gap',rows,19.5,10.4)
h('Boundary cases')
para('Eccentricity excludes 245 fields without a usable component of nonzero extent. Other measurements retain all 8,262 fields. At low foreground mass or variance the training calculation masks particular terms. The Targets sheet shows the denominators and input columns.')
para('In the scored set, adjacent junction pixels form one projected junction. Ten test crosses produced one merged junction each, although each had five junction pixels. Ten bars had zero junctions. A projected crossing cannot establish a physical branch.')
note('Agreement on calibration fields cannot prove the correctness of a gradient or the fidelity of generated images. Review the lowest-agreement cohorts, especially edges and skeletons.')
src('Targets','Junction checks',S+'replicate_f/audit_tables.py')
page('Training','Matched training and generation','The selected descriptor-regularized protocol is designated F throughout this packet. The control uses no auxiliary term. Selection used six cohorts at training seed 42. The remaining twelve were outside that pilot.')
tab('Design element|Both arms',[
['Base and adapter','Stable Diffusion 1.5, LoRA rank 64, one adapter per cohort and seed'],
['Schedule','1,500 updates, constant learning rate 0.00005, batch size one'],
['Inputs','512 × 512, eight rotation/reflection transforms, noise offset 0.05'],
['Training seeds','42, 123 and 456, paired across arms'],
['Synthesis','30 denoising steps, guidance 7.5, generation slots 42 through 141'],
['Coverage','18 cohorts × 3 seeds × 100 images = 5,400 images per arm']],22,10.5,2)
h('Auxiliary objective in F')
para('Below timestep 200, decode a one-step clean latent estimate. For each valid descriptor, standardize against the real cohort mean and sample SD of that same differentiable implementation. Deviations within one SD give zero penalty. For larger deviations, square the excess beyond one SD.')
para('For squared excess q above 16, use 16 + sqrt(q - 16 + 0.000001). Average the terms that pass the validity gates. Target 5% of denoising loss with a detached multiplier capped at 0.01. Limit the resulting LoRA gradient norm to 10% of the denoising gradient norm before global clipping.')
h('Run accounting')
checks=data('Training checks')
tab('Record|Count or value',[[a,b] for a,b in [('Control adapters reused','54'),('Pilot F adapters reused / new F adapters','6 / 48'),('Total F updates','81,000'),('Updates with nonzero auxiliary gradient',f'{checks.active.sum():,}'),('Updates reaching the gradient ceiling',f'{checks.capped.sum():,}'),('Highest recorded gradient ratio',f'{checks.max_ratio.max():.6f}')]],18,10)
note('Counts come from archived logs. The 54 adapters within an arm span different concentrations and morphologies. They are not 54 replicate estimates of the same intervention.')
src('Training checks','Controls')
page('Analysis','Pairing, endpoints and denominators','All generated fields were retained in the all-images view. The primary matched view excludes both sides of a slot when either arm used a retry seed. This maintains a comparison on the originally requested generation seeds.')
h('Generation slots requiring review')
bad=syn[~syn.matched]
tab('DS|Cohort|Training seed|Slot|Control seed|F seed',[[d,k,t,i,int(v.loc[v.arm=='unconstrained','seed'].item()),int(v.loc[v.arm=='F','seed'].item())] for (d,k,t,i),v in bad.groupby(['ds','key','training_seed','slot'])],21,10.5,2)
para('Two of 5,400 slots were excluded, leaving 5,398 images per arm. One slot used the same replacement seed in both arms. The other used a replacement only in F. The workbook retains all rows and a matched flag.')
h('How to read the estimates')
for title,t in [('W*','The one-dimensional Wasserstein distance compares two descriptor distributions. Divide by the sample SD of that descriptor in the real cohort. Zero indicates matching empirical distributions.'),('Family W*','First average within morphology (13), topology (5), crystal intensity (4), color (1), Gabor texture (32) and other texture (8). Then give each family equal weight. The single color measurement receives one sixth of the total.'),('MAZ','Mean absolute difference of synthetic and real descriptor means in real SD units. This is insensitive to many differences in distribution shape.'),('Spread','Area SD ratio divides synthetic area-fraction SD by real SD. Diversity divides median synthetic pairwise distance by the corresponding real median, using 63 real-SD-scaled descriptors. One is the target for both.'),('Aggregation','Each cohort contributes equally within a training seed. DS1 accounts for 12 of the 18 cohorts. Average the three seed means and show their sample SD. Compare arms using paired differences, preserving seed and cohort.')]:
 para(title+'   /   '+t)
note('The same real fields supplied the training and reference distributions. Evaluation concerns similarity to this acquisition population. It cannot establish performance on independent experiments.')
src(S+'replicate_f/score.py',S+'replicate_f/analysis.py')
page('Replication','Paired results across 18 cohorts','Each row reports the three-seed mean ± sample SD. The final column uses unrounded values. For W* and MAZ, a negative difference favors Model F. For both spread measures, the reference value is one.')
summary(main)
h('How much changes with the training seed?')
seed=data('Training seeds');seed=seed[(seed.view=='matched')&(seed.ds=='combined')&(seed.subset=='full')]
tab('Training seed|Arm|Family W*|Common 46¹|Diversity|RF-63 (%)',[[z.training_seed,z.arm,f'{z.W_family:.4f}',f'{z.W46_balanced:.4f}',f'{z.diversity:.4f}',f'{100*z.rf63:.2f}'] for z in seed.sort_values(['training_seed','arm'],ascending=[True,False]).itertuples()],19,10.5,2)
note('¹ Common 46 here and in the headline tables averages the four represented families equally. W46 in the workbook uses equal weight per descriptor.')
h('Selection versus replication coverage')
tab('Cohorts|Control W*|F W*|Paired change|Outside F change',[[n,f'{r.control:.4f}',f'{r.F:.4f}',f'{r.delta:+.5f}',f'{metric("unused47",scope=k).delta:+.5f}'] for k,n in [('pilot','Six pilot'),('remaining','Twelve remaining')] for r in [metric('W_family',scope=k)]],21,10.5)
note('The six pilot cohorts include the seed used to select F. The remaining cohorts share the same datasets and acquisition conditions.')
src('Effects','Training seeds')
page('Replication','Dataset and descriptor-family comparisons','DS1 and DS2 have different dilution conditions, cohort structures and numbers of fields. Apparent differences between datasets cannot be attributed to dilution alone.')
for ds in ['ds1','ds2']:
 h(ds.upper()+'   /   '+('NaOH dilution, 12 cohorts' if ds=='ds1' else 'Water dilution, 6 cohorts'))
 summary([main[i] for i in [0,3,4,6,7]],ds)
h('Within-family W* across all 18 cohorts')
summary(list(zip(['morphology','topology','intensity','color','gabor','other_texture','no_color'],['Morphology','Skeleton and topology','Crystal intensity','Color (Lab b*)','Gabor texture','Other texture','Five families without color'])))
src('Effects')
page('Replication','All 18 cohort comparisons','Three-seed means. For each row the center line on the chart represents zero change in family W*. Bars to the left indicate lower error in F. Each type is a separate morphology cohort. Asterisks mark selection cohorts.')
def pretty(k):return k.replace('_type_',' T')+''
for ds in ['ds1','ds2']:
 h(ds.upper()+'    /    '+('NaOH' if ds=='ds1' else 'DI water'))
 x0=475
 for x,label in [(L,'Cohort'),(143,'Control'),(195,'F'),(248,'Change'),(305,'Area SD¹'),(360,'Diversity¹'),(440,'F minus control')]:txt(x,y,label,9,'Helvetica-Bold',blue)
 y-=7;rule(y);y-=13
 for k in sorted(co[co.ds==ds].key.unique(),key=order):
  a=co[(co.ds==ds)&(co.key==k)]
  row=a.groupby('arm').mean(numeric_only=True)
  f=row.loc['F'];u=row.loc['unconstrained'];diff=f.W_family-u.W_family
  txt(L,y,pretty(k)+(' *' if a.iloc[0].subset=='pilot' else ''),10.5)
  for x,n in zip([169,211,276,336,393],[u.W_family,f.W_family,diff,f.area_sd,f.diversity]):
   txt(x,y,f'{n:+.4f}' if x==276 else f'{n:.4f}',10,'Times-Roman',ink,'right')
  c.setFillColor(HexColor(blue if diff<0 else '#AA582D'));c.rect(min(x0,x0+diff*1570),y-1,max(.6,abs(diff)*1570),7,fill=1,stroke=0)
  c.setLineWidth(.6);c.setStrokeColor(HexColor(gray));c.line(x0,y-6,x0,y+13)
  y-=20
note('¹ Model F values. The workbook contains each seed and both arms. Lower family error and greater diversity can favor different arms for the same cohort.')
src('Cohorts','Cohort deltas')
page('Sensitivity','Sensitivity to weighting and concentration','Paired deltas are F minus control. The empirical 2.5th and 97.5th percentiles come from all 46,656 ordered resamples of the six nominal concentration levels with replacement, after averaging the three training seeds.')
sens=data('Sensitivity').set_index('metric')
items=main+[('no_color','Five families without color'),('color','Color'),('intensity','Intensity'),('topology','Topology'),('rf63','RF-63 fraction'),('mae63','RF-63 MAE')]
tab('Measure|Change|2.5th|97.5th|F lower / 18',[[label,*[f'{v[col]:+.5f}' for col in ['delta','low','high']],int(v.lower_cohorts)] for k,label in items for v in [sens.loc[k]]],21,10)
h('What varies in this check?')
para('A resampled concentration carries both DS1 subtypes and the DS2 cohort together. The intervals describe sensitivity to concentration composition. They do not quantify uncertainty across new crystallization experiments or estimate between-laboratory reproducibility.')
para('The lower-count column describes direction only. Lower RF accuracy is unfavorable. A lower diversity ratio can either improve or worsen agreement, depending on proximity to one. The workbook also reports absolute log-ratio errors.')
signoff('Which conclusions remain reasonable after excluding color, examining the 47 descriptors outside F and separating the twelve cohorts outside the pilot?')
src('Sensitivity','Paired seeds')
page('Prediction','Real-field reference and synthetic transfer','The real-image results on this page were recomputed for this review with the corrected schema. Five-fold RF benchmarks use training-only six-SD row filtering and scaling, 300 trees and random state 42. MAE uses percentage points.')
h('Real fields   /   mean ± SD across five test folds')
folds=data('RF folds')
tab('Dataset|Split|Inputs|Accuracy (%)|Macro-F1|MAE|R²',[[ds.upper(),split,str(n),*[f'{g[k].mean()*fac:.{j}f} ± {g[k].std()*fac:.{j}f}' for k,fac,j in [('accuracy',100,1),('macro_f1',1,3),('mae',1,2),('r2',1,3)]]] for (ds,split,n),g in folds.groupby(['dataset','split','spec'])],21,10,2)
note('Blocked folds hold out contiguous capture-number blocks within each concentration. Both designs can include fields from the same crystal on both sides of a split.')
h('Synthetic transfer   /   mean ± SD across three training seeds')
para('For each dataset the classifier and regressor were fitted to the real fields and evaluated on synthetic fields using the generating cohort label. The secondary task measures whether these real-trained predictors recover the prompt concentration.')
tab('Dataset|Arm|RF-63 accuracy (%)|RF-71 accuracy (%)|MAE-63|MAE-71',[[ds.upper(),n,*[f'{v[arm]*fac:.{j}f} ± {v[arm+"_sd"]*fac:.{j}f}' for k,fac,j in [('rf63',100,1),('rf71',100,1),('mae63',1,2),('mae71',1,2)] for v in [metric(k,ds)]]] for ds in real for arm,n in [('control','Control'),('F','F')]],23,10,2)
note('Fold SD and seed SD describe different sources of variation. The next two pages use pooled fields, so the values can differ slightly from equal-cohort or equal-fold averages.')
src('RF folds','RF reference','RF transfer','Pooled RF')
for ds in real:
 page('Prediction',ds.upper()+'   /   confusion and regression','RF-63. Matrix entries are counts. Rows give nominal concentrations and columns give predicted classes. Regression plots use nominal concentration on x and predicted concentration on y, both in percent.')
 for d,k,x,p,z in getplots():
  if ds!=d:continue
  h({'Real OOF':'Real fields, capture-blocked out-of-fold','F':'Model F','unconstrained':'Unconstrained control'}[k]+f'    /    n = {len(x):,}')
  levels=[1,6.25,12.5,25,50,100]
  mat=np.array([[np.sum((x==i)&(p==j)) for j in levels] for i in levels])
  assert mat.sum()==len(x)
  for j,v in enumerate(levels):
   txt(96+j*35,y,str(v),9,'Helvetica',blue,'mid')
   txt(72,y-16-j*16,str(v),9,'Helvetica',blue,'right')
   for i in range(6):
    a1=mat[j,i]/mat[j].sum()
    c.setFillColorRGB(1-.84*a1,1-.65*a1,1-.55*a1)
    c.rect(79+i*35,y-20-j*16,34,15,fill=1,stroke=0)
    txt(96+i*35,y-16-j*16,mat[j,i],9,'Helvetica',ink if a1<.60 else '#FFFFFF','mid')
  txt(79,y-119,f'Correctly classified   {100*np.mean(x==p):.2f}%',9,'Helvetica')
  slope,intercept,mae,r2=metrics(x,z)
  xx=348;yy=y-96;w=191
  for tick in [0,50,100]:
   c.setStrokeColor(HexColor('#CCD5D9'));c.setLineWidth(.35)
   c.line(xx,yy+tick*.99,xx+w,yy+tick*.99)
   txt(xx-6,yy+tick*.99-3,tick,8,'Helvetica',gray,'right')
   txt(xx+w*tick/100,yy-10,tick,8,'Helvetica',gray,'mid')
  for val in levels:
   q1,med,q3=np.percentile(z[x==val],[25,50,75])
   u=xx+w*val/100
   c.setStrokeColor(HexColor(blue));c.setLineWidth(2);c.line(u,yy+q1*.99,u,yy+q3*.99)
   c.setFillColor(HexColor(blue));c.circle(u,yy+med*.99,2.5,stroke=0,fill=1)
  c.setLineWidth(.7);c.setDash(3,3);c.setStrokeColor(HexColor(gray));c.line(xx,yy,xx+w,yy+99);c.setDash()
  c.setStrokeColor(HexColor('#A34D27'));c.setLineWidth(1.25);c.line(xx,yy+.99*intercept,xx+w,yy+.99*(100*slope+intercept))
  txt(321,y-119,f'Fit   y = {slope:.3f}x + {intercept:.2f}     RF R² = {r2:.3f}    MAE = {mae:.2f}',9,'Helvetica')
  y-=139
 note('Shading shows within-row proportions. Blue dots and bars give medians and interquartile ranges. The orange line is an ordinary least squares fit to all predictions. The dashed line is identity. R² and MAE evaluate the RF predictions directly.')
 src('Pooled RF')
def showimage(path,x,top,size):
 im=prepare(path)
 c.drawImage(ImageReader(im),x,top-size,width=size,height=size)
for block,items in enumerate(sets):
 for part in [0,3]:
  ds='ds1' if block<2 else 'ds2'
  title=['DS1   /   type 0','DS1   /   type 1','DS2   /   water dilution'][block]
  page('Image review',title+'    ·    '+('1 to 12.5%' if not part else '25 to 100%'),'The real field is the lower middle capture in cohort order. Both generated examples use training seed 42 and generation seed 42. No nearest-neighbor or quality screening was used to choose examples for this page.')
  for i,title in enumerate(['Real field','Unconstrained','Model F']):txt(L+178*i+82,y-3,title,11,'Helvetica-Bold',blue,'mid')
  y-=20
  for key,paths in items[part:part+3]:
   txt(L,y,f'{key.split("_")[0]}%    /    real {Path(paths[0]).stem}',10,'Times-Bold')
   for j,path in enumerate(paths):showimage(path,L+178*j,y-5,162)
   y-=183
  note('Same 512-pixel field preparation throughout. Pixel dimensions alone do not establish physical scale. See Examples for source paths.')
page('Image review','DS2 12.5%   /   training-seed sensitivity','The generation seed stays at 42. Each row uses a different trained adapter pair. The same real field is shown for orientation. Numerical estimates below use all matched generation slots in each training run.')
for j,label in enumerate(['Real reference','Unconstrained','Model F']):txt(L+j*178+80,y,label,10,'Helvetica-Bold',blue,'mid')
y-=16
for ts,paths in [(42,sets[2][2][1]),*repeat]:
 txt(L,y,'Training seed '+str(ts),10,'Times-Bold')
 for j,path in enumerate(paths):showimage(path,L+j*178+18,y-4,125)
 y-=143
z=co[(co.ds=='ds2')&(co.key=='12.5')]
tab('Training seed|Control W*|F W*|F accuracy (%)|Area (%)¹|Largest share (%)¹',[[ts,f'{t[t.arm=="unconstrained"].W_family.item():.3f}',f'{t[t.arm=="F"].W_family.item():.3f}',f'{100*t[t.arm=="F"].rf63.item():.1f}',f'{100*b.area_fraction.median():.1f}',f'{100*b.lcc_fraction.median():.1f}'] for ts,t in z.groupby('training_seed') for b in [matched[(matched.ds=='ds2')&(matched.key=='12.5')&(matched.training_seed==ts)&(matched.arm=='F')]]],18,10)
note('¹ Model F medians. Largest share is the fraction of foreground in the largest connected component. Accuracy uses RF-63. W* is family-balanced.')
page('Selection record','Pilot arms and the selection boundary','Six cohorts, one training seed and 100 generations per cohort per arm. These estimates include the data used to select F. They are shown for disclosure and should not be pooled a second time with the replication.')
tab('Arm|Terms|Change from the comparison arm',[[a,b,t] for a,b,t in [('B',14,'Corrected edge linking and float64 component covariance'),('C',15,'B plus foreground Lab b*'),('D',16,'C plus gradient-limited orientation coherence'),('E',15,'C with spectral entropy replacing mean log FFT magnitude'),('F',16,'C plus lacunarity'),('G',15,'C with spectral centroid replacing mean log FFT magnitude')]],21,10,1)
h('Pilot averages')
t=data('Pilot');t=t[(t.ds=='combined')&(t.view=='matched')]
tab('Arm|Family W*|Flat W46|MAZ-71|Diversity|RF-63 (%)|RF-71 (%)',[[v.arm,*[f'{v[k]:.4f}' for k in ['W_family','W46','MAZ71','diversity']],f'{v.rf63*100:.2f}',f'{v.rf71*100:.2f}'] for _,v in t.iterrows()],20,10)
para('F had the lowest pilot family W*. C had the lowest MAZ-71. The unconstrained control had the lowest flat W46. Model choice used the pilot results, so review performance separately for cohorts outside the pilot.')
h('How to use historical evidence')
para('The earlier packet includes external microscopy, illumination, reconstruction and exploratory ablations. It used different feature definitions. Review these as historical evidence before retaining any in a comparison with F.')
txt(L,y,'Open the previous packet at its frozen revision',10,'Helvetica',blue);c.linkURL(OLD,(L,y-2,W-L,y+10));y-=20
src('Pilot',S+'selection/summary.md')
page('Author decisions','Questions for independent review','Use the yellow cells in the workbook to assign an owner, record supporting evidence and resolve each question. The prompts below identify decisions requiring scientific judgment.')
for title,question in [
 ('Laboratory records','Which identifiers establish independence of fields, crystals, slides and preparation batches? Which calibration records support physical units?'),
 ('Measurement validity','Are the soft approximations adequate for the stated quantities? Which operational labels need qualification, especially distance, skeleton mass and projected junctions?'),
 ('Comparative evidence','How do the 16 supervised and 47 remaining measurements differ across DS1 and DS2? Which comparisons depend on giving Lab b* one sixth of the family weight?'),
 ('Reproducibility','Which differences are stable across the three paired seeds and the twelve cohorts outside the pilot? Do the values support a claim about diversity or only about selected descriptors?'),
 ('Scope of reporting','Which controls and prior investigations belong in the main text or supplement? Are there limitations in the image selection, data access or methods that require disclosure?')]:
 h(title);para(question);y-=9;rule(y);y-=17;rule(y);y-=12
note('The compact packet contains the review tables and code checklist. Source_index.csv identifies inputs in the full offline archive. The audit checks tabular consistency and cannot verify the acquisition records or replace human review.')
page('Real-image supplement','Do the corrections change RF performance?',
     'The same 8,262 fields enter both versions with identical fold assignments. Each cell shows the old and corrected five-fold means, in that order. The 63-column specification omits the eight Gabor response means. Both specifications retain color.')
cmp=data('RF comparison')
for ds in ['ds1','ds2']:
 h(ds.upper()+'    /    old to corrected')
 rows=[]
 for r in cmp[cmp.dataset==ds].itertuples():
  values=[]
  for m,k,d in [('accuracy',100,2),('macro_f1',1,4),('mae',1,3),('r2',1,4)]:
   values.append('  to  '.join(f'{getattr(r,m+"_"+v+"_mean")*k:.{d}f}' for v in ['old','corrected']))
  rows.append([r.spec,r.split,*values])
 tab('RF|Split|Accuracy (%)|Macro-F1|MAE|R²',rows,21,10,2)
h('Magnitude of the change')
para('Across the eight comparisons, mean accuracy changes by at most 0.13 percentage points when rounded to two decimals. For blocked RF-71, MAE rises by 0.127 percentage points in DS1 and falls by 0.016 in DS2. These are descriptive comparisons. No equivalence margin was specified.')
note('The corrected analysis refits the training-only six-SD filter in each fold. Its retained training rows can therefore change. All test rows are retained. The rerun of the historical RF-71 reproduces the archived fold scores.')
src('RF comparison','RF paired folds')
page('Real-image supplement','Real-image classification and regression',
     'All models use the same 71 corrected descriptors. Values are means ± sample SD across five folds. Accuracy is a percentage. MAE is in percentage points of nominal stock fraction. Larger Macro-F1 and R² indicate better performance.')
bench=data('Benchmark')
for ds in ['ds1','ds2']:
 h(ds.upper())
 rows=[]
 for r in bench[bench.dataset==ds].itertuples():
  vals=[f'{getattr(r,m+"_mean")*k:.{d}f} ± {getattr(r,m+"_std")*k:.{d}f}' for m,k,d in [('accuracy',100,2),('macro_f1',1,3),('mae',1,2),('r2',1,3)]]
  rows.append([r.scheme,r.model,*vals])
 tab('Split|Model|Accuracy (%)|Macro-F1|MAE|R²',rows,20,10,2)
para('Linear uses logistic classification and ridge regression. HGB uses histogram gradient boosting. RF uses 300 trees for each task. The same split and preprocessing rules apply to all models.')
note('The fold SD describes variation among these partitions. Neighboring captures can show the same crystal. Blocking by capture order cannot establish performance on new crystals or independent preparations.')
src('Benchmark','Benchmark folds')
page('Real-image supplement','Which descriptor subsets retain signal?',
     'Each row uses a separate fit on one subset. Values are five-fold means under capture-order blocking. Accuracy is in percent and MAE in percentage points. Full results with fold SD, Macro-F1 and R² are in the workbook.')
abl=data('Ablation')
groups=['Morphology (15)','Texture and intensity (50)','Spatial and fractal (3)','Frequency (2)','Color (1)','First 61','Complementary 10','All 71']
for ds in ['ds1','ds2']:
 h(ds.upper())
 rows=[]
 for name,(key,g) in zip(groups,abl[abl.dataset==ds].groupby('group',sort=False)):
  rows.append([name,*[f'{g.set_index("model").loc[model,m+"_mean"]*k:.2f}' for model in ['RF','HGB'] for m,k in [('accuracy',100),('mae',1)]]])
 tab('Subset|RF accuracy|RF MAE|HGB accuracy|HGB MAE',rows,17,10)
para('The first 61 and complementary 10 both use corrected definitions. Comparing the first 61 to all 71 evaluates the added measurements. Comparing old to corrected on page 23 evaluates changes in measurement definitions.')
note('The first five subsets partition the 71 inputs for prediction. Their grouping differs from the six families used to weight distributional fidelity. Training-only outlier filtering is repeated for each subset.')
src('Ablation','Ablation folds')
page('Real-image supplement','Which measurements do the forests rely on?',
     'For each held-out blocked fold, shuffle one column ten times while keeping its fitted forest fixed. Average the score changes within each fold and then across folds. Larger positive changes indicate greater reliance. The two rankings are independent.')
imp=data('Importance')
for ds in ['ds1','ds2']:
 h(ds.upper()+'    /    ten leading measurements per task')
 g=imp[imp.dataset==ds]
 rows=[]
 for i in range(1,11):
  a=g[g.macro_f1_drop_rank==i].iloc[0]
  b=g[g.mae_increase_rank==i].iloc[0]
  rows.append([i,a.feature,f'{a.macro_f1_drop_mean:.4f}',b.feature,f'{b.mae_increase_mean:.3f}'])
 tab('Rank|Classifier|Macro-F1 drop|Regressor|MAE increase',rows,16,9.6,2)
para('Mean foreground Lab b* ranks first for both tasks in both datasets. The image signal could include sample color and acquisition conditions. The RF scores alone cannot separate those contributions from morphology.')
note('Correlated measurements can substitute for one another. Shuffling can also produce combinations absent from the real data. Use these ranks as model diagnostics. All 71 ranks and fold SDs are in the workbook.')
src('Importance','Importance folds')
page('Controls','Capture order and real-field variability',
     'The first control changes how close training fields may be to test fields in capture order. The second measures how much two real samples differ within the same cohort. Neither design identifies independent crystals.')
h('Buffered five-fold RF-63')
para('Within each concentration, remove up to the stated number of training captures on each side of a contiguous test block. The test fields stay fixed. Values are fold means ± sample SD. MAE is in percentage points.')
buf=data('Buffer')
tab('Dataset|Buffer|Accuracy (%)|Macro-F1|MAE|R²',[[r.ds.upper(),r.buffer,*[
 f'{getattr(r,m+"_mean")*k:.{d}f} ± {getattr(r,m+"_std")*k:.{d}f}' for m,k,d in
 [('accuracy',100,2),('macro_f1',1,3),('mae',1,2),('r2',1,3)]]] for r in buf.itertuples()],20,10)
note('The zero-buffer rows reproduce all four corrected blocked RF-63 means on page 23. Increasing the buffer also reduces the number of training examples.')
h('Within-cohort family W*')
floor=data('Real floor').pivot(index='ds',columns='scheme',values='W_family')
tab('Dataset|Real random|Real blocked|Model F ± seed SD',[
 [ds.upper(),f'{r.random:.4f}',f'{r.blocked:.4f}',f'{metric("W_family",ds).F:.4f} ± {metric("W_family",ds).F_sd:.4f}'] for ds,r in floor.iterrows()],23,11)
para('Use up to 100 fields per side. Compare the first and last fields in capture order, or two disjoint samples from each of 20 random permutations. Divide each distance by the full real cohort SD, then average within the six families and across cohorts.')
note('Model F uses the full real cohort as its reference. The real splits provide context for sampling and order effects. They are not a matched null distribution or an acceptance threshold.')
src('Buffer','Buffer folds','Real floor','Floor cohorts')
page('Controls','Nearest neighbors and frozen reconstruction',
     'The copying screen includes every generated F image from three training seeds, including replacement generations. Paired arm comparisons elsewhere in this report use only matched slots.')
h('Model F compared with real training fields')
tab('Dataset|Generated|RGB matches|Below real p01|Median ratio',[
 [r.ds.upper(),f'{r.n:,}',r.pixel_matches,r.below_real_p01,f'{r.median_cohort_ratio:.3f}'] for r in data('F neighbors').itertuples()],22,11)
para('Compare SHA-256 hashes of prepared RGB pixels against all 8,262 real fields. Within each cohort, compute nearest real neighbors in 63 dimensions scaled by real SDs. The cutoff is the first percentile of real leave-one-out distances. The last column summarizes the cohort ratios of median generated-to-real and real-to-real distances.')
note('This screen detects exact copies and very close descriptor matches. It cannot exclude transformed copies, local reuse or other kinds of memorization.')
h('Frozen SD 1.5 VAE')
para('Encode each source, take the latent mode and decode with frozen weights. Use 100 paired fields per cohort. All distances use the full real cohort SD. Columns show family W* against all real fields and against only the paired originals, followed by mean absolute paired differences in SD units.')
labels={'ds1':'DS1','ds2':'DS2','agrochemical':'Agrochemical','cephalexin':'Cephalexin'}
tab('Dataset|Features|W* full|W* paired|Paired abs. delta',[
 [labels[r.ds],r.features,f'{r.W_family_full:.4f}',f'{r.W_family_paired:.4f}',f'{r.paired_abs_z:.4f}'] for r in data('VAE').itertuples()],22,10.5)
para('Riboflavin uses 63 features in six families. The grayscale external fields use 62 features in five families, omitting color and retaining their bright-object residual masks. Paired differences weight descriptors equally, then average over fields and cohorts.')
note('Compare within each modality. The VAE control measures reconstruction error in isolation and cannot apportion generation error between the VAE and the denoising model.')
src('F neighbors','Neighbor cohorts','VAE','VAE cohorts')
page('OpenCrystalData','External microscopy and real references',
     'These are separate experiments on grayscale microscopy. The agrochemical task has six solids loadings and the cephalexin task has two impurity conditions. Each external adapter was fitted to its own cohort. No riboflavin adapter was transferred to these images.')
h('Source coverage and reference distances')
ext_anchor=data('Anchor cohorts').pivot(index='key',columns='arm',values='W')
ext_count=data('External counts').groupby('key').present.sum()
ext_order=['random','ordered','source_full','VAE_full','VAE_paired']
def anchor_row(k):
 return [ext_labels[k],sum(ext_real.key==k),ext_count[k],*[f'{ext_anchor.loc[k,f]:.3f}' for f in ext_order]]
tab('Condition|Real|Generated|Random|Ordered|Source|VAE full|VAE paired',[anchor_row(k) for k in ext_keys],19,10)
para('Each reference uses the full real cohort SD. Random and ordered compare each fifth of a series with the remaining fields. Ordered preserves frame order. Random averages five shuffles. Source compares the 100 selected originals with all real fields in that cohort.')
para('VAE full compares reconstructions with the entire real cohort. VAE paired compares distributions using only the 100 matching originals. Page 28 reports the separate field-by-field error. All eight cohort checks agree with the earlier corrected control within numerical precision.')
h('What is comparable?')
para('Use the 62 grayscale descriptors and five equally weighted families within each external cohort. Bright foreground and core masks use residuals above 12 and 24 gray levels after subtracting the Gaussian-smoothed background. Color is excluded. The riboflavin mask and six-family score use different conventions.')
note('3,335 original fields, 800 reconstructions and 3,179 generated images. All saved synthetic files were available. At 5% loading, generation exhausted 1 slot for Dyn 0, 11 for Dyn 0.05 and 9 for Unc 0.05.')
src('External counts','Anchor cohorts','External VAE check')
page('OpenCrystalData','External model comparisons',
     'Unc means unconstrained and Dyn means the original external dynamic loss. The number gives the training noise offset. The comparison uses the actual generation seeds shared by all four arms within each cohort. Lower family W* indicates closer agreement.')
h('Cohort results by shared seed set')
ex=data('External cohorts').query("view=='paired'").set_index(['key','arm'])
tab('Condition|Seeds|'+ '|'.join(ext_names),[[ext_labels[k],int(ex.loc[(k,ext_arms[0]),'n']),*[f"{ex.loc[(k,a),'W']:.3f}" for a in ext_arms]] for k in ext_keys],18,10)
h('Cohort-weighted means')
exsum=data('External arms').query("view=='paired'").set_index(['dataset','arm'])
exsets=[('needle','Agrochemical'),('needle_no5','Excluding 5%'),('cex','Cephalexin')]
tab('Sample|Metric|'+ '|'.join(ext_names),[[label,metric_name,*[f"{exsum.loc[(ds,a),m]*factor:.3f}" for a in ext_arms]] for ds,label in exsets for m,metric_name,factor in [('W','Family W*',1),('RF','RF accuracy (%)',100),('diversity','Diversity ratio',1)]],17,10,2)
para('The lowest mean W* occurs at zero offset for both compounds. The agrochemical difference between dynamic and unconstrained at zero offset narrows when the 5% cohort is excluded. At 0.1%, both arms have lower W* with offset 0.05.')
note('RF uses a real-trained forest within each dataset. Its accuracy measures label recovery. The diversity ratio compares median pairwise distances with the real reference. One indicates equal spread. Shared generation seeds do not measure training-seed variability.')
src('External arms','External cohorts')
page('OpenCrystalData','Effect of the measurement corrections',
     'The same image files were scored twice. Each entry gives the legacy and corrected standardized distances in that order. Each schema uses its own real cohort standard deviations. These changes measure the effect of rescoring existing outputs.')
ext_comp=data('External comparison')
def changes(ds,view):
 g=ext_comp[(ext_comp.dataset==ds)&(ext_comp.key=='MEAN')&(ext_comp['view']==view)].set_index('arm')
 choices=[('VAE_full','VAE full')] if view=='anchor' else list(zip(ext_arms,ext_names))
 return [[label,*[g.loc[a,f] for f in ['W','topology','texture','junctions_per_1000px','high_freq_power_fraction','mean_log_fft_magnitude']]] for a,label in choices]
for ds,label in [exsets[0],exsets[2]]:
 h(label+'    /    legacy followed by corrected')
 tab('Arm|W*|Topology|Texture|Junctions|High freq.|Log FFT',changes(ds,'anchor')+changes(ds,'paired'),20,9)
h('Descriptor checks')
para('Junctions now count connected clusters of junction pixels per 1,000 skeleton pixels. The old value was a fraction of junction pixels. High frequency now uses squared Fourier magnitude above 0.25 cycles per pixel divided by total power. The earlier ratio squared log magnitudes.')
para('Mean log Fourier magnitude retained the same mathematical definition. Across 7,314 images, only junctions and high-frequency power changed by more than 0.000001 in raw descriptor units. The changes in their standardized distances can differ in direction.')
note('The original external training loss was preserved. These results cannot establish how a model trained with the revised measurements would perform. The interactive comparison and workbook include all-image estimates and the paired-seed subset.')
src('External comparison','External measurements')
for part in range(2):
 page('OpenCrystalData','Grayscale fields    /    '+('lower loadings' if not part else 'high loadings and impurities'),
      'Each original and VAE reconstruction form a pair. The four generations share a seed within the row and were generated independently of that original. All panels use the same 0–255 grayscale mapping without contrast adjustment.')
 for j,title in enumerate(['Original','VAE']+ext_names):
  txt(L+44+88*j,y-9,title,10,'Times-Bold',blue,'mid')
 y-=30
 for k in ext_keys[4*part:4*part+4]:
  example=next(r for r in ext_examples if r['key']==k and r['arm']==ext_arms[0])
  txt(L,y,('Agrochemical   /   ' if k.startswith('needle') else 'Cephalexin   /   ')+ext_labels[k]+'     ·     seed '+str(example['generation_seed']),10,'Times-Bold')
  for j,im in enumerate(ext_panels[k]):
   c.drawImage(ImageReader(im),L+2+88*j,y-92,width=84,height=84)
  y-=112
 note('Selection rule for every cohort. Use the 50th of 100 originals ordered by series, frame and path, and the smallest actual seed shared by all four models in the range 42–141. No example was chosen by visual score or proximity.')
 src('External examples')
assert y>37 and len(pages)==33,(y,len(pages))
c.save()
(O/'draft.pdf').replace(O/'Results.pdf')
with pdf.open(O/'Results.pdf') as doc:
 doc.rewrite_images(dpi_threshold=180,dpi_target=158,quality=78,lossy=True,lossless=True)
 doc.save(O/'Reading_copy.pdf',garbage=4,deflate=True)
print('PDFs built',flush=True)
with zipfile.ZipFile(O/'For_coauthors.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in ['README.md','Reading_copy.pdf','Review.xlsx','Review_order.md','Source_index.csv','real_reference.py','build_final.py']:
  z.write(O/name,str(O/name))
 for name in sorted((O/'tables').glob('*.csv')):z.write(name,str(name))

 z.write(O/'compare_rf.py',str(O/'compare_rf.py'))
 for path in local_scripts:z.write(path)
 z.write(K+'README.md')
 for path in sorted(Path(K).glob('*.csv')):z.write(path)
 for name in sorted(Path(B).glob('*.csv')):z.write(name)
 for name in ['comparison.html','comparison.csv','README.md','extract.py','score.py','report.py']:
  z.write(E+name)
