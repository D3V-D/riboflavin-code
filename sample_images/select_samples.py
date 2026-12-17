"""Run from the original experiment workspace with PYTHONPATH set to the repo root."""
from pathlib import Path
import hashlib,shutil
import numpy as np
import pandas as pd
from PIL import Image
from features import NAMES as N,prepare
P=Path('sample_images')
families=[N[:5]+N[12:14]+['fractal_dim','solidity','aspect_ratio','lcc_fraction','lacunarity','orientation_coherence'],N[9:12]+['euler_number','branch_density'],N[5:9],[c for c in N if c.startswith('gabor_') and not c.endswith('_mean')],N[14:19]+['fft_energy','laplacian_variance','high_freq_fft_ratio']]
assert len(set(sum(families,[])))==62
arms=['unconstrained_0','dynamic_0','unconstrained_005','dynamic_005']
def read(f):return pd.read_csv(f,dtype={'key':str})
def ranks(g):
    # Distance to own distribution center. Rank each family first to equalize influence.
    scores=[]
    for cols in families:
        x=g[cols]
        dist=((x-x.median()).abs()/x.std().replace(0,1)).mean(axis=1)
        scores.append(dist.rank(pct=True))
    return (pd.concat(scores,axis=1).mean(axis=1).rank()-.5)/len(g)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
old=read('eval_results_full/synthetic_features.csv')
new=read('eval_results_offset005/synthetic_features.csv')
ext=read('external_phase2/synthetic.csv')
fields=read('external_phase2/real.csv')
manifest=[];sections=[]
for ds,title in [('ds1','Riboflavin · NaOH dilution'),('ds2','Riboflavin · DI water dilution'),('needles','Agrochemical needles · solid loading'),('cephalexin','Cephalexin · impurity series')]:
    ribo=ds.startswith('ds')
    r=read('eval_results_diagnostics/'+ds+'_real.csv') if ribo else fields[fields.key.str.startswith('needle')==(ds=='needles')]
    sections.append('## '+title+'\n')
    for key in sorted(r.key.unique(),key=lambda k: (float(k.split('_')[0]),k) if ribo else (float(k[7:]) if ds=='needles' else 0,k)):
        real=r[r.key==key].sort_values('path').reset_index(drop=True)
        data={}
        for arm in arms:
            if ribo:
                g=new if arm.endswith('_005') else old
                h=g[(g.group==ds+'_'+arm.rsplit('_',1)[0])&(g.key==key)]
            else:h=ext[(ext.arm==arm)&(ext.key==key)]
            h=h[h.seed.between(42,141)]
            if 'slot' in h:h=h[h.slot==h.seed]
            data[arm]=h.set_index('seed',verify_integrity=True)
        shared=sorted(set.intersection(*(set(h.index) for h in data.values())))
        assert len(shared)>=30
        pct=pd.DataFrame({a:ranks(h.loc[shared]) for a,h in data.items()})
        seed=int(((pct-.5)**2).mean(axis=1).idxmin())
        rt=ranks(real);j=(rt-.5).abs().idxmin()
        part=Path(ds)/key
        (P/part).mkdir(parents=True,exist_ok=True)
        label=key.replace('_type_',' · type ').replace('needle_','').replace('_',' ')+(' wt%' if ds=='needles' else '')
        sections.append(f'**{label}** · seed {seed} - {len(shared)} shared candidates\n')
        sections.append('| Real | Unconstrained 0 | Dynamic 0 | Unconstrained 0.05 | Dynamic 0.05 |\n|---|---|---|---|---|')
        cells=[]
        for a in ['real']+arms:
            if a=='real':
                row=real.loc[j];src=row.path;rank=rt[j]
            else:
                row=data[a].loc[seed];rank=pct.loc[seed,a]
                src=row.filename if ribo else f'external_phase2/Data/generated/{a}/{key}/{seed}.png'
            fn=part/(a+'.png');dest=P/fn
            if str(src).lower().endswith('.bmp'):prepare(src).save(dest)
            else:shutil.copyfile(src,dest)
            with Image.open(dest) as im:
                im.load();assert im.size==(512,512) and im.convert('L').getextrema()[0]!=im.convert('L').getextrema()[1]
                assert abs(np.asarray(im.convert('L')).mean()-row.brightness)<.01 if 'brightness' in row else True
            manifest.append(dict(dataset=ds,cohort=key,arm=a,seed=seed if a!='real' else '',shared_seeds=len(shared),distance_percentile=round(rank*100,2),file=fn.as_posix(),sha256=sha(dest),source=row.get('source',src) if a=='real' else src))
            cells.append(f'[![{ds} {key} {a}]({fn.as_posix()})]({fn.as_posix()})')
        sections.append('|'+'|'.join(cells)+'|\n')
assert len(manifest)==130
pd.DataFrame(manifest).to_csv(P/'manifest.csv',index=False)
intro="""# Crystal microscopy · real and generated fields

Each row shows a real field and four independently generated images at a common seed. Click an image for the 512 × 512 PNG. Column numbers give noise offset. Dynamic denotes morphology-informed training. DS1 types are clusters within a concentration. The real field is not an input to the four generations.

[Selection manifest](manifest.csv) · [Selection script](select_samples.py) · [Study reports](../SUPPLEMENTARY_REPORTS.md)

## How the examples were chosen

All 18 riboflavin and eight external cohorts appear here, including cohorts with poor transfer. Within each cohort and arm, we measure each image's mean absolute deviation from descriptor medians in units of the within-group SD. We rank distances separately for geometry, topology, intensity, Gabor and other texture features, then rank the equal-weight mean of the five percentile ranks. The real field is closest to the 50th percentile. The generated quartet minimizes mean squared departure from the 50th percentile across the four arms. Ties use source path or lowest seed. Candidates are original seeds 42 through 141 retained in every arm, excluding retries. The selection uses 62 grayscale descriptors and no classifier scores or visual ratings. Each model is compared with its own distribution. These examples illustrate typicality under this rule, not the full range of variation. Screening reduced the 5 wt% pool to 30 seeds.

Riboflavin fields use the study center crop and bicubic resize. External real fields use the study grayscale preparation. Generated files are original PNGs. Rerunning the script requires the local experimental data and Python environment.

External field credits are OpenCrystalData, [Ag-Crystal Image Characterization](https://www.kaggle.com/datasets/opencrystaldata/agcrystal-images) and [Crystallization impurity detection](https://www.kaggle.com/datasets/opencrystaldata/cephalexin-reactive-crystallization). The adapted external real fields are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original archive filenames are in the manifest.
"""
(P/'README.md').write_text(intro+'\n'+'\n'.join(sections),encoding='utf8')
print(len(manifest),sum(x.stat().st_size for x in P.rglob('*.png')))
