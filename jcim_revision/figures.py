"""From repository root. Image panels use the cited sample gallery and archived external fields."""
from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from sklearn.metrics import confusion_matrix
R=Path("eval_results_replication")
T=R/"three_seed"
P=Path("jcim_revision")
G=P/"figures"
G.mkdir(exist_ok=True)
navy="#143247"; teal="#007A76"; rust="#AD4827"; gray="#536677"
colors=[teal,rust]
labels=['1','6.25','12.5','25','50','100']
lev=list(map(float,labels))
cm=LinearSegmentedColormap.from_list('ocean',['#f1f6f7','#8ecec9','#147577',navy])
mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#afbfcb','text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlesize':11,'legend.frameon':False})
def save(f,n):
    f.savefig(G/(n+'.pdf'),bbox_inches='tight',pad_inches=.045,dpi=260)
    plt.close(f)
f,a=plt.subplots(figsize=(9,2.65))
a.axis('off');a.set(xlim=(0,9),ylim=(0,2.65))
for x,b,title,desc,col in [(0,1.4,'DS1    Interior','NaOH diluent   /   3,108 fields\n6 dilutions × 2 subtypes',teal),(0,.09,'DS2    Ring margin','Water diluent   /   5,154 fields\n6 dilutions × 1 cohort',teal),(3.28,1.4,'Real-image prediction','63 image descriptors\n5 capture-order folds',navy),(3.28,.09,'Within-cohort synthesis','18 cohorts × 2 objectives\n× 3 seeds = 108 adapters',navy),(6.47,1.4,'Concentration signal','Accuracy and regression\n0–20 frame buffers',rust),(6.47,.09,'10,800 synthetic fields','Distribution and spread\nReal-trained predictions',rust)]:
    a.add_patch(FancyBboxPatch((x+.05,b),2.45 if x>6 else 2.72,1.09,boxstyle='round,pad=0.035',facecolor=col+'0D',edgecolor=col+'70'))
    a.text(x+.14,b+.79,title,weight='bold',color=col,fontsize=10.3)
    a.text(x+.14,b+.14,desc,linespacing=1.4,fontsize=9.5)
for y in [.63,1.94]:
    for v in [.63,1.94]:a.annotate('',(3.24,v),(2.82,y),arrowprops=dict(arrowstyle='->',color=gray,lw=.95))
    a.annotate('',(6.43,y),(6.09,y),arrowprops=dict(arrowstyle='->',color=gray))
save(f,'design')
def predict(t,real):
    f,ax=plt.subplots(2,2,figsize=(8.2,6.3),layout='constrained',height_ratios=[1,1.25])
    for i,ds in enumerate(['ds1','ds2']):
        h=t[t.ds==ds] if real else t[t.group==ds+'_'+realarm]
        a=ax[0,i];b=ax[1,i]; rng=np.random.default_rng(5)
        x=h.label.values;y=h.estimate.values
        a.scatter(x+rng.uniform(-1,1,len(h)),y,s=2,color=teal,alpha=.12,rasterized=True)
        a.plot([0,100],[0,100],ls='--',color=gray,lw=1.3,label='Identity')
        a.plot([0,100],np.polyval(np.polyfit(x,y,1),[0,100]),c=rust,lw=1.6,label='OLS fit')
        v=h.groupby('label').estimate
        a.errorbar(lev,v.mean(),v.std(),fmt='o',color=navy,capsize=2,ms=4,label='Mean ± SD')
        a.set(xlim=(-3,104),ylim=(-4,105),xlabel='Nominal stock (%)',ylabel='Predicted stock (%)')
        a.set_title(['A    DS1   /   Interior','B    DS2   /   Ring margin'][i],loc='left')
        a.legend(fontsize=8,loc='upper left',labelspacing=.25)
        M=100*confusion_matrix(h.label.astype(str),h.pred.astype(float).astype(str),labels=[str(l) for l in lev],normalize='true')
        b.imshow(M,cmap=cm,vmin=0,vmax=100)
        b.set(xticks=range(6),xticklabels=labels,yticks=range(6),yticklabels=labels,xlabel='Predicted class (%)',ylabel='Nominal stock (%)')
        for (j,k),z in np.ndenumerate(M):
            b.text(k,j,f'{z:.1f}' if z else '–',ha='center',va='center',fontsize=8.7,color='white' if z>58 else navy)
    save(f,'real' if real else realarm)
predict(pd.read_csv(R/'controls/buffered_predictions.csv').query('buffer==0'),True)
for realarm in ['unconstrained','dynamic']:predict(pd.read_csv(T/'transfer_predictions.csv'),False)
f,ax=plt.subplots(6,6,figsize=(8.25,8.25))
f.subplots_adjust(wspace=.035,hspace=.055,left=.16,right=.995,top=.95,bottom=.02)
for i,group in enumerate(['ds2','ds1','ds1']):
    for j,l in enumerate(labels):
        k=l if not i else l+'_type_'+str(i-1)
        for z,arm in enumerate(['real','unconstrained_005']):
            a=ax[2*i+z,j];a.imshow(Image.open(Path('sample_images')/group/k/(arm+'.png')))
            a.axis('off')
            if not i and not z:a.set_title(l+'%',pad=5)
            if not j:a.text(-.08,.5,['DS2','DS1 · T0','DS1 · T1'][i]+'\n'+['Real','Generated'][z],transform=a.transAxes,ha='right',va='center',fontsize=10,weight='bold' if not z else 'normal')
save(f,'fields')
t=pd.read_csv(T/'seed.csv')
f,ax=plt.subplots(1,2,figsize=(8.45,3.75),layout='constrained',width_ratios=[1,1.25])
a,b=ax
for i,ds in enumerate(['ds1','ds2']):
    for j,arm in enumerate(['unconstrained','dynamic']):
        vals=t[t.group==ds+'_'+arm].W_family.values
        a.scatter(i*3+j+np.array([-.14,0,.14]),vals,color=colors[j],s=32,zorder=3)
        a.plot([i*3+j-.31,i*3+j+.31],[vals.mean()]*2,lw=2.3,color=navy)
    a.hlines([.386,.574][i],i*3-.42,i*3+1.42,ls='--',lw=1.4,color=gray)
a.set(xticks=[0,1,3,4],xticklabels=['DS1\nBase','DS1\nGuided','DS2\nBase','DS2\nGuided'],ylim=(.33,.88),ylabel='Family-balanced distance')
a.set_title('A    Training seeds',loc='left')
a.grid(axis='y',alpha=.22)
m=pd.read_csv(T/'family_seed.csv').pivot_table(index='family',columns='group',values='W').loc[['morphology','topology','intensity','color','gabor','texture_fft'],['ds1_unconstrained','ds1_dynamic','ds2_unconstrained','ds2_dynamic']].values
b.imshow(m,cmap=cm,aspect='auto',vmin=.5,vmax=1)
b.set(xticks=range(4),xticklabels=['DS1\nBase','DS1\nGuided','DS2\nBase','DS2\nGuided'],yticks=range(6),yticklabels=['Morphology','Topology','Intensity','Color','Gabor','Texture / FFT'])
for (i,j),v in np.ndenumerate(m):b.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.78 else navy,fontsize=10)
b.set_title('B    Error by descriptor family',loc='left')
save(f,'fidelity')
f,ax=plt.subplots(4,4,figsize=(7.5,7.4))
f.subplots_adjust(wspace=.03,hspace=.03)
for i,paths in enumerate(json.load(open(R/'controls/grid_sources.json'))):
    for j,idx in enumerate([0,1,2,4]):
        a=ax[i,j];a.imshow(Image.open(paths[idx]).convert('L'),vmin=0,vmax=255,cmap='gray')
        a.axis('off')
        if not i:a.set_title(['Real','Reconstructed','Offset 0','Offset 0.05'][j],fontsize=10)
        if not j:a.text(-.06,.5,['Needles\n0.1 wt%','Needles\n5 wt%','Cephalexin\nwith impurity','Cephalexin\nwithout impurity'][i],transform=a.transAxes,ha='right',va='center',fontsize=9)
save(f,'external')
# Per-cohort paired outcomes
q=pd.read_csv(T/'paired_differences.csv',dtype={'key':str})
f,a=plt.subplots(figsize=(7.8,5.6),layout='constrained')
keys=[l+'_type_'+str(i) for l in labels for i in (0,1)]+labels
a.axvline(0,c=navy,lw=1)
for j,k in enumerate(keys):
    vals=q[q.key==k].W_family.values
    a.hlines(j,vals.min(),vals.max(),lw=1,color=gray)
    a.scatter(vals,[j]*3,color=teal,s=24,zorder=3)
    a.scatter(vals.mean(),j,color=rust,marker='D',s=28,zorder=4)
a.axhline(11.5,c=gray,lw=.7)
a.set(yticks=range(18),yticklabels=[('DS1   ' if '_' in s else 'DS2   ')+s.replace('_type_','%  T')+('%' if '_' not in s else '') for s in keys],xlabel='Guided minus base distance     (negative favors guidance)')
a.invert_yaxis()
a.grid(axis='x',alpha=.2)
save(f,'paired')

