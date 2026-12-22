import numpy as np,cv2
from PIL import Image
from pathlib import Path
P=Path('external_phase2')
D=P/'Data'
def residual(x):
    a=x.astype(np.float32)
    return a-cv2.GaussianBlur(a,(49,49),8,borderType=cv2.BORDER_REFLECT_101)
def masks(x):
    v=residual(x)
    return v>12,v>24
def key(r):
    return ('needle_'+f'{float(r.label):g}' if r.material=='Agrochemical' else r.label)
def caption(k):
    if k.startswith('needle_'):
        return f'a grayscale microscopy image of agrochemical needle crystals in slurry, solid loading {k[7:]} wt percent'
    if k in ['with_impurity','without_impurity']:
        return 'a grayscale microscopy image of cephalexin crystals '+k.split('_')[0]+' phenylglycine impurity'
    raise ValueError(k)
def match_key(text,profiles):
    import re
    def norm(t):return re.sub(r'\s+','',t.lower())
    matches=[k for k in profiles if norm(caption(k))==norm(text)]
    if len(matches)!=1:raise ValueError(text)
    return matches[0]
