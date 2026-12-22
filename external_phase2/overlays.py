from config_external import *
import json,base64
rows=json.load(open('external_inspection/Data/maps.json'))
s='<style>body{font:12px system-ui}section{display:grid;grid-template-columns:repeat(3,1fr);gap:5px}img{width:100%;display:block}div{position:relative}canvas{position:absolute;top:0;width:100%}</style><section>'
for i in [118,121,124,127,130,133,37,40,43]:
    r=rows[i];p=(Path('external_inspection')/r['file']).resolve()
    x=np.asarray(Image.open(p).convert('L').resize((512,512),Image.Resampling.BICUBIC))
    m=masks(x)[0];b=base64.b64encode(np.packbits(m).tobytes()).decode()
    s+=f"""<article>{r['name'].split(' · ')[-1]} · {m.mean():.1%}<div><img src="{p.as_posix()}"><canvas id="c{i}" width="512" height="512"></canvas></div></article><script>{{let a=document.getElementById('c{i}').getContext('2d'),b=atob('{b}');a.fillStyle='#ff6025aa';for(let i=0;i<262144;i++)if(b.charCodeAt(i>>3)&128>>(i%8))a.fillRect(i%512,i>>9,1,1)}}</script>"""
(P/'overlays.html').write_text(s+'</section>',encoding='utf8')
