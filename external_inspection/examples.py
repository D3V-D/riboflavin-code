from download import *
recs=json.loads((P/'maps.json').read_text())
s='<style>body{font:13px system-ui}section{display:grid;grid-template-columns:1fr 1fr;gap:6px}img,canvas{width:100%;aspect-ratio:1;object-fit:cover}div{position:relative}canvas{position:absolute;top:0;left:0}</style><section>'
for j,name in [(118,'Needles 0.1%'),(133,'Needles 5%'),(37,'Cephalexin with impurity'),(43,'Cephalexin without impurity'),(31,'Wollastonite 20%'),(1,'Glutamic acid 5%')]:
 r=recs[j];path=(P.parent/r['file']).as_posix()
 s+=f"""<article>{name} · mask {r['coverage']}%<div><img src="{path}"><canvas width="512" height="512" id="c{j}"></canvas></div></article>
 <script>{{let a=document.getElementById('c{j}').getContext('2d'),b=atob("{r['mask']}");a.fillStyle='#ff7719';for(let i=0;i<262144;i++)if(b.charCodeAt(i>>3)&128>>(i%8))a.fillRect(i%512,i>>9,1,1)}}</script>"""
(P.parent/'examples.html').write_text(s+'</section>',encoding='utf8')
