"""Build a standalone side-by-side review table after score.py."""
from pathlib import Path
import json
import pandas as pd

OUT=Path(__file__).resolve().parent
metrics=['W','topology','texture','junctions_per_1000px','high_freq_power_fraction','mean_log_fft_magnitude']
rows=[]
for folder in ['anchors','analysis']:
    for name in ['summary','cohorts']:
        data=pd.read_csv(OUT/folder/f'compare_{name}.csv')
        for rec in data.to_dict('records'):
            rows.append([rec['dataset'],rec.get('key','Mean'),rec.get('view','anchor'),rec['arm'],
                         rec['n'],*[ [rec[m+'_legacy'],rec[m+'_corrected']] for m in metrics]])
doc="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OpenCrystalData | Descriptor comparison</title>
<style>
body{font:14px/1.4 var(--font-sans,system-ui);color:var(--foreground,#182737);margin:0}
main{max-width:1200px;margin:auto} h2{font-size:17px;margin:4px 0}p{margin:6px 0 10px}
select{font:inherit;color:inherit;background:var(--secondary,#f4f6f8);border:1px solid var(--border,#cad3df);padding:5px;border-radius:6px;max-width:98%}
nav{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:8px}.scroll{overflow:auto;max-height:610px}
table{border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums;width:100%;font-size:12px}
th,td{padding:5px 4px;border-bottom:1px solid var(--border,#dde3e7);text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:var(--secondary,#e9eef3);z-index:1}td:first-child,th:first-child{text-align:left}
small{font-size:11px}td:first-child small{display:block}td span{display:block;opacity:.78}
b{font-weight:650}i{display:block;height:3px;background:var(--chart-2,#087c79);border-radius:2px;margin:2px 0 0 auto}
@media print{nav{display:none}.scroll{max-height:none;overflow:visible}tr{break-inside:avoid}}
</style><main><h2>OpenCrystalData · Standardized Wasserstein distances</h2>
<p>Each cell shows legacy above <b>corrected</b>. Bars show corrected overall W on a shared scale. Cohort means have equal weight.</p>
<nav><select id="group" aria-label="Cohort"></select><select id="view" aria-label="Comparison"><option value="anchor">VAE and split references</option><option value="paired">Models · shared seeds</option><option value="all">Models · all images</option><option value="any">All comparisons</option></select><select id="display" aria-label="Values"><option value="both">Both values</option><option value="change">Corrected minus legacy</option></select></nav>
<div class="scroll"><table><thead><tr><th>Cohort / arm</th><th>W</th><th>Topology</th><th>Texture</th><th>Junctions</th><th>High freq.</th><th>Log FFT</th></tr></thead><tbody id="rows"></tbody></table></div>
<p><small id="count"></small></p><p><small>Junctions compares junction-pixel fraction with merged junctions per 1,000 skeleton pixels. High freq. compares squared-log fraction with raw power fraction. Log FFT compares mean log magnitudes. Each distance uses the corresponding real SD. N is the number of test or generated images, averaged for summary rows.</small></p></main>
<script>
const data=__ROWS__,get=id=>document.getElementById(id),group=get('group'),view=get('view'),display=get('display');
const names={needle:'Agrochemical',cex:'Cephalexin',needle_no5:'Agrochemical excluding 5'};
for(const key of ['VAE_full','VAE_paired','source_full','ordered','random']){
 view.add(new Option(key.replaceAll('_',' '),key));
}
const options=['Dataset means','All cohorts',...new Set(data.filter(x=>x[1]!='Mean').map(x=>x[1]))];
for(let o of options)group.add(new Option(o.replaceAll('_',' '),o));
group.value='All cohorts';view.value='VAE_full';
function draw(){
 const rows=data.filter(([d,k,v,a])=>(group.value===options[0]?k==='Mean':group.value===options[1]?k!=='Mean':group.value===k)&&(view.value==='any'||v===view.value||a===view.value));
 const max=Math.max(...rows.map(x=>x[5][1]));
 get('rows').innerHTML=rows.map(([ds,k,v,a,n,...m])=>'<tr><td><b>'+(k==='Mean'?names[ds]:k.replaceAll('_',' '))+'</b><small>'+a.replace('unconstrained','Unc').replace('dynamic','Dyn').replace('_005',' 0.05').replace('_0',' 0')+' · '+(v==='anchor'?'':v+' · ')+Number(n.toFixed(1))+'</small></td>'+m.map(([old,val],j)=>'<td>'+(display.value==='both'?'<span>'+old.toFixed(3)+'</span><b>'+val.toFixed(3)+'</b>':(val-old).toFixed(4))+(j===0&&display.value==='both'?'<i style="width:'+100*val/max+'%"></i>':'')+'</td>').join('')+'</tr>').join('');
 get('count').textContent=rows.length+' of '+data.length+' rows · N shown beside each arm. Unc = unconstrained, Dyn = dynamic. Models excluding 5 appear only in the summaries.';
}
for (const x of [group,view,display])x.onchange=draw;draw();
</script></html>"""
(OUT/'comparison.html').write_text(doc.replace('__ROWS__',json.dumps(rows,allow_nan=False)),encoding='utf-8')
