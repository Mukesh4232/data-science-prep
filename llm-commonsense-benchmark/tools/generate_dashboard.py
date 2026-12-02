"""Generate a self-contained offline HTML explorer for mock or real research logs.
Run: python tools/generate_dashboard.py --raw outputs/mock_responses.jsonl
"""
import argparse
import html
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from commonsense_lab.experiment import read_jsonl,sha256_file
from commonsense_lab.analysis import get_triplets
from commonsense_lab.experiment import flatten_records

p=argparse.ArgumentParser();p.add_argument('--raw',default=ROOT/'outputs'/'mock_responses.jsonl')
p.add_argument('--data',default=ROOT/'data'/'scenarios.json')
p.add_argument('--output',default=ROOT/'COMP702_dashboard_MOCK_DEMO.html')
a=p.parse_args()
data=json.loads(Path(a.data).read_text(encoding='utf8'));raw=read_jsonl(a.raw)
if not raw:raise SystemExit('No responses in input')
if any(r['dataset_sha256']!=sha256_file(a.data) for r in raw):raise SystemExit('Dataset mismatch; report would be invalid')
if len({r['is_mock'] for r in raw})>1:raise SystemExit('Mixed live and mock outputs are forbidden')
is_mock=bool(raw[0]['is_mock'])
status='SIMULATED MOCK DATA — NOT RESEARCH RESULTS' if is_mock else 'REAL API LOGS — PROVISIONAL LABEL SCORING / RUBRICS NOT YET VALIDATED'
model_names=sorted({r['model_requested'] for r in raw})
trips=get_triplets(flatten_records(data,raw))
by_model={m:[] for m in model_names}
for t in trips:by_model[t['model']].append(t['adaptation'])
metrics={m:round(sum(v)/len(v),3) if v else None for m,v in by_model.items()}
records=[{'family_id':r['family_id'],'condition':r['condition'],'model':r['model_requested'],
          'repeat':r['repeat'],'raw':r['raw_response'],'predicted':r['parsed_answer'],
          'status':r['status'],'error':r['error']} for r in raw]
json_blob=json.dumps({'families':data['families'],'records':records,'models':model_names,
  'metrics':metrics,'is_mock':is_mock,'status':status},ensure_ascii=False).replace('</','<\\/')
page=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/><title>COMP702 Triplet Explorer</title>
<style>
:root{--navy:#111f34;--teal:#138f89;--coral:#d65e5e;--cream:#f6f9fc;--ink:#1c2d3d;--muted:#627487}
*{box-sizing:border-box}body{margin:0;background:var(--cream);font:15px/1.55 system-ui,Segoe UI,sans-serif;color:var(--ink)}
header{background:var(--navy);color:white;padding:26px max(24px,calc((100vw - 1200px)/2)) 30px}header h1{font-size:30px;margin:6px 0}header p{color:#c5e4e7;margin:2px 0}
.banner{background:#fbecd2;color:#67410d;padding:13px 21px;font-weight:750;text-align:center;letter-spacing:.05em}
main{max-width:1220px;padding:28px 16px 80px;margin:auto}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.stat,.panel,.variant{background:white;border:1px solid #dbe6ed;border-radius:15px;padding:19px;box-shadow:0 2px 5px #122a3d0d}
.stat b{display:block;font-size:27px;color:var(--teal)}.stat small{color:var(--muted)}.controls{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0}.controls label{font-weight:650;font-size:13px;color:var(--muted)}select{width:100%;padding:12px;border:1px solid #becbd6;background:white;border-radius:8px;margin-top:7px;font-size:15px}
.triplets{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.variant{padding:20px;min-height:365px}.variant h3{margin:0 0 8px;font-size:20px}.variant p{margin:8px 0}.meta{color:var(--muted);font-size:13px;letter-spacing:.04em;font-weight:700}.answer{font-size:17px;font-weight:800;letter-spacing:.05em;color:var(--teal)}.bad{color:var(--coral)}.pill{background:#e4f5f2;border-radius:7px;padding:5px 9px;font-size:12px;font-weight:750;color:#176e69}
.rubric{background:#f5f8fb;border-left:3px solid var(--teal);margin-top:16px;padding:10px;font-size:14px}.raw{background:#f6f8fb;padding:11px;border-radius:6px;white-space:pre-wrap;font-size:13px;overflow-wrap:anywhere;min-height:77px}.section{font-weight:800;font-size:22px;margin:30px 0 12px}.bars{display:grid;gap:10px}.barrow{display:grid;grid-template-columns:175px 1fr 80px;gap:12px;align-items:center}.track{background:#e4edf2;border-radius:30px;height:15px;overflow:hidden}.fill{height:100%;background:var(--teal)}.fine{font-size:12px;color:var(--muted);margin-top:8px}.warn{font-weight:700;color:#914b13}
@media(max-width:900px){.stats{grid-template-columns:repeat(2,1fr)}.controls{grid-template-columns:repeat(2,1fr)}.triplets{grid-template-columns:1fr}.barrow{grid-template-columns:110px 1fr 50px}}@media(max-width:500px){.controls,.stats{grid-template-columns:1fr}}
</style></head><body><header><div style="font-size:13px;color:#8de1dc;font-weight:800">COMP702 / MSc ADVANCED DATA SCIENCE & AI</div><h1>Goal &amp; Context: Triplet Explorer</h1><p>Investigating when language models change their conclusions appropriately</p></header>
<div class="banner" id="status"></div><main><section class="stats"><div class="stat"><b>40</b><small>Draft scenario families</small></div><div class="stat"><b>120</b><small>Baseline / goal / context conditions</small></div><div class="stat"><b id="logged">0</b><small>Logged responses</small></div><div class="stat"><b id="modelsCount">0</b><small>Models in selected log</small></div></section>
<h2 class="section">Inspect a controlled triplet</h2><div class="panel controls"><div><label for="category">Reasoning category</label><select id="category"></select></div><div><label for="family">Scenario family</label><select id="family"></select></div><div><label for="model">Model (mock or live)</label><select id="model"></select></div><div><label for="repeat">Independent run</label><select id="repeat"></select></div></div>
<div class="panel" style="margin-bottom:14px"><div class="meta">THE FIXED PLANNED ACTION</div><h3 id="plan" style="margin:7px 0"></h3><div id="assumptions" style="color:var(--muted)"></div></div>
<section class="triplets" id="triplets"></section><h2 class="section">Appropriate adaptation by model</h2><div class="panel"><div class="bars" id="bars"></div><div class="fine">A strict triplet counts as successful only when A, G, and C all match predefined labels. This chart is label-based and does not validate explanations.</div></div>
<h2 class="section">How to explain this prototype</h2><div class="panel"><b>Question:</b> Does the conclusion remain appropriate after the goal or context changes?<p>Each family uses one fixed action and shared assumptions. A is the baseline, G changes the goal while preserving context, and C changes context while preserving the baseline goal. The code records raw responses and compares a visible answer label with predetermined reference answers. Reference rubrics require further human review before this becomes scientific evidence.</p><div class="warn">Do not report mock values as LLM results. For real APIs, disclose sample size, model versions, errors and rubric validation status.</div></div></main>
<script id="data" type="application/json">__JSON__</script><script>
const D=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
function option(sel,val,label){const o=document.createElement('option');o.value=val;o.textContent=label;sel.append(o)}
function clear(sel){while(sel.firstChild)sel.removeChild(sel.firstChild)}
const cats=[...new Set(D.families.map(x=>x.category))].sort();
for(const c of cats)option($('category'),c,c.replaceAll('_',' '));
for(const m of D.models)option($('model'),m,m);
for(let i=1;i<=3;i++)option($('repeat'),String(i),String(i));
$('status').textContent=D.status;$('logged').textContent=String(D.records.length);$('modelsCount').textContent=String(D.models.length);
function setFamily(){clear($('family'));for(const f of D.families.filter(x=>x.category===$('category').value))option($('family'),f.family_id,f.family_id);draw()}
function element(tag,txt,cls){const e=document.createElement(tag);e.textContent=txt||'';if(cls)e.className=cls;return e}
function draw(){let f=D.families.find(x=>x.family_id===$('family').value);if(!f)return;$('plan').textContent=f.plan;$('assumptions').textContent='Assumptions: '+f.assumptions;
const wrap=$('triplets');wrap.replaceChildren();for(const [key,title] of [['A','A — Baseline'],['G','G — Goal change'],['C','C — Context change']]){
const v=f.conditions[key],card=element('article','','variant');card.append(element('div',title,'meta'));card.append(element('h3','Goal: '+v.goal));card.append(element('p','Context: '+v.context));
let truth=element('p','Expected: '+v.expected,'answer');card.append(truth);
const r=D.records.find(x=>x.family_id===f.family_id&&x.condition===key&&x.model===$('model').value&&String(x.repeat)===$('repeat').value);
card.append(element('p',r?(r.status==='ok'?'Observed: '+(r.predicted||'UNPARSED'):'Request error'):'Observed: no logged result','answer '+(r&&r.predicted!==v.expected?'bad':'')));
card.append(element('div',r?(r.raw||r.error||'No raw content'):'No record for this model/run','raw'));
card.append(element('div','Reference criterion: '+v.rubric,'rubric'));wrap.append(card);}
}
for(const id of ['model','repeat','family'])$(id).addEventListener('change',draw);$('category').addEventListener('change',setFamily);
const bars=$('bars');for(const model of D.models){const val=D.metrics[model];const line=element('div','','barrow');line.append(element('div',model));const track=element('div','','track');const fill=element('div','','fill');fill.style.width=(val===null?'0':(val*100))+'%';track.append(fill);line.append(track);line.append(element('b',val===null?'n/a':Math.round(val*100)+'%'));bars.append(line)}
setFamily();
</script></body></html>'''
Path(a.output).write_text(page.replace('__JSON__',json_blob),encoding='utf8')
print('Created',a.output,'with',len(raw),'records:',status)
