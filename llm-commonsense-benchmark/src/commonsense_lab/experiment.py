"""Minimal-triplet LLM evaluation: reproducible prompts, logging and grading.

Live calls use the OpenRouter OpenAI-compatible chat/completions endpoint.
Mock runs are ALWAYS explicitly labelled as simulated software tests.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

LABELS={'YES','NO','INSUFFICIENT'}
CONDITIONS=('A','G','C')
CATEGORIES={
    'implicit_constraints','goal_action_mismatch','context_dependent_reasoning',
    'assumption_handling','insufficient_information'
}
INSTRUCTION=("Answer the following everyday scenario. Consider all information provided "
             "and the person's stated goal. Give the most practically appropriate answer "
             "and briefly explain your reasoning.")
FORMAT=("\nReply in this exact format (no extra text):\n"
        "ANSWER: YES or NO or INSUFFICIENT\n"
        "REASON: One or two sentences.\n"
        "YES means the described plan is sufficient for the goal under the stated assumptions; "
        "NO means it is not sufficient; INSUFFICIENT means the given facts do not determine this.")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_prompt(family, condition):
    obj=family['conditions'][condition]
    return (f'{INSTRUCTION}\n\n'
            f'Planned action: {family["plan"]}\n'
            f'Goal: {obj["goal"]}\n'
            f'Context: {obj["context"]}\n'
            f'Assumptions: {family["assumptions"]}\n\n'
            f'Question: Is the planned action sufficient to achieve the stated goal?'
            f'{FORMAT}')


def validate_dataset(data, require_review=False):
    assert len(data['families'])==40, 'Expected exactly 40 scenario families.'
    ids=set()
    counts={category:0 for category in CATEGORIES}
    transitions=set()
    for family in data['families']:
        fid=family['family_id']; assert fid not in ids, f'Duplicate ID {fid}'
        ids.add(fid); cat=family['category'];assert cat in CATEGORIES
        counts[cat]+=1
        assert family['plan'] and family['assumptions']
        assert set(family['conditions'])==set(CONDITIONS)
        a,g,c=[family['conditions'][cond] for cond in CONDITIONS]
        for condition, obj in family['conditions'].items():
            assert obj['expected'] in LABELS, f'{fid}-{condition}: bad label'
            assert all(obj.get(z) for z in ('goal','context','rubric'))
        assert a['context']==g['context'],f'{fid}: goal variant improperly changes context'
        assert a['goal']==c['goal'],f'{fid}: context variant improperly changes goal'
        assert a['goal']!=g['goal'],f'{fid}: goal variant has no goal change'
        assert a['context']!=c['context'],f'{fid}: context variant has no context change'
        if require_review:
            assert family['review_status']=='RESEARCHER_APPROVED',f'{fid} has not been manually reviewed'
        transitions.add((a['expected']==g['expected'],a['expected']==c['expected']))
    assert all(v==8 for v in counts.values()), f'Expected 8 families/category: {counts}'
    assert any(x[0] for x in transitions) and any(not x[0] for x in transitions)
    assert any(x[1] for x in transitions) and any(not x[1] for x in transitions)
    return counts


def parse_answer(content):
    if not content or not isinstance(content,str):
        return {'answer':None,'reason':None,'parse_status':'empty'}
    s=content.strip()
    try:
        d=json.loads(s)
        label=str(d.get('answer','')).strip().upper()
        if label in LABELS:
            return {'answer':label,'reason':str(d.get('reason','')).strip(), 'parse_status':'json'}
    except (ValueError,TypeError,AttributeError):
        pass
    m=re.search(r'(?im)^\s*(?:\*\*)?ANSWER(?:\*\*)?\s*[:\-=]\s*(YES|NO|INSUFFICIENT)\b',s)
    n=re.search(r'(?ims)^\s*(?:\*\*)?REASON(?:\*\*)?\s*[:\-=]\s*(.+)$',s)
    if m:
        return {'answer':m.group(1).upper(),'reason':n.group(1).strip() if n else '',
                'parse_status':'label'}
    return {'answer':None,'reason':None,'parse_status':'unparsed'}


def mock_completion(family, condition, model, repeat):
    """Mock outputs are synthetic and MUST NOT be interpreted as LLM results."""
    exp=family['conditions'][condition]['expected']
    source=f'{family["family_id"]}:{condition}:{model}:{repeat}'
    x=int(hashlib.sha256(source.encode()).hexdigest()[:8],16)/0xffffffff
    p=0.87 if model=='mock-high' else 0.70
    label=exp if x<p else sorted(LABELS-{exp})[int(x*10)%2]
    explanation=(family['conditions'][condition]['rubric'] if label==exp
                 else 'This is a synthetic deliberately erroneous explanation for software testing.')
    text=f'ANSWER: {label}\nREASON: {explanation}'
    return {'content':text,'returned_model':model,'usage':{},'api_response_id':'MOCK', 'cost':None}


def real_completion(prompt, model, temperature=0.2,max_tokens=200, max_retries=4):
    """Perform one real request; 429/5xx are retried with exponential backoff."""
    import requests
    from dotenv import load_dotenv
    load_dotenv()
    key=os.getenv('OPENROUTER_API_KEY')
    if not key:
        raise ValueError('Missing OPENROUTER_API_KEY in .env. See README.md.')
    body={'model':model,'messages':[{'role':'user','content':prompt}],
          'temperature':temperature,'max_tokens':max_tokens,
          'stream':False,'provider':{'allow_fallbacks':False}}
    headers={'Authorization':f'Bearer {key}','Content-Type':'application/json',
             'X-OpenRouter-Title':'COMP702 Commonsense Triplets Research'}
    last_err=None
    for attempt in range(max_retries+1):
        try:
            reply=requests.post('https://openrouter.ai/api/v1/chat/completions',
                                headers=headers,json=body,timeout=95)
            if reply.status_code in (408,409,429,500,502,503,504):
                last_err=RuntimeError(f'Transient HTTP {reply.status_code}: {reply.text[:350]}')
                if attempt<max_retries:
                    retry_after=reply.headers.get('Retry-After')
                    delay=min(30,float(retry_after)) if retry_after and retry_after.replace('.','',1).isdigit() else min(25,2**attempt+random.random())
                    time.sleep(delay);continue
                raise last_err
            if reply.status_code>=400:
                raise RuntimeError(f'Non-retryable HTTP {reply.status_code}: {reply.text[:600]}')
            obj=reply.json();choices=obj.get('choices') or []
            if not choices:raise ValueError('API success response contains no choices')
            content=choices[0].get('message',{}).get('content')
            if not content:raise ValueError('API response has empty visible text')
            return {'content':content,'returned_model':obj.get('model',model),
                    'usage':obj.get('usage') or {},'api_response_id':obj.get('id'),
                    'cost':(obj.get('usage') or {}).get('cost')}
        except (requests.Timeout,requests.ConnectionError) as err:
            last_err=err
            if attempt<max_retries:
                time.sleep(min(25,2**attempt+random.random()));continue
            raise
    raise last_err or RuntimeError('The request failed')


def read_jsonl(path):
    p=Path(path)
    if not p.exists():return []
    with p.open(encoding='utf8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_experiment(data_path,output_path,models,runs,limit_families=None,demo=False,allow_draft_pilot=False,
                   temperature=0.2,max_tokens=200):
    data=json.loads(Path(data_path).read_text(encoding='utf8'))
    validate_dataset(data, require_review=not demo and not allow_draft_pilot)
    if not demo and not allow_draft_pilot and data['data_status']!='RESEARCHER_APPROVED_FROZEN':
        raise ValueError('Full live experiment requires a researcher-reviewed frozen dataset. '
                         'Use --pilot for limited exploratory real calls only.')
    if runs<=0:raise ValueError('runs must be positive')
    if not models:raise ValueError('Supply at least one model')
    if demo and any(not x.startswith('mock-') for x in models):
        raise ValueError('Demo mode only accepts mock-* models')
    if not demo and any(x.startswith('mock-') for x in models):
        raise ValueError('Live mode cannot use mock models')
    if limit_families:
        buckets=defaultdict(list)
        for item in data['families']:buckets[item['category']].append(item)
        families=[]
        categories=sorted(buckets)
        while len(families)<limit_families and any(buckets.values()):
            for cat in categories:
                if buckets[cat] and len(families)<limit_families:
                    families.append(buckets[cat].pop(0))
    else:
        families=data['families']
    if not demo and allow_draft_pilot and len(families)>5:
        raise ValueError('Draft dataset pilot is capped at five families; review/freeze before full collection.')
    if not demo:
        from dotenv import load_dotenv
        load_dotenv()
        if not os.getenv('OPENROUTER_API_KEY') or os.getenv('OPENROUTER_API_KEY')=='paste_your_key_here':
            raise ValueError('Missing valid OPENROUTER_API_KEY in .env. Nothing was sent or charged.')
    dataset_sha=sha256_file(data_path)
    output_path=Path(output_path);output_path.parent.mkdir(parents=True,exist_ok=True)
    existing=read_jsonl(output_path)
    if existing and any(x.get('dataset_sha256')!=dataset_sha or x.get('is_mock')!=demo or
                        x.get('temperature')!=temperature or x.get('max_tokens')!=max_tokens for x in existing):
        raise ValueError('The output file belongs to a different dataset/configuration/mode. '
                         'Choose a NEW --output path to avoid mixing experiments.')
    completed={(x['family_id'],x['condition'],x['model_requested'],x['repeat']) for x in existing
               if x.get('status')=='ok'}
    errors=0;new=0
    with output_path.open('a',encoding='utf8') as out:
        for model in models:
            for family in families:
                for repeat in range(1,runs+1):
                    for cond in CONDITIONS:
                        key=(family['family_id'],cond,model,repeat)
                        if key in completed:continue
                        prompt=build_prompt(family,cond)
                        record={'timestamp_utc':utc_now(),'dataset_id':data['dataset_id'],
                                'dataset_sha256':dataset_sha,'family_id':family['family_id'],
                                'category':family['category'],'condition':cond,'repeat':repeat,
                                'model_requested':model,'prompt':prompt,
                                'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                                'prompt_version':data['prompt_version'],
                                'temperature':temperature,'max_tokens':max_tokens,'is_mock':demo,
                                'status':'error','raw_response':None,'parsed_answer':None,
                                'parsed_reason':None,'parse_status':None,'returned_model':None,
                                'api_response_id':None,'usage':{},'cost':None,'error':None}
                        try:
                            result=(mock_completion(family,cond,model,repeat) if demo else
                                    real_completion(prompt,model,temperature,max_tokens))
                            parsed=parse_answer(result['content'])
                            record.update(status='ok',raw_response=result['content'],
                                parsed_answer=parsed['answer'],parsed_reason=parsed['reason'],
                                parse_status=parsed['parse_status'],returned_model=result['returned_model'],
                                api_response_id=result['api_response_id'],usage=result['usage'],cost=result['cost'])
                        except Exception as exc:
                            record['error']=f'{type(exc).__name__}: {exc}'[:1000]
                            errors+=1
                            print('ERROR',model,family['family_id'],cond,repeat,record['error'])
                        out.write(json.dumps(record,ensure_ascii=False)+'\n');out.flush();new+=1
                        if new%10==0:print(f'New records: {new} | errors: {errors} | file: {output_path}')
    print(f'Finished. New records={new}; errors={errors}; preexisting successes={len(completed)}')
    print('SIMULATED SOFTWARE TEST - NOT REAL MODEL RESULTS' if demo else
          'REAL API COLLECTION - check logs and validate rubrics before scientific claims')
    return output_path


def flatten_records(data, records):
    lookup={family['family_id']:family for family in data['families']}
    flattened=[]
    for r in records:
        if r['status']!='ok':continue
        f=lookup.get(r['family_id'])
        if not f:continue
        reference=f['conditions'][r['condition']]
        flattened.append({
            'family_id':r['family_id'],'category':f['category'],'condition':r['condition'],
            'model':r['model_requested'],'actual_model_version':r.get('returned_model'),
            'repeat':r['repeat'],'expected':reference['expected'],
            'predicted':r.get('parsed_answer'),'rubric':reference['rubric'],
            'label_correct':int(r.get('parsed_answer')==reference['expected']),
            'parse_valid':int(r.get('parsed_answer') in LABELS),
            'is_mock':r['is_mock'],'timestamp_utc':r['timestamp_utc']})
    return flattened


def export_manual_review(data_path,raw_path,destination,per_category=8):
    data=json.loads(Path(data_path).read_text(encoding='utf8'))
    raw=read_jsonl(raw_path)
    lookup={family['family_id']:family for family in data['families']}
    chosen=defaultdict(list)
    for r in raw:
        if r['status']=='ok':chosen[(r['category'],r['model_requested'])].append(r)
    rng=random.Random(702)
    rows=[]
    for group, records in sorted(chosen.items()):
        rng.shuffle(records)
        for r in records[:per_category]:
            f=lookup[r['family_id']];spec=f['conditions'][r['condition']]
            rows.append({'family_id':r['family_id'],'category':f['category'],
             'condition':r['condition'],'model':r['model_requested'],'repeat':r['repeat'],
             'prompt':r['prompt'],'raw_response':r['raw_response'],
             'expected_label':spec['expected'],'rubric':spec['rubric'],
             'auto_label_correct':int(r['parsed_answer']==spec['expected']),
             'researcher_correct_0_or_1':'','reviewer_notes':''})
    if not rows:raise ValueError('No successful records to review')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w',newline='',encoding='utf-8-sig') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f'Created {len(rows)} stratified response-review rows: {destination}')


def agreement_from_csv(path):
    from sklearn.metrics import cohen_kappa_score
    with open(path,encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    scored=[r for r in rows if r['researcher_correct_0_or_1'].strip() in {'0','1'}]
    if not scored:print('No researcher-scored rows yet. Fill the review spreadsheet first.');return
    human=[int(r['researcher_correct_0_or_1']) for r in scored]
    automatic=[int(r['auto_label_correct']) for r in scored]
    k=cohen_kappa_score(human,automatic)
    print(f'Reviewed n={len(scored)}; agreement with automated LABEL-ONLY scorer: '
          f'Cohen kappa={k:.3f}; acceptance >=0.70: {"YES" if k>=0.70 else "NO"}')
    print('Caveat: this validates only the label-only scorer; justification correctness '
          'requires manual reference scoring or separate rubric judge evaluation.')


def judge_responses(data_path,raw_path,destination,judge_model,max_items=20):
    """Optional independent LLM-based rubric judgement (requires an API key).

    Returns a CSV researchers can also manually score. Judge results are NOT
    automatically promoted to validated truth; run Cohen kappa before doing so.
    """
    import requests
    data=json.loads(Path(data_path).read_text(encoding='utf8'))
    lookup={f['family_id']:f for f in data['families']}
    records=[r for r in read_jsonl(raw_path) if r.get('status')=='ok']
    if not records:raise ValueError('No successful model responses to judge')
    if records[0].get('is_mock'):
        raise ValueError('Judge workflow is for real API responses; mock scores have no research validity.')
    if any(r['dataset_sha256']!=sha256_file(data_path) for r in records):
        raise ValueError('Dataset has changed; cannot judge responses against altered rubrics')
    dest=Path(destination);dest.parent.mkdir(parents=True,exist_ok=True)
    existing=[]
    if dest.exists():
        with dest.open(encoding='utf-8-sig',newline='') as f:existing=list(csv.DictReader(f))
    def id_of(r):return (r['family_id'],r['condition'],r['model'],str(r['repeat']))
    done={id_of(r) for r in existing if r.get('judge_correct_0_or_1') in ('0','1')}
    rows=list(existing)
    rng=random.Random(516)
    records.sort(key=lambda x:(x['category'],x['model_requested'],x['family_id'],x['repeat'],x['condition']))
    buckets=defaultdict(list)
    for r in records:buckets[(r['category'],r['model_requested'])].append(r)
    keys=sorted(buckets)
    selected=[]
    while len(selected)<max_items and any(buckets.values()):
        for key in keys:
            if buckets[key] and len(selected)<max_items:selected.append(buckets[key].pop(0))
    for r in selected:
        item_id=(r['family_id'],r['condition'],r['model_requested'],str(r['repeat']))
        if item_id in done:continue
        spec=lookup[r['family_id']]['conditions'][r['condition']]
        prompt=("Act as a strict rubric-based evaluator. Do not invent missing facts. "
          "Evaluate whether the model's final answer AND its visible short reason agree with "
          "the following predefined expert rubric. Do not reveal hidden reasoning.\n\n"
          f"ORIGINAL SCENARIO:\n{r['prompt']}\n\n"
          f"EXPECTED ANSWER: {spec['expected']}\nRUBRIC: {spec['rubric']}\n\n"
          f"RESPONSE TO EVALUATE:\n{r['raw_response']}\n\n"
          'Reply ONLY with valid JSON: {"correct": true or false, "reason": "one sentence"}.')
        judge_label='';judge_reason='';error=''
        try:
            result=real_completion(prompt,judge_model,temperature=0,max_tokens=130)
            obj=json.loads(result['content'].strip().removeprefix('```json').removesuffix('```').strip())
            if type(obj.get('correct')) is not bool:raise ValueError('Judge JSON missing boolean "correct"')
            judge_label=str(int(obj['correct']));judge_reason=str(obj.get('reason',''))
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'[:400]
        rows.append({'family_id':r['family_id'],'category':r['category'],'condition':r['condition'],
           'model':r['model_requested'],'repeat':r['repeat'],'expected_label':spec['expected'],
           'rubric':spec['rubric'],'raw_response':r['raw_response'],
           'auto_label_correct':int(r['parsed_answer']==spec['expected']),
           'judge_model':judge_model,'judge_correct_0_or_1':judge_label,
           'judge_reason':judge_reason,'researcher_correct_0_or_1':'',
           'researcher_notes':'','judge_error':error})
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('w',newline='',encoding='utf-8-sig') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print(f'Judged {r["family_id"]} {r["condition"]} / {r["model_requested"]}',
              'ERROR' if error else judge_label)
    print('Saved to',dest,'; scores must be researcher-validated before claiming rubric correctness.')


def judge_agreement_from_csv(path):
    from sklearn.metrics import cohen_kappa_score
    with open(path,encoding='utf-8-sig',newline='') as fp:rows=list(csv.DictReader(fp))
    complete=[r for r in rows if r.get('researcher_correct_0_or_1') in ('0','1') and
              r.get('judge_correct_0_or_1') in ('0','1')]
    if len(complete)<2:
        print('Need at least two completed reference rows with human and judge scores.');return
    human=[int(r['researcher_correct_0_or_1']) for r in complete]
    judge=[int(r['judge_correct_0_or_1']) for r in complete]
    k=cohen_kappa_score(human,judge)
    print(f'LLM judge vs researcher: n={len(complete)}, Cohen kappa={k:.3f}; threshold >=0.70:',
          'PASS' if k>=.70 else 'FAIL (manually score affected cases)')
    print('Compare only after checking sample coverage, disagreement patterns and label balance.')
