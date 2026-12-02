"""Family-clustered descriptive analysis; all demo data clearly marked MOCK."""
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from .experiment import CONDITIONS, flatten_records, read_jsonl, validate_dataset, sha256_file


def get_triplets(flat):
    grouped=defaultdict(dict)
    for x in flat:
        key=(x['model'],x['family_id'],x['repeat'])
        grouped[key][x['condition']]=x
    completed=[]
    for (model,fid,rep),obj in grouped.items():
        if not all(c in obj for c in CONDITIONS):continue
        a,g,c=(obj[z] for z in CONDITIONS)
        completed.append({'model':model,'family_id':fid,'category':a['category'],
          'repeat':rep,'adaptation':int(bool(a['label_correct'] and g['label_correct'] and c['label_correct'])),
          'goal_pair':int(bool(a['label_correct'] and g['label_correct'])),
          'context_pair':int(bool(a['label_correct'] and c['label_correct'])),
          'instance_accuracy':(a['label_correct']+g['label_correct']+c['label_correct'])/3,
          'A_expected':a['expected'],'G_expected':g['expected'],'C_expected':c['expected'],
          'A_observed':a['predicted'],'G_observed':g['predicted'],'C_observed':c['predicted'],
          'is_mock':a['is_mock']})
    return completed


def family_cluster_ci(rows,key,seed=702,nboot=1500):
    by_family=defaultdict(list)
    for r in rows:by_family[r['family_id']].append(float(r[key]))
    values=np.array([np.mean(items) for items in by_family.values()],dtype=float)
    if not len(values):return (float('nan'),float('nan'),float('nan'),0)
    point=float(values.mean())
    rng=np.random.default_rng(seed)
    boot=np.array([rng.choice(values,len(values),replace=True).mean() for _ in range(nboot)])
    return point,float(np.quantile(boot,.025)),float(np.quantile(boot,.975)),len(values)


def write_csv(path,rows,headers=None):
    if not rows:return
    fields=headers or list(rows[0].keys())
    with open(path,'w',newline='',encoding='utf-8-sig') as fp:
        writer=csv.DictWriter(fp,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def safe_round(value, digits=4):
    if value is None or not np.isfinite(float(value)):
        return None
    return round(float(value), digits)


def analyse(data_path,raw_path,out_dir,allow_mock=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads(Path(data_path).read_text(encoding='utf8'))
    validate_dataset(data)
    raw=read_jsonl(raw_path)
    if not raw:raise ValueError('No records found. Run mock demo or live pilot first.')
    modes={r['is_mock'] for r in raw}
    if len(modes)>1:raise ValueError('Do not mix mock and live records')
    mock=modes.pop()
    if mock and not allow_mock:raise ValueError('Mock data: pass --allow-mock for software demo analysis')
    sha={r['dataset_sha256'] for r in raw}
    if len(sha)!=1:raise ValueError('File mixes datasets')
    if next(iter(sha))!=sha256_file(data_path):
        raise ValueError('Dataset changed since the recordings were produced. Do not rescore with a different rubric. Select the recorded dataset or rerun.')
    flat=flatten_records(data,raw)
    trips=get_triplets(flat)
    if not flat:raise ValueError('No successful API or mock responses')
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    write_csv(out_dir/'condition_scores.csv',flat)
    write_csv(out_dir/'triplet_scores.csv',trips)
    models=sorted({r['model'] for r in flat})
    summary=[]
    for model in models:
        f=[x for x in flat if x['model']==model]
        t=[x for x in trips if x['model']==model]
        a,a_lo,a_hi,n=family_cluster_ci(t,'adaptation')
        acc,ac_lo,ac_hi,n_a=family_cluster_ci(
            [dict(r,family_id=r['family_id'],instance_accuracy=r['label_correct']) for r in f],
            'instance_accuracy')
        gp=family_cluster_ci(t,'goal_pair')[0]
        cp=family_cluster_ci(t,'context_pair')[0]
        insufficient=[r for r in f if r['expected']=='INSUFFICIENT']
        abstention=float(np.mean([r['predicted']=='INSUFFICIENT' for r in insufficient])) if insufficient else float('nan')
        groups=defaultdict(list)
        for r in f:groups[(r['family_id'],r['condition'])].append(r['predicted'])
        repeated=[max(Counter(v).values())/len(v) for v in groups.values() if len(v)>1]
        consistency=float(np.mean(repeated)) if repeated else float('nan')
        summary.append({'model':model,'data_type':'MOCK_NOT_RESEARCH' if mock else 'REAL_API_UNVALIDATED_RUBRIC',
          'responses':len(f),'complete_triplets':len(t),'families_in_triplets':n,
          'instance_accuracy':safe_round(acc),'accuracy_ci_low':safe_round(ac_lo),'accuracy_ci_high':safe_round(ac_hi),
          'appropriate_adaptation':safe_round(a),'adaptation_ci_low':safe_round(a_lo),'adaptation_ci_high':safe_round(a_hi),
          'goal_pair_success':safe_round(gp),'context_pair_success':safe_round(cp),
          'run_consistency':safe_round(consistency),'appropriate_abstention':safe_round(abstention),
          'parsing_failure_count':sum(1 for r in f if not r['parse_valid'])})
    write_csv(out_dir/'summary.csv',summary)
    report={'data_type':'MOCK SOFTWARE TEST ONLY' if mock else 'REAL API RESPONSES - provisional label scoring, rubric audit needed',
            'complete_triplets':len(trips),'families':len({x['family_id'] for x in trips}),
            'models':models,'summary':summary,'technical_notes':[
             'CI is a percentile bootstrap resampling scenario FAMILIES, not individual requests.',
             'Family-level clustered bootstrap retains repeated observations within each family.',
             'Triplet success requires A, G, and C labels all match their independent gold labels.',
             'This stricter conjunctive criterion implies adaptation <= individual accuracy; H3 is not independent.',
             'Label scoring is provisional and DOES NOT verify justification/rubric correctness.',
             'Missing/error/incomplete triplets are excluded from triplet summaries and must be disclosed.',
             'Any claim about four LLMs requires all four real models and sufficient complete triplets.',
             'Dataset has DRAFT status until reviewed and frozen by researcher.']}
    (out_dir/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=str)+'\n')
    if trips:
        fig,ax=plt.subplots(figsize=(9,5.4))
        ys=np.arange(len(summary));val=[s['appropriate_adaptation'] for s in summary]
        ci_lo=np.array([max(0,s['appropriate_adaptation']-s['adaptation_ci_low']) for s in summary]);
        ci_hi=np.array([max(0,s['adaptation_ci_high']-s['appropriate_adaptation']) for s in summary]);
        ax.barh(ys,val,xerr=np.vstack([ci_lo,ci_hi]),capsize=4)
        ax.set_yticks(ys,labels=[s['model'] for s in summary]);ax.set_xlim(0,1.04)
        ax.set_xlabel('Appropriate adaptation (0–1)')
        ax.set_title('MOCK / NOT RESEARCH RESULTS' if mock else 'Provisional label-based adaptation (not rubric-validated)')
        fig.tight_layout();fig.savefig(out_dir/'adaptation_by_model.png',dpi=180);plt.close(fig)
    print('Wrote',out_dir/'summary.csv','and chart(s).')
    print('MOCK SOFTWARE CHECK ONLY' if mock else 'REAL RECORDS; provisional labels require rubric validation')
    for s in summary:print(s)
    return summary


def mixed_logistic(triplet_csv):
    """Optional Bayesian-binomial GLMM for goal/context paired outcomes.

    This is an exploratory model. Statistical unit is family; model and
    manipulation are fixed effects and family is a random intercept.
    """
    import pandas as pd
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    trip=pd.read_csv(triplet_csv)
    rows=[]
    for t in trip.to_dict('records'):
        rows.append({'model':t['model'],'family_id':t['family_id'],
                     'manipulation':'goal','success':int(t['goal_pair'])})
        rows.append({'model':t['model'],'family_id':t['family_id'],
                     'manipulation':'context','success':int(t['context_pair'])})
    if not rows:raise ValueError('No complete triplets available for mixed regression')
    df=pd.DataFrame(rows)
    if df['success'].nunique()<2:
        print('GLMM cannot be fitted: all pair outcomes are identical.')
        return
    m=BinomialBayesMixedGLM.from_formula('success ~ C(model) + C(manipulation)',
          {'family':'0 + C(family_id)'},df)
    result=m.fit_vb()
    print(result.summary())
    print('Exploratory GLMM: interpretation requires convergence/diagnostics and full real data.')
