import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from commonsense_lab.experiment import (build_prompt,parse_answer,validate_dataset,
                                        flatten_records,read_jsonl)
from commonsense_lab.analysis import get_triplets,family_cluster_ci

DATA=json.loads((ROOT/'data'/'scenarios.json').read_text(encoding='utf8'))

def test_dataset_40_120_balanced_categories():
    assert len(DATA['families'])==40
    assert list(sorted(validate_dataset(DATA).values()))==[8]*5

def test_controlled_single_changes():
    for f in DATA['families']:
        a=f['conditions']['A'];g=f['conditions']['G'];c=f['conditions']['C']
        assert g['context']==a['context'] and g['goal']!=a['goal']
        assert c['goal']==a['goal'] and c['context']!=a['context']

def test_gold_answer_not_leaked_into_prompt():
    f=DATA['families'][0];text=build_prompt(f,'A')
    assert f['conditions']['A']['rubric'] not in text
    assert 'ANSWER: YES or NO or INSUFFICIENT' in text

def test_parse_standard_and_json_and_failure():
    assert parse_answer('ANSWER: NO\nREASON: Needs vehicle.')['answer']=='NO'
    assert parse_answer('{"answer":"yes", "reason":"It works"}')['answer']=='YES'
    assert parse_answer('Maybe') ['answer'] is None

def test_strict_triplet_require_all_three_correct():
    flat=[]
    for cond,correct in [('A',1),('G',1),('C',0)]:
        flat.append({'model':'m','family_id':'F','repeat':1,'condition':cond,
                     'label_correct':correct,'expected':'YES','predicted':'YES' if correct else 'NO',
                     'category':'x','is_mock':True})
    out=get_triplets(flat)
    assert len(out)==1 and out[0]['adaptation']==0
    assert out[0]['goal_pair']==1 and out[0]['context_pair']==0

def test_family_cluster_bootstrap_same_values():
    arr=[{'family_id':str(i),'adaptation':1} for i in range(5)]
    assert family_cluster_ci(arr,'adaptation')[:3]==(1.,1.,1.)
