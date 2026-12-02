"""Command-line entry point. Run from the project root: python main.py --help."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from commonsense_lab.experiment import (run_experiment,validate_dataset,export_manual_review,
                                        agreement_from_csv,judge_responses,judge_agreement_from_csv)
from commonsense_lab.analysis import analyse,mixed_logistic

ROOT=Path(__file__).resolve().parent
DEFAULT_DATA=ROOT/'data'/'scenarios.json'


def main():
    parser=argparse.ArgumentParser(description='COMP702 minimal-triplet research pipeline')
    cmd=parser.add_subparsers(dest='command',required=True)
    v=cmd.add_parser('validate',help='Check dataset structure and split controls')
    v.add_argument('--data',default=DEFAULT_DATA)
    r=cmd.add_parser('run',help='Run a synthetic demo OR perform real live API requests')
    r.add_argument('--data',default=DEFAULT_DATA)
    r.add_argument('--mode',choices=['mock','live'],required=True)
    r.add_argument('--models',nargs='+',help='OpenRouter model IDs in live mode')
    r.add_argument('--runs',type=int,default=1)
    r.add_argument('--families',type=int,default=5,help='First N families (default: 5)')
    r.add_argument('--output',help='JSONL path (defaults depend on mode)')
    r.add_argument('--pilot',action='store_true',help='Allow max five DRAFT families with real calls')
    r.add_argument('--temperature',type=float,default=0.2)
    r.add_argument('--max-tokens',type=int,default=200)
    a=cmd.add_parser('analyze',help='Score and draw figures using existing response records')
    a.add_argument('--data',default=DEFAULT_DATA)
    a.add_argument('--input',required=True)
    a.add_argument('--out-dir',default=ROOT/'outputs'/'analysis')
    a.add_argument('--allow-mock',action='store_true')
    m=cmd.add_parser('review-sheet',help='Generate a stratified researcher scoring CSV')
    m.add_argument('--data',default=DEFAULT_DATA)
    m.add_argument('--input',required=True)
    m.add_argument('--output',default=ROOT/'outputs'/'manual_review.csv')
    m.add_argument('--per-category',type=int,default=8)
    k=cmd.add_parser('agreement',help='Cohen kappa between manual and automatic label scores')
    k.add_argument('--input',required=True)
    j=cmd.add_parser('judge',help='Optional real LLM rubric judge on stratified live responses')
    j.add_argument('--data',default=DEFAULT_DATA)
    j.add_argument('--input',required=True)
    j.add_argument('--output',default=ROOT/'outputs'/'llm_judge_review.csv')
    j.add_argument('--model',required=True)
    j.add_argument('--limit',type=int,default=20)
    ja=cmd.add_parser('judge-agreement',help='Compare manually scored reference vs LLM rubric judge')
    ja.add_argument('--input',required=True)
    gl=cmd.add_parser('mixed-logistic' ,help='Optional Bayesian mixed-effects model (requires complete triplets)')
    gl.add_argument('--input',required=True)
    f=cmd.add_parser('freeze',help='Only after human review: approve and hash dataset')
    f.add_argument('--data',default=DEFAULT_DATA)
    f.add_argument('--confirm-manually-reviewed-all-40',action='store_true')
    args=parser.parse_args()
    if args.command=='validate':
        data=json.loads(Path(args.data).read_text(encoding='utf8'))
        print('Valid:',validate_dataset(data));print('Dataset status:',data['data_status'])
    elif args.command=='run':
        mock=args.mode=='mock'
        models=args.models or (['mock-high','mock-medium'] if mock else [])
        target=args.output or (ROOT/'outputs'/('mock_responses.jsonl' if mock else 'pilot_live_responses.jsonl'))
        run_experiment(args.data,target,models,args.runs,args.families,mock,args.pilot,
                       args.temperature,args.max_tokens)
    elif args.command=='analyze':analyse(args.data,args.input,args.out_dir,args.allow_mock)
    elif args.command=='review-sheet':export_manual_review(args.data,args.input,args.output,args.per_category)
    elif args.command=='agreement':agreement_from_csv(args.input)
    elif args.command=='mixed-logistic':mixed_logistic(args.input)
    elif args.command=='judge':judge_responses(args.data,args.input,args.output,args.model,args.limit)
    elif args.command=='judge-agreement':judge_agreement_from_csv(args.input)
    elif args.command=='freeze':
        if not args.confirm_manually_reviewed_all_40:
            raise SystemExit('Refusing to freeze: first review every rubric/answer, then use the explicit confirmation flag.')
        p=Path(args.data);data=json.loads(p.read_text(encoding='utf8'))
        validate_dataset(data)
        for family in data['families']:family['review_status']='RESEARCHER_APPROVED'
        data['data_status']='RESEARCHER_APPROVED_FROZEN'
        p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
        from commonsense_lab.experiment import sha256_file
        print('FROZEN dataset hash:',sha256_file(p))
        print('IMPORTANT: this command does not verify actual research quality. Your confirmation is a scholarly responsibility.')

if __name__=='__main__':main()
