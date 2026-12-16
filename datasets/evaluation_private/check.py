"""Private evaluator. Execute untrusted code only inside an external sandbox."""
from pathlib import Path
import argparse, json, importlib.util, subprocess, sys, tempfile, re, unicodedata
from decimal import Decimal
ROOT=Path(__file__).resolve().parent

def read_case(case_id):
    if not re.fullmatch(r"S[1-6]-[0-9]{2}",case_id): raise ValueError("invalid case ID")
    return json.loads((ROOT/'cases'/f'{case_id}.json').read_text())

def normalize(v):
    return ' '.join(unicodedata.normalize('NFKC',str(v)).strip().casefold().split()).rstrip('.')

def answer_pass(case, answer):
    return case['expected_answer'] is not None and normalize(case['expected_answer']) == normalize(answer)

def source_precision(case, items):
    # items: list of source-ID lists; unmappable items are None. Caller audits content relevance.
    if any(x is None for x in items): return None
    if not items: return 0.0
    relevant=set(case['relevant_source_ids'])
    return sum(bool(relevant.intersection(x)) for x in items)/len(items)

def relationship_counts(case, triples):
    def canon(t): return tuple(normalize(t[k]) for k in ('subject','predicate','object'))
    expected={canon(t) for t in case.get('expected_relationships',[])}
    actual={canon(t) for t in triples}
    return {'correct':len(expected & actual),'returned':len(actual),'expected':len(expected)}

def decode(value):
    if isinstance(value,dict):
        if '$decimal' in value: return Decimal(value['$decimal'])
        if '$set' in value: return set(value['$set'])
    return value

def run_vectors(case, workspace):
    t=case['code_test']; p=Path(workspace)/f"{t['module']}.py"
    spec=importlib.util.spec_from_file_location(t['module'],p)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    fn=getattr(mod,t['function']); results=[]
    for i,v in enumerate(t['vectors']):
        try:
            out=fn(*(decode(a) for a in v['args']))
            expected=decode(v.get('expected'))
            passed='raises' not in v and type(out) is type(expected) and out==expected
            results.append({'vector':i,'pass':passed,'actual':repr(out),'conclusive':True})
        except Exception as exc:
            passed=type(exc).__name__==v.get('raises')
            results.append({'vector':i,'pass':passed,'actual':type(exc).__name__,'conclusive':passed or not isinstance(exc,(NotImplementedError,NameError,TypeError,AttributeError,ImportError))})
    return {'case_id':case['case_id'],'pass':all(r['pass'] for r in results),'vectors':results}

def isolated_run(case_id,workspace):
    try:
        p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker','--case',case_id,'--workspace',str(Path(workspace).resolve())],capture_output=True,text=True,timeout=10)
        if p.returncode: return {'case_id':case_id,'pass':False,'error':p.stderr[-1500:] or 'worker failed'}
        return json.loads(p.stdout)
    except (subprocess.TimeoutExpired,ValueError) as e: return {'case_id':case_id,'pass':False,'error':type(e).__name__}

def self_test():
    solutions=json.loads((ROOT/'reference_implementations.json').read_text()); results=[]
    with tempfile.TemporaryDirectory() as tmp:
        for cid,source in sorted(solutions.items()):
            case=read_case(cid); module=case['code_test']['module']
            (Path(tmp)/f'{module}.py').write_text('from decimal import Decimal\n'+source+'\n')
            results.append(isolated_run(cid,tmp))
    return results

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--worker',action='store_true'); p.add_argument('--case'); p.add_argument('--workspace'); a=p.parse_args()
    if a.self_test:
        results=self_test(); print(json.dumps(results,indent=2)); return 0 if all(x['pass'] for x in results) else 1
    if not a.case or not a.workspace: p.error('--case and --workspace required')
    result=run_vectors(read_case(a.case),a.workspace) if a.worker else isolated_run(a.case,a.workspace)
    print(json.dumps(result,indent=2)); return 0 if a.worker or result['pass'] else 1
if __name__=='__main__': sys.exit(main())
