"""Evaluate the preregistered synthetic gates; never tune or overwrite a result."""
import argparse,hashlib,json,re
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save_json(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def test_binding(path,expected_sha256=None):
    """Bind this fixed 144-scene study to its original, trusted test manifest."""
    raw=Path(path).read_bytes();manifest_sha=hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and manifest_sha!=expected_sha256:
        raise RuntimeError("TEST_MANIFEST_HASH")
    manifest=json.loads(raw)
    if manifest.get("split")!="test":raise RuntimeError("TEST_MANIFEST_SPLIT")
    count=manifest.get("count");episodes=manifest.get("episodes")
    if type(count) is not int or count!=144 or not isinstance(episodes,list) or len(episodes)!=count:
        raise RuntimeError("TEST_MANIFEST_COUNT")
    data_sha=manifest.get("sha256")
    if not isinstance(data_sha,str) or re.fullmatch(r"[0-9a-f]{64}",data_sha) is None:
        raise RuntimeError("TEST_MANIFEST_DATA_HASH")
    return {"manifestSha256":manifest_sha,"split":"test","count":count,"dataSha256":data_sha}


def summarize(root,scores_root=None,test_manifest=None,test_manifest_sha256=None):
    root=Path(root);runs=root/'runs';scores=Path(scores_root) if scores_root else runs
    if test_manifest is not None and test_manifest_sha256 is None:
        raise RuntimeError('EXTERNAL_TEST_MANIFEST_REQUIRES_SHA256')
    binding=test_binding(test_manifest if test_manifest is not None else root/'data/test.json',test_manifest_sha256)
    freeze=json.loads((root/'frozen-models-before-test.json').read_text())
    allmetrics={};gates={}
    for name,digest in freeze['models'].items():
        if sha(runs/name/'model.pt')!=digest:raise RuntimeError('MODEL_CHANGED '+name)
        fit=json.loads((runs/name/'result.json').read_text())
        scored=json.loads((scores/('score-'+name)/'result.json').read_text())
        if scored.get('status')!='COMPLETE':raise RuntimeError('SCORE_NOT_COMPLETE '+name)
        if scored.get('dataSha256')!=binding['dataSha256']:raise RuntimeError('WRONG_TEST_DATA '+name)
        if scored['modelSha256']!=digest:raise RuntimeError('WRONG_SCORE '+name)
        cold=json.loads((runs/('cold-'+name+'.json')).read_text())
        allmetrics[name]={'test':scored['metrics'],'absentQuery':scored['absentQuery'],
            'consumer':scored['consumer'],'initialDev':fit['initialDev'],'dev':fit['dev'],
            'peakAllocatedBytes':fit['peakAllocatedBytes'],'fitSeconds':fit['wallSeconds'],
            'coldStatus':cold['status']}
    for seed in (17,29):
        f=allmetrics[f'full-{seed}'];n=allmetrics[f'no_query-{seed}'];r=allmetrics[f'reset_state-{seed}']
        m=f['test'];query_delta=m['active']['f1']-n['test']['active']['f1']
        memory_delta=m['passive']['f1']-r['test']['passive']['f1']
        checks={'activeRecall':m['active']['recall']>=.85,'passiveRecall':m['passive']['recall']>=.75,
            'absentQueryFalseFocus':f['absentQuery']['falseFocusRate']<=.10,
            'activeFPR':m['active']['falsePositiveRate']<=.10,'passiveFPR':m['passive']['falsePositiveRate']<=.10,
            'queryAdvantage':query_delta>=.10,'temporalAdvantage':memory_delta>=.05}
        gates[str(seed)]={'checks':checks,'pass':all(checks.values()),'activeF1DeltaVsNoQuery':query_delta,
                         'passiveF1DeltaVsReset':memory_delta}
    return {'quality':'PASS' if all(v['pass'] for v in gates.values()) else 'FAIL','gates':gates,'models':allmetrics,'heldout':binding,
        'acceptance':'synthetic auditory prototype only; not real rooms, emotional benefit or production activation'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--scores-root')
    p.add_argument('--test-manifest');p.add_argument('--test-manifest-sha256');a=p.parse_args()
    if Path(a.out).exists():raise RuntimeError('EXISTING_RESULT')
    result=summarize(a.root,a.scores_root,a.test_manifest,a.test_manifest_sha256);save_json(a.out,result);print(json.dumps(result))
