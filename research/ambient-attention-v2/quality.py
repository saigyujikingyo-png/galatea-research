"""Aggregate only frozen test results, not dev or partially scored artifacts."""
import argparse,hashlib,json
from pathlib import Path
SEEDS=(73,101,137);ARMS=('A','B','C','D')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def aggregate(root):
    root=Path(root);manifestpath=root/'data/test.json';manifest=json.loads(manifestpath.read_text(encoding='utf8'))
    if manifest['split']!='test' or manifest['count']!=1024 or manifest['groupCount']!=256 or not manifest['completeSplit']:raise ValueError('TEST_MANIFEST')
    if sha(root/'data/test.npz')!=manifest['sha256']:raise ValueError('TEST_DATA_HASH')
    frozen=json.loads((root/'frozen-models-before-test.json').read_text(encoding='utf8'));items={}
    for seed in SEEDS:
        for arm in ARMS:
            key=f'{arm}-{seed}';path=root/'runs'/('score-'+key)/'result.json';score=json.loads(path.read_text(encoding='utf8'))
            if score['status']!='COMPLETE' or score['dataSha256']!=manifest['sha256'] or score['manifestSha256']!=sha(manifestpath):raise ValueError('SCORE_BINDING')
            if score['modelSha256']!=frozen['models'][key] or score['arm']!=arm or score['seed']!=seed:raise ValueError('MODEL_BINDING')
            if score['classwise']['groups']!=256 or score['classwise']['scenes']!=1024:raise ValueError('SCORE_COUNTS')
            if sha(path.parent/'traces.npz')!=score['traceSha256']:raise ValueError('TRACE_BINDING')
            items[key]={'scoreSha256':sha(path),'quality':score['classwise']['quality'],'classes':score['classwise']['classes']}
    return {'quality':'PASS' if all(items[f'D-{s}']['quality']=='PASS' for s in SEEDS) else 'FAIL','primaryArm':'D','items':items,
        'testManifestSha256':sha(manifestpath),'testDataSha256':manifest['sha256'],'note':'Engineering completion and scientific quality are separate; all original negatives retained.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=aggregate(a.root)
    Path(a.out).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf8');print(json.dumps({'quality':r['quality']}))
