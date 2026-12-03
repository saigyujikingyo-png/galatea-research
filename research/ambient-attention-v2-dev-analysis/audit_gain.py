"""Read existing train/dev pairs to audit full-episode gain, without inference or fitting."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def stats(x):
    x=np.asarray(x,float)
    return {'count':int(x.size),'min':float(x.min()),'p01':float(np.quantile(x,.01)),
            'median':float(np.median(x)),'p99':float(np.quantile(x,.99)),'max':float(x.max())} if x.size else {'count':0}

def run(data_root):
    results={}
    for name in ('train-ordinary','train-hard','dev'):
        path=Path(data_root)/(name+'.npz');manifest=json.loads(path.with_suffix('.json').read_text())
        assert manifest['split'] in ('train','dev')
        with np.load(path,allow_pickle=False) as z:
            x=z['x'];power=z['power'];presence=z['presence'];valid=z['valid']
        prefixes=[];contrast={str(c):[] for c in range(4)}
        for group in range(manifest['groupCount']):
            a,b=4*group,4*group+2;m=manifest['episodes'][b];c=m['target']
            time=np.arange(x.shape[1]);before=(time>=2)&(time<m['onset'])&(valid[a]>0)&(valid[b]>0)
            assert not presence[a,before,c].any() and not presence[b,before,c].any()
            selected=before[:,None]&(power[a]>1e-12)&(power[b]>1e-12)
            delta=20*(x[b]-x[a])
            if selected.any():
                values=delta[selected];prefixes.append({'group':group,'target':c,'frames':int(before.sum()),
                    'gainDifferenceDb':float(np.median(values)),'gainSpreadDb':float(values.max()-values.min())})
            target_present=(presence[b,:,c]>0)&(presence[a,:,c]==0)&(valid[a]>0)&(valid[b]>0)
            contrast[str(c)].extend(np.max(abs(x[b]-x[a]),axis=-1)[target_present].tolist())
        results[name]={'groups':manifest['groupCount'],'prefixes':prefixes,
            'prefixGainDifferenceDb':stats([v['gainDifferenceDb'] for v in prefixes]),
            'prefixMaxGainSpreadDb':max(v['gainSpreadDb'] for v in prefixes),
            'prefixAbsoluteGainAtLeast01Db':sum(abs(v['gainDifferenceDb'])>=.1 for v in prefixes),
            'oppositeLabelPairedFeatureMaxAbs':{c:{**stats(v),'exactlyEqual':int(np.count_nonzero(np.array(v)==0)),
                'withinFrozenNumericTolerance':int(np.count_nonzero(np.array(v)<=2e-5))} for c,v in contrast.items()}}
    return {'scope':'existing train/dev arrays only; no model, optimizer or heldout test','datasets':results,
        'caveat':'Counterfactual prefix gain proves a future-dependent generator transformation, not a model reading future samples or a measured exploitation rate.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    r=run(a.data_root);out=Path(a.out)
    with out.open('x',encoding='utf8',newline='\n') as f:f.write(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{n:v for n,v in x.items() if n!='prefixes'} for k,x in r['datasets'].items()}))
