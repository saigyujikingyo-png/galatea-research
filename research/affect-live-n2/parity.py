"""CPU-only n2 export parity: actual PyTorch GRUCell vs canonical TypeScript.

Inputs JSON: {format:'affect-live-n2-parity-inputs-v1', sourceSha256:{all SOURCE_PATHS},
 runtime:{python,torch,node}, artifacts:[{id,manifestPath,manifestSha256,weightsPath,weightsSha256}]}.
All artifact paths are explicit absolute paths. Never discovers models, opens data or trains.
CLI: --source-root ROOT --inputs JSON --inputs-sha256 SHA --node NODE --output NEWDIR.
Alternatively --self-test creates three new, explicitly untrained numeric artifacts in NEWDIR.
Root must first create INDEX and bind TEMP/TMP/TMPDIR to its separate test directory.
Thresholds retain the previous native oracle: FP64 1e-10, FP32 2e-5 (atol and rtol).
The original n1 format is not covered. TS exposes no gain values; compare their effects
through every hidden/output coordinate and report Python gain diagnostics separately.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

SOURCE_PATHS=('research/affect-live-n2/parity.py','research/affect-live-n2/parity.ts',
    'research/affect-live-n2/model.py','research/affect-live-n2/CONTRACT.md',
    'src/affect-live-network-n2.ts','src/affect-live-state.ts',
    'research/affect-live-n2/input_units.py','src/affect-n2-unit-scaling.ts',
    'src/visual-neural-input.ts','src/sensory-validation.ts')
TOL={'float64':{'atol':1e-10,'rtol':1e-10},'float32':{'atol':2e-5,'rtol':2e-5}}
LIMIT_SECONDS=120
NODE_LIMIT_SECONDS=60
GROUPS={'native19':19,'B12':12,'D6':6,'E64':64,'T15':15,'P16':16,'A12':12,'V12':12}
FLOAT_FIELDS=('hidden','probabilities','excessRaw','excess','modulation')
CLOCK_FIELDS=('atMs','lastEventMs','lastExternalMs')


def require(ok,code):
    if not ok:raise ValueError(code)


def sha(data):return hashlib.sha256(data).hexdigest()


def read_json(path):
    def pairs(items):
        out={}
        for key,value in items:
            require(key not in out,'DUPLICATE_JSON_KEY');out[key]=value
        return out
    return json.loads(Path(path).read_text(encoding='utf8'),object_pairs_hook=pairs,
        parse_constant=lambda _:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def write_json(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2);f.write('\n')


def source_pins(root):return {p:sha((root/p).read_bytes()) for p in SOURCE_PATHS}


def import_model(root):
    spec=importlib.util.spec_from_file_location('_n2_parity_model',root/'research/affect-live-n2/model.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def group(manifest,name,variant=0,age=0,mask_mode='all',own=False,measurement=None):
    n=GROUPS[name]
    values=[math.sin((i+1)*.37+variant*.41)*.7 for i in range(n)]
    if name=='native19':values=([0.0]*6+[.1] if own else [1.0]+[0.0]*6)+[.1,.2,.3,.4,.5,.6]+[1.0]*6
    mask=[False]*n if mask_mode=='none' else [i%3!=1 for i in range(n)] if mask_mode=='some' else [True]*n
    if name=='T15':
        # Explicit synthetic task result; not an acoustic or external-stimulus surrogate.
        values=[1.,0.,1.,1.]+[0.,0.,1.,0.,0.,0.,0.]+[1.,.5,.25,.75]
    if name=='P16':values=[.7,.4,math.sin(variant),math.cos(variant),.5,.6,86400.,1200.,.3,600.,200000.,3600.,1.,0.,0.,0.]
    if name=='A12':values=[(math.sin(i*.37+variant)+1)/2 for i in range(12)]
    if name=='V12':values=[.4,.6,.2,.7,.5,.3,.1,-.6,.2,.1,-.2,.25]
    if mask_mode=='none':values=[19.0+i for i in range(n)] # finite masked data must contribute zero, not its magnitude.
    if name=='V12':values=[v if known else 0.0 for v,known in zip(values,mask,strict=True)]
    result={'sourceVersion':manifest['sourceVersions'][name],'values':values,'mask':mask,'ageMs':age}
    if manifest.get('measurementProfile')=='source-sample-v1' and name in ('B12','D6','P16','A12','V12'):
        require(measurement is not None,'PARITY_MEASUREMENT_ID');result['measurement']=dict(measurement)
    return result


def traces_for(manifest):
    start=1_000_000
    sequence={'B12':0,'D6':0,'P16':0,'A12':0,'V12':0}
    def ev(offset,names,external=False,age=0,mask_mode='all',own=False):
        groups={}
        for name in names:
            measurement=None
            if manifest.get('measurementProfile')=='source-sample-v1' and name in sequence:
                # Ordinal of this explicitly generated synthetic measurement, never a timestamp-derived ID.
                sequence[name]+=1
                measurement={'sourceEpoch':'synthetic-parity-'+name,'sampleSeq':sequence[name]}
            groups[name]=group(manifest,name,offset/1000,age,mask_mode,own,measurement)
        return {'arrivalMs':start+offset,'externalStimulus':external,'groups':groups}
    e=[ev(50,['native19'],True),ev(550,['B12'],age=400),ev(575,['D6'],age=None),
       ev(800,['B12'],mask_mode='none'),ev(900,['native19'],mask_mode='some'),
       ev(2000,['B12'],age=1500),ev(2000,['D6'],age=100),
       ev(5000,['B12','D6'],age=10000),ev(15000,['native19'],own=True)]
    if manifest['e64Binding'] is not None:e.insert(5,ev(950,['E64'],age=600))
    if manifest.get('taskFeedbackProfile')=='observed-task-v1':
        e.insert(4,ev(850,['T15'],age=None))
        e.insert(next(i for i,v in enumerate(e) if v['arrivalMs']==start+2000),ev(2000,['T15'],age=None,mask_mode='some'))
    if manifest.get('physiologyProfile')=='P16-v1':
        e.extend([ev(1000,['P16']),ev(10000,['P16'],mask_mode='some'),ev(12000,['P16'],mask_mode='none')])
    if manifest.get('ambientProfile')=='A12-v1':
        e.extend([ev(1000,['A12']),ev(9000,['A12'],age=100)])
    if manifest.get('visualProfile')=='V12-frame-v1':
        e.extend([ev(1100,['V12']),ev(8500,['V12'],age=None),ev(9500,['V12'],mask_mode='some')])
    if manifest.get('physiologyProfile') or manifest.get('ambientProfile') or manifest.get('visualProfile'):
        e.sort(key=lambda v:v['arrivalMs'])
    if manifest.get('writeProfile') == 'source-time-split-v1':
        # A genuinely new same-time sample still writes fast; repeated identity does not.
        e.append(ev(2000,['B12'],age=None))
        first_b = next(v for v in e if set(v['groups']) == {'B12'})
        e.append({**first_b,'arrivalMs':start+2500,
                  'groups':{'B12':{**first_b['groups']['B12'],'ageMs':1950}}})
        e.sort(key=lambda v:v['arrivalMs'])
    each=[{'label':'initial','toMs':start,'events':[]}]
    for i,event in enumerate(e):each.append({'label':f'event-{i}','toMs':event['arrivalMs'],'events':[event]})
    each.extend([{'label':'hold-120s','toMs':start+120050,'events':[]},
       {'label':'own-and-dense-600s','toMs':start+600050,
        'events':[ev(600050,['native19'],own=True),ev(600050,['D6'])]},
       {'label':'external-renews','toMs':start+600100,'events':[ev(600100,['B12'],True)]},
       {'label':'renewed-hold','toMs':start+720100,'events':[]},
       {'label':'renewed-zero','toMs':start+1200100,'events':[]},
       {'label':'long-gap','toMs':start+7200000,'events':[]}])
    # Same chronological events, different query placement; last rows have the same semantic state.
    one=[{'label':'final','toMs':start+120050,'events':e}]
    split=[{'label':'empty-prefix','toMs':start+25,'events':[]}]
    for event in e:split.append({'label':f"at-{event['arrivalMs']}",'toMs':event['arrivalMs'],'events':[event]})
    split.extend([{'label':'empty-mid','toMs':start+60000,'events':[]},
                  {'label':'final','toMs':start+120050,'events':[]}])
    return [{'id':'mixed','startMs':start,'calls':each},
            {'id':'one-read','startMs':start,'calls':one},
            {'id':'split-reads','startMs':start,'calls':split}]


def validate_inputs(inputs,root):
    require(set(inputs)=={'format','sourceSha256','runtime','artifacts'},'INPUT_FIELDS')
    require(inputs['format']=='affect-live-n2-parity-inputs-v1','INPUT_FORMAT')
    require(inputs['sourceSha256']==source_pins(root),'SOURCE_HASH')
    require(set(inputs['runtime'])=={'python','torch','node'},'RUNTIME_FIELDS')
    require(isinstance(inputs['artifacts'],list) and 1<=len(inputs['artifacts'])<=32,'ARTIFACT_COUNT')
    ids=set()
    for a in inputs['artifacts']:
        require(set(a)=={'id','manifestPath','manifestSha256','weightsPath','weightsSha256'},'ARTIFACT_FIELDS')
        require(isinstance(a['id'],str) and a['id'] and a['id'] not in ids,'ARTIFACT_ID');ids.add(a['id'])
        for path_key,hash_key in [('manifestPath','manifestSha256'),('weightsPath','weightsSha256')]:
            p=Path(a[path_key]);require(p.is_absolute(),'ABSOLUTE_ARTIFACT_PATH')
            require(sha(p.read_bytes())==a[hash_key],'ARTIFACT_HASH')
        manifest=read_json(a['manifestPath']);require(manifest.get('format') in ('affect-live-n2','affect-live-n2-prior-v1'),'N1_NOT_COVERED')
        require(manifest.get('weightsSha256')==a['weightsSha256'],'MANIFEST_WEIGHT_HASH')


def self_test_inputs(root,out,model,torch,node_version):
    artifacts=[]
    for index,(identifier,h,d,l,mode) in enumerate([
        ('analytic-fixed',1,2,1,'fixed'),('analytic-learned-stacked',3,4,2,'learned'),('analytic-b40',1,1,1,'fixed'),
        ('prior-fixed',1,2,1,'fixed'),('prior-learned-stacked',3,4,2,'learned')]):
        torch.manual_seed(90+index)
        cfg={'hidden':h,'projection':d,'layers':l,'gainMode':mode,
             'sourceVersions':{n:'synthetic-'+n+'/1' for n in GROUPS if n not in ('T15','P16','A12','V12')},'e64Binding':None}
        if identifier.startswith('prior-'):
            cfg['readoutBaseline']={'estimator':'scene-macro-known-v1','probabilities':[.2,.3,.8,.1,.2,.4,.1],
                'trainManifestSha256':sha(b'synthetic-parity-train-manifest'),
                'labelRuleSha256':sha(b'synthetic-parity-label-rule')}
        m=model.LiveN2(cfg)
        with torch.no_grad():
            if mode=='learned':
                for g in m.groups.values():
                    g.gainProjection.copy_(torch.tensor([.03*math.sin(i+1) for i in range(d)]))
                    g.gainHidden.copy_(torch.tensor([.02*math.cos(i+1) for i in range(h)]))
                    g.gainAgeKnown.fill_(.11);g.gainObservedFraction.fill_(-.07);g.gainBias.fill_(.05)
            if identifier=='analytic-b40':
                for p in m.parameters():p.zero_()
                m._native_tau=True;m.taus[0].fill_(30000)
                m.cells[0].bias_ih[2]=20;m.cells[0].bias_hh[2]=.25
                m.heads.weight.fill_(2);m.heads.bias.fill_(40)
        directory=out/identifier;info=model.export_native(directory,m)
        artifacts.append({'id':identifier,'manifestPath':str(directory/'manifest.json'),
            'manifestSha256':info['manifestSha256'],'weightsPath':str(directory/'weights.f32'),
            'weightsSha256':info['weightsSha256']})
    return {'format':'affect-live-n2-parity-inputs-v1','sourceSha256':source_pins(root),
        'runtime':{'python':platform.python_version(),'torch':torch.__version__,'node':node_version},'artifacts':artifacts}


def torch_rows(model,item,dtype,torch,budget):
    manifest=read_json(item['manifestPath']);data=Path(item['weightsPath']).read_bytes()
    m=model.load_native(manifest,data,item['weightsSha256'],dtype=dtype).cpu().eval()
    out=[]
    with torch.no_grad():
        for trace in item['traces']:
            state=m.start(trace['startMs']);rows=[];gains=[]
            for call in trace['calls']:
                budget();state,readout,diagnostics=m.read(state,call['toMs'],call['events'])
                gains.extend(v[0].tolist() for v in diagnostics)
                rows.append({'label':call['label'],'hidden':[h[0].tolist() for h in state.hidden],
                    **{k:readout[k][0].tolist() for k in FLOAT_FIELDS if k!='hidden'},
                    'atMs':state.at_ms,'lastEventMs':state.last_event_ms,'lastExternalMs':state.last_external_ms})
            out.append({'id':trace['id'],'eventsApplied':sum(len(c['events']) for c in trace['calls']),
                        'rows':rows,'pythonGainRows':gains})
    return {'id':item['id'],'weightsSha256':item['weightsSha256'],
            'layout':model.tensor_layout(m.config),'traces':out}


def flatten(value):
    if isinstance(value,list):
        for v in value:yield from flatten(v)
    else:yield value


def compare(actual,expected,tolerance,stats,key,errors):
    a,e=list(flatten(actual)),list(flatten(expected))
    if len(a)!=len(e):errors.append({'key':key,'code':'COORDINATE_COUNT'});return
    row=stats.setdefault(key,{'coordinates':0,'maxAbsoluteError':0.,'maxToleranceRatio':0.,'failures':0})
    for i,(x,y) in enumerate(zip(a,e,strict=True)):
        row['coordinates']+=1
        if type(x) not in (int,float) or type(y) not in (int,float) or not math.isfinite(x) or not math.isfinite(y):
            row['failures']+=1
            if len(errors)<30:errors.append({'key':key,'index':i,'code':'NONFINITE_OR_TYPE'})
            continue
        delta=abs(x-y);allowed=tolerance['atol']+tolerance['rtol']*abs(y)
        row['maxAbsoluteError']=max(row['maxAbsoluteError'],delta)
        if allowed:row['maxToleranceRatio']=max(row['maxToleranceRatio'],delta/allowed)
        if delta>allowed:
            row['failures']+=1
            if len(errors)<30:errors.append({'key':key,'index':i,'actual':x,'expected':y,'allowed':allowed})


def check_oracles(result,request,tol,stats,errors,prefix):
    require(len(result['artifacts'])==len(request['artifacts']),'ARTIFACT_RESULT_COUNT')
    exact={'atol':0.,'rtol':0.}
    analytic={'atol':1e-12,'rtol':0.} if prefix in ('native','float64') else tol
    for actual,item in zip(result['artifacts'],request['artifacts'],strict=True):
        require(actual['id']==item['id'] and len(actual['traces'])==len(item['traces']),'RESULT_ID')
        for measured,trace in zip(actual['traces'],item['traces'],strict=True):
            require(measured['id']==trace['id'] and len(measured['rows'])==len(trace['calls']),'TRACE_RESULT_COUNT')
            require(measured['eventsApplied']==sum(len(c['events']) for c in trace['calls']),'EVENT_COUNT')
            last_event=last_external=trace['startMs']; seen_samples=set()
            for row,call in zip(measured['rows'],trace['calls'],strict=True):
                require(row['label']==call['label'],'READ_LABEL')
                for event in call['events']:
                    # These fixed traces use in-window IDs. A cached sample is a raw
                    # record, not another assimilation or external-stimulus renewal.
                    retained=False
                    for name,group in event['groups'].items():
                        identity=group.get('measurement')
                        if identity is None:retained=True;continue
                        key=(name,group['sourceVersion'],identity['sourceEpoch'],identity['sampleSeq'])
                        if key not in seen_samples:retained=True;seen_samples.add(key)
                    if retained:
                        last_event=event['arrivalMs']
                        if event['externalStimulus']:last_external=event['arrivalMs']
                for key,value in [('atMs',call['toMs']),('lastEventMs',last_event),('lastExternalMs',last_external)]:
                    compare([row[key]],[value],exact,stats,prefix+'/clock/'+key,errors)
                quiet=call['toMs']-last_external
                ceiling=1 if quiet<=120000 else max(0.,(600000-quiet)/480000)
                expected=[min(row['excessRaw'][i],ceiling) for i in (1,4,6)]
                compare(row['excess'],expected,analytic,stats,prefix+'/cap',errors)
                if ceiling==0:compare(row['modulation'],[.5]*5,analytic,stats,prefix+'/neutral-after-600s',errors)
        one,split=actual['traces'][1]['rows'][-1],actual['traces'][2]['rows'][-1]
        for key in FLOAT_FIELDS:compare(one[key],split[key],tol,stats,prefix+'/query-split/'+key,errors)
        if actual['id']=='analytic-b40':
            row=actual['traces'][0]['rows'][1]
            compare(row['hidden'],[[.5]],analytic,stats,prefix+'/b40-hidden',errors)
            compare(row['excessRaw'],[-math.expm1(-1)]*7,analytic,stats,prefix+'/b40-stable-excess',errors)


def run(args):
    started=time.monotonic();root=Path(args.source_root).resolve();out=Path(args.output).resolve()
    require(Path(__file__).resolve()==root/'research/affect-live-n2/parity.py','EXECUTING_SOURCE_ROOT')
    require(Path(args.node).is_absolute(),'EXPLICIT_NODE')
    for k in ('TEMP','TMP','TMPDIR'):require(os.environ.get(k) and Path(os.environ[k]).is_dir(),'TEMP_ROOT_REQUIRED')
    require(len({str(Path(os.environ[k]).resolve()) for k in ('TEMP','TMP','TMPDIR')})==1,'TEMP_ROOT_MISMATCH')
    out.mkdir(exist_ok=False)
    receipt={'format':'affect-live-n2-parity-result-v1','status':'RUNNING','pid':os.getpid(),
        'scope':'SYNTHETIC_UNTRAINED' if args.self_test else 'EXPLICIT_N2_EXPORTS',
        'n1':'NOT_COVERED','training':False,'tolerances':TOL,'comparisons':{},'errors':[],'child':None}
    child=None
    def budget():require(time.monotonic()-started<=LIMIT_SECONDS,'PARITY_DEADLINE')
    try:
        import torch
        torch.set_num_threads(1);torch.set_grad_enabled(False)
        receipt['runtime']={'python':platform.python_version(),'torch':torch.__version__}
        model=import_model(root)
        node_version=subprocess.check_output([args.node,'--version'],timeout=10,text=True).strip()
        if args.self_test:
            inputs=self_test_inputs(root,out,model,torch,node_version);input_path=out/'self-test-inputs.json'
            write_json(input_path,inputs);receipt['inputsSha256']=sha(input_path.read_bytes())
        else:
            require(args.inputs and args.inputs_sha256,'INPUTS_REQUIRED')
            require(sha(Path(args.inputs).read_bytes())==args.inputs_sha256,'INPUTS_HASH')
            inputs=read_json(args.inputs);receipt['inputsSha256']=args.inputs_sha256
        validate_inputs(inputs,root)
        require(inputs['runtime']=={**receipt['runtime'],'node':node_version},'RUNTIME_PIN')
        receipt['runtime']['node']=node_version;receipt['sourceBefore']=source_pins(root)
        request={'format':'affect-live-n2-parity-request-v1','nodeVersion':node_version,
                 'sourceSha256':inputs['sourceSha256'],'artifacts':[]}
        for item in inputs['artifacts']:
            manifest=read_json(item['manifestPath'])
            request['artifacts'].append({**item,'traces':traces_for(manifest)})
        request_path=out/'request.json';write_json(request_path,request)
        receipt['requestSha256']=sha(request_path.read_bytes());budget()
        node_out=out/'native.json'
        argv=[args.node,str(root/'research/affect-live-n2/parity.ts'),'--request',str(request_path),
              '--request-sha256',receipt['requestSha256'],'--output',str(node_out)]
        with (out/'node.stdout.log').open('xb') as stdout,(out/'node.stderr.log').open('xb') as stderr:
            child=subprocess.Popen(argv,cwd=root,stdout=stdout,stderr=stderr,env=os.environ.copy())
            receipt['child']={'argv':argv,'pid':child.pid,'timedOut':False}
            try:code=child.wait(timeout=min(NODE_LIMIT_SECONDS,max(1,LIMIT_SECONDS-(time.monotonic()-started))))
            except subprocess.TimeoutExpired:
                receipt['child']['timedOut']=True;child.kill();code=child.wait(timeout=10)
            receipt['child']['exitCode']=code
        require(code==0 and not receipt['child']['timedOut'],'NODE_FAILED')
        native=read_json(node_out)
        require(native['pid']==child.pid and native['requestSha256']==receipt['requestSha256'],'CHILD_BINDING')
        receipt['nativeSha256']=sha(node_out.read_bytes());receipt['child']['reportedPid']=native['pid']
        receipt['tsGainDiagnostics']=native['gainDiagnostics']
        check_oracles(native,request,TOL['float64'],receipt['comparisons'],receipt['errors'],'native')
        for dtype in ('float64','float32'):
            budget();actual={'artifacts':[torch_rows(model,item,getattr(torch,dtype),torch,budget) for item in request['artifacts']]}
            write_json(out/(dtype+'.json'),actual)
            for a,e in zip(actual['artifacts'],native['artifacts'],strict=True):
                require(a['id']==e['id'] and a['weightsSha256']==e['weightsSha256'] and a['layout']==e['layout'],'LAYOUT_PARITY')
                for at,et in zip(a['traces'],e['traces'],strict=True):
                    require(len(at['rows'])==len(et['rows']),'READ_COUNT')
                    for ar,er in zip(at['rows'],et['rows'],strict=True):
                        for key in FLOAT_FIELDS:compare(ar[key],er[key],TOL[dtype],receipt['comparisons'],dtype+'/'+key,receipt['errors'])
                        for key in CLOCK_FIELDS:compare([ar[key]],[er[key]],{'atol':0.,'rtol':0.},receipt['comparisons'],dtype+'/'+key,receipt['errors'])
            check_oracles(actual,request,TOL[dtype],receipt['comparisons'],receipt['errors'],dtype)
        budget();validate_inputs(inputs,root);receipt['sourceAfter']=source_pins(root)
        require(receipt['sourceBefore']==receipt['sourceAfter'],'SOURCE_CHANGED')
        receipt['artifacts']=[{'id':a['id'],'manifestSha256':a['manifestSha256'],'weightsSha256':a['weightsSha256'],
             'e64':read_json(a['manifestPath'])['e64Binding'] is not None,
             'callsPerRuntime':sum(len(t['calls']) for t in a['traces']),
             'eventsPerRuntime':sum(len(c['events']) for t in a['traces'] for c in t['calls'])} for a in request['artifacts']]
        receipt['status']='PASS' if not receipt['errors'] and all(v['failures']==0 for v in receipt['comparisons'].values()) else 'FAIL'
    except BaseException as exc:
        receipt['status']='FAIL';receipt['exception']={'type':type(exc).__name__,'message':str(exc)}
        raise
    finally:
        if child is not None and child.poll() is None:
            # Only the exact Popen child owned by this invocation; never scan or kill by name.
            receipt['childForcedTermination']=True
            child.kill();child.wait(timeout=10)
        receipt['elapsedSeconds']=time.monotonic()-started
        receipt['childReaped']=child is None or child.poll() is not None
        receipt['files']={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}
        write_json(out/'result.json',receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source-root','node','output'):parser.add_argument('--'+key,required=True)
    parser.add_argument('--inputs');parser.add_argument('--inputs-sha256');parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args();require(not args.self_test or not (args.inputs or args.inputs_sha256),'INPUT_MODE')
    result=run(args);print(json.dumps({'status':result['status'],'artifacts':len(result.get('artifacts',[])),'elapsedSeconds':result['elapsedSeconds']}))
    if result['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
