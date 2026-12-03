"""Actual terminal artifacts: original TS/Torch dev parity and bounded diagnostics.
No optimizer, collection, test family, policy score, checkpoint selection or tuning.
"""
from __future__ import annotations
import argparse
import math
import os
from pathlib import Path
import sys
import time
import importlib.util
import torch

HERE=Path(__file__).resolve().parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value;spec.loader.exec_module(value);return value

R=module('_task_posttrain_frozen_training',HERE/'train.py')
P=module('_task_posttrain_original_parity',HERE.parent/'affect-input-units-1/posttrain.py')
A,M=R.A,R.M
require,sha256,read,write=A.require,A.sha256,A.strict_json,A.write_json
NATIVE_FILES=P.NATIVE_FILES


def source_pins():
    names=tuple(dict.fromkeys((*R.SOURCE_PATHS,'research/affect-input-units-1/posttrain.py',
        'research/affect-task-feedback-1/posttrain.py','research/affect-task-feedback-1/test_posttrain.py')))
    return {p:sha256(R.ROOT/p) for p in names}


def validate_training(result,cold,config):
    require(result['status']=='COMPLETE' and result['actualUpdatesThisRun']==1024 and result['testOpened'] is False
            and result['plannedFits']==8 and result['plannedUpdates']==1024,'TRAINING_COMPLETE')
    require(config['schemaVersion']=='affect-task-feedback-training-v1' and config['purpose']=='synthetic-closed-loop'
            and config['arms']==list(R.ARMS) and config['seeds']==list(R.SEEDS) and config['training']==R.PLAN
            and config['factors']==R.FACTORS and config['sourceSha256']==result['sourceSha256']
            and config['runtime']==result['runtime'],'CONFIG_BINDING')
    require(cold['status']=='PASS' and cold['optimizerUpdates']==0,'COLD_COMPLETE')
    expected={(arm,seed) for arm in R.ARMS for seed in R.SEEDS};fits={};cold_rows={}
    for row in result['fits']:
        key=(row['arm'],row['seed']);require(key in expected and key not in fits,'FIT_ID');fits[key]=row
        c=row['counters'];require(row['state']=='COMPLETE' and row['valueArm']=='MC' and row['selection']=='fixed-terminal'
            and c['updates']==c['optimizerAttempts']==128 and c['optimizerInflight'] is False,'FIT_BUDGET')
        require([e['epoch'] for e in row['epochs']]==list(range(1,23))
            and [e['updates'] for e in row['epochs']]==[*range(6,127,6),128]
            and [e['batches'] for e in row['epochs']]==[6]*21+[2],'EPOCH_BUDGET')
        require(row['measurementProfile']==M.MEASUREMENT_PROFILE and row['inputUnits']==M.INPUT_UNITS
            and row['taskFeedbackProfile']==M.TASK_FEEDBACK_PROFILE and row['factors']==R.FACTORS[key[0]],'FIT_PROFILE')
        for name in ('checkpointSha256','selectedParameterSha256','initialParameterSha256',
                     'initialSharedExceptZSha256','initialValueParameterSha256','shuffleOrderSha256'):
            A.digest(row[name])
    for row in cold['fits']:
        key=(row['arm'],row['seed']);require(key in expected and key not in cold_rows,'COLD_ID');cold_rows[key]=row
        require(row['byteExact'] is True and sorted(row['files'])==list(NATIVE_FILES),'COLD_FILES')
        require(all(row[k]==fits[key][k] for k in ('checkpointSha256','selectedParameterSha256'))
            and row['bundleSha256']==fits[key]['native']['bundleSha256'],'COLD_CHECKPOINT')
    require(set(fits)==set(cold_rows)==expected,'FIT_SET')
    for seed in R.SEEDS:
        rows=[fits[arm,seed] for arm in R.ARMS]
        for k in ('parameterCount','initialSharedExceptZSha256','initialValueParameterSha256','shuffleOrderSha256'):
            require(len({r[k] for r in rows})==1,'PAIRED_FIT')
        require(all(r['counters']==rows[0]['counters'] for r in rows),'PAIRED_EXPOSURE')
        require(rows[0]['initialParameterSha256']==rows[1]['initialParameterSha256']
            and rows[2]['initialParameterSha256']==rows[3]['initialParameterSha256']
            and rows[0]['initialParameterSha256']!=rows[2]['initialParameterSha256'],'CHRONO_INITIALIZATION')
    return fits


def bind(args):
    training=Path(args.training);cold_path=Path(args.cold)
    result=P.pinned_json(training,args.training_sha);cold=P.pinned_json(cold_path,args.cold_sha)
    config=P.pinned_json(args.config,result['configSha256']);fits=validate_training(result,cold,config)
    require(cold['trainingSha256']==args.training_sha and cold['sourceSha256']==result['sourceSha256'],'COLD_TRAINING_BINDING')
    require(set(result['sourceSha256'])==set(R.SOURCE_PATHS),'TRAINING_SOURCE_SET')
    bindings={name:R.U.source_representation(R.ROOT/name,pin) for name,pin in result['sourceSha256'].items()}
    require(sha256(args.manifest)==result['manifestSha256'],'TRAINING_MANIFEST');manifest=read(args.manifest)
    qualified=P.pinned_json(args.qualification,result['qualificationSha256'])
    require(qualified['status']=='READY' and qualified['testOpened'] is False and qualified['manifestSha256']==result['manifestSha256']
        and qualified['sourceSha256']==result['sourceSha256'] and qualified['dataSha256']==result['dataSha256'],'QUALIFICATION_BINDING')
    require(qualified['qualificationRule']==result['qualificationRule'] and qualified['protocolAmendment']==result['protocolAmendment'],
            'QUALIFICATION_RULE')
    R.protocol_binding(manifest['protocolSha256'])
    records={}
    for (arm,seed),fit in fits.items():
        directory=training.parent/f'{arm}-seed{seed}';native=directory/'native';cold_native=cold_path.parent/directory.name
        require(sha256(directory/'terminal.pt')==fit['checkpointSha256'],'CHECKPOINT_HASH')
        bundle=P.pinned_json(native/'bundle.json',fit['native']['bundleSha256'])
        require({**bundle,'bundleSha256':fit['native']['bundleSha256']}==fit['native'],'NATIVE_METADATA')
        require(bundle['arm']=='MC' and bundle['seed']==seed and bundle['updates']==128
            and bundle['checkpointSha256']==fit['checkpointSha256'] and bundle['selectedParameterSha256']==fit['selectedParameterSha256'],
            'NATIVE_CHECKPOINT')
        require(sorted(p.relative_to(native).as_posix() for p in native.rglob('*') if p.is_file())==list(NATIVE_FILES)
            and sorted(p.relative_to(cold_native).as_posix() for p in cold_native.rglob('*') if p.is_file())==list(NATIVE_FILES),'NATIVE_FILE_SET')
        hashes={name:sha256(native/name) for name in NATIVE_FILES}
        require(all(sha256(cold_native/name)==pin for name,pin in hashes.items()),'COLD_BYTE_MISMATCH')
        for part in ('backbone','value'):
            require(hashes[part+'/manifest.json']==bundle[part]['manifestSha256']
                and hashes[part+'/weights.f32']==bundle[part]['weightsSha256']
                and (native/part/'weights.f32').stat().st_size==bundle[part]['bytes'],'NATIVE_FILE_HASH')
        bm=read(native/'backbone/manifest.json')
        require(bm.get('measurementProfile')==M.MEASUREMENT_PROFILE and bm.get('inputUnits')==M.INPUT_UNITS
            and bm.get('taskFeedbackProfile')==M.TASK_FEEDBACK_PROFILE and bm['sourceVersions']==manifest['sourceVersions']
            and bm.get('transitionProfile')==R.FACTORS[arm]['transitionProfile'],'NATIVE_PROFILE')
        checkpoint,data=A.load_checkpoint(directory/'terminal.pt',fit['checkpointSha256'])
        require(A.parameter_pin(checkpoint)==fit['selectedParameterSha256'] and data['config']==R.model_config(manifest,arm)
            and data['seed']==seed and data['updates']==128 and data['arm']=='MC','CHECKPOINT_PARAMETERS')
        records[arm,seed]={'fit':fit,'directory':directory,'native':native,'files':hashes,'checkpointConfig':data['config']}
    evidence={'trainingSha256':args.training_sha,'coldSha256':args.cold_sha,'configSha256':result['configSha256'],
        'manifestSha256':result['manifestSha256'],'qualificationSha256':result['qualificationSha256'],
        'protocolAmendment':result['protocolAmendment'],'trainingSourceBindings':bindings,'sourceSha256':source_pins(),
        'trainingRuntime':config['runtime'],'parityRuntime':{'python':'.'.join(map(str,sys.version_info[:3])),
            'torch':torch.__version__,'device':'cpu'},
        'optimizerUpdatesThisEntry':0,'artifacts':{f'{arm}-seed{seed}':{
            'checkpointSha256':r['fit']['checkpointSha256'],'selectedParameterSha256':r['fit']['selectedParameterSha256'],
            'factors':r['fit']['factors'],'nativeFiles':r['files']} for (arm,seed),r in records.items()}}
    return manifest,qualified,records,evidence


def magnitude(tensor):
    value=tensor.detach();require(bool(torch.isfinite(value).all()),'NONFINITE_DIAGNOSTIC')
    return {'count':value.numel(),'min':float(value.min()),'max':float(value.max()),
            'rms':float(value.square().mean().sqrt()),'absMax':float(value.abs().max())}


def gate_observation(cell,inputs,output):
    """Observe actual GRUCell inputs. This reconstruction is checked, never fed back."""
    with torch.no_grad():
        x,h=inputs;xi=torch.nn.functional.linear(x,cell.weight_ih,cell.bias_ih)
        hh=torch.nn.functional.linear(h,cell.weight_hh,cell.bias_hh)
        xr,xz,xn=xi.chunk(3,1);hr,hz,hn=hh.chunk(3,1)
        r=torch.sigmoid(xr+hr);z=torch.sigmoid(xz+hz);candidate_input=xn+r*hn;n=torch.tanh(candidate_input)
        error=float((n+z*(h-n)-output).abs().max());require(error<=1e-12,'GRU_OBSERVER_MISMATCH')
        return {'input':magnitude(x),'previousHidden':magnitude(h),'reset':magnitude(r),'update':magnitude(z),
            'candidateInput':magnitude(candidate_input),'candidate':magnitude(n),'output':magnitude(output),
            'updateBelow01':int((z<.1).sum()),'updateAbove09':int((z>.9).sum()),
            'candidateAbsAbove099':int((n.abs()>.99).sum()),'outputAbsAbove099':int((output.abs()>.99).sum()),
            'reconstructedOutputMaxError':error}


def observed_replay(backbone,value,source):
    """Original numerical read, with hooks removed even on an observed failure."""
    rows=[];gates=[];handles=[];context={'point':0}
    for layer,cell in enumerate(backbone.cells):
        def observer(cell,inputs,output,layer=layer):
            gates.append({'pointIndex':context['point'],'layer':layer,**gate_observation(cell,inputs,output)})
        handles.append(cell.register_forward_hook(observer))
    session=backbone.start(source['startMs']);cut=0;gain_rows=[]
    try:
        with torch.no_grad():
            for i,point in enumerate(source['points']):
                context['point']=i;next_cut=point['eventCut']
                session,readout,gains=backbone.read(session,point['atMs'],source['events'][cut:next_cut]);cut=next_cut
                for gain in gains:gain_rows.append({'pointIndex':i,'gains':dict(zip(backbone.group_dimensions,gain[0].tolist(),strict=True))})
                q=None if point['goal'] is None else value(session.hidden[-1],torch.tensor([A.goal_values(point['goal'])],dtype=session.hidden[-1].dtype))[0].tolist()
                rows.append({'atMs':point['atMs'],'hidden':[h[0].tolist() for h in session.hidden],
                    'predictions':readout['probabilities'][0].tolist(),'utilities':q})
    finally:
        for handle in handles:handle.remove()
    return rows,{'gates':gates,'gains':gain_rows,'gainZeroMeaning':'original read uses zero for absent groups; this field alone does not prove presence',
        'inputAmplitude':'actual first-GRU input after the optional radial bound; not a pre-bound sum',
        'gateMeaning':'z is retained previous hidden fraction; magnitude thresholds are descriptive, not quality gates'}


def first_history_gradient(backbone,value,scene):
    """Local derivative on the original prefix chunks; parameters remain frozen."""
    compiled=R.compile_scene(scene);last=scene['decisions'][0]['pointIndex'];compiled['steps']=compiled['steps'][:last+1]
    batch=R.T.pack_batch([compiled],dtype=torch.float64)
    for data in batch['groups'].values():data.requires_grad_(True)
    # Reuse the original chunks implementation with the actual exported native tensors.
    network=A.ActionValueNetwork(backbone.config,'MC',bottleneck=value.bottleneck).double()
    network.backbone=backbone;network.value=value
    order=[]
    for point,counts in enumerate(batch['eventCounts']):
        for event,count in enumerate(counts):
            if count:order.append((point,event))
    first_b=next((i for i,(p,e) in enumerate(order) if bool(batch['present']['B12'][0,p,e])),None)
    if first_b is None:return {'status':'NOT_SUPPORTED','reason':'no accepted B12 before first decision'}
    captured={};seen=0
    def cell_hook(_cell,_inputs,output):
        nonlocal seen
        if seen==first_b:captured['history']=output
        seen+=1
    def value_hook(_value,inputs,_output):captured['decision']=inputs[0]
    handles=[backbone.cells[-1].register_forward_hook(cell_hook),value.register_forward_hook(value_hook)]
    try:
        chunks=list(network.chunks(batch,256));require(len(chunks)==1,'PREFIX_DETACHED')
        q=chunks[0][2][0,-1];contrast=q[A.OPTIONS.index('SPEAK')]-q[A.OPTIONS.index('ASK')]
        inputs=[captured['history'],captured['decision'],*batch['groups'].values()]
        grads=torch.autograd.grad(contrast,inputs,allow_unused=True)
        result={'status':'MEASURED','target':'first Q(SPEAK)-Q(ASK)','contrast':float(contrast.detach()),
            'inputGradientCoordinates':'scaled masked value slots, not raw physical units or mask/age derivatives',
            'firstB12Ordinal':first_b,'historyHiddenGradientL2':None if grads[0] is None else float(grads[0].norm()),
            'decisionHiddenGradientL2':None if grads[1] is None else float(grads[1].norm()),'observedInputValueGradients':{}}
        for (name,n),grad in zip(backbone.group_dimensions.items(),grads[2:],strict=True):
            visible=batch['groups'][name][... ,n:2*n].detach().bool() & batch['present'][name][...,None]
            data=torch.zeros_like(batch['groups'][name][...,:n]) if grad is None else grad[...,:n]
            data=data[visible];require(bool(torch.isfinite(data).all()),'NONFINITE_GRADIENT_DIAGNOSTIC')
            result['observedInputValueGradients'][name]={'coordinates':data.numel(),'l2':float(data.norm()),
                'absMax':float(data.abs().max()) if data.numel() else None,'unused':grad is None}
        require(all(math.isfinite(v) for v in (result['contrast'],result['historyHiddenGradientL2'] or 0,result['decisionHiddenGradientL2'] or 0)),
                'NONFINITE_GRADIENT_DIAGNOSTIC')
        return result
    finally:
        for handle in handles:handle.remove()


def history_pairs(scenes,outputs):
    catalog={s['sceneId']:s for s in R.W.specs('dev')};by_pair={};rows=[]
    for scene in scenes:
        spec=catalog[scene['sceneId']];at=scene['decisions'][0]['pointIndex'];row=outputs[scene['sceneId']][at]
        by_pair[spec['familyId'],spec['initialDesiredOutcome'],spec['historyClearanceSign']]=(spec,row)
    current={(r['familyId'],r['goal']):r for r in R.current_history_pairs({'dev':scenes})}
    for (fid,goal,history),(spec,matched) in by_pair.items():
        if history!=goal:continue
        _,opposite=by_pair[fid,goal,-history]
        def contrast(row):return row['utilities'][A.OPTIONS.index('SPEAK')]-row['utilities'][A.OPTIONS.index('ASK')]
        a=[v for h in matched['hidden'] for v in h];b=[v for h in opposite['hidden'] for v in h]
        rows.append({'familyId':fid,'world':spec['task'],'goal':goal,'matchingHistoryContrast':contrast(matched),
            'oppositeHistoryContrast':contrast(opposite),'contrastDifference':contrast(matched)-contrast(opposite),
            'hiddenDifferenceL2':math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b,strict=True))),
            'currentObservation':current[fid,goal]['groups']})
    return {'pairs':rows,'scope':'dev mechanism description only, not held-out quality or policy return',
        'worldMeans':{task:{'pairs':sum(r['world']==task for r in rows),
            'contrastDifference':P.mean(r['contrastDifference'] for r in rows if r['world']==task),
            'hiddenDifferenceL2':P.mean(r['hiddenDifferenceL2'] for r in rows if r['world']==task)} for task in R.TASKS}}


def verify(args,output):
    manifest,qualified,records,evidence=bind(args)
    _,splits,pins,_=R.load_numeric(args.manifest,evidence['manifestSha256'])
    require(pins==qualified['dataSha256'],'PARITY_DATA_CHANGED');require(len(splits['dev'])==24,'DEV_SIZE')
    fits=[]
    for (arm,seed),record in records.items():
        destination=output/f'{arm}-seed{seed}';destination.mkdir();native=record['native'];bundle_sha=record['fit']['native']['bundleSha256']
        models=[A.load_bundle(native,bundle_sha,dtype)[:2] for dtype in (torch.float64,torch.float32)]
        before=[(A.parameter_pin(b),A.parameter_pin(v)) for b,v in models];rows=[];outputs={}
        for scene in splits['dev']:
            source=P.trace_input(scene);path=destination/(scene['sceneId']+'.input.json');write(path,source)
            actual=P.node_parity(args.node,args.loader,native,bundle_sha,path,destination/(scene['sceneId']+'.ts.json'),destination/scene['sceneId'])
            errors=[];diagnostics=None
            for dtype,(backbone,value),tolerance in zip(('fp64','fp32'),models,(1e-10,2e-5),strict=True):
                if dtype=='fp64':expected,diagnostics=observed_replay(backbone,value,source)
                else:expected=A.forward_records(backbone,value,source['startMs'],source['events'],source['points'])
                write(destination/(scene['sceneId']+'.'+dtype+'.json'),expected);errors.append(P.compare_rows(actual,expected,tolerance))
            outputs[scene['sceneId']]=actual
            gradient=first_history_gradient(*models[0],scene)
            write(destination/(scene['sceneId']+'.diagnostics.json'),{'observation':diagnostics,'gradient':gradient})
            rows.append({'sceneId':scene['sceneId'],'reads':len(actual),'maxErrorFp64':errors[0],'maxErrorFp32':errors[1],
                'gateEvents':len(diagnostics['gates']),'gradientStatus':gradient['status']})
        require(before==[(A.parameter_pin(b),A.parameter_pin(v)) for b,v in models],'DIAGNOSTIC_CHANGED_WEIGHTS')
        history=history_pairs(splits['dev'],outputs);write(destination/'history.json',history)
        fits.append({'arm':arm,'seed':seed,'factors':record['fit']['factors'],'bundleSha256':bundle_sha,'scenes':rows,'history':history['worldMeans']})
    require(source_pins()==evidence['sourceSha256'],'SOURCE_CHANGED')
    root=Path(args.manifest).resolve().parent;require(all(sha256(root/p)==pin for p,pin in pins.items()),'DATA_CHANGED')
    for record in records.values():
        require(all(sha256(record['native']/p)==pin and sha256(Path(args.cold).parent/record['directory'].name/p)==pin
            for p,pin in record['files'].items())
            and sha256(record['directory']/'terminal.pt')==record['fit']['checkpointSha256'],'ARTIFACT_CHANGED')
    for path,pin in ((args.training,args.training_sha),(args.cold,args.cold_sha),(args.config,evidence['configSha256']),
                     (args.manifest,evidence['manifestSha256']),(args.qualification,evidence['qualificationSha256'])):
        require(sha256(path)==pin,'BINDING_CHANGED')
    return {**evidence,'status':'PASS','scope':'eight actual terminal artifacts, dev-only CPU parity and mechanism diagnostics',
        'testOpened':False,'qualityGate':'NOT_EVALUATED','fits':fits,'readsPerRuntime':sum(s['reads'] for f in fits for s in f['scenes']),
        'maxErrorFp64':max(s['maxErrorFp64'] for f in fits for s in f['scenes']),
        'maxErrorFp32':max(s['maxErrorFp32'] for f in fits for s in f['scenes']),
        'causalLimit':'paired synthetic input differences and local derivatives are not proof of real-world memory or policy benefit'}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['verify'])
    for key in ('training','training-sha','cold','cold-sha','config','manifest','qualification','node','output'):ap.add_argument('--'+key,required=True)
    ap.add_argument('--loader');args=ap.parse_args();output=Path(args.output);output.mkdir(exist_ok=False)
    result={'status':'FAILED','pid':os.getpid(),'optimizerUpdatesThisEntry':0,'testOpened':False};started=time.monotonic();code=1
    try:
        require(all(os.environ.get(k) for k in ('TEMP','TMP','TMPDIR')),'TEMP_BINDING')
        torch.set_num_threads(1);result.update(verify(args,output));code=0
    except Exception as exc:result.update(errorType=type(exc).__name__,error=str(exc))
    finally:result['elapsedSeconds']=time.monotonic()-started;write(output/'result.json',result)
    return code

if __name__=='__main__':raise SystemExit(main())
