"""Eight fixed terminal fits on qualified train/dev only. Optimizer requires the named edge GPU."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import random
import socket
import sys
import time
import torch
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_physiology_study_prepare',HERE/'prepare.py')
P=importlib.util.module_from_spec(spec);sys.modules[spec.name]=P;spec.loader.exec_module(P)
V,A,M,N=P.V,P.A,P.M,P.N
require,keys=P.require,P.keys
PLAN={'batchScenes':16,'learningRate':.003,'weightDecay':0,'clipNorm':1,'updatesPerFit':128,
      'selection':'fixed-terminal','supervision':'anchor-only-complete-40m','loss':'scene-macro-known-component-MSE',
      'continuationTaskProfile':V.CONTINUATION_PROFILE,'components':['task','physiology','continuation']}
FACTORS={arm:{'physiologyValueAblation':'zero-v1' if arm.startswith('zero-') else None,
              'candidateProfile':'act-kind-collapsed-v1' if arm.endswith('collapsed') else 'act-kind-v1'} for arm in P.ARMS}

def configure_math():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    result={'float32MatmulPrecision':torch.get_float32_matmul_precision(),
            'cudaMatmulAllowTf32':torch.backends.cuda.matmul.allow_tf32,
            'cudnnAllowTf32':torch.backends.cudnn.allow_tf32,
            'deterministicAlgorithms':torch.are_deterministic_algorithms_enabled()}
    require(result==MATH,'MATH_CONFIGURATION');return result

MATH={'float32MatmulPrecision':'highest','cudaMatmulAllowTf32':False,'cudnnAllowTf32':False,'deterministicAlgorithms':True}

def model_config(manifest,arm):
    require(arm in P.ARMS,'ARM')
    c={'hidden':16,'projection':64,'layers':1,'gainMode':'learned','sourceVersions':manifest['sourceVersions'],
       'e64Binding':None,'measurementProfile':'source-sample-v1','inputUnits':'physical-units-v1',
       'taskFeedbackProfile':'observed-task-v1','physiologyProfile':'P16-v1','physiologyMaxAgeMs':30000,
       'transitionProfile':'rms-bounded-v1','updateInitialization':'chrono-4-32-v1'}
    if FACTORS[arm]['physiologyValueAblation'] is not None:c['physiologyValueAblation']='zero-v1'
    return c

def compile_anchor(row):
    scene=row['scene'];anchor=scene['anchor'];at=last=scene['startMs'];windows={};events=[]
    for raw in scene['events'][:anchor['eventCut']]:
        event={k:v for k,v in raw.items() if k!='recordRef'};now=event['arrivalMs']
        event,windows,_=M.align_measurements(event,windows)
        if event is None:continue
        events.append({'groups':{name:M.encode_group(group,name=name,input_units='physical-units-v1') for name,group in event['groups'].items()},
                       'dt':now-at,'gap':M.phi(now-last)})
        at=last=now
    return {'scene':{k:scene[k] for k in ('startMs','anchorMs','anchor')},'steps':[{'events':events,'dt':scene['anchorMs']-at,'y':[0.0]*7,'mask':[False]*7}],
        'counts':[0]*7,'taskFeedbackProfile':'observed-task-v1','physiologyProfile':'P16-v1',
        'target':[row['derived']['task'],row['derived']['physiology'],row['derived']['continuation']]}

def batch_forward(model,rows,device,*,budget=None,counters=None):
    """One original batched GRU transition per event index, never sixteen separate RNNs."""
    dtype=next(model.parameters()).dtype;batch=N.pack_batch(rows,device,dtype)
    hidden=model.backbone.initial_hidden(len(rows))
    for index,count in enumerate(batch['eventCounts'][0]):
        if not count:continue
        if budget:budget()
        groups={name:(batch['groups'][name][:,0,index],batch['present'][name][:,0,index]) for name in model.backbone.group_dimensions}
        hidden,_=model.backbone.event_batch(hidden,groups,batch['eventDt'][:,0,index],batch['gap'][:,0,index],batch['eventValid'][:,0,index])
        if counters is not None:counters['eventExposures']+=count
    hidden=model.backbone.decay(hidden,batch['pointDt'][:,0])
    contexts=[V.context_features(row['scene']['anchor']['context']['goal'],row['scene']['anchor']['selected'],model.value.candidate_profile) for row in rows]
    predicted=model.value(hidden[-1],torch.tensor(contexts,dtype=dtype,device=device))
    mask=torch.tensor([[v is not None for v in row['target']] for row in rows],dtype=torch.bool,device=device)
    target=torch.tensor([[0.0 if v is None else v for v in row['target']] for row in rows],dtype=dtype,device=device)
    require(predicted.shape==target.shape and predicted.shape[-1]==3,'VALUE_COMPONENTS')
    require(bool(mask[:,1].all()),'MISSING_PHYSIOLOGY_TARGET')
    # Qualification requires complete study labels; this pure loss still masks any unknown head.
    loss=(((predicted-target).square()*mask).sum(dim=1)/mask.sum(dim=1)).mean()
    require(bool(torch.isfinite(loss)) and bool(torch.isfinite(predicted).all()),'NONFINITE_LOSS')
    return loss,predicted,target,mask,hidden[-1]

def schedule(size,seed):
    require(size==512 and seed in P.SEEDS,'BATCH_PLAN');rng=random.Random(seed);result=[]
    for _ in range(4):
        order=list(range(size));rng.shuffle(order);result.extend(order[i:i+16] for i in range(0,size,16))
    require(len(result)==128,'UPDATE_PLAN');return result

def initializations(manifest,seed):
    rows=[]
    for arm in P.ARMS:
        torch.manual_seed(seed);model=V.PhysiologyActionValueNetwork(model_config(manifest,arm),candidate_profile=FACTORS[arm]['candidateProfile'],continuation_profile=V.CONTINUATION_PROFILE)
        rows.append({'arm':arm,'parameterCount':sum(p.numel() for p in model.parameters()),'parameterSha256':A.parameter_pin(model)})
    require(len({r['parameterCount'] for r in rows})==1 and rows[0]['parameterCount']==23692,'PARAMETER_COUNT')
    require(len({r['parameterSha256'] for r in rows})==1,'INITIALIZATION');return rows

def evaluate(model,rows,device,budget):
    totals=[0.0,0.0,0.0];counts=[0,0,0];hidden=[]
    with torch.no_grad():
        for i in range(0,len(rows),16):
            _,pred,target,mask,h=batch_forward(model,rows[i:i+16],device,budget=budget)
            sq=(pred-target).square()
            for j in range(3):totals[j]+=float((sq[:,j]*mask[:,j]).sum().cpu());counts[j]+=int(mask[:,j].sum().cpu())
            hidden.extend(h.cpu().tolist())
    return {'taskMse':totals[0]/counts[0] if counts[0] else None,'physiologyMse':totals[1]/counts[1] if counts[1] else None,
            'continuationMse':totals[2]/counts[2] if counts[2] else None,
            'counts':counts,'hiddenAbsMax':max(abs(v) for row in hidden for v in row),'selectionUsed':False}

def export_checkpoint(checkpoint,output):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    require(saved['format']=='physiology-recovery-checkpoint-v1' and saved['updates']==128
            and saved['arm'] in P.ARMS and saved['seed'] in P.SEEDS,'CHECKPOINT')
    profile=saved.get('continuationTaskProfile')
    require('continuationTaskProfile' not in saved or profile==V.CONTINUATION_PROFILE,'CHECKPOINT_PROFILE')
    model=V.PhysiologyActionValueNetwork(saved['config'],candidate_profile=saved['candidateProfile'],continuation_profile=profile).eval()
    model.load_state_dict(saved['stateDict'],strict=True)
    require(A.parameter_pin(model)==saved['parameterSha256'],'CHECKPOINT_PARAMETER')
    output=Path(output);output.mkdir(exist_ok=False)
    b=M.export_native(output/'backbone',model.backbone)
    binding={'format':b['format'],'physiologyProfile':'P16-v1','manifestSha256':b['manifestSha256'],'weightsSha256':b['weightsSha256']}
    v=V.export_value(output/'value',model.value,binding,list(P.SUPPORTED),list(P.SUPPORTED),
        None if profile is None else list(P.SUPPORTED))
    def pin(folder,row):return {'manifestPath':folder+'/manifest.json','manifestSha256':row['manifestSha256'],
                                'weightsPath':folder+'/weights.f32','weightsSha256':row['weightsSha256']}
    bundle={'format':'physiology-action-value-v2-bundle-v1','arm':saved['arm'],'seed':saved['seed'],'updates':128,
        'sourceSha256':saved['sourceSha256'],'trainingManifestSha256':saved['manifestSha256'],
        'backbone':pin('backbone',b),'value':pin('value',v),
        **({} if profile is None else {'continuationTaskProfile':profile})}
    P.write_json(output/'bundle.json',bundle)
    return {'bundleSha256':P.sha256(output/'bundle.json'),'backbone':b,'value':v,
            'checkpointSha256':P.sha256(checkpoint),'selectedParameterSha256':saved['parameterSha256']}

def fit(arm,seed,manifest,rows,dev,directory,config,receipt,budget):
    directory.mkdir(exist_ok=False);torch.manual_seed(seed)
    model=V.PhysiologyActionValueNetwork(model_config(manifest,arm),candidate_profile=FACTORS[arm]['candidateProfile'],continuation_profile=V.CONTINUATION_PROFILE).to(config['execution']['device'])
    receipt.update(arm=arm,seed=seed,state='RUNNING',parameterCount=sum(p.numel() for p in model.parameters()),
        initialParameterSha256=A.parameter_pin(model),forecastSupervision=False,continuationTaskProfile=V.CONTINUATION_PROFILE,counters={'updates':0,'sceneExposures':0,'eventExposures':0},history=[])
    require(receipt['parameterCount']==23692,'PARAMETER_COUNT')
    batches=schedule(len(rows),seed);receipt['shuffleOrderSha256']=P.encoded_hash(batches)
    optimizer=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=0)
    for update,indices in enumerate(batches,1):
        budget();optimizer.zero_grad(set_to_none=True)
        loss,_,_,_,_=batch_forward(model,[rows[i] for i in indices],config['execution']['device'],budget=budget,counters=receipt['counters'])
        loss.backward()
        gradient_rows={name:{'parameters':parameter.numel(),'nonzeroElements':int(torch.count_nonzero(parameter.grad.detach()).cpu()),'absoluteSum':float(parameter.grad.detach().abs().sum().cpu())}
                       for name,parameter in model.named_parameters() if parameter.grad is not None} if update in (1,128) else None
        require(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None),'NONFINITE_GRADIENT')
        if update==1:receipt['firstGradient']={'parameterCountWithAutogradGradient':sum(r['parameters'] for r in gradient_rows.values()),'nonzeroGradientElements':sum(r['nonzeroElements'] for r in gradient_rows.values()),'withoutGradient':[name for name,p in model.named_parameters() if p.grad is None],'tensors':gradient_rows}
        if update==128:receipt['terminalGradient']={'parameterCountWithAutogradGradient':sum(r['parameters'] for r in gradient_rows.values()),'nonzeroGradientElements':sum(r['nonzeroElements'] for r in gradient_rows.values()),'withoutGradient':[name for name,p in model.named_parameters() if p.grad is None],'tensors':gradient_rows}
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        require(bool(torch.isfinite(norm)),'NONFINITE_GRADIENT');optimizer.step()
        require(all(bool(torch.isfinite(p).all()) for p in model.parameters()),'NONFINITE_PARAMETER')
        receipt['counters']['updates']+=1;receipt['counters']['sceneExposures']+=len(indices)
        receipt['history'].append({'update':update,'loss':float(loss.detach().cpu()),'gradientNorm':float(norm.detach().cpu())})
    require(receipt['counters']['updates']==128,'UPDATE_BUDGET')
    model.eval();receipt['dev']=evaluate(model,dev,config['execution']['device'],budget)
    checkpoint=directory/'terminal.pt';parameter=A.parameter_pin(model)
    with checkpoint.open('xb') as f:torch.save({'format':'physiology-recovery-checkpoint-v1','config':model.backbone.config,
        'candidateProfile':model.value.candidate_profile,'continuationTaskProfile':V.CONTINUATION_PROFILE,'arm':arm,'seed':seed,'updates':128,
        'stateDict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'parameterSha256':parameter,
        'sourceSha256':config['sourceSha256'],'manifestSha256':config['manifestSha256']},f)
    receipt.update(state='COMPLETE',selection='fixed-terminal',native=export_checkpoint(checkpoint,directory/'native'),
        checkpointSha256=P.sha256(checkpoint),selectedParameterSha256=parameter)
    P.write_json(directory/'fit.json',receipt);return receipt

def validate_config(c):
    keys(c,('schemaVersion','purpose','manifestSha256','sourceSha256','runtime','execution','arms','seeds','training','factors','math'))
    require(c['schemaVersion']=='physiology-recovery-training-v1' and c['purpose']=='synthetic-closed-loop','TRAINING_CONFIG')
    require(c['math']==MATH,'MATH_CONFIGURATION')
    A.digest(c['manifestSha256']);require(c['sourceSha256']==P.source_pins(),'SOURCE_CHANGED')
    require(c['runtime']=={'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},'RUNTIME')
    e=c['execution'];keys(e,('device','expectedDeviceName','expectedHost','maxSeconds'))
    require(isinstance(e['device'],str) and e['device'].startswith('cuda:') and e['device'][5:].isdigit(),'EDGE_DEVICE')
    require(isinstance(e['expectedDeviceName'],str) and 'RTX PRO 4000' in e['expectedDeviceName'],'EDGE_DEVICE')
    A.identifier(e['expectedHost']);A.integer(e['maxSeconds'],1,7200)
    require(c['arms']==list(P.ARMS) and c['seeds']==list(P.SEEDS) and c['training']==PLAN and c['factors']==FACTORS,'FROZEN_PLAN')
    return c

def run(args):
    output=Path(args.output);output.mkdir(exist_ok=False);started=time.monotonic();code=1
    receipt={'status':'RUNNING','pid':os.getpid(),'testOpened':False,'fits':[],'quality':'NOT_EVALUATED'}
    try:
        require(P.sha256(args.config)==A.digest(args.config_sha),'CONFIG_HASH');config=validate_config(P.strict_json(args.config))
        require(config['manifestSha256']==args.manifest_sha,'DATA_CONFIG')
        require(P.sha256(args.qualification)==A.digest(args.qualification_sha),'QUALIFICATION_HASH');q=P.strict_json(args.qualification)
        require(q['status']=='READY' and q['manifestSha256']==args.manifest_sha and q['sourceSha256']==config['sourceSha256']
                and q['testOpened'] is False and q['continuationTaskProfile']==V.CONTINUATION_PROFILE,'QUALIFICATION')
        require(socket.gethostname()==config['execution']['expectedHost'],'HOST_IDENTITY')
        require(all(os.environ.get(k) for k in ('TEMP','TMP','TMPDIR')),'TEMP_BINDING')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8',':16:8'),'CUBLAS_CONFIG')
        torch.set_num_threads(1);torch.set_num_interop_threads(1);receipt['math']=configure_math()
        require(torch.cuda.is_available() and torch.cuda.get_device_name(torch.device(config['execution']['device']))==config['execution']['expectedDeviceName'],'DEVICE_IDENTITY')
        manifest,splits,pins,bindings=P.load_numeric(args.manifest,args.manifest_sha)
        require(P.qualify(splits)['status']=='READY' and pins==q['dataSha256'] and bindings==q['collectionSourceBindings'],'QUALIFICATION_CHANGED')
        compiled={s:[compile_anchor(r) for r in splits[s]] for s in ('train','dev')}
        # Full post-anchor source evidence was validated above; training retains only its causal prefix and scalar targets.
        del splits
        receipt.update(sourceSha256=config['sourceSha256'],manifestSha256=args.manifest_sha,configSha256=args.config_sha,
            qualificationSha256=args.qualification_sha,dataSha256=pins,continuationTaskProfile=V.CONTINUATION_PROFILE,runtime=config['runtime'],execution=config['execution'])
        def budget():require(time.monotonic()-started<=config['execution']['maxSeconds'],'DEADLINE')
        for seed in P.SEEDS:
            initializations(manifest,seed);pair=[]
            for arm in P.ARMS:
                row={};receipt['fits'].append(row);pair.append(fit(arm,seed,manifest,compiled['train'],compiled['dev'],output/f'{arm}-seed{seed}',config,row,budget))
            for key in ('parameterCount','initialParameterSha256','shuffleOrderSha256'):
                require(len({r[key] for r in pair})==1,'PAIRED_INITIALIZATION')
            require(all(r['counters']==pair[0]['counters'] for r in pair),'PAIRED_EXPOSURE')
        require(sum(r['counters']['updates'] for r in receipt['fits'])==1024,'TOTAL_BUDGET')
        require(P.source_pins()==config['sourceSha256'] and P.sha256(args.manifest)==args.manifest_sha,'SOURCE_CHANGED')
        root=Path(args.manifest).resolve().parent;require(all(P.sha256(P.safe(root,p))==h for p,h in pins.items()),'DATA_CHANGED')
        receipt.update(status='COMPLETE',actualUpdatesThisRun=1024);code=0
    except Exception as exc:receipt.update(status='FAILED',errorType=type(exc).__name__,error=str(exc))
    finally:receipt['elapsedSeconds']=time.monotonic()-started;P.write_json(output/'result.json',receipt)
    return code

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('plan')
    for key in ('manifest-sha','device','device-name','expected-host','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--max-seconds',type=int,required=True)
    p=sub.add_parser('train')
    for key in ('manifest','manifest-sha','config','config-sha','qualification','qualification-sha','output'):p.add_argument('--'+key,required=True)
    p=sub.add_parser('cold-export')
    for key in ('checkpoint','output'):p.add_argument('--'+key,required=True)
    args=ap.parse_args()
    if args.command=='train':return run(args)
    if args.command=='cold-export':
        torch.set_num_threads(1);result=export_checkpoint(args.checkpoint,args.output)
        print(P.json.dumps({'status':'PASS','optimizerUpdates':0,**result},ensure_ascii=False));return 0
    c={'schemaVersion':'physiology-recovery-training-v1','purpose':'synthetic-closed-loop','manifestSha256':args.manifest_sha,
       'sourceSha256':P.source_pins(),'runtime':{'python':'.'.join(map(str,sys.version_info[:3])),'torch':torch.__version__},
       'execution':{'device':args.device,'expectedDeviceName':args.device_name,'expectedHost':args.expected_host,'maxSeconds':args.max_seconds},
       'arms':list(P.ARMS),'seeds':list(P.SEEDS),'training':PLAN,'factors':FACTORS,'math':MATH}
    validate_config(c);P.write_json(args.output,c);return 0
if __name__=='__main__':raise SystemExit(main())
