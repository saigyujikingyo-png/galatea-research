import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAffectNetwork, inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';

const root = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
const source = join(root, 'research/affect-observation-readout-1/experiment.py');
const python = process.env.AFFECT_DYNAMICS_PYTHON ?? 'python';
const bridge = String.raw`
import contextlib, copy, io, json, os, pathlib, random, subprocess, sys, time
request=json.loads(sys.stdin.buffer.read().decode('utf-8'))
sys.path.insert(0,str(pathlib.Path(sys.argv[1]).parent))
import experiment as e
import torch
e.configure('cpu',123)
d=e.data; temp=pathlib.Path(request['directory']); operation=request['operation']
if operation=='data':
    train,dev=d.dataset('train'),d.dataset('dev'); twins=d.unobservable_twins()
    original=d.response_rows(); noise=d.bernoulli_response_rows(); old=e.module('old_e1_data',e.HERE.parent/'affect-equilibrium-1/data.py')
    immutable=True; continuous=True; binary=True; changed=0
    for i,row in enumerate(noise):
        base=original[i//8]
        for key in base:
            if key!='events': immutable &= row[key]==base[key]
        for event,means in zip(row['events'],base['events']):
            immutable &= all(event[k]==means[k] for k in means if k!='values')
            for slot in range(16):
                if slot in d.BINARY:
                    binary &= event['values'][slot] in (0.,1.)
                    changed += event['values'][slot]!=means['values'][slot]
                else: continuous &= event['values'][slot]==means['values'][slot]
    rejected=False
    try:d.dataset('sealed')
    except ValueError:rejected=True
    rng=random.Random(2026110531+1009*4000)
    expected_tau=tuple(rng.uniform(a,b) for a,b in ((4,12),(90,300),(30,90),(10,30)))
    result={'train':len(train),'dev':len(dev),'seed':d.SEED,'namespace':d.NAMESPACE,
      'trainFamilies':sorted({r['family'] for r in train}),'devFamilies':sorted({r['family'] for r in dev}),
      'allNamespaces':all(r['namespace']==d.NAMESPACE for r in train+dev),
      'newActualTau':d.family_parameters(4000)==expected_tau and d.family_parameters(4000)!=old.family_parameters(4000),
      'oldGeneratorUntouched':old.SEED==2026110523 and old.TRAIN_FAMILIES[0]==3000,
      'sameNoiseTargetsMasks':all(train[i+2]['targets']==train[i+3]['targets'] and
           [v['mask'] for v in train[i+2]['events']]==[v['mask'] for v in train[i+3]['events']] for i in range(0,len(train),4)),
      'noiseDiffers':train[2]['events']!=train[3]['events'],
      'unobservableInputsEqual':twins[0]['events']==twins[1]['events'],
      'unobservableTargetsDifferent':twins[0]['target']!=twins[1]['target'],
      'sealedRejected':rejected,'times':train[0]['timesSeconds'],
      'noiseRows':len(noise),'uniqueSeeds':len({r['noiseSeedSha256'] for r in noise}),
      'noiseDeterministic':noise==d.bernoulli_response_rows(),'noisePreservesPhysical':immutable,
      'noisePreservesContinuous':continuous,'noiseOnlyBinary':binary,'changedBinary':changed,
      'directionsKept':all(r['replicate'] in (1,-1) and r['noiseReplica']==i%8 for i,r in enumerate(noise)),
      'seedExample':noise[0]['noiseSeedSha256'],'primaryNotMutated':original==d.response_rows()}
elif operation=='warmstart':
    original=e.LeakyGRU(8); initial=e.snapshot(original)
    rows=[d.trajectory(4024,0,16),d.trajectory(4025,1,16)]; batch=e.pack(rows,torch.device('cpu'))
    old=e.rollout(original,'original',batch); arms={}
    for arm in e.ARMS:
        rng=torch.get_rng_state().clone(); model=e.training_start(initial,arm)
        rng_same=torch.equal(rng,torch.get_rng_state()); p=e.rollout(model,arm,batch)
        arms[arm]={'maxAbs':max(float((a-b).abs().max()) for a,b in zip(old,p)),
          'parameters':sum(v.numel() for v in model.parameters()),'rngPreserved':rng_same,
          'allTrainable':all(v.requires_grad for v in model.parameters()),'importedTauEmpty':model.imported_tau_ms.numel()==0}
        if arm=='Z584':
            snap=e.snapshot(model); H=model.hidden_size
            arms[arm]['gatesCopied']=all(torch.equal(snap['weight_ih'][g*H:g*H+8],initial['weight_ih'][g*8:(g+1)*8]) and torch.equal(snap['weight_hh'][g*H:g*H+8,:8],initial['weight_hh'][g*8:(g+1)*8]) for g in range(3))
            arms[arm]['outgoingZero']=bool(all(torch.count_nonzero(snap['weight_hh'][g*H:g*H+8,8:])==0 for g in range(3)) and torch.count_nonzero(snap['weight_out'][:,8:])==0)
            arms[arm]['newInputsActive']=bool(all(torch.count_nonzero(snap['weight_ih'][g*H+8:(g+1)*H])>0 for g in range(3)))
    rejected=False
    try:e.training_start(e.snapshot(e.EquilibriumGRU(8)),'O576')
    except ValueError:rejected=True
    result={'arms':arms,'elapsedDtype':str(batch['dt'].dtype),'learnedEquilibriumWarmstartRejected':rejected,
      'elapsedPreserved':batch['dt'].tolist()==[[v['elapsedMs'] for v in row['events']] for row in rows]}
elif operation=='causality':
    model=e.ObservationEquilibriumGRU(8)
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        model.log_tau_offset.copy_(torch.log(torch.full((8,),2000.)/model.base_tau_ms))
        model.weight_mu[:,9]=2; model.bias_mu.fill_(-1)
        model.head.weight[[0,5,11],0]=1; model.head.bias[5]=-.4; model.head.bias[11]=.7
        model.weight_observation[[0,5,11],9]=2
    baseline=e.install(e.EquilibriumGRU(8),{k:v for k,v in e.snapshot(model).items() if k!='weight_observation'})
    low=torch.zeros((1,48)); low[0,9]=.2; high=low.clone(); high[0,9]=.8; zero=torch.zeros((1,))
    p,state=e.step(model,'O576',low,model.initial(1),zero)
    ab,as0=e.step(model,'O576-s0',low,model.initial(1),zero)
    expected,es=e.step(baseline,'E576',low,baseline.initial(1),zero)
    before=state.clone()
    quiet,qs=e.step(model,'O576',high,state.clone(),torch.tensor([1000.]),event=False)
    quiet2,qs2=e.step(model,'O576',low,state.clone(),torch.tensor([1000.]),event=False)
    aq,aqs=e.step(model,'O576-s0',high,state.clone(),torch.tensor([1000.]),event=False)
    eq,eqs=e.step(baseline,'E576',low,e.EquilibriumState(state.h,state.mu),torch.tensor([1000.]),event=False)
    changed,cs=e.step(model,'O576',high,state.clone(),torch.tensor([500.]))
    unchanged,us=e.step(model,'O576',low,state.clone(),torch.tensor([500.]))
    rows=[d.trajectory(4000,0,16),d.trajectory(4001,1,16)]; batch=e.pack(rows,torch.device('cpu'))
    counter=dict(eventCalls=0,eventRows=0,quietCalls=0,quietRows=0)
    inserted=e.quiet_insertion(model,'O576',batch,counter)
    p1,q1=e.forward(model,'O576',batch); altered=copy.deepcopy(rows); altered[0]['targets']=[[.99]*16]*16
    p2,q2=e.forward(model,'O576',e.pack(altered,torch.device('cpu')))
    e.level_loss(p1,q1,batch)['level'].backward()
    result={'eventReadoutChanges':bool((p[:,[0,5,11]]-ab[:,[0,5,11]]).abs().min()>0),
      'ablationMatchesOriginalIncludingSigned':float((ab-expected).abs().max()),
      'ablationEventDynamicsIdentical':torch.equal(state.h,as0.h) and torch.equal(state.mu,as0.mu),
      'ablationSZero':bool(torch.count_nonzero(as0.s)==0 and torch.count_nonzero(aqs.s)==0),
      'quietInputIgnored':torch.equal(quiet,quiet2) and all(torch.equal(a,b) for a,b in zip(qs,qs2)),
      'quietHoldsS':torch.equal(qs.s,state.s),'quietAblationMatches':float((aq-eq).abs().max()),
      'quietAblationDynamicsIdentical':torch.equal(qs.h,aqs.h) and torch.equal(qs.mu,aqs.mu),
      'switchHUnchanged':torch.equal(cs.h,us.h),'switchMuChanges':not torch.equal(cs.mu,us.mu),
      'switchImmediateReadoutChanges':not torch.equal(changed,unchanged),'sourceStateUnchanged':all(torch.equal(a,b) for a,b in zip(before,state)),
      'labelsCannotDrive':torch.equal(p1,p2) and torch.equal(q1,q2),'quietInsertion':inserted,
      'observationGradient':float(model.weight_observation.grad.abs().max()),
      'muGradients':{n:float(p.grad.abs().max()) for n,p in model.named_parameters() if 'mu' in n},
      'tauGradient':float(model.log_tau_offset.grad.abs().max())}
elif operation=='branches':
    class Mutating:
        def initial(self,n):return e.ObservationEquilibriumState(*(torch.zeros((n,16)) for _ in range(3)))
        def step(self,x,state,dt,**kw):
            if kw.get('event',True):state=e.ObservationEquilibriumState(state.h+1,state.mu+2,state.s+3)
            else:
                state.h.add_(dt[:,None]/1000); state.mu.add_(dt[:,None]/500); state.s.add_(3*dt[:,None]/1000)
            return state.h+state.mu+state.s,state
    rows=[d.trajectory(4000,0,16)]; batch=e.pack(rows,torch.device('cpu')); batch['quietIndices']=[3,7,15]
    p,q=e.forward(Mutating(),'O576',batch)
    parts=[torch.full((2,n),float(i+1),requires_grad=True) for i,n in enumerate((8,8,16))]
    state=e.ObservationEquilibriumState(*parts); cloned=state.clone(); cleared=e.reset_state(state,torch.tensor([True,False]))
    sum(v.sum() for v in cloned).backward()
    result={'last':float(p[0,-1,0]),'branches':[[float(v) for v in branch[:,0]] for branch in q[0]],
      'cloneNoAliases':all(a.data_ptr()!=b.data_ptr() for a,b in zip(state,cloned)),
      'cloneKeepsAutograd':all(torch.equal(v.grad,torch.ones_like(v)) for v in parts),
      'resetAllParts':all(bool(torch.count_nonzero(v[0])==0) and torch.equal(v[1],o[1]) for v,o in zip(cleared,state)),
      'resetSourcePreserved':all(torch.equal(v,torch.full_like(v,float(i+1))) for i,v in enumerate(state))}
elif operation=='gates':
    rows=d.response_rows(); oracle=e.reference.response_metrics(torch.tensor([r['targets'] for r in rows],dtype=torch.float64),rows)
    def decision(candidate=None,response=None,noise=.010499,extra=None):
        return e.acceptance({'E576':{'objective':dict(level=.01,quiet=.012,event=.009),'raw7NoiseTwinMse':.01},
          'Z584':{'objective':dict(level=.009,quiet=.014,event=.008),'raw7NoiseTwinMse':.02},
          'O576':{'objective':candidate or dict(level=.008549,quiet=.011399,event=.008399),
            'raw7NoiseTwinMse':noise,'response':oracle if response is None else response,'bernoulliResponse':extra}},
          {'primary':{'totalRatio':.95,'quietRatio':.95,'eventRatio':1.05,'noiseTwinRatio':1.05}})
    lag=copy.deepcopy(oracle); lag[-1]['latencyUpperBoundSeconds']=16
    amp=copy.deepcopy(oracle); amp[0]['amplitudeRatio']=.84
    absent=copy.deepcopy(oracle); absent[1]['t50SampleBracket']=None
    duplicate=copy.deepcopy(oracle); duplicate[-1]=copy.deepcopy(duplicate[0])
    result={'pass':decision(),'badTotal':decision(dict(level=.009,quiet=.011399,event=.008399)),
      'noiseBestFailure':decision(noise=.010501),'late':decision(response=lag),'amplitude':decision(response=amp),
      'incomplete':decision(response=oracle[:-1]),'duplicate':decision(response=duplicate),'missingCrossing':decision(response=absent),
      'empty':decision(response=[]),'diagnosticCannotRescue':decision(response=lag,extra={'allPass':True}),
      'diagnosticCannotReject':decision(extra={'allPass':False})}
elif operation=='diagnostics':
    # Full frozen diagnostic layout, tiny untrained H8/H16 models: zero updates.
    initial=e.snapshot(e.LeakyGRU(8)); models={arm:e.training_start(initial,arm) for arm in e.ARMS}
    dev_rows=[d.trajectory(4024,r,16) for r in range(4)]
    seen={}; original_rollout=e.rollout
    def record_inputs(model,mode,batch,*args,**kw):
        seen.setdefault(mode,[]).append(e.digest(e.canonical({k:batch[k].tolist() for k in ('x','dt','reset')})))
        return original_rollout(model,mode,batch,*args,**kw)
    e.rollout=record_inputs
    metrics,insertion=e.evaluate_all(temp,{**models,'O576-s0':models['O576']},dev_rows,torch.full((16,),.5),time.monotonic()+50)
    noisy=d.bernoulli_response_rows(); prediction=torch.tensor([r['targets'] for r in noisy],dtype=torch.float64)
    prediction[:8,:,0]=0.; failed=e.bernoulli_response_metrics(prediction,noisy)
    manifest=e.read_json(temp/'evaluation-inputs.json'); counts=e.read_json(temp/'evaluation-counts.json')
    result={'allArmInputsIdentical':all(v==seen['E576'] for v in seen.values()),'inputSplitCount':len(seen['E576']),
      'inputManifestBeforeInference':manifest['beforeInference'],'inputHashValid':all(e.file_digest(temp/(k+'-inputs.jsonl'))==v['sha256'] for k,v in manifest['splits'].items()),
      'noiseSeeds':len(manifest['bernoulli']),'arms':{name:{'primary':len(v['response']),'raw':len(v['bernoulliResponse']['raw']),
        'groups':len(v['bernoulliResponse']['groups']),'complete':v['bernoulliResponse']['complete'],
        'allEight':all(g['count']==8 for g in v['bernoulliResponse']['groups']),
        'noiseTwinScalars':v['raw7NoiseTwinScalarCount']} for name,v in metrics.items()},
      'failedGroup':failed['groups'][0],'failedRawCount':len(failed['raw']),
      'dispersion':e.dispersion([None,float('nan'),1.,3.]),'counts':counts['models'],
      'insertions':insertion,'actualOptimizerUpdates':0}
elif operation=='train':
    train=e.pack([d.trajectory(4000,0,16),d.trajectory(4001,1,16)],torch.device('cpu'))
    dev_rows=[d.trajectory(4024,0,16),d.trajectory(4025,1,16)]; dev=e.pack(dev_rows,torch.device('cpu'))
    initial=e.snapshot(e.LeakyGRU(8))
    frozen={**e.plan('cpu','unused-tiny-fixture'),'epochs':3,'selectionEpochs':[3],'batchSize':2,
      'updatesPerArm':3,'eventExposuresPerArm':96,'supervisedEventExposuresPerArm':48}
    result={'arms':{},'artifacts':{}}; infos={}
    e.write_json(temp/'tiny-plan.json',frozen)
    with contextlib.redirect_stdout(io.StringIO()):
        for arm in e.ARMS:
            info,model=e.train_arm(temp,frozen,torch.device('cpu'),arm,initial,train,dev,time.monotonic()+40)
            e.write_json(temp/arm/'golden.json',e.golden(model,info['weightsSha256'],dev_rows[0])); infos[arm]=info
            result['arms'][arm]={k:info[k] for k in ['updates','parameterCount','updateScopeValid','allTrainableGroupsHadGradient','parityPassed','wideExtensionDelta','finalWideExtensionDelta','wideExtensionGradients','gradients','delta','finalDelta']}
            result['artifacts'][arm]={'directory':str(temp/arm),'sha256':info['weightsSha256']}
    e.write_json(temp/'tiny-training-evidence.json',{'arms':infos,'qualityStatus':'NOT_EVALUATED_TINY_MECHANISM_ONLY'})
    child_code='''import json,pathlib,sys,time
sys.path.insert(0,sys.argv[1]);import experiment as e;import torch
e.configure('cpu',123)
p=pathlib.Path(sys.argv[2]);frozen=e.read_json(p/'tiny-plan.json');infos=e.read_json(p/'tiny-training-evidence.json')['arms']
batch=e.pack([e.data.trajectory(4024,0,16),e.data.trajectory(4025,1,16)],torch.device('cpu'))
result={a:e.reload_arm(p,a,info,batch,e.digest(e.canonical(frozen)),frozen['epochs'],time.monotonic()+30) for a,info in infos.items()}
result['wrongPlanRejected']=not e.checkpoint_binding(p/'O576',infos['O576']['weightsSha256'],'0'*64,3,3)
result['wrongUpdatesRejected']=not e.checkpoint_binding(p/'O576',infos['O576']['weightsSha256'],e.digest(e.canonical(frozen)),3,4)
result['cudaInitialized']=torch.cuda.is_initialized()
print(json.dumps(result))'''
    child=subprocess.run([sys.executable,'-X','utf8','-I','-B','-c',child_code,str(pathlib.Path(sys.argv[1]).parent),str(temp)],
      capture_output=True,text=True,encoding='utf-8',env=dict(os.environ),timeout=40,check=False)
    (temp/'fresh-cpu.stdout.log').write_text(child.stdout,encoding='utf-8'); (temp/'fresh-cpu.stderr.log').write_text(child.stderr,encoding='utf-8')
    if child.returncode:raise RuntimeError('FRESH_CPU_FAILED: '+child.stderr)
    result['freshProcessReload']=json.loads(child.stdout)
    result['actualOptimizerUpdates']=sum(v['updates'] for v in infos.values())
else:raise ValueError(operation)
result['cudaInitialized']=torch.cuda.is_initialized()
print(json.dumps(result,allow_nan=False))
`;

function fixture(t: TestContext) {
  const base = realpathSync(tmpdir());
  const rel = relative(root, base);
  assert(isAbsolute(base) && (rel.startsWith('..' + sep) || rel === '..' || isAbsolute(rel)), 'source-external temporary root required');
  assert(!base.toLowerCase().includes('onedrive'), 'runtime output stays outside OneDrive');
  const directory = mkdtempSync(join(base, 'aff-observation-mechanism-'));
  const temp = join(directory, 'temp'); mkdirSync(temp);
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'AUTHOR_SYNTHETIC_H8_H16_CPU_ONLY', test: t.name,
    sourceSha256: createHash('sha256').update(readFileSync(source)).digest('hex'), formalSealed: 'NOT_RUN' }));
  return (operation: string): any => {
    const child = spawnSync(python, ['-X', 'utf8', '-I', '-B', '-c', bridge, source], {
      input: JSON.stringify({ operation, directory }), encoding: 'utf8', cwd: directory,
      env: { ...process.env, TEMP: temp, TMP: temp, TMPDIR: temp, CUDA_VISIBLE_DEVICES: '-1',
        OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1', PYTHONDONTWRITEBYTECODE: '1' },
      timeout: 60_000, maxBuffer: 8 * 1024 * 1024,
    });
    writeFileSync(join(directory, operation + '.stdout.log'), child.stdout ?? '');
    writeFileSync(join(directory, operation + '.stderr.log'), child.stderr ?? '');
    assert.equal(child.status, 0, child.stderr || String(child.error));
    const value = JSON.parse(child.stdout);
    assert.equal(value.cudaInitialized, false);
    return value;
  };
}

test('fresh randomness and eight Bernoulli streams preserve exact physical and continuous observations', t => {
  const r = fixture(t)('data');
  assert.equal(r.train, 96); assert.equal(r.dev, 48); assert.equal(r.seed, 2026110531);
  assert.equal(r.namespace, 'AFF-OBSERVATION-READOUT-1');
  assert.deepEqual(r.trainFamilies, Array.from({ length: 24 }, (_, i) => 4000 + i));
  assert.deepEqual(r.devFamilies, Array.from({ length: 12 }, (_, i) => 4024 + i));
  for (const key of ['allNamespaces', 'newActualTau', 'oldGeneratorUntouched', 'sameNoiseTargetsMasks', 'noiseDiffers',
    'unobservableInputsEqual', 'unobservableTargetsDifferent', 'sealedRejected', 'noiseDeterministic', 'noisePreservesPhysical',
    'noisePreservesContinuous', 'noiseOnlyBinary', 'directionsKept', 'primaryNotMutated']) assert.equal(r[key], true, key);
  assert.deepEqual(r.times.slice(0, 8), [0, 1, 5, 15, 30, 60, 90, 119]);
  assert.equal(r.noiseRows, 192); assert.equal(r.uniqueSeeds, 192); assert(r.changedBinary > 0);
  assert.equal(r.seedExample, createHash('sha256').update('AFF-OBSERVATION-READOUT-1|2026110531|bernoulli-response|4024|1|0').digest('hex'));
});

test('three warm starts preserve the original function and independently embed all capacity gate blocks', t => {
  const r = fixture(t)('warmstart');
  assert.equal(r.elapsedDtype, 'torch.float32'); assert.equal(r.elapsedPreserved, true);
  assert.equal(r.learnedEquilibriumWarmstartRejected, true);
  for (const name of ['E576', 'Z584', 'O576']) {
    assert(r.arms[name].maxAbs <= 2e-6, name);
    for (const key of ['allTrainable', 'importedTauEmpty', 'rngPreserved']) assert.equal(r.arms[name][key], true, `${name}:${key}`);
  }
  assert.equal(r.arms.E576.parameters, 3 * 8 ** 2 + 217 * 8 + 16);
  assert.equal(r.arms.O576.parameters, 3 * 8 ** 2 + 217 * 8 + 16 + 768);
  assert.equal(r.arms.Z584.parameters, 3 * 16 ** 2 + 167 * 16 + 16);
  for (const key of ['gatesCopied', 'outgoingZero', 'newInputsActive']) assert.equal(r.arms.Z584[key], true, key);
});

test('s0 removes current and held readout including signed slots while retaining exactly the E dynamics', t => {
  const r = fixture(t)('causality');
  for (const key of ['eventReadoutChanges', 'ablationEventDynamicsIdentical', 'ablationSZero', 'quietInputIgnored', 'quietHoldsS',
    'quietAblationDynamicsIdentical', 'switchHUnchanged', 'switchMuChanges', 'switchImmediateReadoutChanges', 'sourceStateUnchanged', 'labelsCannotDrive']) assert.equal(r[key], true, key);
  assert(r.ablationMatchesOriginalIncludingSigned <= 2e-6); assert(r.quietAblationMatches <= 2e-6);
  assert.equal(r.quietInsertion.pass, true); assert.deepEqual(Object.keys(r.quietInsertion.maxErrorByStatePart), ['h', 'mu', 's']);
  assert(r.observationGradient > 0 && r.tauGradient > 0);
  for (const value of Object.values(r.muGradients) as number[]) assert(value > 0);
});

test('quiet branches clone all three states and masked reset preserves the untouched rows', t => {
  const r = fixture(t)('branches');
  assert.equal(r.last, 96);
  assert.deepEqual(r.branches, [4, 8, 16].map(n => [1, 15, 60, 300, 600].map(h => 6 * n + 6 * h)));
  for (const key of ['cloneNoAliases', 'cloneKeepsAutograd', 'resetAllParts', 'resetSourcePreserved']) assert.equal(r[key], true, key);
});

test('all five primary gates use the best baseline and require all 48 original response groups', t => {
  const r = fixture(t)('gates');
  assert.equal(r.pass.developerPass, true); assert.equal(Object.keys(r.pass.gates).length, 5);
  assert.equal(r.pass.primaryResponse.actualGroups, 48);
  assert.equal(r.badTotal.gates.totalImprovesBoth, false);
  assert.equal(r.noiseBestFailure.gates.raw7NoiseTwinNoninferiorToBest, false);
  for (const key of ['late', 'amplitude', 'incomplete', 'duplicate', 'missingCrossing', 'empty', 'diagnosticCannotRescue']) {
    assert.equal(r[key].gates.responseAmplitudeAndLatency, false, key); assert.equal(r[key].developerPass, false, key);
  }
  assert.equal(r.diagnosticCannotReject.developerPass, true);
  assert.equal(r.pass.bernoulliDiagnosticUsedForDecision, false);
});

test('tiny diagnostic integration retains 384 records, missing crossings, shared inputs and post-prefix noise counts', t => {
  const r = fixture(t)('diagnostics');
  assert.equal(r.actualOptimizerUpdates, 0);
  for (const key of ['allArmInputsIdentical', 'inputManifestBeforeInference', 'inputHashValid']) assert.equal(r[key], true, key);
  assert.equal(r.inputSplitCount, 5); assert.equal(r.noiseSeeds, 192);
  for (const info of Object.values(r.arms) as any[]) {
    assert.equal(info.primary, 48); assert.equal(info.raw, 384); assert.equal(info.groups, 48);
    assert.equal(info.complete, true); assert.equal(info.allEight, true); assert.equal(info.noiseTwinScalars, 8 * 7);
  }
  assert.equal(r.failedRawCount, 384); assert.equal(r.failedGroup.count, 8);
  assert.equal(r.failedGroup.predictedMissingCrossingCount, 8); assert.equal(r.failedGroup.missingLatencyCount, 8);
  assert.equal(r.failedGroup.statistics.t50Seconds.nullCount, 8); assert.equal(r.failedGroup.statistics.t50Seconds.mean, null);
  assert.deepEqual(r.dispersion, { finiteCount: 2, nullCount: 1, nonfiniteCount: 1, mean: 2, populationStd: 1, min: 1, max: 3 });
  for (const name of ['E576', 'Z584', 'O576', 'O576-s0']) assert.equal(r.counts[name].bernoulli.eventRows, 192 * 191);
  for (const info of Object.values(r.insertions) as any[]) assert.equal(info.pass, true);
});

test('nine tiny updates export all learned groups and bind fresh CPU checkpoints plus native TypeScript', t => {
  const r = fixture(t)('train');
  assert.equal(r.actualOptimizerUpdates, 9); assert.equal(r.freshProcessReload.cudaInitialized, false);
  assert.equal(r.freshProcessReload.wrongPlanRejected, true); assert.equal(r.freshProcessReload.wrongUpdatesRejected, true);
  for (const arm of ['E576', 'Z584', 'O576']) {
    assert.equal(r.arms[arm].updates, 3);
    for (const key of ['updateScopeValid', 'allTrainableGroupsHadGradient', 'parityPassed']) assert.equal(r.arms[arm][key], true, `${arm}:${key}`);
    assert(r.freshProcessReload[arm].maxAbs <= 2e-6);
    for (const key of ['actualDeltasMatch', 'selectedCheckpointBindingMatch', 'finalCheckpointBindingMatch']) assert.equal(r.freshProcessReload[arm][key], true, `${arm}:${key}`);
    assert.equal(r.freshProcessReload[arm].finalOptimizerUpdates, 3);
    for (const delta of Object.values(r.arms[arm].delta) as any[]) assert(delta.changedElements > 0);
    for (const delta of Object.values(r.arms[arm].finalDelta) as any[]) assert(delta.changedElements > 0);
    const artifact = r.artifacts[arm];
    const manifest = JSON.parse(readFileSync(join(artifact.directory, 'manifest.json'), 'utf8'));
    assert.equal(Object.keys(manifest).length, 4);
    if (arm === 'O576') assert.equal(manifest.format, 'affect-observation-equilibrium-gru-v1');
    const weights = loadAffectWeights(manifest, readFileSync(join(artifact.directory, 'weights.f32le')), artifact.sha256);
    assert.equal(inspectAffectWeights(weights).parameterCount, r.arms[arm].parameterCount);
    const network = createAffectNetwork(weights);
    const golden = JSON.parse(readFileSync(join(artifact.directory, 'golden.json'), 'utf8'));
    for (const frame of golden.frames) {
      const result = network.step(frame.input);
      assert.equal(result.status, 'available');
      if (result.status !== 'available') throw new Error('unavailable numeric fixture');
      result.predictions.forEach((value, i) => assert(Math.abs(value - frame.predictions[i]) <= 2e-5, `${arm}:${i}`));
    }
    network.close();
  }
  for (const key of ['newInputRows', 'newRecurrentRows', 'outgoingToOld', 'readoutColumns']) {
    assert.equal(r.arms.Z584.wideExtensionGradients[key].nonzero, true);
    assert(r.arms.Z584.wideExtensionDelta[key].changedElements > 0);
    assert(r.arms.Z584.finalWideExtensionDelta[key].changedElements > 0);
  }
  assert.equal(r.arms.O576.gradients.weight_observation.nonzero, true);
});
