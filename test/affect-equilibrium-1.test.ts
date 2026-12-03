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
const source = join(root, 'research/affect-equilibrium-1/experiment.py');
const python = process.env.AFFECT_DYNAMICS_PYTHON ?? 'python';
const bridge = String.raw`
import contextlib, copy, io, json, pathlib, subprocess, sys, time
request=json.loads(sys.stdin.buffer.read().decode('utf-8'))
sys.path.insert(0,str(pathlib.Path(sys.argv[1]).parent))
import experiment as e
import torch
e.configure('cpu',123)
d=e.data;temp=pathlib.Path(request['directory']);operation=request['operation']
if operation=='data':
    train,dev=d.dataset('train'),d.dataset('dev');twins=d.unobservable_twins()
    rejected=False
    try:d.dataset('sealed')
    except ValueError:rejected=True
    result={'train':len(train),'dev':len(dev),'seed':d.SEED,
      'trainFamilies':sorted({r['family'] for r in train}),'devFamilies':sorted({r['family'] for r in dev}),
      'sameNoiseTargets':all(train[i+2]['targets']==train[i+3]['targets'] for i in range(0,len(train),4)),
      'noiseDiffers':train[2]['events']!=train[3]['events'],
      'unobservableInputsEqual':twins[0]['events']==twins[1]['events'],
      'unobservableTargetsDifferent':twins[0]['target']!=twins[1]['target'],
      'unobservableQuietDifferent':twins[0]['quietTargets']!=twins[1]['quietTargets'],
      'sealedRejected':rejected,'times':train[0]['timesSeconds'],
      'denseEvents':len(d.response_rows()[0]['events']),'sparseEvents':len(d.sparse_response_rows()[0]['events'])}
elif operation=='warmstart':
    original=e.LeakyGRU(8);initial=e.snapshot(original)
    rows=[d.trajectory(3024,0,16),d.trajectory(3025,1,16)];batch=e.pack(rows,torch.device('cpu'))
    old=e.rollout(original,'Z576',batch);arms={}
    for arm in e.ARMS:
        model=e.training_start(initial,arm);p=e.rollout(model,arm,batch)
        arms[arm]={'maxAbs':max(float((a-b).abs().max()) for a,b in zip(old,p)),
          'parameters':sum(v.numel() for v in model.parameters()),
          'allTrainable':all(v.requires_grad for v in model.parameters()),'importedTauEmpty':model.imported_tau_ms.numel()==0}
        if arm=='Z584':
            snap=e.snapshot(model);H=model.hidden_size
            arms[arm]['gatesCopied']=all(torch.equal(snap['weight_ih'][g*H:g*H+8],initial['weight_ih'][g*8:(g+1)*8]) and torch.equal(snap['weight_hh'][g*H:g*H+8,:8],initial['weight_hh'][g*8:(g+1)*8]) for g in range(3))
            arms[arm]['outgoingZero']=bool(all(torch.count_nonzero(snap['weight_hh'][g*H:g*H+8,8:])==0 for g in range(3)) and torch.count_nonzero(snap['weight_out'][:,8:])==0)
            arms[arm]['newInputsActive']=bool(all(torch.count_nonzero(snap['weight_ih'][g*H+8:(g+1)*H])>0 for g in range(3)))
    result={'arms':arms,'elapsedDtype':str(batch['dt'].dtype),
            'elapsedPreserved':batch['dt'].tolist()==[[v['elapsedMs'] for v in row['events']] for row in rows]}
elif operation=='causality':
    model=e.EquilibriumGRU(8)
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        # Interior tau avoids a lower-bound log/exp rounding clip in this gradient fixture.
        model.log_tau_offset.copy_(torch.log(torch.full((8,),2000.)/model.base_tau_ms))
        model.weight_mu[:,9]=2;model.bias_mu.fill_(-1);model.head.weight[0,0]=1
    low=torch.zeros((1,48));low[0,9]=.2;high=low.clone();high[0,9]=.8;zero=torch.zeros((1,))
    _,ls=e.step(model,'E576',low,model.initial(1),zero)
    _,hs=e.step(model,'E576',high,model.initial(1),zero)
    lp,lq=e.step(model,'E576',low,ls.clone(),torch.tensor([1000.]),event=False)
    hp,hq=e.step(model,'E576',high,hs.clone(),torch.tensor([1000.]),event=False)
    before=ls.clone()
    switched,ss=e.step(model,'E576',high,ls.clone(),torch.tensor([500.]))
    unchanged,us=e.step(model,'E576',low,ls.clone(),torch.tensor([500.]))
    future,_=e.step(model,'E576',high,ss.clone(),torch.tensor([1000.]),event=False)
    oldfuture,_=e.step(model,'E576',low,us.clone(),torch.tensor([1000.]),event=False)
    rows=[d.trajectory(3000,0,16),d.trajectory(3001,1,16)];batch=e.pack(rows,torch.device('cpu'))
    counter=dict(eventCalls=0,eventRows=0,quietCalls=0,quietRows=0)
    inserted=e.quiet_insertion(model,'E576',batch,counter)
    p,q=e.forward(model,'E576',batch);changed=copy.deepcopy(rows);changed[0]['targets']=[[.99]*16]*16
    p2,q2=e.forward(model,'E576',e.pack(changed,torch.device('cpu')))
    loss=e.level_loss(p,q,batch)['level'];loss.backward()
    result={'low':float(lp[0,0]),'high':float(hp[0,0]),'lowState':float(lq.h[0,0]),
      'switchOutputEqual':torch.equal(switched,unchanged),'switchStateEqual':torch.equal(ss.h,us.h),
      'switchMuDifferent':not torch.equal(ss.mu,us.mu),'futureDifferent':not torch.equal(future,oldfuture),
      'sourceStateUnchanged':torch.equal(before.h,ls.h) and torch.equal(before.mu,ls.mu),
      'labelsCannotDrive':torch.equal(p,p2) and torch.equal(q,q2),'quietInsertion':inserted,
      'muGradients':{n:float(p.grad.abs().max()) for n,p in model.named_parameters() if 'mu' in n},
      'tauGradient':float(model.log_tau_offset.grad.abs().max())}
elif operation=='branches':
    class Mutating:
        def initial(self,n):return e.EquilibriumState(torch.zeros((n,16)),torch.zeros((n,16)))
        def step(self,x,state,dt,**kw):
            if kw.get('event',True):state=e.EquilibriumState(state.h+1,state.mu+2)
            else:state.h.add_(dt[:,None]/1000);state.mu.add_(dt[:,None]/500)
            return state.h+state.mu,state
    rows=[d.trajectory(3000,0,16)];batch=e.pack(rows,torch.device('cpu'));batch['quietIndices']=[3,7,15]
    p,q=e.forward(Mutating(),'E576',batch)
    result={'last':float(p[0,-1,0]),'branches':[[float(v) for v in branch[:,0]] for branch in q[0]]}
elif operation=='gates':
    row=d.response_rows()[0];oracle=e.reference.response_metrics(torch.tensor([row['targets']],dtype=torch.float64),[row])
    def decision(z,wide,candidate,response=oracle):
        return e.acceptance({'Z576':{'objective':z},'Z584':{'objective':wide},'E576':{'objective':candidate,'response':response}}, {'primary':{'totalRatio':.95,'quietRatio':.95,'eventRatio':1.05}})
    z=dict(level=.01,quiet=.012,event=.009);wide=dict(level=.009,quiet=.014,event=.008)
    good=dict(level=.008549,quiet=.011399,event=.008399)
    bad=dict(good,level=.009);lag=copy.deepcopy(oracle);lag[0]['latencyUpperBoundSeconds']=3
    result={'pass':decision(z,wide,good),'wrongBest':decision(z,wide,bad),'late':decision(z,wide,good,lag)}
elif operation=='train':
    train=e.pack([d.trajectory(3000,0,16),d.trajectory(3001,1,16)],torch.device('cpu'))
    dev_rows=[d.trajectory(3024,0,16),d.trajectory(3025,1,16)];dev=e.pack(dev_rows,torch.device('cpu'))
    initial=e.snapshot(e.LeakyGRU(8))
    frozen={**e.plan('cpu','unused-tiny-fixture'),'epochs':3,'selectionEpochs':[3],'batchSize':2,
      'updatesPerArm':3,'eventExposuresPerArm':96,'supervisedEventExposuresPerArm':48}
    result={'arms':{},'artifacts':{}}
    with contextlib.redirect_stdout(io.StringIO()):
        for arm in e.ARMS:
            info,model=e.train_arm(temp,frozen,torch.device('cpu'),arm,initial,train,dev,time.monotonic()+40)
            e.write_json(temp/arm/'golden.json',e.golden(model,info['weightsSha256'],dev_rows[0]))
            result['arms'][arm]={k:info[k] for k in ['updates','parameterCount','updateScopeValid','allTrainableGroupsHadGradient','parityPassed','wideExtensionDelta','gradients']}
            result['artifacts'][arm]={'directory':str(temp/arm),'sha256':info['weightsSha256']}
    child_code='''import json,pathlib,sys
sys.path.insert(0,sys.argv[1]);import experiment as e;import torch
e.configure('cpu',123)
p=pathlib.Path(sys.argv[2]);out={}
for arm,pin in json.loads(sys.argv[3]).items():
 m,_=e.load_model(p/arm,pin);batch=e.pack([e.data.trajectory(3024,0,16),e.data.trajectory(3025,1,16)],torch.device('cpu'));ref=e.read_json(p/arm/'cpu-reference.json');out[arm]=max(float((v-torch.tensor(ref[k])).abs().max()) for v,k in zip(e.rollout(m,arm,batch),('eventPredictions','quietPredictions')))
print(json.dumps(out))'''
    child=subprocess.run([sys.executable,'-X','utf8','-I','-B','-c',child_code,str(pathlib.Path(sys.argv[1]).parent),str(temp),json.dumps({a:v['sha256'] for a,v in result['artifacts'].items()})],capture_output=True,text=True,encoding='utf-8',timeout=40,check=True)
    result['freshProcessReload']=json.loads(child.stdout)
else:raise ValueError(operation)
result['cudaInitialized']=torch.cuda.is_initialized()
print(json.dumps(result,allow_nan=False))
`;

function fixture(t: TestContext) {
  const base = realpathSync(tmpdir());
  const rel = relative(root, base);
  assert(isAbsolute(base) && (rel.startsWith('..' + sep) || rel === '..' || isAbsolute(rel)), 'source-external temporary root required');
  assert(!base.toLowerCase().includes('onedrive'), 'runtime output stays outside OneDrive');
  const directory = mkdtempSync(join(base, 'aff-equilibrium-mechanism-'));
  const temp = join(directory, 'temp'); mkdirSync(temp);
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'NEW_SYNTHETIC_H8_H16_ONLY', test: t.name,
    sourceSha256: createHash('sha256').update(readFileSync(source)).digest('hex') }));
  return (operation: string): any => {
    const child = spawnSync(python, ['-X', 'utf8', '-I', '-B', '-c', bridge, source], {
      input: JSON.stringify({ operation, directory }), encoding: 'utf8', cwd: directory,
      env: { ...process.env, TEMP: temp, TMP: temp, TMPDIR: temp, CUDA_VISIBLE_DEVICES: '-1',
        OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1', PYTHONDONTWRITEBYTECODE: '1' },
      timeout: 60_000, maxBuffer: 4 * 1024 * 1024,
    });
    writeFileSync(join(directory, operation + '.stdout.log'), child.stdout ?? '');
    writeFileSync(join(directory, operation + '.stderr.log'), child.stderr ?? '');
    assert.equal(child.status, 0, child.stderr || String(child.error));
    const value = JSON.parse(child.stdout);
    assert.equal(value.cudaInitialized, false);
    return value;
  };
}

test('new families preserve analytic targets and expose unobservable-driver twins', t => {
  const r = fixture(t)('data');
  assert.equal(r.train, 96); assert.equal(r.dev, 48); assert.equal(r.seed, 2026110523);
  assert.deepEqual(r.trainFamilies, Array.from({ length: 24 }, (_, i) => 3000 + i));
  assert.deepEqual(r.devFamilies, Array.from({ length: 12 }, (_, i) => 3024 + i));
  for (const key of ['sameNoiseTargets', 'noiseDiffers', 'unobservableInputsEqual', 'unobservableTargetsDifferent', 'unobservableQuietDifferent', 'sealedRejected']) assert.equal(r[key], true, key);
  assert.deepEqual(r.times.slice(0, 8), [0, 1, 5, 15, 30, 60, 90, 119]);
  assert.equal(r.denseEvents, 191); assert.equal(r.sparseEvents, 35);
});

test('zero-equilibrium and capacity controls preserve the original function at warm start', t => {
  const r = fixture(t)('warmstart');
  assert.equal(r.elapsedDtype, 'torch.float32'); assert.equal(r.elapsedPreserved, true);
  for (const name of ['Z576', 'E576', 'Z584']) {
    assert(r.arms[name].maxAbs <= 2e-6, name);
    assert.equal(r.arms[name].allTrainable, true); assert.equal(r.arms[name].importedTauEmpty, true);
  }
  assert.equal(r.arms.Z576.parameters, 3 * 8 ** 2 + 167 * 8 + 16);
  assert.equal(r.arms.E576.parameters, 3 * 8 ** 2 + 217 * 8 + 16);
  assert.equal(r.arms.Z584.parameters, 3 * 16 ** 2 + 167 * 16 + 16);
  for (const key of ['gatesCopied', 'outgoingZero', 'newInputsActive']) assert.equal(r.arms.Z584[key], true, key);
});

test('held equilibrium is causal, differentiable and invariant to inserted quiet reads', t => {
  const r = fixture(t)('causality');
  const expected = Math.tanh(-0.6) * (1 - Math.exp(-0.5));
  assert(Math.abs(r.lowState - expected) <= 2e-6);
  assert(r.low < 0.5 && r.high > 0.5);
  for (const key of ['switchOutputEqual', 'switchStateEqual', 'switchMuDifferent', 'futureDifferent', 'sourceStateUnchanged', 'labelsCannotDrive']) assert.equal(r[key], true, key);
  assert.equal(r.quietInsertion.pass, true); assert(r.tauGradient > 0);
  for (const value of Object.values(r.muGradients) as number[]) assert(value > 0);
});

test('each quiet horizon clones both states without advancing the event trajectory', t => {
  const r = fixture(t)('branches');
  assert.equal(r.last, 48);
  assert.deepEqual(r.branches, [4, 8, 16].map(n => [1, 15, 60, 300, 600].map(h => 3 * n + 3 * h)));
});

test('primary gates use each best baseline and retain the original latency bound', t => {
  const r = fixture(t)('gates');
  assert.equal(r.pass.developerPass, true);
  assert.equal(r.wrongBest.gates.totalImprovesBoth, false);
  assert.equal(r.late.gates.responseAmplitudeAndLatency, false);
});

test('tiny real updates activate all arms and exports reload in new Python and native TypeScript', t => {
  const r = fixture(t)('train');
  for (const arm of ['Z576', 'E576', 'Z584']) {
    assert.equal(r.arms[arm].updates, 3);
    for (const key of ['updateScopeValid', 'allTrainableGroupsHadGradient', 'parityPassed']) assert.equal(r.arms[arm][key], true, `${arm}:${key}`);
    assert(r.freshProcessReload[arm] <= 2e-6);
    const artifact = r.artifacts[arm];
    const weights = loadAffectWeights(JSON.parse(readFileSync(join(artifact.directory, 'manifest.json'), 'utf8')),
      readFileSync(join(artifact.directory, 'weights.f32le')), artifact.sha256);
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
});
