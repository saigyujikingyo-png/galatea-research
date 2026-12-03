import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { mapAffectOutputTarget } from '../src/affect-output-dynamics.ts';

const root = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
const source = join(root, 'research/affect-dynamics-2/experiment.py');
const python = process.env.AFFECT_DYNAMICS_PYTHON ?? 'python';
const bridge = String.raw`
import contextlib, copy, io, json, math, pathlib, sys, time
request = json.loads(sys.stdin.buffer.read().decode('utf-8'))
sys.path.insert(0, str(pathlib.Path(sys.argv[1]).parent))
import data
operation = request['operation']
if operation == 'data':
    train, dev = data.dataset('train'), data.dataset('dev')
    denied = False
    try: data.dataset('sealed')
    except ValueError: denied = True
    twins = all(train[i+2]['targets'] == train[i+3]['targets'] and
                [e['mask'] for e in train[i+2]['events']] == [e['mask'] for e in train[i+3]['events']]
                for i in range(0,len(train),4))
    row = copy.deepcopy(train[0]); row['burnIn'] = 0
    for event in row['events']: event['mask'] = [True]*16
    base = data.event_pairs(row,600)
    row['events'][3]['mask'][5] = False
    interior = data.event_pairs(row,600)
    row['events'][3]['mask'][5] = True; row['events'][3]['reset'] = True
    reset = data.event_pairs(row,600)
    row['events'][3]['reset'] = False; row['events'][3]['elapsedMs'] += 1
    badtime = False
    try: data.event_pairs(row,600)
    except ValueError: badtime = True
    rows = train + dev
    result = {'trainRows':len(train),'devRows':len(dev),'repeat':train==data.dataset('train'),
      'familyDisjoint':not({r['family'] for r in train}&{r['family'] for r in dev}),
      'sealedRejected':denied,'twins':twins,'differentNoise':train[2]['events']!=train[3]['events'],
      'timing':train[0]['timesSeconds'],'basePair':(0,40) in base,'interiorExcluded':(0,40) not in interior,
      'resetExcluded':(0,40) not in reset,'badTimeRejected':badtime,
      'bridgeSlots':list(data.BRIDGE_SLOTS),
      'bridgeHidden':all(all(not r['events'][i]['mask'][j] and r['events'][i]['values'][j]==0
                          for j in data.BRIDGE_SLOTS) for r in rows
                         for i in r['identifiability']['hiddenControlAndStateIndices']),
      'binaryObservations':sorted({e['values'][j] for r in rows for e in r['events'] for j in data.BINARY if e['mask'][j]}),
      'fractionalTargets':all(0<y[j]<1 for r in rows for y in r['targets'] for j in data.BINARY),
      'boundedTargets':all(0<=v<=1 for r in rows for y in r['targets'] for v in y),
      'knownPrefix':all(all(all(e['mask']) for e in r['events'][:8]) for r in rows)}
elif operation == 'mapping':
    result = [data.raw7(v['prediction'],v['mask']) for v in request['cases']]
else:
    import experiment as e
    import torch
    e.configure('cpu',123)
    temp=pathlib.Path(request['directory'])
    if operation == 'objective':
        rows=[]
        for index in range(2):
            times=[0,1,15,60,300,600]
            events=[{'values':[0.]*16,'mask':[True]*16,'ageMs':[0.]*16,
                     'elapsedMs':0 if i==0 else (t-times[i-1])*1000,'reset':False} for i,t in enumerate(times)]
            if index: events[2]['mask'][5]=False
            y=[[.1+.001*t]*15+[.4] for t in times]
            q=[[.71+.01*h]*15+[.4] for h in range(5)]
            rows.append({'family':2000+index,'replicate':0,'events':events,'timesSeconds':times,
                         'targets':y,'quietTargets':[q],'quietIndices':[5],'burnIn':0})
        scales=e.fit_scales(rows); packed=e.pack(rows,torch.device('cpu'))
        # Double-precision fixture targets avoid measuring serialization rounding.
        packed['y']=torch.tensor([r['targets'] for r in rows],dtype=torch.float64)
        packed['qy']=torch.tensor([r['quietTargets'] for r in rows],dtype=torch.float64)
        gain=torch.tensor([.9,.6],dtype=torch.float64)[:,None,None]
        bias=torch.tensor([.02,.1],dtype=torch.float64)[:,None,None]
        p=packed['y']*gain+bias; q=packed['qy']*gain[:,None]+bias[:,None]
        scored=e.metrics(p,q,packed,scales)
        perfect=e.metrics(packed['y'],packed['qy'],packed,scales)
        rejected=False
        bad=copy.deepcopy(rows);bad[0]['family']=2024
        try:e.fit_scales(bad)
        except ValueError:rejected=True
        reverse=e.pack(list(reversed(rows)),torch.device('cpu'))
        reverse['y']=packed['y'].flip(0);reverse['qy']=packed['qy'].flip(0)
        result={'scales':scales,'metrics':scored,'perfect':perfect,'devScaleRejected':rejected,
                'permuted':e.metrics(p.flip(0),q.flip(0),reverse,scales)['ms'],
                'truth':torch.cat((packed['y'],packed['qy'].flatten(1,2)),1).tolist(),
                'prediction':torch.cat((p,q.flatten(1,2)),1).tolist()}
    elif operation == 'causality':
        rows=[data.trajectory(2000,0,16),data.trajectory(2001,1,16)]
        packed=e.pack(rows,torch.device('cpu'));initial=e.snapshot(e.LeakyGRU(8))
        model=e.training_start(initial,'B');counter={};p,q=e.forward(model,'B',packed,counter=counter)
        hidden=model.initial(2); events=[];branches=[]
        for i in range(16):
            v,hidden=model.step(packed['x'][:,i],hidden,packed['dt'][:,i]);events.append(e.normalized(v))
            if i==15:
                before=hidden.clone()
                for h in data.HORIZONS:
                    v,_=model.step(torch.zeros_like(packed['x'][:,i]),before.clone(),packed['dt'].new_full((2,),h*1000),event=False)
                    branches.append(e.normalized(v))
        changed=copy.deepcopy(rows);changed[0]['targets']=[[.99]*16]*16
        other=e.pack(changed,torch.device('cpu'));p2,q2=e.forward(model,'B',other)
        future=copy.deepcopy(rows);future[0]['events'][-1]['values'][6]=.2
        pf,_=e.forward(model,'B',e.pack(future,torch.device('cpu')))
        class MutatingQuiet:
            def initial(self,n):return torch.zeros((n,16))
            def step(self,x,h,dt,**kw):
                if kw.get('event',True):h=h+1
                else:h.add_(dt[:,None]/1000)
                return h,h
        probe={**packed,'quietIndices':[3,7,15]}
        mp,mq=e.forward(MutatingQuiet(),'B',probe)
        scales=e.fit_scales(rows)
        loss=e.loss_terms(p,q,packed,scales)['level'];loss.backward()
        result={'eventsEqual':torch.equal(p,torch.stack(events,1)),
                'branchesEqual':torch.equal(q[:,0],torch.stack(branches,1)),
                'labelsDoNotChangePredictions':torch.equal(p,p2) and torch.equal(q,q2),
                'labelsChangeLoss':float(loss)!=float(e.loss_terms(p2,q2,other,scales)['level']),
                'futureCannotChangePast':torch.equal(p[:,:-1],pf[:,:-1]),
                'mutationDoesNotLeak':float(mp[0,-1,0])==16,
                'branchesOriginalHidden':[float(mq[0,b,h,0]) for b in range(3) for h in range(5)],
                'tauGradient':float(model.log_tau_offset.grad.abs().max()),
                'importedTauEmpty':model.imported_tau_ms.numel()==0,'actualCalls':counter}
    elif operation == 'train':
        train_rows=[data.trajectory(2000,0,16),data.trajectory(2001,1,16)]
        dev_rows=[data.trajectory(2024,0,16),data.trajectory(2025,1,16)]
        train,dev=e.pack(train_rows,torch.device('cpu')),e.pack(dev_rows,torch.device('cpu'))
        scales=e.fit_scales(train_rows);initial=e.snapshot(e.LeakyGRU(8))
        frozen={**e.plan('cpu',{}),'epochs':1,'selectionEpochs':[1],'batchSize':2,'updatesPerArm':1,
                'eventExposuresPerArm':32,'supervisedEventExposuresPerArm':16}
        arms={}; reloads={}
        with contextlib.redirect_stdout(io.StringIO()):
            for arm in e.ARMS:
                arms[arm],model=e.train_arm(temp,frozen,torch.device('cpu'),arm,initial,train,dev,scales,time.monotonic()+40)
                loaded,_=e.load_model(temp/arm,arms[arm]['weightsSha256'])
                reloads[arm]=max(float((a-b).abs().max()) for a,b in zip(e.rollout(model,arm,dev),e.rollout(loaded,arm,dev)))
        fault=temp/'synthetic-parity-fault';fault.mkdir()
        original=e.rollout; calls=0
        def injected(*args,**kwargs):
            global calls
            calls+=1;p,q=original(*args,**kwargs)
            return (p+3e-6,q) if calls==2 else (p,q)
        e.rollout=injected
        with contextlib.redirect_stdout(io.StringIO()):
            failed,_=e.train_arm(fault,frozen,torch.device('cpu'),'C',initial,train,dev,scales,time.monotonic()+40)
        e.rollout=original
        result={'arms':arms,'reloadMaxErrors':reloads,'frozen':e.plan('cpu',{}),
                'syntheticParityFault':{'rejected':not failed['parityPassed'],
                  'reportPreserved':(fault/'C-report.json').exists(),'gradientsPreserved':bool(failed['gradients']),
                  'error':failed['selectedDeviceCpuMaxAbs'],'tolerance':failed['parityTolerance']}}
    elif operation == 'lag-regression':
        row=data.probe(2026,1,'primed-step')
        tau=row['tauSeconds'][1]; times=row['timesSeconds']
        before=times.index(899);end=times.index(1500)
        threshold=(row['targets'][before][1]+row['targets'][end][1])/2
        equilibrium=row['stepControl'];x0=row['stepState'][1]
        exact=-tau*math.log((threshold-equilibrium)/(x0-equilibrium))-15
        def delayed_prediction(delay):
            values=copy.deepcopy(row['targets'])
            for i,t in enumerate(times):
                if t>=900:
                    values[i][1]=(row['targets'][before][1] if t<900+delay else
                        equilibrium+(x0-equilibrium)*math.exp(-(t-900-delay+15)/tau))
            return torch.tensor([values],dtype=torch.float64)
        scored=e.response_metrics(delayed_prediction(40),[row])
        slow=next(v for v in scored if v['scale']=='slow')
        short=next(v for v in e.response_metrics(delayed_prediction(10),[row]) if v['scale']=='slow')
        # Also retain the reviewer's whole-curve delay, including the pre-step value.
        full_delay=copy.deepcopy(row['targets'])
        x120=.8+(.2-.8)*math.exp(-120/tau)
        for i,t in enumerate(times):
            past=max(0,t-40)
            if past<120:
                driver=.8;state=.8+(.2-.8)*math.exp(-past/tau)
            elif past<900:
                driver=.15;state=.15+(x120-.15)*math.exp(-(past-120)/tau)
            else:
                driver=equilibrium;state=equilibrium+(x0-equilibrium)*math.exp(-(past-900)/tau)
            full_delay[i][1]=driver+(state-driver)*math.exp(-15/tau)
        full=next(v for v in e.response_metrics(torch.tensor([full_delay],dtype=torch.float64),[row]) if v['scale']=='slow')
        result={'tau':tau,'oracleExact':exact,'delayedExact':exact+40,'slow':slow,
                'lagGatePassed':e.response_ok([slow]),'shortLagGatePassed':e.response_ok([short]),
                'shortLag':short,'wholeCurveDelay':full,'wholeCurveLagGatePassed':e.response_ok([full]),
                'probeEvents':len(times)}
    elif operation == 'gates':
        rows={'dev':[data.trajectory(2024,r,16) for r in range(4)],
              'response':data.response_rows(),'history':data.history_rows()}
        packed={k:e.pack(v,torch.device('cpu')) for k,v in rows.items()}
        scales=e.fit_scales([data.trajectory(2000,0,16)])
        mean=torch.tensor(data.trajectory(2000,0,16)['targets'][8:]).mean(0)
        oracle={k:(v['y'],v['qy']) for k,v in packed.items()}
        outputs={k:oracle for k in ('A','B','C','oracle')}
        for name in ('zero','train-mean','first-frame','half-amplitude','lowpass-60s'):
            outputs[name]={k:e.cheap_control(name,oracle[k],p,mean) for k,p in packed.items()}
        scored=e.summarize_outputs(outputs,rows,packed,scales)
        result={'decision':e.acceptance(scored),'oracleResponse':scored['oracle']['response'],
                'oracleObjective':scored['oracle']['objective'],'oracleRaw7':scored['oracle']['raw7'],
                'halfAmplitude':[v['amplitudeRatio'] for v in scored['half-amplitude']['response']],
                'responseCounts':sorted({len(r['events']) for r in rows['response']}),
                'historyCounts':sorted({len(r['events']) for r in rows['history']})}
    else:raise ValueError(operation)
    result['cudaInitialized']=torch.cuda.is_initialized()
print(json.dumps(result,allow_nan=False))
`;

function fixture(t: TestContext) {
  const base = realpathSync(tmpdir());
  assert(isAbsolute(base));
  const rel = relative(root, base);
  assert(rel.startsWith('..' + sep) || rel === '..' || isAbsolute(rel), 'temporary output must be outside source');
  assert(!base.toLowerCase().includes('onedrive'), 'temporary output must be outside OneDrive');
  const directory = mkdtempSync(join(base, 'aff-dyn2-mechanism-'));
  const temp = join(directory, 'temp'); mkdirSync(temp);
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'NEW_AFF_DYN2_SYNTHETIC_H8_ONLY', test: t.name,
    files: ['data.py', 'experiment.py', 'PROTOCOL.md'].map(name => ({ name,
      sha256: createHash('sha256').update(readFileSync(join(root, 'research/affect-dynamics-2', name))).digest('hex') })) }));
  return (operation: string, args: Record<string, unknown> = {}) => {
    const result = spawnSync(python, ['-X', 'utf8', '-I', '-B', '-c', bridge, source], {
      input: JSON.stringify({ operation, directory, ...args }), encoding: 'utf8', cwd: directory,
      env: { ...process.env, TEMP: temp, TMP: temp, TMPDIR: temp, CUDA_VISIBLE_DEVICES: '-1',
        OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1', PYTHONDONTWRITEBYTECODE: '1' },
      timeout: 60_000, maxBuffer: 12 * 1024 * 1024,
    });
    writeFileSync(join(directory, operation + '.stdout.log'), result.stdout ?? '');
    writeFileSync(join(directory, operation + '.stderr.log'), result.stderr ?? '');
    assert.equal(result.error, undefined); assert.equal(result.status, 0, result.stderr);
    return JSON.parse(result.stdout);
  };
}

test('fresh families, analytical targets, full proxy bridges and exact physical pair admission', t => {
  const r = fixture(t)('data');
  assert.equal(r.trainRows, 96); assert.equal(r.devRows, 48);
  for (const key of ['repeat', 'familyDisjoint', 'sealedRejected', 'twins', 'differentNoise', 'basePair',
    'interiorExcluded', 'resetExcluded', 'badTimeRejected', 'bridgeHidden', 'fractionalTargets', 'boundedTargets', 'knownPrefix']) assert.equal(r[key], true, key);
  assert.deepEqual(r.binaryObservations, [0, 1]);
  for (const slot of [0, 1, 2, 3, 7, 9, 10, 13, 15]) assert(r.bridgeSlots.includes(slot));
  assert.equal(r.timing.length, 96); assert.equal(r.timing.at(-1), 1439);
});

test('train-only scales and unequal pair counts match an independent scalar calculation', t => {
  const r = fixture(t)('objective');
  const eventPairs = [
    [[[0, 1]], [[0, 2]], [[0, 3]], [[0, 4], [4, 5]], [[0, 5]]],
    [[[0, 1]], [], [], [[4, 5]], []],
  ];
  const counts = [4, 3, 3, 5, 3];
  let score = 0;
  for (let h = 0; h < 5; h++) {
    for (let j = 0; j < 16; j++) {
      let targetSum = 0, errorSum = 0;
      for (let row = 0; row < 2; row++) {
        for (const [a, b] of [...eventPairs[row]![h]!, [5, 6 + h]]) {
          const dy = r.truth[row][b!][j] - r.truth[row][a!][j];
          const dp = r.prediction[row][b!][j] - r.prediction[row][a!][j];
          targetSum += dy * dy; errorSum += (dp - dy) ** 2;
        }
      }
      const scale = Math.max(.0025, targetSum / counts[h]!);
      assert.equal(r.scales.scalarPairCounts[h][j], counts[h]);
      assert.equal(r.metrics.scalarPairCounts[h][j], counts[h]);
      assert(Math.abs(r.scales.scaleSquared[h][j] - scale) < 1e-12);
      assert(Math.abs(r.metrics.deltaNumerator[h][j] - errorSum) < 1e-12);
      score += errorSum / counts[h]! / scale / 80;
    }
  }
  assert(Math.abs(r.metrics.ms - score) < 1e-12);
  assert(Math.abs(r.permuted - score) < 1e-12);
  assert.equal(r.perfect.ms, 0); assert.equal(r.perfect.level, 0);
  assert.equal(r.devScaleRejected, true); assert.equal(r.cudaInitialized, false);
});

test('quiet branches clone original hidden, preserve causal inputs and restore trainable tau', t => {
  const r = fixture(t)('causality');
  for (const key of ['eventsEqual', 'branchesEqual', 'labelsDoNotChangePredictions', 'labelsChangeLoss',
    'futureCannotChangePast', 'mutationDoesNotLeak', 'importedTauEmpty']) assert.equal(r[key], true, key);
  assert.deepEqual(r.branchesOriginalHidden, [4, 8, 16].flatMap(anchor => [1, 15, 60, 300, 600].map(h => anchor + h)));
  assert.deepEqual(r.actualCalls, { eventCalls: 16, eventRows: 32, quietCalls: 5, quietRows: 10 });
  assert(r.tauGradient > 0); assert.equal(r.cudaInitialized, false);
});

test('raw7 is the original native mapping including Body-mask strata', t => {
  const bytes = readFileSync(join(root, 'src/affect-output-dynamics.ts'), 'utf8').replaceAll('\r\n', '\n');
  assert.equal(createHash('sha256').update(bytes).digest('hex'), '2d4f84edac23d5d4eb43db82d0c20c5e4a8825cdb5fd123c20f69f8040986e18');
  const cases = Array.from({ length: 12 }, (_, n) => ({ prediction: Array.from({ length: 16 }, (_, i) => ((n * 17 + i * 31) % 101) / 100),
    mask: Array.from({ length: 16 }, (_, i) => i === 0 ? (n & 1) !== 0 : i === 1 ? (n & 2) !== 0 : n % 3 !== 0) }));
  const actual = fixture(t)('mapping', { cases });
  cases.forEach((item, i) => {
    const out = mapAffectOutputTarget(item.prediction.map((v, j) => j === 5 || j === 11 ? 2 * v - 1 : v), item.mask);
    [...Object.values(out.modulation), ...Object.values(out.motives)].forEach((value, j) => assert(Math.abs(value - actual[i][j]) < 1e-14));
  });
});

test('three H8 updates preserve scopes, exports, counters and rejected numerical evidence', t => {
  const r = fixture(t)('train');
  for (const arm of ['A', 'B', 'C']) {
    const v = r.arms[arm];
    assert.equal(v.parameterCount, 1544); assert.equal(v.trainableParameterCount, arm === 'C' ? 144 : 1544);
    assert.equal(v.updates, 1); assert.equal(v.eventExposures, 32); assert.equal(v.supervisedEventExposures, 16);
    assert.equal(v.selectedEpoch, 1); assert.equal(v.initialWeightsSha256, r.arms.A.initialWeightsSha256);
    assert.equal(v.updateScopeValid, true); assert.equal(v.allTrainableGroupsHadGradient, true);
    assert.equal(v.gradients.log_tau_offset.nonzero, arm !== 'C'); assert.equal(v.parityPassed, true);
    assert.equal(r.reloadMaxErrors[arm], 0);
  }
  for (const key of ['rejected', 'reportPreserved', 'gradientsPreserved']) assert.equal(r.syntheticParityFault[key], true);
  assert.equal(r.syntheticParityFault.tolerance, 2e-6); assert(r.syntheticParityFault.error > 2e-6);
  assert.equal(r.frozen.updatesPerArm, 432); assert.equal(r.frozen.totalUpdates, 1296);
  assert.equal(r.frozen.eventExposuresPerArm, 663552); assert.equal(r.cudaInitialized, false);
});

test('oracle passes arithmetic gates while constant, half-amplitude and sluggish controls fail', t => {
  const r = fixture(t)('gates');
  assert.equal(r.oracleObjective.level, 0); assert.equal(r.oracleObjective.ms, 0);
  assert.equal(r.oracleRaw7.mse, 0); assert.equal(r.decision.developerPass, true);
  for (const value of Object.values(r.decision.negativeControls) as { rejected: boolean }[]) assert.equal(value.rejected, true);
  assert(r.halfAmplitude.every((v: number) => Math.abs(v - .5) < 1e-6));
  assert(r.oracleResponse.every((v: { amplitudeRatio: number; tauRelativeError: number }) => Math.abs(v.amplitudeRatio - 1) < 1e-6 && v.tauRelativeError < .1));
  assert.deepEqual(r.responseCounts, [191]); assert.deepEqual(r.historyCounts, [35]);
  for (const v of r.oracleResponse) {
    assert.equal(v.maxPostStepSamplingGapSeconds, v.scale === 'fast' ? 1 : 5);
    assert(v.latencyUpperBoundSeconds <= (v.scale === 'fast' ? 2 : 15));
  }
  assert.equal(r.cudaInitialized, false);
});

test('slow response rejects the frozen 40-second delay hidden by the old coarse grid', t => {
  const r = fixture(t)('lag-regression');
  assert(Math.abs(r.tau - 237.42211743979652) < 1e-10);
  assert(Math.abs(r.oracleExact - 132.2011171637554) < 1e-9);
  assert(Math.abs(r.delayedExact - 172.2011171637554) < 1e-9);
  assert(r.slow.amplitudeRatio >= .85 && r.slow.amplitudeRatio <= 1.15);
  assert.equal(r.lagGatePassed, false, 'a true 40-second delay must not pass the unchanged 15-second gate');
  assert.deepEqual(r.slow.oracleT50SampleBracket, { lowerSeconds: 130, upperSeconds: 135, lowerInclusive: false });
  assert.deepEqual(r.slow.t50SampleBracket, { lowerSeconds: 170, upperSeconds: 175, lowerInclusive: false });
  assert.equal(r.slow.latencyUpperBoundSeconds, 45);
  assert.equal(r.shortLagGatePassed, true); assert.equal(r.shortLag.latencyUpperBoundSeconds, 15);
  assert(Math.abs(r.wholeCurveDelay.amplitudeRatio - .9822141273) < 1e-9);
  assert.equal(r.wholeCurveLagGatePassed, false); assert.equal(r.wholeCurveDelay.latencyUpperBoundSeconds, 45);
  assert.equal(r.probeEvents, 191);
  assert.equal(r.cudaInitialized, false);
});
