import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { EventEmitter } from 'node:events';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { syncBuiltinESMExports } from 'node:module';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { liveNetworkN2TensorLayout } from '../src/affect-live-network-n2.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, projectNativeBodyVisualSleep, readNativeVisualSituation } from '../src/perceptual-cycle.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import type { ReinspectionHint } from '../src/visual-reinspection.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualFrame } from '../src/visual-glance-contract.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
function fixture(t:TestContext){
  const root=mkdtempSync(join(tmpdir(),'cp1-scene-')),runDirectory=join(root,'run');mkdirSync(runDirectory);
  writeFileSync(join(root,'INDEX.md'),'Synthetic original CP1 with tiny test weights and mocked transport/counter; no real model.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+root);
  const {body:_body,...base}=cp1BodyFixtureConfig(root,runDirectory);
  const shape={hidden:2,projection:1,layers:1 as const,gainMode:'fixed' as const,visualProfile:'V12-frame-v1' as const};
  const layout=liveNetworkN2TensorLayout(shape),bytes=Buffer.alloc(4*layout.reduce((n,r)=>n+r.length,0));
  for(const r of layout)for(let i=0;i<r.length;i++)bytes.writeFloatLE(r.name.endsWith('.tauMs')?60000:0,4*(r.offset+i));
  const weightsSha256=createHash('sha256').update(bytes).digest('hex'),manifestPath=join(root,'manifest.json'),weightsPath=join(root,'weights.bin');
  writeFileSync(weightsPath,bytes);writeFileSync(manifestPath,JSON.stringify({format:'affect-live-n2',...shape,
    measurementProfile:'source-sample-v1',weightsSha256,e64Binding:null,
    sourceVersions:{native19:'native',B12:'b',D6:'d',E64:'disabled',V12:'edge-visual-features/1'}}));
  const scene={version:'visual-scene/1' as const,maxAgeMs:5000,detector:{classSet:'synthetic/1',modelSha256:'a'.repeat(64),
    preprocessSha256:'b'.repeat(64),classLabels:['cup']}};
  const config:Cp1LocalBindingsConfig={...base,
    vault:{...base.vault,maxCalls:120,callBudgetProfile:'cp1-30m-120-v1',storageProfile:'blocks-br4-safety-br4-v1'},
    limits:{total:120,hourly:120,daily:120},
    perception:{journalId:base.perception.journalId,body:base.perception.body,visualScene:scene,
      eyes:{clock:'synthetic-camera',motion_threshold:{value:.15,source:'synthetic'}}},
    decision:{...base.decision,affect:{mode:'network-n2',manifestPath,weightsPath,weightsSha256,usePredictedModulation:false}}};
  const rows=()=>readdirSync(runDirectory).filter(n=>n.endsWith('.ndjson')).flatMap(n=>readFileSync(join(runDirectory,n),'utf8').trim().split('\n').map(l=>JSON.parse(l)));
  return {root,base,config,scene,rows};
}
function captureRequests(t: TestContext, decide?: (request: Record<string, unknown>) => unknown) {
  const requests:Record<string,unknown>[]=[],workers:WorkerOptions[]=[];
  class Counter extends EventEmitter{control:Int32Array;constructor(options:WorkerOptions){super();workers.push(options);this.control=new Int32Array(options.workerData.control);}
    ref(){return this;}unref(){return this;}postMessage(message:{kind:string;id?:number}){if(message.kind==='close'){queueMicrotask(()=>this.emit('exit',0));return;}
      Atomics.store(this.control,1,100);Atomics.store(this.control,2,message.id!);Atomics.store(this.control,0,1);Atomics.notify(this.control,0);}}
  const mocked=t.mock.method(workerThreads,'Worker',function(_file:string|URL,options?:WorkerOptions){assert(options);return new Counter(options);});syncBuiltinESMExports();
  const oldFetch=globalThis.fetch;globalThis.fetch=async(_input,init)=>{assert.equal(typeof init?.body,'string');assert.ok(typeof init?.body==='string');
    requests.push(JSON.parse(init.body) as Record<string,unknown>);return new Response(JSON.stringify({choices:[{index:0,finish_reason:'stop',message:{role:'assistant',
      content:JSON.stringify(decide?.(requests.at(-1)!) ?? {version:5,z:Object.fromEntries(DECISION_OPTIONS.map(o=>[o,o==='SILENT'?4:-4])),payloads:{}})}}]}),{headers:{'content-type':'application/json'}});};
  t.after(()=>{globalThis.fetch=oldFetch;mocked.mock.restore();syncBuiltinESMExports();});
  return { requests, workers };
}
test('actual CP1 scene-only option reaches the next native request with V12 loaded and no image service or automatic call',async t=>{
  const f=fixture(t), {requests,workers}=captureRequests(t);
  const binding=createCp1LocalBindings(f.config,{send:()=>{throw Error('UNEXPECTED_EFFECTOR');}});
  try{
    // the actual mutable source below must not alter the captured labels or age limit
    f.scene.detector.classLabels[0]='changed-later';f.scene.maxAgeMs=1;
    const receive=(record:Record<string,unknown>,seq:number)=>binding.perception.receive({body_id:'synthetic-body',session:'synthetic-session',seq,...record});
    assert.equal(receive({iface:'edge-perception/0.3',kind:'link_echo',nonce:binding.perception.probe().nonce,clocks:{'synthetic-camera':100}},1).outcome,'ADMITTED');
    assert.equal(receive({iface:'edge-perception/0.4',kind:'sensory_status',sense:'camera',state:'open',frame_ready:true,action:null,nonce:null,
      why:null,t:100,clock:'synthetic-camera'},2).outcome,'ADMITTED');
    const {classLabels:_labels,...detector}=f.scene.detector;
    const result=receive({iface:'visual-scene/1',kind:'scene_snapshot',status:'observed',why:null,t:100,clock:'synthetic-camera',
      frame:{source:'synthetic',sourceEpoch:'epoch',sampleSeq:1,t:100,clock:'synthetic-camera',width:640,height:480},lightReference:null,
      features:{sourceVersion:'edge-visual-features/1',sourceEpoch:'epoch',sampleSeq:1,values:[.8,0,0,0,0,0,0,0,0,0,0,0],known:[true,false,false,false,false,false,false,false,false,false,false,false]},
      objects:{binding:detector,truncated:false,items:[{trackId:null,classIndex:0,score:.7,box:{x:0,y:0,width:.2,height:.2}}]}},3);
    assert.equal(result.outcome,'ADMITTED');assert.equal(result.salient,null);assert.equal(requests.length,0);
    assert.equal(readNativeVisualSituation(binding.perception.port,binding.perception.port.capture()),null);
    const out=await binding.host.considerCognitive({requestId:'synthetic-scene-next',selection:binding.select()});
    assert.equal(out.kind,'SELECTED');assert.equal(requests.length,1);
    const text=JSON.stringify(requests[0]);assert(text.includes('category_estimate'));assert(text.includes('cup'));assert(!text.includes('changed-later'));
    assert(!text.includes('image_url'));assert.equal(workers.length,1);assert.equal(workers[0]?.workerData.imageTokenization,undefined);
    const start=f.rows().find(r=>r.phase==='START');assert.equal(start.visualScene.version,'visual-scene/1');assert.equal(start.visualScene.maxAgeMs,5000);
    assert.equal(start.affect.loaded,true);assert.equal(Object.hasOwn(start,'visualGlance'),false);
  }finally{await binding.close();}
});
test('CP1 rejects scene getters or missing V2/eyes before opening its original instance',t=>{
  for(const mode of ['getter','v1','no-eyes'] as const){const f=fixture(t);let reads=0;let config=f.config;
    if(mode==='getter')Object.defineProperty(config.perception,'visualScene',{enumerable:true,get(){reads++;return f.scene;}});
    if(mode==='v1'){const {observationVersion:_version,...withoutVersion}=config;config=withoutVersion;}
    if(mode==='no-eyes'){const {eyes:_eyes,...perception}=config.perception;config={...config,perception};}
    assert.throws(()=>createCp1LocalBindings(config,{send:()=> 'not_sent'}),/SCENE/);assert.equal(reads,0);assert.equal(existsSync(config.authority.directory),false);
  }
});

test('actual default CP1 retains its non-image counter and has no scene configuration or snapshot field',async t=>{
  const f=fixture(t),binding=createCp1LocalBindings(f.base,{send:()=>{throw Error('UNEXPECTED_EFFECTOR');}});
  try{
    const start=f.rows().find(r=>r.phase==='START');assert(start);
    assert.equal(Object.hasOwn(start,'visualScene'),false);assert.equal(Object.hasOwn(start,'visualGlance'),false);
    assert.equal(Object.hasOwn(start.tokenizer,'mode'),false);
    assert.equal(Object.hasOwn(JSON.parse(binding.perception.port.capture().text).now,'visual_scene'),false);
  }finally{await binding.close();}
});
const workingSceneConfig = {
  version: 'visual-scene/2' as const, maxAgeMs: 5000, objectMaxAgeMs: { category: 2000, position: 1500 },
  detector: { classSet: 'synthetic/1', modelSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64),
    classLabels: ['cup', 'book', 'pen', 'box', 'lamp'] },
};

function workingCamera(cycle: ReturnType<typeof createPerceptualCycle>, time: () => number) {
  let seq = 0, session = 'working-camera', sampleSeq = 0;
  const clock = 'synthetic-camera', { classLabels: _labels, ...binding } = workingSceneConfig.detector;
  const send = (record: object) => cycle.receive({ body_id: 'synthetic-body', session, seq: ++seq, ...record });
  function status(state: 'open' | 'closed') {
    assert.equal(send({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state,
      frame_ready: state === 'open', action: null, nonce: null, why: null, t: time(), clock }).outcome, 'ADMITTED');
  }
  function bind(name: string) {
    session = name; seq = 0; sampleSeq = 0;
    assert.equal(send({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: cycle.probe().nonce,
      clocks: { [clock]: time() } }).outcome, 'ADMITTED');
    status('open');
  }
  const nextFrame = () => ({ sampleSeq: sampleSeq + 1, t: time() });
  function frame(indices: readonly number[] | null, opts: {
    pastCategory?: { sampleSeq: number; t: number }; unknownVisibility?: boolean; epoch?: string;
    centers?: readonly number[]; centerY?: number; tracks?: readonly string[]; truncated?: boolean; capturedAt?: number } = {}) {
    const ref = { sampleSeq: ++sampleSeq, t: opts.capturedAt ?? time() };
    const items = indices?.map((index, i) => ({
      trackId: opts.tracks?.[i] ?? 'anonymous-' + i, visibility: opts.unknownVisibility ? 'unknown' : 'observed',
      category: { classIndex: index, score: 1 - i / 10, sourceRef: opts.pastCategory ?? ref },
      position: { box: { x: (opts.centers?.[i] ?? .3) - .1, y: opts.centerY === undefined ? .1 : opts.centerY - .05,
        width: .2, height: .1 }, sourceRef: ref },
    }));
    const result = send({ iface: 'visual-scene/2', kind: 'scene_snapshot', status: 'observed',
      why: null, t: ref.t, clock, frame: { ...ref, source: 'synthetic', sourceEpoch: opts.epoch ?? 'epoch-1',
        clock, width: 640, height: 480 }, features: null, lightReference: null,
      objects: items === undefined ? null : { binding, items, truncated: opts.truncated ?? false } });
    assert.equal(result.outcome, 'ADMITTED');
    assert.equal(result.salient, null);
    return ref;
  }
  function hear(content: string) {
    const t = time();
    assert.equal(send({ iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' },
      label_ns: 'synthetic', calib: { asr: null }, t_start: Math.max(0, t - .01), t_end: t, clock, clock_unc: 0,
      valid_until: null, stage: 'final', segment: seq + 1, content, confidence: .8, alternatives: [], lang: 'en', affect_other: null,
      events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 },
      retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  }
  function peripheral(ref: { sampleSeq: number; t: number }, point: { x: number; y: number },
    options: { frame?: Partial<VisualFrame>; record?: Record<string, unknown> } = {}) {
    return send({ iface: 'visual-glance/2', kind: 'visual_attention', cause: 'motion', strength: .85,
      selfCaused: false, cameraMotion: false, point, frame: { ...ref, source: 'synthetic',
        sourceEpoch: 'epoch-1', clock, width: 640, height: 480, ...options.frame }, ...options.record });
  }
  function motion(ref: { sampleSeq: number; t: number }) {
    assert.equal(peripheral(ref, { x: .5, y: .5 }, { record: { cameraMotion: true } }).outcome, 'ADMITTED');
  }
  return { bind, status, frame, nextFrame, hear, motion, peripheral, send };
}

type WorkingView = { now: { heard?: readonly { heard: string }[]; visual_scene: { status: string; detections: null | {
  estimates: readonly { category_estimate: string | null; visibility: string }[] } } };
  earlier: readonly { past_visual_estimates?: readonly { category: string; age_ms: number; suggested_look?: ReinspectionHint }[]; visible_now?: string }[] };
function earlierVisual(view: WorkingView) {
  return view.earlier.flatMap(row => {
    if (row.past_visual_estimates === undefined) return [];
    assert.equal(row.visible_now, 'unknown');
    return row.past_visual_estimates;
  });
}

test('a seen cup followed by an empty frame enters the actual next CP1 decision as past evidence', async t => {
  const f = fixture(t), { requests } = captureRequests(t);
  const config = { ...f.config, perception: { ...f.config.perception, visualScene: workingSceneConfig } };
  const binding = createCp1LocalBindings(config, { send: () => { throw Error('UNEXPECTED_EFFECTOR'); } });
  try {
    const camera = workingCamera(binding.perception, () => performance.now() / 1000);
    camera.bind('native-cp1');
    await new Promise(resolve => setTimeout(resolve, 30));
    camera.frame([0]);
    const positive = JSON.parse(binding.perception.port.capture().text) as WorkingView;
    assert.equal(positive.now.visual_scene.detections?.estimates[0]?.visibility, 'observed');
    assert.deepEqual(earlierVisual(positive), []);
    camera.frame([]);
    camera.hear('Is the cup still there?');
    assert.equal(requests.length, 0);
    const result = await binding.host.considerCognitive({ requestId: 'working-after-empty', selection: binding.select() });
    assert.equal(result.kind, 'SELECTED');
    assert.equal(requests.length, 1);
    const messages = requests[0]!.messages as { role: string; content: string }[];
    const observations = messages.filter(m => m.role === 'user').map(m => JSON.parse(m.content))
      .filter((view): view is WorkingView => view.now?.visual_scene !== undefined);
    assert.equal(observations.length, 1);
    const view = observations[0]!;
    assert.deepEqual(view.now.heard?.map(row => row.heard), ['Is the cup still there?']);
    assert.equal(view.now.visual_scene.status, 'current');
    assert.deepEqual(view.now.visual_scene.detections?.estimates, []);
    assert.deepEqual(earlierVisual(view).map(item => item.category), ['cup']);
    assert(earlierVisual(view)[0]!.age_ms >= 0);
    assert(!JSON.stringify(view.earlier).includes('anonymous-'));
    assert(!JSON.stringify(messages).includes('image_url'));
  } finally { await binding.close(); }
});

function workingCycle(t: TestContext, withGaze = false) {
  const instanceDirectory = mkdtempSync(join(tmpdir(), 'working-eye-')), clock = createManualLiveChoiceClock(100);
  writeFileSync(join(instanceDirectory, 'INDEX.md'), 'Synthetic bounded visual working memory, original perceptual port.\n');
  const commands: EffectorCommand[] = [];
  const options = { instanceDirectory, journalId: 'working-visual', body: { body_id: 'synthetic-body', label: 'Synthetic' },
    clock: clock.sample, monotonic: clock.sample, observationVersion: 'V2' as const,
    eyes: { clock: 'synthetic-camera', motion_threshold: { value: .15, source: 'synthetic' } }, visualScene: workingSceneConfig,
    ...(withGaze && { visualGlance: { version: 'visual-glance/2' as const, reflex: 'REPORT_ONLY' as const } }),
    send(command: EffectorCommand) { commands.push(command); return 'not_sent' as const; } };
  let cycle = createPerceptualCycle(options), camera = workingCamera(cycle, clock.sample);
  camera.bind('session-a');
  t.after(() => cycle.close());
  return { clock, commands, get camera() { return camera; }, get cycle() { return cycle; },
    view: () => JSON.parse(cycle.port.capture().text) as WorkingView,
    reopen() { cycle.close(); cycle = createPerceptualCycle(options); camera = workingCamera(cycle, clock.sample); camera.bind('session-b'); } };
}

test('same original class and position exposure, independent short deadline and measured reacquisition', t => {
  const f = workingCycle(t);
  f.clock.advanceTo(100.05); const seen = f.camera.frame([0]);
  f.clock.advanceTo(100.55); f.camera.frame([1]);
  const atBook = f.view();
  assert.equal(atBook.now.visual_scene.detections?.estimates[0]?.category_estimate, 'book');
  assert.deepEqual(earlierVisual(atBook).map(r => r.category), ['cup']);
  const age = earlierVisual(atBook)[0]!.age_ms;
  assert(age >= 500 && age <= 503);
  f.clock.advanceTo(101.25); f.camera.frame([0], { pastCategory: seen, unknownVisibility: true });
  assert(earlierVisual(f.view()).find(r => r.category === 'cup')!.age_ms >= 1200);
  f.clock.advanceTo(101.56); f.camera.frame(null);
  assert.deepEqual(earlierVisual(f.view()).map(r => r.category), ['book']);
  assert.equal(f.view().now.visual_scene.detections, null);
  f.clock.advanceTo(101.65); f.camera.frame([0]);
  assert.equal(earlierVisual(f.view()).some(r => r.category === 'cup'), false);
  f.clock.advanceTo(101.7); f.camera.frame([]);
  assert(earlierVisual(f.view()).find(r => r.category === 'cup')!.age_ms < 60);
});

test('crowded scenes keep three distinct measured categories without admitting hidden or carried-only categories', t => {
  const f = workingCycle(t);
  f.clock.advanceTo(100.05); const first = f.camera.frame([0, 1, 0, 2, 3, 4]);
  f.clock.advanceTo(100.2); f.camera.frame([4], { pastCategory: first });
  f.clock.advanceTo(100.3); f.camera.frame([3], { unknownVisibility: true });
  f.clock.advanceTo(100.4); f.camera.frame([]);
  assert.deepEqual(earlierVisual(f.view()).map(item => item.category).sort(), ['book', 'cup', 'pen']);
});

for (const boundary of ['closed', 'sleep', 'session', 'cold', 'epoch'] as const) {
  test('earlier category cannot return after ' + boundary, t => {
    const f = workingCycle(t);
    f.clock.advanceTo(100.05); f.camera.frame([0]);
    f.clock.advanceTo(100.15); f.camera.frame([]);
    assert.deepEqual(earlierVisual(f.view()).map(item => item.category), ['cup']);
    if (boundary === 'closed') { f.camera.status('closed'); f.camera.status('open'); }
    if (boundary === 'sleep') {
      f.cycle.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: true, source: 'engineering' } });
      f.cycle.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: false, source: 'engineering' } });
    }
    if (boundary === 'session') f.camera.bind('session-b');
    if (boundary === 'cold') f.reopen();
    f.clock.advanceTo(100.35); f.camera.frame([], boundary === 'epoch' ? { epoch: 'epoch-2' } : {});
    assert.deepEqual(earlierVisual(f.view()), []);
  });
}

test('short gaze hypotheses use one track and expire independently of category recall', t => {
  const f = workingCycle(t, true);
  f.clock.advanceTo(100.05); f.camera.frame([0], { centers: [.25] });
  f.clock.advanceTo(100.25); f.camera.frame([0], { centers: [.35] });
  f.clock.advanceTo(100.45); f.camera.frame([0], { centers: [.45] });
  f.clock.advanceTo(100.65); const gap = f.camera.frame([]);
  const cup = () => earlierVisual(f.view()).find(item => item.category === 'cup');
  const hint = cup()?.suggested_look;
  assert.equal(hint?.basis, 'short_motion'); assert(Math.abs(hint!.gaze.x - .5) < .00001);
  assert.equal(hint!.gaze.zoom, 4); assert(Math.abs(hint!.last_seen_center!.x - .45) < .00001);
  assert.deepEqual(f.view().now.visual_scene.detections?.estimates, []);
  f.clock.advanceTo(100.82); assert.equal(cup()?.suggested_look?.gaze.x, hint!.gaze.x);
  f.camera.motion(gap); assert.equal(cup()?.suggested_look, undefined); assert(cup());
  f.clock.advanceTo(101); f.camera.frame([0], { centers: [.34] });
  f.clock.advanceTo(101.1); f.camera.frame([]);
  assert.equal(cup()?.suggested_look?.basis, 'last_seen');
  f.clock.advanceTo(101.61); assert(cup()); assert.equal(cup()?.suggested_look, undefined);
  f.clock.advanceTo(102); f.camera.frame([0, 0], { centers: [.25, .8] });
  f.clock.advanceTo(102.1); f.camera.frame([]);
  assert(cup()); assert.equal(cup()?.suggested_look, undefined);
  f.clock.advanceTo(102.2); f.camera.frame([0], { truncated: true });
  f.clock.advanceTo(102.3); f.camera.frame([]); assert.equal(cup()?.suggested_look, undefined);
});

test('late camera motion excludes earlier exposures from the reinspection velocity', t => {
  const f = workingCycle(t, true);
  f.clock.advanceTo(100.05); f.camera.frame([0], { centers: [.25] });
  f.clock.advanceTo(100.25); const moved = f.camera.frame([0], { centers: [.35] });
  f.clock.advanceTo(100.45); f.camera.frame([0], { centers: [.45] });
  f.clock.advanceTo(100.65); f.camera.frame([]);
  const hint = () => earlierVisual(f.view())[0]?.suggested_look;
  assert.equal(hint()?.basis, 'short_motion');
  f.camera.motion(moved);
  const after = hint();
  assert.equal(after?.basis, 'last_seen');
  assert(Math.abs(after!.gaze.x - .45) < .00001);
  assert.deepEqual(f.view().now.visual_scene.detections?.estimates, []);
});

for (const order of ['motion-first', 'scene-first'] as const) {
  test('only the jointly admitted exposure changes one proposed crop, ' + order, t => {
    const f = workingCycle(t, true);
    for (const [i, x] of [.25, .35, .45].entries()) {
      f.clock.advanceTo(100.05 + .2 * i); f.camera.frame([0], { centers: [x] });
    }
    f.clock.advanceTo(100.65);
    const exposure = f.camera.nextFrame(), point = { x: .33, y: .15 };
    const crop = () => {
      const hint = earlierVisual(f.view())[0]!.suggested_look!;
      assert.equal(hint.basis, 'short_motion'); assert.equal(hint.gaze.zoom, 4);
      return visualCrop(640, 480, hint.gaze);
    };
    if (order === 'motion-first') {
      assert.equal(f.camera.peripheral(exposure, point).outcome, 'ADMITTED');
      assert.deepEqual(earlierVisual(f.view()), []);
    }
    assert.deepEqual(f.camera.frame([]), exposure);
    if (order === 'scene-first') {
      // The measured box centres put the uncued gaze one rounding ulp below x=.5.
      assert.equal(crop().x, 259);
      assert.equal(f.camera.peripheral(exposure, point).outcome, 'ADMITTED');
    }
    assert.deepEqual(crop(), { x: 258, y: 12, width: 120, height: 120 });
    assert.equal(f.camera.peripheral(exposure, point).outcome, 'ADMITTED'); // second transport seq, same capture
    assert.equal(crop().x, 258);
    assert.deepEqual(f.view().now.visual_scene.detections?.estimates, []);
    assert.equal(f.commands.length, 0);
    // Neither a foreign nor a late adjacent exposure may replace the already matched point.
    assert.equal(f.camera.peripheral(exposure, { x: .8, y: .8 }, { frame: { sampleSeq: exposure.sampleSeq - 1 } }).outcome, 'ADMITTED');
    assert.equal(crop().x, 258);
    f.clock.advanceTo(100.66); f.camera.frame([]);
    assert.equal(crop().x, 259);
    assert.equal(f.camera.peripheral(exposure, point).outcome, 'ADMITTED');
    assert.equal(crop().x, 259);
    f.clock.advanceTo(101.2);
    assert.equal(earlierVisual(f.view())[0]!.suggested_look, undefined);
    assert.equal(f.commands.length, 0);
  });
}

test('different measured motion points steer opposite directions on the same three sightings', t => {
  for (const [cueY, cropY] of [[.26, 124], [.54, 139]] as const) {
    const f = workingCycle(t, true);
    for (const [i, x] of [.25, .39, .53].entries()) {
      f.clock.advanceTo(100.05 + .2 * i); f.camera.frame([0], { centers: [x], centerY: .4 });
    }
    f.clock.advanceTo(100.65); const gap = f.camera.frame([]);
    const crop = () => visualCrop(640, 480, earlierVisual(f.view())[0]!.suggested_look!.gaze);
    assert.deepEqual(crop(), { x: 323, y: 132, width: 120, height: 120 });
    assert.equal(f.camera.peripheral(gap, { x: .53, y: cueY }).outcome, 'ADMITTED');
    assert.deepEqual(crop(), { x: 323, y: cropY, width: 120, height: 120 });
    assert.deepEqual(f.view().now.visual_scene.detections?.estimates, []);
  }
});

test('foreign and unmeasured cues cannot alter the original crop or create current detections', t => {
  const f = workingCycle(t, true);
  for (const [i, x] of [.25, .35, .45].entries()) {
    f.clock.advanceTo(100.05 + .2 * i); f.camera.frame([0], { centers: [x] });
  }
  f.clock.advanceTo(100.65); const gap = f.camera.frame([]);
  const point = { x: .33, y: .15 }, prior = earlierVisual(f.view())[0]!.suggested_look;
  assert(prior); assert.equal(visualCrop(640, 480, prior.gaze).x, 259);
  for (const frame of [{ source: 'camera' as const }, { sourceEpoch: 'other' }, { clock: 'unanchored' },
    { sampleSeq: gap.sampleSeq + 1 }, { t: gap.t - .001 }, { t: gap.t + 1 }, { width: 641 }, { height: 479 }]) {
    assert.equal(f.camera.peripheral(gap, point, { frame }).outcome, 'ADMITTED');
    assert.deepEqual(earlierVisual(f.view())[0]!.suggested_look, prior);
  }
  for (const record of [{ body_id: 'foreign' }, { session: 'foreign' }, { selfCaused: null }]) {
    assert.equal(f.camera.peripheral(gap, point, { record }).outcome, 'REFUSED');
    assert.deepEqual(earlierVisual(f.view())[0]!.suggested_look, prior);
  }
  for (const selfCaused of [false, null, true]) {
    assert.equal(f.camera.peripheral(gap, point, { record: { cause: 'light', selfCaused, dynamicsVersion: 'visual-dynamics/1' } }).outcome, 'ADMITTED');
    assert.deepEqual(earlierVisual(f.view())[0]!.suggested_look, prior);
  }
  assert.equal(f.camera.peripheral(gap, point, { record: { selfCaused: true } }).outcome, 'ADMITTED');
  assert.deepEqual(earlierVisual(f.view())[0]!.suggested_look, prior);
  assert.equal(f.camera.peripheral(gap, point).outcome, 'ADMITTED');
  assert.deepEqual(earlierVisual(f.view())[0]!.suggested_look, prior); // conflicting attribution stays unusable
  f.camera.motion(gap); // an admitted camera bump also invalidates the previous measured trajectory
  assert.equal(earlierVisual(f.view())[0]!.suggested_look, undefined);
  assert.deepEqual(f.view().now.visual_scene.detections?.estimates, []);
  assert.equal(f.commands.length, 0);
});

test('motion queued while closed cannot steer fresh decisions after reopening', t => {
  const f = workingCycle(t, true);
  f.clock.advanceTo(100.02); f.camera.status('closed');
  f.clock.advanceTo(100.70); f.camera.status('open');
  // All four captures were taken during the closed interval and delivered late; keep the existing scene contract.
  for (const [i, x] of [.25, .35, .45].entries()) {
    f.camera.frame([0], { centers: [x], capturedAt: 100.05 + .2 * i });
  }
  const gap = f.camera.frame([], { capturedAt: 100.65 });
  const before = earlierVisual(f.view());
  assert.equal(f.camera.peripheral(gap, { x: .33, y: .15 }).outcome, 'ADMITTED');
  assert.deepEqual(earlierVisual(f.view()), before);
  assert.equal(f.commands.length, 0);
});

test('a previous wake or process cannot lend its motion point to the next native scene', t => {
  for (const boundary of ['native sleep', 'new session', 'cold reopen'] as const) {
    const f = workingCycle(t, true), point = { x: .53, y: .26 };
    function trajectory(start: number) {
      for (const [i, x] of [.25, .39, .53].entries()) {
        f.clock.advanceTo(start + .2 * i); f.camera.frame([0], { centers: [x], centerY: .4 });
      }
      f.clock.advanceTo(start + .6); return f.camera.frame([]);
    }
    const cropY = () => visualCrop(640, 480, earlierVisual(f.view())[0]!.suggested_look!.gaze).y;
    const old = trajectory(100.05);
    assert.equal(f.camera.peripheral(old, point).outcome, 'ADMITTED');
    assert.equal(cropY(), 124);
    f.clock.advanceTo(100.75);
    if (boundary === 'native sleep') {
      projectNativeBodyVisualSleep(f.cycle.port, true);
      assert.equal(f.camera.peripheral(old, point).outcome, 'ADMITTED'); assert.deepEqual(earlierVisual(f.view()), []);
      f.clock.advanceTo(100.9); projectNativeBodyVisualSleep(f.cycle.port, false);
    } else if (boundary === 'new session') {
      f.camera.bind('session-b');
    } else {
      f.reopen();
    }
    const delayed = f.camera.peripheral(old, point, { record: { session: 'session-a' } });
    assert.equal(delayed.outcome, boundary === 'native sleep' ? 'ADMITTED' : 'REFUSED');
    assert.deepEqual(earlierVisual(f.view()), []);
    const current = trajectory(101);
    assert.equal(cropY(), 132);
    assert.equal(f.camera.peripheral(current, point).outcome, 'ADMITTED');
    assert.equal(cropY(), 124);
    assert.equal(f.commands.length, 0);
  }
});

test('a track replacement starts from its own position, and changes of camera epoch clear the hint', t => {
  const f = workingCycle(t, true);
  for (const [i, x] of [.22, .32, .42].entries()) {
    f.clock.advanceTo(100.05 + .2 * i); f.camera.frame([0], { centers: [x] });
  }
  f.clock.advanceTo(100.65); f.camera.frame([0], { centers: [.68], tracks: ['new-anonymous'] });
  f.clock.advanceTo(100.85); f.camera.frame([]);
  const hint = earlierVisual(f.view())[0]?.suggested_look;
  assert.equal(hint?.basis, 'last_seen'); assert(Math.abs(hint!.gaze.x - .68) < .00001);
  f.clock.advanceTo(101); f.camera.frame([], { epoch: 'camera-moved' });
  assert.deepEqual(earlierVisual(f.view()), []);
});

for (const withCue of [false, true]) test('a subject LOOK consumes one proposed crop and a failed look cannot certify reacquisition, ' +
  (withCue ? 'same exposure motion' : 'trajectory only'), async t => {
  const f = fixture(t), sent: EffectorCommand[] = [];
  let chosen: ReinspectionHint | undefined;
  const { requests } = captureRequests(t, request => {
    const messages = request.messages as { role: string; content: string }[];
    const scene = messages.filter(m => m.role === 'user' && typeof m.content === 'string')
      .map(m => JSON.parse(m.content)).find((v): v is WorkingView => !!v.now?.visual_scene);
    assert(scene);
    if (!chosen) {
      assert.deepEqual(scene.now.visual_scene.detections?.estimates, []);
      chosen = earlierVisual(scene)[0]?.suggested_look;
      assert.equal(chosen?.basis, 'short_motion');
      if (withCue) assert.deepEqual(visualCrop(640, 480, chosen!.gaze), { x: 258, y: 12, width: 120, height: 120 });
      else assert(Math.abs(chosen!.gaze.x - .6) < .0001);
      return { version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'ACT' ? 3 : -3])),
        payloads: { ACT: { action: 'LOOK', gaze: chosen!.gaze } } };
    }
    return undefined;
  });
  const config: Cp1LocalBindingsConfig = { ...f.config,
    perception: { ...f.config.perception, visualScene: workingSceneConfig, visualGlance: { version: 'visual-glance/2', reflex: 'REPORT_ONLY' } },
    http: { ...f.config.http, imageInputProfile: 'nemotron-look-pair-v2' },
    situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: [] },
    tokenizer: { ...f.config.tokenizer, imageTokenization: { endpoint: 'https://synthetic.invalid/tokenize',
      model: f.config.http.model, maxModelLen: 16384, timeoutMs: 1000 } } };
  const binding = createCp1LocalBindings(config, { send(command) { sent.push(command); return 'handed_over'; } });
  try {
    const start = performance.now() / 1000; let at = start;
    const cam = workingCamera(binding.perception, () => at);
    cam.bind('native-reinspection');
    await new Promise(resolve => setTimeout(resolve, 380));
    for (const [i, x] of (withCue ? [.25, .35, .45] : [.35, .45, .55]).entries()) {
      at = start + .03 + .08 * i; cam.frame([0], { centers: [x] });
    }
    at = start + .27; const gap = cam.frame([]);
    if (withCue) assert.equal(cam.peripheral(gap, { x: .33, y: .15 }).outcome, 'ADMITTED');
    cam.hear('Can you look again?');
    assert.equal(requests.length, 0); assert.equal(sent.length, 0);
    const result = await binding.host.considerCognitive({ requestId: 'reinspect', selection: binding.select() });
    assert.equal(result.kind, 'SELECTED', JSON.stringify(result)); assert.equal(sent.length, 1);
    const look = sent[0]!; assert(look.kind === 'look'); assert.deepEqual(look.gaze, chosen!.gaze);
    assert.equal(cam.send({ iface: 'visual-glance/2', kind: 'look_result', action: look.action, nonce: look.nonce,
      status: 'unavailable', why: 'frame_unavailable', t: at, clock: 'synthetic-camera', gaze: look.gaze,
      frame: null, crop: null, features: null, lightReference: null, images: null }).outcome, 'ADMITTED');
    await binding.host.considerCognitive({ requestId: 'after-no-frame', selection: binding.select() });
    assert.equal(requests.length, 2); assert.equal(sent.length, 1);
    assert.deepEqual((JSON.parse(binding.perception.port.capture().text) as WorkingView).now.visual_scene.detections?.estimates, []);
    at = performance.now() / 1000; cam.frame([0], { centers: [.36] });
    const actual = JSON.parse(binding.perception.port.capture().text) as WorkingView;
    assert.equal(actual.now.visual_scene.detections?.estimates[0]?.category_estimate, 'cup');
    assert.deepEqual(earlierVisual(actual), []);
  } finally { await binding.close(); }
});

test('expired contributing exposures cannot steer a fresh category', t => {
  const f = workingCycle(t, true);
  f.clock.advanceTo(100.05); f.camera.frame([0], { centers: [.25] });
  f.clock.advanceTo(100.72); f.camera.frame([0], { centers: [.4] });
  f.clock.advanceTo(101.39); f.camera.frame([0], { centers: [.55] });
  f.clock.advanceTo(101.94); f.camera.frame([]);
  const suggestion = earlierVisual(f.view())[0]?.suggested_look;
  assert.equal(suggestion?.basis, 'last_seen');
  assert(Math.abs(suggestion!.gaze.x - .55) < .00001);
});
