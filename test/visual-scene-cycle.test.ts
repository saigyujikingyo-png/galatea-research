import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, bindNativePerceptualAffectContinuous, takeNativeVisualInput,
  projectNativeBodyVisualSleep, readNativeVisualSituation, readPerceptualDialogue, readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { EventEntry } from '../src/percept-history.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { PerceptualStream, RecordStore } from '../src/perceptual-journal.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2, startLiveNetworkN2, readLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { nativeEventForN2 } from '../src/affect-feature-input.ts';
const B='synthetic-body', C='synthetic-camera';
const detector={classSet:'synthetic-objects/1',modelSha256:'a'.repeat(64),preprocessSha256:'b'.repeat(64)};
const config={version:'visual-scene/1' as const,maxAgeMs:5000,detector:{...detector,classLabels:['cup','book']}};
type View={now:{visual_scene?:{status:string;why:string|null;image_age_ms:number|null;panorama_features:(number|null)[]|null;
  detections:{truncated:boolean;estimates:{category_estimate:string;confidence:number}[]}|null}};visual?:{lastObservation:{imageAgeMs:number|null}|null}};
const parse=(text:string)=>JSON.parse(text) as View;
function jpeg(w=384,h=216){return 'data:image/jpeg;base64,'+Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,
  255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');}
function fixture(t:TestContext, scene=true, glance=false, anchored=true, sceneVersion: 'visual-scene/1' | 'visual-scene/2' = 'visual-scene/1'){
  const directory=mkdtempSync(join(tmpdir(),'scene-cycle-')),clock=createManualLiveChoiceClock(100),sent:EffectorCommand[]=[];
  writeFileSync(join(directory,'INDEX.md'),'Synthetic scene/real journal/owner; no device, detector or N.\n');t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const visualScene = sceneVersion === 'visual-scene/1' ? config : { ...config, version: sceneVersion,
    objectMaxAgeMs: { category: 2000, position: 1500 } };
  const options:PerceptualCycleOptions={instanceDirectory:directory,journalId:'scene-journal',body:{body_id:B,label:'Synthetic'},
    clock:clock.sample,monotonic:clock.sample,observationVersion:'V2',affectNetwork:'n2',eyes:{clock:C,motion_threshold:{value:.15,source:'synthetic'}},
    ...(scene?{visualScene}:{}),...(glance?{visualGlance:{version:'visual-glance/2' as const,reflex:'REPORT_ONLY' as const}}:{}),
    send(command){sent.push(command);return 'handed_over';}};
  let cycle=createPerceptualCycle(options),session='session-1',seq=0;
  t.after(()=>cycle.close());
  const send=(record:Record<string,unknown>)=>cycle.receive({body_id:B,session,seq:++seq,...record});
  const echo=(known=true)=>send({iface:'edge-perception/0.3',kind:'link_echo',nonce:cycle.probe().nonce,
    clocks:known?{[C]:clock.sample()}:{other:clock.sample()}});
  const status=(state='open')=>send({iface:'edge-perception/0.4',kind:'sensory_status',sense:'camera',state,frame_ready:true,
    action:null,nonce:null,why:null,t:clock.sample(),clock:C});
  function makeScene(sampleSeq=1,luma=.8){return {iface:'visual-scene/1',kind:'scene_snapshot',status:'observed',why:null,t:clock.sample(),clock:C,
    frame:{source:'synthetic',sourceEpoch:'camera-epoch',sampleSeq,t:clock.sample(),clock:C,width:640,height:480},
    features:{sourceVersion:'edge-visual-features/1',sourceEpoch:'camera-epoch',sampleSeq,values:[luma,0,.2,0,.5,.3,.1,-.5,.5,0,0,0],
      known:[true,false,true,false,true,true,true,true,true,false,false,false]},lightReference:null,
    objects:{binding:detector,truncated:false,items:[{trackId:'local-1',classIndex:0,score:.8,box:{x:.1,y:.1,width:.2,height:.2}}]}};}
  const f={get cycle(){return cycle;},clock,directory,sent,send,echo,status,scene:makeScene,
    look(scene=makeScene()){
      cycle.port.commit({requestId:'look-'+seq,snapshot:cycle.port.capture(),action:{kind:'visual',action:{action:'LOOK'}},validateBeforeSend:()=>true});
      const command=sent.at(-1) as VisualCommand,gaze=command.gaze,crop=visualCrop(640,480,gaze);
      return {iface:'visual-glance/2',kind:'look_result',action:command.action,nonce:command.nonce,status:'seen',why:null,t:clock.sample(),clock:C,
        gaze,frame:scene.frame,crop,features:{...scene.features,values:[...scene.features.values.slice(0,9),2*gaze.x-1,2*gaze.y-1,crop.width*crop.height/(640*480)],
          known:[...scene.features.known.slice(0,9),true,true,true]},lightReference:null,
        images:[{type:'image_url',image_url:{url:jpeg()}},{type:'image_url',image_url:{url:jpeg(448,448)}}]};},
    cold(){cycle.close();cycle=createPerceptualCycle(options);seq+=20;echo();status();},
    nextSession(){session='session-2';seq=0;echo();status();},
    rows(){cycle.close();const j=PerceptualJournal.open({instanceDirectory:directory,journalId:'scene-journal',bodyId:B});try{return j.recover().records;}finally{j.close();}},
  };assert.equal(f.echo(anchored).outcome,'ADMITTED');assert.equal(f.status().outcome,'ADMITTED');return f;
}
function neural(f:ReturnType<typeof fixture>,after?:(count:number)=>void){
  const shape={hidden:2,projection:1,layers:1 as const,gainMode:'fixed' as const,visualProfile:'V12-frame-v1' as const};
  const layout=liveNetworkN2TensorLayout(shape),bytes=Buffer.alloc(4*layout.reduce((n,r)=>n+r.length,0));
  for(const r of layout)for(let i=0;i<r.length;i++)bytes.writeFloatLE(r.name.endsWith('.tauMs')?60000:
    r.name==='groups.V12.weight'&&i===0?1:r.name==='layers.0.weight_ih'&&i>=4?1:0,4*(r.offset+i));
  const sha=createHash('sha256').update(bytes).digest('hex');
  const weights=loadLiveNetworkN2({format:'affect-live-n2',...shape,measurementProfile:'source-sample-v1',weightsSha256:sha,e64Binding:null,
    sourceVersions:{native19:'native',B12:'b',D6:'d',E64:'disabled',V12:'edge-visual-features/1'}},bytes,sha);
  let state=startLiveNetworkN2(weights,f.clock.sample()*1000),count=0;
  const bound=bindNativePerceptualAffectContinuous(f.cycle.port,{measurementProfile:'source-sample-v1',visualProfile:'V12-frame-v1',
    consume(input){const events=(input.n2Events??[]).map(e=>'arrivalMs'in e?e:nativeEventForN2(e));
      count+=events.filter(e=>e.groups.V12!==undefined).length;state=readLiveNetworkN2(weights,state,input.asOfMs,events).session;after?.(count);},
    capture(at){return state=readLiveNetworkN2(weights,state,at,[]).session;}});assert(bound);
  return {get state(){return state;},get count(){return count;},bound};
}
test('periodic scene commits feed the original n2 without selecting, starting N or entering dialogue',async t=>{
  const f=fixture(t),n=neural(f);let calls=0;
  const driver=createPerceptualDriver({perception:f.cycle,observationVersion:'V2',
    host:{async considerCognitive(){calls++;throw Error('UNEXPECTED_HOST');}},select(){throw Error('UNEXPECTED_SELECTION');},close(){}});
  t.after(()=>driver.close());
  for(let i=0;i<10;i++){f.clock.advanceTo(100+i*.5);const r=f.scene(i);const result=driver.receive({...r,body_id:B,session:'session-1',seq:100+i});
    assert.equal(result.outcome,'ADMITTED');assert.equal(result.salient,null);}
  await driver.idle();assert.equal(calls,0);assert.equal(n.count,10);assert.equal(n.state.mode,'live');assert(n.state.hidden[0]![0]!>0);
  const snapshot=f.cycle.port.capture();assert.equal(parse(snapshot.text).now.visual_scene?.detections?.estimates[0]?.category_estimate,'cup');
  assert.equal(readNativeVisualSituation(f.cycle.port,snapshot),null);assert.equal(readPerceptualMemoryInput(f.cycle,0),null);
  assert.equal(readPerceptualDialogue(f.cycle,{fromHistoryIndex:0,untilHistoryIndex:null}).turns.length,0);
  assert.equal(f.sent.length,0);
});
for (const version of ['visual-scene/1', 'visual-scene/2'] as const) {
  test(version + ' admits a delayed sleeping exposure without using it as waking vision', t => {
    const f = fixture(t, true, false, true, version), network = neural(f);
    f.clock.advanceTo(100.1); projectNativeBodyVisualSleep(f.cycle.port, true);
    f.clock.advanceTo(100.2); const asleepFrame = { ...f.scene(1), iface: version, objects: null };
    f.clock.advanceTo(100.3); projectNativeBodyVisualSleep(f.cycle.port, false);
    f.clock.advanceTo(100.4);
    assert.equal(f.send(asleepFrame).outcome, 'ADMITTED');
    assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status, 'unknown');
    assert.equal(network.count, 0);
    f.clock.advanceTo(100.5);
    assert.equal(f.send({ ...f.scene(2), iface: version, objects: null }).outcome, 'ADMITTED');
    assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status, 'current');
    assert.equal(network.count, 1);
  });
}
test('scene and LOOK share one neural capture; a later scene never refreshes the original image age',t=>{
  const f=fixture(t,true,true),n=neural(f),r=f.scene();assert.equal(f.send(r).outcome,'ADMITTED');
  const frozen=f.cycle.port.capture(),before=n.bound.read(frozen)?.session;
  assert.equal(f.send(f.look(r)).outcome,'ADMITTED');assert.equal(n.count,1);
  const pic=f.cycle.port.capture();assert.equal(takeNativeVisualInput(f.cycle.port,pic)?.length,3);assert.equal(takeNativeVisualInput(f.cycle.port,pic),null);
  f.clock.advanceTo(101);assert.equal(f.send(f.scene(2,.4)).outcome,'ADMITTED');assert.equal(n.count,2);
  const view=parse(f.cycle.port.capture().text);assert.equal(view.now.visual_scene?.status,'current');
  assert((view.now.visual_scene?.image_age_ms??100)>-1&&(view.now.visual_scene?.image_age_ms??100)<10);
  assert((view.visual?.lastObservation?.imageAgeMs??0)>=1000);
  assert.equal(n.bound.read(frozen)?.session,before);assert.equal(parse(frozen.text).now.visual_scene?.panorama_features?.[0],.8);
});
test('LOOK then panorama accepts legal missing crop slots and refuses a conflicting shared known value',t=>{
  const f=fixture(t,true,true),n=neural(f),r=f.scene();assert.equal(f.send(f.look(r)).outcome,'ADMITTED');
  assert.equal(f.send(r).outcome,'ADMITTED');assert.equal(n.count,1);
  assert.equal(f.send(r).outcome,'DUPLICATE');assert.equal(n.count,1);
  assert.equal(f.send({...r,features:{...r.features,values:[.7,...r.features.values.slice(1)]}}).code,'VISUAL_CAPTURE_CONFLICT');
});
test('stale, unanchored, cold, new-session and unavailable scenes never become present or empty by inference',t=>{
  const f=fixture(t),r=f.scene();assert.equal(f.send(r).outcome,'ADMITTED');f.clock.advanceTo(106);
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'stale');
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.detections,null);
  f.cold();assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'unknown');
  assert.equal(f.send(r).outcome,'DUPLICATE');assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.image_age_ms,null);
  const newer=f.scene(2);assert.equal(f.send(newer).outcome,'ADMITTED');f.nextSession();
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'unknown');
  assert.equal(f.send({...f.scene(3),status:'unavailable',why:'capture_gap',frame:null,features:null,objects:null,lightReference:null}).outcome,'ADMITTED');
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'unavailable');
  const u=fixture(t,true,false,false),n=neural(u);assert.equal(u.send(u.scene()).outcome,'ADMITTED');
  assert.equal(parse(u.cycle.port.capture().text).now.visual_scene?.status,'unknown');assert.equal(n.count,0);
});
test('valid empty detection is distinct from no detector, and a closed eye makes the scene unknown',t=>{
  const f=fixture(t),r=f.scene();assert.equal(f.send({...r,objects:null}).outcome,'ADMITTED');
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.detections,null);
  f.clock.advanceTo(101);const next=f.scene(2);assert.equal(f.send({...next,objects:{...next.objects,items:[]}}).outcome,'ADMITTED');
  assert.deepEqual(parse(f.cycle.port.capture().text).now.visual_scene?.detections?.estimates,[]);
  f.status('closed');const view=parse(f.cycle.port.capture().text);assert.equal(view.now.visual_scene?.status,'unknown');assert.equal(view.now.visual_scene?.detections,null);
});
test('COMMIT failure does not publish scene RAM or neural inputs',t=>{
  const f=fixture(t),n=neural(f),r=f.scene(),original=DatabaseSync.prototype.exec;
  const mock=t.mock.method(DatabaseSync.prototype,'exec',function(this:DatabaseSync,sql:string){if(sql==='COMMIT')throw Error('synthetic-commit-failure');return original.call(this,sql);});
  assert.equal(f.send(r).outcome,'REFUSED');assert.equal(n.count,0);mock.mock.restore();
  assert.equal(f.rows().filter(row=>row.stream==='events'&&(row.value as {event?:string}).event==='visual_scene').length,0);
});
test('scene publication precedes synchronous observer reentry and cannot overwrite a later committed scene',t=>{
  const f=fixture(t);const observed:number[]=[];let entered=false;
  const n=neural(f,()=>{observed.push(parse(f.cycle.port.capture().text).now.visual_scene?.panorama_features?.[0]??-1);
    if(!entered){entered=true;f.clock.advanceTo(101);assert.equal(f.send(f.scene(2,.4)).outcome,'ADMITTED');}});
  assert.equal(f.send(f.scene(1,.8)).outcome,'ADMITTED');assert.deepEqual(observed,[.8,.4]);assert.equal(n.count,2);
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.panorama_features?.[0],.4);
});
test('scene receives use committed new entries without a full event scan; ordinary capture retains its existing scan',t=>{
  let scans=0;const original=PerceptualJournal.prototype.stream;
  t.mock.method(PerceptualJournal.prototype,'stream',function<T>(this:PerceptualJournal,name:PerceptualStream):RecordStore<T>{
    const store=original.call(this,name) as RecordStore<T>;return Object.freeze({...store,all(){scans++;return store.all();}});});
  const f=fixture(t,true,true);scans=0;
  for(let i=0;i<5;i++){f.clock.advanceTo(100+i*.5);assert.equal(f.send(f.scene(i)).outcome,'ADMITTED');}
  assert.equal(scans,0);f.cycle.port.capture();assert(scans>0);
});
test('default cycle refuses scene input and keeps its old snapshot shape',t=>{
  const f=fixture(t,false);assert.equal(f.send(f.scene()).code,'VISUAL_SCENE_NOT_CONFIGURED');
  assert.equal(Object.hasOwn(parse(f.cycle.port.capture().text).now,'visual_scene'),false);
});

test('a panorama without V12 leaves the same capture available for its first real LOOK measurement',t=>{
  const f=fixture(t,true,true),n=neural(f),r=f.scene();assert.equal(f.send({...r,features:null}).outcome,'ADMITTED');assert.equal(n.count,0);
  assert.equal(f.send(f.look(r)).outcome,'ADMITTED');assert.equal(n.count,1);assert.equal(n.state.mode,'live');
});
test('delayed capture does not replace a newer scene, and eye reopen never refreshes its original age',t=>{
  const f=fixture(t),old=f.scene(11);f.clock.advanceTo(101);assert.equal(f.send(f.scene(12,.4)).outcome,'ADMITTED');
  assert.equal(f.send({...old,t:102}).code,'VISUAL_SCENE_FRAME_REGRESSION');
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.panorama_features?.[0],.4);
  f.status('closed');f.clock.advanceTo(108);f.status('open');const view=parse(f.cycle.port.capture().text).now.visual_scene;
  assert.equal(view?.status,'stale');assert((view?.image_age_ms??0)>=7000);
});
for(const mode of ['commit-then-throw','post-commit-file-check'] as const)test(`${mode} keeps committed evidence but publishes no scene or n2`,t=>{
  const f=fixture(t),n=neural(f),r=f.scene(),exec=DatabaseSync.prototype.exec,prepare=DatabaseSync.prototype.prepare;let committed=false;
  const execMock=t.mock.method(DatabaseSync.prototype,'exec',function(this:DatabaseSync,sql:string){
    const value=exec.call(this,sql);if(sql==='COMMIT'){committed=true;if(mode==='commit-then-throw')throw Error('synthetic-after-commit');}return value;});
  const prepareMock=t.mock.method(DatabaseSync.prototype,'prepare',function(this:DatabaseSync,sql:string){
    const statement=prepare.call(this,sql);if(committed&&mode==='post-commit-file-check'&&sql==='PRAGMA page_count')
      t.mock.method(statement,'get',()=>({page_count:0}));return statement;});
  const result=f.send(r);assert.equal(result.outcome,'REFUSED');assert.equal(result.code,'COMMIT_UNKNOWN');assert.equal(n.count,0);
  assert.throws(()=>f.cycle.port.capture());execMock.mock.restore();prepareMock.mock.restore();
  f.cold();assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'unknown');
  assert.equal(f.send(r).outcome,'DUPLICATE');assert.equal(n.count,0);
});

test('shared camera evidence learned after a missing slot remains comparable on later same-frame LOOK',t=>{
  const f=fixture(t,true,true),n=neural(f),r=f.scene();assert.equal(f.send(r).outcome,'ADMITTED');
  const enhanced=()=>{const look=f.look(r),values=[...look.features.values],known=[...look.features.known];values[1]=.25;known[1]=true;
    return {...look,features:{...look.features,values,known},lightReference:100};};
  assert.equal(f.send(enhanced()).outcome,'ADMITTED');f.clock.advanceTo(101);assert.equal(f.send(enhanced()).outcome,'ADMITTED');
  f.clock.advanceTo(102);const changed=enhanced();changed.features.values[1]=.6;
  assert.equal(f.send(changed).code,'VISUAL_CAPTURE_CONFLICT');assert.equal(n.count,1);
});

test('changing the link session cannot turn the same source capture into a new neural sample or fresh scene',t=>{
  const f=fixture(t),n=neural(f),r=f.scene();assert.equal(f.send(r).outcome,'ADMITTED');assert.equal(n.count,1);
  f.nextSession();assert.equal(f.send(r).outcome,'DUPLICATE');assert.equal(n.count,1);
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'unknown');
});
for(const mode of ['session-replay','cold-replay','changed-frame-time','changed-common-feature','late-LOOK'] as const)
  test(`evicted capture proof survives ${mode} without counting cache absence as a new measurement`,t=>{
    const f=fixture(t,true,true);let n=neural(f);const first=f.scene(1);
    for(let i=1;i<=257;i++){f.clock.advanceTo(100+(i-1)/100);assert.equal(f.send(f.scene(i)).outcome,'ADMITTED');}
    assert.equal(n.count,257);
    if(mode==='cold-replay'){f.cold();n=neural(f);}else f.nextSession();
    const before=n.count;
    if(mode==='late-LOOK')assert.equal(f.send(f.look(first)).outcome,'ADMITTED');
    else if(mode==='changed-frame-time'){
      const result=f.send({...first,t:100.25,frame:{...first.frame,t:100.25}});
      assert.equal(result.outcome,'REFUSED');assert.equal(result.code,'VISUAL_CAPTURE_CONFLICT');
    }else if(mode==='changed-common-feature'){
      const result=f.send({...first,features:{...first.features,values:[.1,...first.features.values.slice(1)]}});
      assert.equal(result.outcome,'REFUSED');assert.equal(result.code,'VISUAL_CAPTURE_CONFLICT');
    }else assert.equal(f.send(first).outcome,'DUPLICATE');
    assert.equal(n.count,before);
    assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'unknown');
    const fresh=f.scene(1,.4),next={...fresh,frame:{...fresh.frame,sourceEpoch:'genuinely-new-epoch'},
      features:{...fresh.features,sourceEpoch:'genuinely-new-epoch'}};
    assert.equal(f.send(next).outcome,'ADMITTED');
    // The original continuous owner is fenced after a changed live generation; a cold owner is new.
    if(mode==='cold-replay')assert.equal(n.count,before+1);
    assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'current');
  });
for(const cold of [false,true])test(`evicted null-only capture preserves ${cold?'cold unknown':'warm first-valid'} sampling authority`,t=>{
  const f=fixture(t,true,true);let n=neural(f);const first=f.scene(1);
  for(let i=1;i<=257;i++){f.clock.advanceTo(100+(i-1)/100);assert.equal(f.send({...f.scene(i),features:null}).outcome,'ADMITTED');}
  assert.equal(n.count,0);if(cold){f.cold();n=neural(f);}
  assert.equal(f.send(f.look(first)).outcome,'ADMITTED');assert.equal(n.count,cold?0:1);
});

test('a genuinely new epoch remains fresh after cache eviction without replaying the previous epoch',t=>{
  const f=fixture(t),n=neural(f);
  for(let i=1;i<=257;i++){f.clock.advanceTo(100+(i-1)/100);assert.equal(f.send(f.scene(i)).outcome,'ADMITTED');}
  f.clock.advanceTo(103);const r=f.scene(1,.4);
  const newer={...r,frame:{...r.frame,sourceEpoch:'new-epoch'},features:{...r.features,sourceEpoch:'new-epoch'}};
  assert.equal(f.send(newer).outcome,'ADMITTED');assert.equal(n.count,258);
  assert.equal(parse(f.cycle.port.capture().text).now.visual_scene?.status,'current');
});
for(const gate of ['unanchored','closed-eye'] as const)for(const evicted of [false,true])
  test(`unselected non-null V12 under ${gate} keeps first-sample eligibility after ${evicted?'eviction':'cache hit'}`,t=>{
    const f=fixture(t,true,true,gate!=='unanchored'),n=neural(f),first=f.scene(1);
    if(gate==='closed-eye')assert.equal(f.status('closed').outcome,'ADMITTED');
    assert.equal(f.send(first).outcome,'ADMITTED');assert.equal(n.count,0);
    if(evicted)for(let i=2;i<=257;i++){
      f.clock.advanceTo(100+(i-1)/100);assert.equal(f.send({...f.scene(i),features:null}).outcome,'ADMITTED');
    }
    if(gate==='unanchored')assert.equal(f.echo(true).outcome,'ADMITTED');
    else assert.equal(f.status('open').outcome,'ADMITTED');
    assert.equal(f.send(f.look(first)).outcome,'ADMITTED');assert.equal(n.count,1);
    const records=f.rows().filter(row=>row.stream==='events').map(row=>row.value as EventEntry);
    const initial=records.find(e=>e.event==='visual_scene'),look=records.find(e=>e.event==='visual'&&e.record.kind==='look_result');
    assert(initial?.event==='visual_scene');assert.equal(initial.neuralCaptureSelected,false);
    assert(look?.event==='visual');assert.equal(look.neuralCaptureSelected,true);
  });
test('journal selection facts respect stale/order gates, record selection rather than observer success, and preserve default LOOK entries',t=>{
  const entries=(f:ReturnType<typeof fixture>)=>f.rows().filter(row=>row.stream==='events').map(row=>row.value as EventEntry);
  const stale=fixture(t),sn=neural(stale),old=stale.scene();stale.clock.advanceTo(106);
  assert.equal(stale.send(old).outcome,'ADMITTED');assert.equal(sn.count,0);
  const se=entries(stale).find(e=>e.event==='visual_scene');assert(se?.event==='visual_scene');assert.equal(se.neuralCaptureSelected,false);
  const ordered=fixture(t,true,true),on=neural(ordered),first=ordered.scene();
  assert.equal(ordered.send({...first,features:null}).outcome,'ADMITTED');ordered.clock.advanceTo(101);
  assert.equal(ordered.send(ordered.scene(2)).outcome,'ADMITTED');assert.equal(ordered.send(ordered.look(first)).outcome,'ADMITTED');assert.equal(on.count,1);
  const oe=entries(ordered).find(e=>e.event==='visual'&&e.record.kind==='look_result');assert(oe?.event==='visual');assert.equal(oe.neuralCaptureSelected,false);
  const throwing=fixture(t);neural(throwing,()=>{throw Error('SYNTHETIC_OBSERVER_FAILURE');});
  assert.equal(throwing.send(throwing.scene()).outcome,'ADMITTED');
  const te=entries(throwing).find(e=>e.event==='visual_scene');assert(te?.event==='visual_scene');assert.equal(te.neuralCaptureSelected,true);
  const legacy=fixture(t,false,true),ln=neural(legacy);assert.equal(legacy.send(legacy.look()).outcome,'ADMITTED');assert.equal(ln.count,1);
  const le=entries(legacy).find(e=>e.event==='visual'&&e.record.kind==='look_result');assert(le?.event==='visual');
  assert.equal(Object.hasOwn(le,'neuralCaptureSelected'),false);
});