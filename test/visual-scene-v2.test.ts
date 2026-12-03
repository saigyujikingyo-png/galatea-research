import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readPerceptualDialogue, readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { EventEntry } from '../src/percept-history.ts';
import { captureVisualSceneConfig, decodeVisualSceneRecord, assertVisualSceneBinding } from '../src/visual-scene-contract.ts';
import type { VisualSceneObserved, VisualObjectSourceRef } from '../src/visual-scene-contract.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';

const B='synthetic-body', C='synthetic-camera';
const detector={classSet:'synthetic-objects/1',modelSha256:'a'.repeat(64),preprocessSha256:'b'.repeat(64)};
const config={version:'visual-scene/2' as const,maxAgeMs:5000,objectMaxAgeMs:{category:2000,position:2000},
  detector:{...detector,classLabels:['cup','book']}};
const semanticBinding={modelManifestSha256:'c'.repeat(64),preprocessSha256:'d'.repeat(64),promptSha256:'e'.repeat(64)};
type Scene=Extract<VisualSceneObserved,{iface:'visual-scene/2'}>;
type Estimate={category_estimate:string|null;confidence:number|null;category_status:string;category_age_ms:number|null;
  position:{x:number;y:number;width:number;height:number}|null;position_status:string;position_age_ms:number|null;
  visibility:string;anonymous_track_hint:string};
type View={now:{visual_scene:{status:string;image_age_ms:number|null;detections:{truncated:boolean;estimates:Estimate[]}|null}};
  visual?:{lastObservation:{imageAgeMs:number|null}|null}};
function fixture(t:TestContext, anchored=true, extra:Partial<PerceptualCycleOptions>={}){
  const directory=mkdtempSync(join(tmpdir(),'scene-v2-')),clock=createManualLiveChoiceClock(100),sent:EffectorCommand[]=[];
  writeFileSync(join(directory,'INDEX.md'),'Synthetic mixed-age objects / original journal; no device, detector or N.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const options:PerceptualCycleOptions={instanceDirectory:directory,journalId:'scene-v2-journal',body:{body_id:B,label:'Synthetic'},
    clock:clock.sample,monotonic:clock.sample,observationVersion:'V2',eyes:{clock:C,motion_threshold:{value:.15,source:'synthetic'}},
    visualScene:config,send(command){sent.push(command);return 'handed_over';},...extra};
  let cycle=createPerceptualCycle(options),session='session-1',seq=0;
  t.after(()=>cycle.close());
  const send=(record:object)=>cycle.receive({...record,body_id:B,session,seq:++seq});
  const echo=(known=true)=>send({iface:'edge-perception/0.3',kind:'link_echo',nonce:cycle.probe().nonce,
    clocks:known?{[C]:clock.sample()}:{other:clock.sample()}});
  const status=(state='open')=>send({iface:'edge-perception/0.4',kind:'sensory_status',sense:'camera',state,frame_ready:true,
    action:null,nonce:null,why:null,t:clock.sample(),clock:C});
  function scene(sampleSeq=1,categoryRef:VisualObjectSourceRef={sampleSeq,t:clock.sample()},epoch='epoch-1'):Scene{
    const frame={source:'synthetic' as const,sourceEpoch:epoch,sampleSeq,t:clock.sample(),clock:C,width:640,height:480};
    return {iface:'visual-scene/2',kind:'scene_snapshot',body_id:B,session,seq:0,status:'observed',why:null,t:clock.sample(),clock:C,
      frame,features:null,lightReference:null,objects:{binding:detector,truncated:false,items:[{trackId:'local-1',visibility:'observed',
        category:{classIndex:0,score:.8,sourceRef:categoryRef},
        position:{box:{x:.1,y:.1,width:.2,height:.2},sourceRef:{sampleSeq,t:frame.t}}}]}};
  }
  const f={get cycle(){return cycle;},clock,directory,sent,send,echo,status,scene,
    view:()=>JSON.parse(cycle.port.capture().text) as View,
    cold(){cycle.close();cycle=createPerceptualCycle(options);seq+=20;echo();status();},
    nextSession(){session='session-2';seq=0;echo();status();},
    rows(){cycle.close();const j=PerceptualJournal.open({instanceDirectory:directory,journalId:'scene-v2-journal',bodyId:B});
      try{return j.recover().records.flatMap(row=>row.stream==='events'?[row.value as EventEntry]:[]);}finally{j.close();}},
  };
  assert.equal(echo(anchored).outcome,'ADMITTED');assert.equal(status().outcome,'ADMITTED');return f;
}
const first=(f:ReturnType<typeof fixture>)=>f.view().now.visual_scene.detections!.estimates[0]!;
const near=(actual:number|null,expected:number)=>{assert.notEqual(actual,null);assert(Math.abs(actual!-expected)<.01,`${actual} != ${expected}`);};
function look(f:ReturnType<typeof fixture>,frame:Scene['frame']){
  f.cycle.port.commit({requestId:'synthetic-look',snapshot:f.cycle.port.capture(),action:{kind:'visual',action:{action:'LOOK'}},validateBeforeSend:()=>true});
  const command=f.sent.at(-1) as VisualCommand,gaze=command.gaze,crop=visualCrop(frame.width,frame.height,gaze);
  const jpeg=(w:number,h:number)=>'data:image/jpeg;base64,'+Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,
    1,1,17,0,255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');
  return {iface:'visual-glance/2',kind:'look_result',action:command.action,nonce:command.nonce,status:'seen',why:null,t:f.clock.sample(),clock:C,
    gaze,frame,crop,features:{sourceVersion:'edge-visual-features/1',sourceEpoch:frame.sourceEpoch,sampleSeq:frame.sampleSeq,
      values:[.8,0,.2,0,.5,.3,.1,-.5,.5,2*gaze.x-1,2*gaze.y-1,crop.width*crop.height/(frame.width*frame.height)],
      known:[true,false,true,false,true,true,true,true,true,true,true,true]},lightReference:null,
    images:[{type:'image_url',image_url:{url:jpeg(384,216)}},{type:'image_url',image_url:{url:jpeg(448,448)}}]};
}

test('/2 requires explicit version and independent finite age limits; /1 config retains its exact shape',t=>{
  const legacy={version:'visual-scene/1' as const,maxAgeMs:5000,detector:config.detector};
  assert.equal(JSON.stringify(captureVisualSceneConfig(legacy)),JSON.stringify(legacy));
  assert.deepEqual(captureVisualSceneConfig(config),config);
  for(const bad of [{...legacy,objectMaxAgeMs:config.objectMaxAgeMs},{...config,objectMaxAgeMs:undefined},
    {...config,objectMaxAgeMs:{category:5001,position:2000}},{...config,objectMaxAgeMs:{category:2000,position:0}}])
    assert.throws(()=>captureVisualSceneConfig(bad));
  const f=fixture(t),r=decodeVisualSceneRecord(f.scene());
  assert.throws(()=>assertVisualSceneBinding(r,legacy),/VISUAL_SCENE_VERSION/);
  const one={...f.scene(),iface:'visual-scene/1',objects:{binding:detector,truncated:false,
    items:[{trackId:'local-1',classIndex:0,score:.8,box:{x:.1,y:.1,width:.2,height:.2}}]}};
  assert.throws(()=>assertVisualSceneBinding(decodeVisualSceneRecord(one),config),/VISUAL_SCENE_VERSION/);
  assert.equal(f.send(one).code,'VISUAL_SCENE_VERSION');
});

test('/2 source references are bounded to the parent domain and actual observed position',t=>{
  const f=fixture(t),r=f.scene(),item=r.objects!.items[0]!;
  const withItem=(value:object)=>({...r,objects:{...r.objects,items:[value]}});
  for(const sourceRef of [{sampleSeq:2,t:100},{sampleSeq:0,t:101},{sampleSeq:1,t:99},
    {sampleSeq:0,t:99,sourceEpoch:'foreign'}, {sampleSeq:0,t:99,clock:'foreign'}])
    assert.throws(()=>decodeVisualSceneRecord(withItem({...item,category:{...item.category,sourceRef}})));
  assert.throws(()=>decodeVisualSceneRecord(withItem({...item,position:null})),/VISUAL_SCENE_VISIBILITY/);
  assert.throws(()=>decodeVisualSceneRecord(withItem({...item,position:{...item.position,sourceRef:{sampleSeq:0,t:99}}})),/VISUAL_SCENE_VISIBILITY/);
  assert.throws(()=>decodeVisualSceneRecord({...r,objects:{...r.objects,items:[item,item]}}));
  assert.throws(()=>decodeVisualSceneRecord({...r,objects:{...r.objects,items:[
    {...item,category:{...item.category,sourceRef:{sampleSeq:0,t:98}}},
    {...item,trackId:'local-2',category:{...item.category,sourceRef:{sampleSeq:0,t:99}}}]}}),/VISUAL_SCENE_SOURCE_REF/);
  assert.throws(()=>decodeVisualSceneRecord({...r,objects:{...r.objects,items:Array.from({length:17},(_,i)=>({...item,trackId:String(i)}))}}));
  assert.throws(()=>assertVisualSceneBinding(decodeVisualSceneRecord(withItem({...item,category:{...item.category,classIndex:2}})),config),/BINDING/);
});

test('first delayed A evidence enters with B without an extra A publication, and each field keeps its age',t=>{
  const f=fixture(t),a={sampleSeq:1,t:100.1};f.clock.advanceTo(101);
  assert.equal(f.send(f.scene(2,a)).outcome,'ADMITTED');const b=first(f);
  // Original clock drift widens the 100->101 anchor by 1ms. This is not a new tolerance.
  near(b.position_age_ms,1);near(b.category_age_ms,901);assert.equal(b.visibility,'observed');
  f.clock.advanceTo(102.5);const r=f.scene(3,a),item=r.objects!.items[0]!;
  assert.equal(f.send({...r,objects:{...r.objects,items:[{...item,position:{...item.position,box:{x:.6,y:.1,width:.2,height:.2}}}]}}).outcome,'ADMITTED');
  const c=first(f);near(c.category_age_ms,2401);near(c.position_age_ms,2.5);
  assert.equal(c.category_status,'stale');assert.equal(c.category_estimate,'cup');assert.equal(c.position_status,'current');
  assert.equal(c.position!.x,.6);assert.equal(c.anonymous_track_hint,b.anonymous_track_hint);
  assert.equal(f.rows().filter(e=>e.event==='visual_scene').length,2);
});

test('known original capture time wins over a newer heartbeat',t=>{
  const f=fixture(t),a=f.scene();assert.equal(f.send(a).outcome,'ADMITTED');f.clock.advanceTo(101);
  assert.equal(f.send(f.scene(2,{sampleSeq:1,t:100})).outcome,'ADMITTED');near(first(f).category_age_ms,1000);
  f.clock.advanceTo(102.2);assert.equal(f.send(f.scene(3,{sampleSeq:1,t:100})).outcome,'ADMITTED');
  near(first(f).category_age_ms,2200);assert.equal(first(f).category_status,'stale');
});

test('unknown visibility retains the last measured position as old evidence, never as current sight',t=>{
  const f=fixture(t),a=f.scene();assert.equal(f.send(a).outcome,'ADMITTED');f.clock.advanceTo(101);
  const b=f.scene(2,{sampleSeq:1,t:100}),item=b.objects!.items[0]!;
  assert.equal(f.send({...b,objects:{...b.objects,items:[{...item,visibility:'unknown',position:a.objects!.items[0]!.position}]}}).outcome,'ADMITTED');
  const view=first(f);assert.equal(view.visibility,'unknown');near(view.position_age_ms,1000);assert.equal(view.position!.x,.1);
  f.clock.advanceTo(102.1);assert.equal(first(f).position_status,'stale');assert.equal(first(f).visibility,'unknown');
});

test('first source proof is not a previously received scene/LOOK image for semantic admission',t=>{
  const f=fixture(t,true,{visualSemantic:{version:'visual-semantic/1',maxAgeMs:5000,binding:semanticBinding}});
  f.clock.advanceTo(101);const b=f.scene(2,{sampleSeq:1,t:100});assert.equal(f.send(b).outcome,'ADMITTED');
  assert.equal(f.send({iface:'visual-semantic/1',kind:'visual_semantic',frame:{...b.frame,sampleSeq:1,t:100},t:101,clock:C,
    binding:semanticBinding,status:'described',description:'Synthetic old image.',why:null}).code,'VISUAL_SEMANTIC_CAPTURE_REQUIRED');
  assert.equal(f.send({iface:'visual-semantic/1',kind:'visual_semantic',frame:b.frame,t:101,clock:C,
    binding:semanticBinding,status:'described',description:'Synthetic received frame.',why:null}).outcome,'ADMITTED');
});

for(const revoked of [false,true])test(`actual LOOK can supply old image content with revoked=${revoked}, without rebasing its time`,t=>{
  const f=fixture(t,true,{visualGlance:{version:'visual-glance/2',reflex:'REPORT_ONLY'},
    visualSemantic:{version:'visual-semantic/1',maxAgeMs:5000,binding:semanticBinding}});
  f.clock.advanceTo(101);const b=f.scene(2,{sampleSeq:1,t:100.1});assert.equal(f.send(b).outcome,'ADMITTED');
  f.clock.advanceTo(101.2);if(revoked){f.status('closed');f.status();}
  const frame={...b.frame,sampleSeq:1,t:100.1};assert.equal(f.send(look(f,frame)).outcome,'ADMITTED');
  assert.equal(f.send({iface:'visual-semantic/1',kind:'visual_semantic',frame,t:101.2,clock:C,binding:semanticBinding,
    status:'described',description:'Synthetic received old frame.',why:null}).outcome,'ADMITTED');
  const semantic=JSON.parse(f.cycle.port.capture().text).now.visual_semantics as {status:string;capture_age_ms:number|null};
  assert.equal(semantic.status,revoked?'unknown':'current');
  if(revoked)assert.equal(semantic.capture_age_ms,null);else near(semantic.capture_age_ms,1101);
});

test('reference timestamp conflicts with earlier committed proof are refused',t=>{
  const f=fixture(t);f.clock.advanceTo(101);assert.equal(f.send(f.scene(2,{sampleSeq:1,t:100.1})).outcome,'ADMITTED');
  f.clock.advanceTo(102);assert.equal(f.send(f.scene(3,{sampleSeq:1,t:100.5})).code,'VISUAL_CAPTURE_CONFLICT');
  near(first(f).category_age_ms,1901);
});

test('capture uncertainty crossing the real live-window boundary remains unknown',t=>{
  const f=fixture(t);f.clock.advanceTo(101);assert.equal(f.send(f.scene(2,{sampleSeq:1,t:100})).outcome,'ADMITTED');
  // Parent age1ms + source delta1000ms puts the conservative lower bound at99.999, before opening100.
  assert.equal(first(f).category_status,'unknown');assert.equal(first(f).category_age_ms,null);
  assert.equal(first(f).position_status,'current');
});

test('unanchored first evidence stays unknown after anchoring and a fresh parent frame',t=>{
  const f=fixture(t,false);assert.equal(f.send(f.scene()).outcome,'ADMITTED');assert.equal(f.view().now.visual_scene.status,'unknown');
  f.clock.advanceTo(101);assert.equal(f.echo().outcome,'ADMITTED');assert.equal(f.status().outcome,'ADMITTED');
  assert.equal(f.send(f.scene(2,{sampleSeq:1,t:100})).outcome,'ADMITTED');
  assert.equal(first(f).category_status,'unknown');assert.equal(first(f).category_estimate,null);
  assert.equal(first(f).position_status,'current');
});

for(const boundary of ['closed','sleep','session','cold'] as const)test(`${boundary} cannot revive an old category through a fresh parent`,t=>{
  const f=fixture(t);assert.equal(f.send(f.scene()).outcome,'ADMITTED');
  f.clock.advanceTo(100.5);
  if(boundary==='closed'){f.status('closed');f.status();}
  if(boundary==='sleep'){f.cycle.eyes!.inject({kind:'sleep',value:{bound:true,asleep:true,source:'engineering'}});
    f.cycle.eyes!.inject({kind:'sleep',value:{bound:true,asleep:false,source:'engineering'}});}
  if(boundary==='session')f.nextSession();
  if(boundary==='cold')f.cold();
  assert.equal(f.view().now.visual_scene.status,'unknown');
  f.clock.advanceTo(101);assert.equal(f.send(f.scene(2,{sampleSeq:1,t:100})).outcome,'ADMITTED');
  assert.equal(first(f).category_status,'unknown');assert.equal(first(f).category_estimate,null);
  assert.equal(first(f).position_status,'current');
});

test('a first unseen pre-close reference and a retired epoch cannot gain current evidence',t=>{
  const f=fixture(t);f.clock.advanceTo(100.5);f.status('closed');f.clock.advanceTo(101);f.status();
  const b=f.scene(2,{sampleSeq:1,t:100});assert.equal(f.send(b).outcome,'ADMITTED');
  assert.equal(first(f).category_status,'unknown');const hint=first(f).anonymous_track_hint;
  f.clock.advanceTo(101.2);assert.equal(f.send(f.scene(1,undefined,'epoch-2')).outcome,'ADMITTED');
  assert.notEqual(first(f).anonymous_track_hint,hint);
  f.clock.advanceTo(101.4);assert.equal(f.send(f.scene(3,{sampleSeq:2,t:101},'epoch-1')).outcome,'ADMITTED');
  assert.equal(first(f).category_status,'unknown');assert.equal(first(f).position_status,'current');
});

test('new-domain delayed A->B evidence uses capture time, not first network arrival as an epoch floor',t=>{
  const f=fixture(t);assert.equal(f.send(f.scene()).outcome,'ADMITTED');f.clock.advanceTo(101);
  const b=f.scene(2,{sampleSeq:1,t:100.5},'epoch-2');f.clock.advanceTo(101.5);
  assert.equal(f.send(b).outcome,'ADMITTED');const view=first(f);
  assert.equal(view.category_status,'current');assert.equal(view.position_status,'current');
  near(view.category_age_ms,1001);near(view.position_age_ms,501);
});

test('an advancing LOOK domain retires old scene objects; a late old-domain scene cannot reverse it',t=>{
  const f=fixture(t,true,{visualGlance:{version:'visual-glance/2',reflex:'REPORT_ONLY'}});
  assert.equal(f.send(f.scene()).outcome,'ADMITTED');f.clock.advanceTo(100.5);const late=f.scene(2);
  f.clock.advanceTo(101);const newer=f.scene(1,undefined,'epoch-2');assert.equal(f.send(look(f,newer.frame)).outcome,'ADMITTED');
  assert.equal(f.view().now.visual_scene.status,'unknown');assert.equal(f.view().now.visual_scene.detections,null);
  f.clock.advanceTo(101.1);assert.equal(f.send({...late,t:101.1}).outcome,'ADMITTED');
  assert.equal(f.view().now.visual_scene.status,'unknown');assert.equal(f.view().now.visual_scene.detections,null);
  assert.equal(f.send({...newer,t:101.1}).outcome,'ADMITTED');
  assert.equal(f.view().now.visual_scene.status,'current');assert.equal(first(f).visibility,'observed');near(first(f).category_age_ms,101);
});

test('a newly delivered capture from before a committed close is not current after reopening',t=>{
  const f=fixture(t);f.clock.advanceTo(100.2);const old=f.scene();f.clock.advanceTo(100.5);f.status('closed');
  f.clock.advanceTo(101);f.status();assert.equal(f.send({...old,t:101}).outcome,'ADMITTED');
  assert.equal(f.view().now.visual_scene.status,'unknown');assert.equal(f.view().now.visual_scene.detections,null);
});

test('evicted evidence remains unknown when later reused; historical source time is not rebased',t=>{
  const f=fixture(t);assert.equal(f.send(f.scene()).outcome,'ADMITTED');
  for(let n=2;n<=260;n++){f.clock.advanceTo(100+n*.001);assert.equal(f.send({...f.scene(n),objects:null}).outcome,'ADMITTED');}
  f.clock.advanceTo(100.5);assert.equal(f.send(f.scene(261,{sampleSeq:1,t:100})).outcome,'ADMITTED');
  assert.equal(first(f).category_status,'unknown');assert.equal(first(f).position_status,'current');
});

test('COMMIT failure leaves no first-source proof or current scene in the original journal',t=>{
  const f=fixture(t);f.clock.advanceTo(101);const original=DatabaseSync.prototype.exec;
  const mock=t.mock.method(DatabaseSync.prototype,'exec',function(this:DatabaseSync,sql:string){
    if(sql==='COMMIT')throw Error('synthetic-commit-failure');return original.call(this,sql);});
  assert.equal(f.send(f.scene(2,{sampleSeq:1,t:100})).outcome,'REFUSED');mock.mock.restore();
  assert.equal(f.rows().filter(e=>e.event==='visual_scene').length,0);
});

test('/2 metadata uses the original passive route and does not start N, dialogue or memory',async t=>{
  const f=fixture(t);let calls=0;
  const driver=createPerceptualDriver({perception:f.cycle,observationVersion:'V2',
    host:{async considerCognitive(){calls++;throw Error('UNEXPECTED_N');}},select(){throw Error('UNEXPECTED_SELECTION');},close(){}});
  t.after(()=>driver.close());
  for(let i=1;i<=3;i++){f.clock.advanceTo(100+i*.1);const result=driver.receive({...f.scene(i),seq:100+i});
    assert.equal(result.outcome,'ADMITTED');assert.equal(result.salient,null);}
  await driver.idle();assert.equal(calls,0);assert.equal(f.sent.length,0);
  assert.equal(readPerceptualMemoryInput(f.cycle,0),null);
  assert.equal(readPerceptualDialogue(f.cycle,{fromHistoryIndex:0,untilHistoryIndex:null}).turns.length,0);
});

test('/2 retains original LOOK age and once-only neural selection for the same actual capture',t=>{
  const f=fixture(t,true,{visualGlance:{version:'visual-glance/2',reflex:'REPORT_ONLY'}}),r=f.scene();
  const features={sourceVersion:'edge-visual-features/1' as const,sourceEpoch:r.frame.sourceEpoch,sampleSeq:r.frame.sampleSeq,
    values:[.8,0,.2,0,.5,.3,.1,-.5,.5,0,0,0],known:[true,false,true,false,true,true,true,true,true,false,false,false]};
  assert.equal(f.send({...r,features}).outcome,'ADMITTED');
  assert.equal(f.send(look(f,r.frame)).outcome,'ADMITTED');
  f.clock.advanceTo(101);assert.equal(f.send(f.scene(2,{sampleSeq:1,t:100})).outcome,'ADMITTED');
  assert((f.view().visual?.lastObservation?.imageAgeMs??0)>=1000);near(first(f).category_age_ms,1000);
  assert.equal(f.rows().filter(e=>(e.event==='visual_scene'||e.event==='visual')&&e.neuralCaptureSelected===true).length,1);
});
