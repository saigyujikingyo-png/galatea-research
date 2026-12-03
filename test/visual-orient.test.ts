import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, projectNativeBodyVisualSleep, readNativeVisualSituation, takeNativeVisualInput } from '../src/perceptual-cycle.ts';
import { captureVisualOrientConfig } from '../src/visual-orient.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand, VisualFrame, VisualReflexMode } from '../src/visual-glance-contract.ts';
import type { VisualAct } from '../src/visual-glance-decision.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';

const body = 'synth-body', session = 'synth-link', clockName = 'synth-clock';
const home = { x: .22, y: .63, zoom: 3 }, side = { x: .81, y: .25 };
const task = { id: 'synthetic-desk-card', revision: 1, values: [1,.5,.25,.125] };

function jpeg(width: number, height: number) {
  const header = [255,216,255,226,0,2,255,192,0,11,8,height>>8,height&255,width>>8,width&255,1,1,17,0,
    255,218,0,8,1,1,0,0,63,0,63,255,217];
  return {type:'image_url', image_url:{url:'data:image/jpeg;base64,' + Buffer.from(header).toString('base64')}};
}

function fixture(t: TestContext, mode: 'fixed'|'state'|null = 'state', reflex: VisualReflexMode = 'REPORT_ONLY') {
  const clock = createManualLiveChoiceClock(100), sent: EffectorCommand[] = [];
  let wireSeq = 0, frameSeq = 0, request = 0, activeSession = session;
  const owner = createPerceptualCycle({
    instanceDirectory:mkdtempSync(join(tmpdir(),'native-visual-focus-')), journalId:'synthetic-orient',
    body:{body_id:body,label:'Synthetic'}, clock:clock.sample, monotonic:clock.sample, observationVersion:'V2',
    eyes:{clock:clockName,motion_threshold:{value:.15,source:'synthetic'}}, taskFeedback:true,
    visualGlance:{version:'visual-glance/2',reflex}, ...(mode ? {visualOrient:{version:'visual-orient/1',mode}} as const : {}),
    send(command) { sent.push(command); return 'handed_over'; }
  });
  t.after(()=>owner.close());
  const receive = (record:Record<string,unknown>) => owner.receive({body_id:body,session:activeSession,seq:++wireSeq,...record});
  const connect = (next = activeSession) => {
    activeSession = next;
    return receive({iface:'edge-perception/0.3',kind:'link_echo',nonce:owner.probe().nonce,clocks:{[clockName]:clock.sample()}});
  };
  const status = (state:'open'|'closed') => receive({iface:'edge-perception/0.4',kind:'sensory_status',sense:'camera',
    state,frame_ready:true,action:null,nonce:null,why:null,t:clock.sample(),clock:clockName});
  assert.equal(connect().outcome,'ADMITTED'); assert.equal(status('open').outcome,'ADMITTED');
  const frame = ():VisualFrame => ({source:'synthetic',sourceEpoch:'synth-camera',sampleSeq:++frameSeq,t:clock.sample(),clock:clockName,width:640,height:480});
  const cue = (strength:number, extra:Record<string,unknown>={}) => receive({iface:'visual-glance/2',kind:'visual_attention',
    frame:frame(), cause:'light', strength, point:side,selfCaused:false,cameraMotion:false,dynamicsVersion:'visual-dynamics/1',...extra});
  const act = (action:VisualAct, permitted=true, snapshot=owner.port.capture(), id='subject-'+ ++request) =>
    owner.port.commit({requestId:id,snapshot,action:{kind:'visual',action},selectedOption:'ACT',validateBeforeSend:()=>permitted});
  const last = ():VisualCommand => {const c=sent.at(-1); assert(c?.kind==='look'||c?.kind==='set_gaze'); return c;};
  const reply = (command:VisualCommand, image:VisualFrame|null = null, motionPoint=side, motionFraction=.2) => {
    const crop = image && visualCrop(image.width,image.height,command.gaze);
    return receive({iface:'visual-glance/2',kind:'look_result',action:command.action,nonce:command.nonce,clock:clockName,t:clock.sample(),
      gaze:command.gaze,status:command.kind==='set_gaze'?'gaze_set':image?'seen':'unavailable',why:command.kind==='look'&&!image?'frame_unavailable':null,
      frame:image,crop,features:image && crop ? {sourceVersion:'edge-visual-features/1',sourceEpoch:image.sourceEpoch,sampleSeq:image.sampleSeq,
        values:[.8,0,.2,0,.5,.3,motionFraction,2*motionPoint.x-1,2*motionPoint.y-1,2*command.gaze.x-1,2*command.gaze.y-1,crop.width*crop.height/(image.width*image.height)],
        known:[true,false,true,false,true,true,true,true,true,true,true,true]} : null,
      lightReference:null,images:image?[jpeg(384,216),jpeg(448,448)]:null});
  };
  const view = () => JSON.parse(readNativeVisualSituation(owner.port,owner.port.capture())!.text).orientation;
  const goal = () => owner.observeTaskFeedback!({schema:'task-feedback-v1',kind:'goal_set',goal:task,previousGoal:null,
    sourceRef:{sourceId:'synthetic-work-observer',observationId:'desk'}});
  const anchor = () => {
    act({action:'SET_GAZE',gaze:home});
    assert.equal(reply(last()).outcome,'ADMITTED');
    assert.deepEqual(view().workTarget,home);
  };
  return {owner,clock,sent,receive,connect,status,frame,cue,act,last,reply,view,goal,anchor};
}

test('state and fixed use the same authorized LOOK budget; a live desk changes the actual crop selected for an ambiguous cue', t => {
  for (const mode of ['fixed','state'] as const) for (const working of [false,true]) {
    const f=fixture(t,mode);
    if(working) assert.equal(f.goal().outcome,'ADMITTED');
    f.anchor(); f.clock.advanceTo(100.1);
    assert.equal(f.cue(.88).outcome,'ADMITTED');
    assert.equal(f.sent.length,1);
    const expectSide=mode==='fixed'||!working;
    assert.equal(f.view().unpointedLook.role,expectSide?'inspect':'work');
    f.act({action:'LOOK'});
    assert.deepEqual(f.last().gaze,expectSide?{...home,...side}:home);
    assert.equal(f.last().event,null);
    f.clock.advanceTo(100.14);
    const current=f.frame(); assert.equal(f.reply(f.last(),current).outcome,'ADMITTED');
    const snapshot=f.owner.port.capture();
    assert.equal(takeNativeVisualInput(f.owner.port,snapshot)?.length,3);
    assert.equal(takeNativeVisualInput(f.owner.port,snapshot),null);
    assert.equal(f.sent.filter(command=>command.kind==='look').length,1);
    assert.equal(f.view().returns.opportunities,Number(expectSide));
  }
});

test('a confirmed interruption and a confirmed return still require later observed work to count completion', t => {
  const f=fixture(t);
  f.goal(); f.anchor();
  f.clock.advanceTo(100.12); f.cue(1);
  assert.equal(f.view().unpointedLook.role,'inspect');
  f.act({action:'LOOK'});
  f.clock.advanceTo(100.16);
  const frame=f.frame(); assert.equal(f.reply(f.last(),frame).outcome,'ADMITTED');
  assert.equal(f.view().lastSubjectResult.motionInCrop,.2);
  assert.deepEqual(f.view().returns,{opportunities:1,reoriented:0,completedByTaskOwner:0});
  f.clock.advanceTo(101.15);
  assert.equal(f.view().unpointedLook.role,'return');
  f.act({action:'LOOK'}); assert.deepEqual(f.last().gaze,home);
  f.clock.advanceTo(101.19); assert.equal(f.reply(f.last(),f.frame()).outcome,'ADMITTED');
  assert.deepEqual(f.view().returns,{opportunities:1,reoriented:1,completedByTaskOwner:0});
  const reported = f.owner.port.commit({requestId:'desk-write',snapshot:f.owner.port.capture(),selectedOption:'SPEAK',
    action:{kind:'output',option:'SPEAK',utterance:{mode:'WRITE',write:'K7'}},validateBeforeSend:()=>true});
  const write=f.sent.at(-1); assert(write?.kind==='write' && write.text==='K7');
  assert.equal(reported.commands[0]?.state,'HANDED_OVER');
  assert.equal(f.receive({iface:'edge-perception/0.3',kind:'write_receipt',action:write.action,nonce:write.nonce,
    state:'sent',delivery:'UNKNOWN',why:null,typing_s:.1,t:f.clock.sample(),clock:clockName}).outcome,'ADMITTED');
  const evidence={schema:'task-feedback-v1',kind:'task_result',goal:task,status:'achieved',
    cause:{requestId:'desk-write',actionId:write.action,option:'SPEAK'},sourceRef:{sourceId:'synthetic-work-observer',observationId:'desk-done'}};
  assert.equal(f.owner.observeTaskFeedback!(evidence).outcome,'ADMITTED');
  assert.equal(f.owner.observeTaskFeedback!(evidence).outcome,'DUPLICATE');
  assert.deepEqual(f.view().returns,{opportunities:1,reoriented:1,completedByTaskOwner:1});
  assert.equal(f.view().workTarget,null);
});

test('dependence on sustained new evidence: one or duplicate low pulses versus a sequence with the same final strength', t => {
  for (const sequence of ['one','duplicate','new']) {
    const f=fixture(t,'fixed'); f.anchor();
    const original=f.frame();
    for(let i=0;i<18;i++) {
      f.clock.advanceTo(100.1+i*.1);
      if(sequence==='new') f.cue(.64);
      else if(sequence==='duplicate') f.cue(.64,{frame:original});
      else if(i===17) f.cue(.64);
    }
    assert.equal(f.view().unpointedLook.role,sequence==='new'?'inspect':'work');
    f.act({action:'LOOK'});
    assert.deepEqual(f.last().gaze,sequence==='new'?{...home,...side}:home);
    assert.equal(f.sent.filter(command=>command.kind==='look').length,1);
  }
});

test('missing target and wrong, unavailable, reused or expired observations never count a return opportunity', t => {
  for(const fault of ['no-target','unavailable','same-frame','other-epoch','late','outside-crop']) {
    const f=fixture(t,'fixed');
    if(fault!=='no-target') f.anchor();
    f.clock.advanceTo(100.1);
    const cause=f.frame(); f.cue(1,{frame:cause});
    f.act({action:'LOOK'}); assert.equal(f.last().gaze.x,side.x);
    f.clock.advanceTo(fault==='late'?100.9:100.14);
    const image=fault==='unavailable'?null:fault==='same-frame'?cause:f.frame();
    const measured=fault==='other-epoch'&&image?{...image,sourceEpoch:'another-camera-epoch'}:image;
    assert.equal(f.reply(f.last(),measured,fault==='outside-crop'?home:side).outcome,'ADMITTED');
    assert.equal(f.view().returns.opportunities,Number(fault==='outside-crop'));
    assert.equal(f.view().returns.reoriented,0);
    if(fault==='outside-crop') assert.equal(f.view().lastSubjectResult.motionInCrop,0);
    if(fault==='no-target') assert.equal(f.view().workTarget,null);
  }
});

test('legacy ORIENT_AND_SEE retains one automatic capture; pending, explicit focus and original permission still own dispatch', t => {
  const f=fixture(t,'state','ORIENT_AND_SEE'); f.anchor(); f.clock.advanceTo(100.1);
  f.cue(1);
  assert.equal(f.sent.length,2); const reflex=f.last(); assert(reflex.event);
  assert.throws(()=>f.act({action:'LOOK'}),/VISUAL_ACTION_UNAVAILABLE/);
  f.clock.advanceTo(100.15); assert.equal(f.reply(reflex,f.frame()).outcome,'ADMITTED');
  assert.equal(f.view().returns.opportunities,0); assert.deepEqual(f.view().workTarget,home);
  f.clock.advanceTo(101.2);
  const explicit={x:.39,y:.94,zoom:2};
  f.act({action:'LOOK',gaze:explicit}); assert.deepEqual(f.last().gaze,explicit); assert.equal(f.last().event,null);
  f.clock.advanceTo(101.25); f.reply(f.last(),f.frame()); assert.deepEqual(f.view().workTarget,explicit);
  f.clock.advanceTo(102.3); const before=f.sent.length;
  assert.equal(f.act({action:'LOOK'},false).commands[0]?.state,'NOT_SENT');
  assert.equal(f.sent.length,before);
});

test('freshness and lifecycle suppress side capture from an old view, self-motion, prior wake or a closed eye', t => {
  for(const fault of ['stale','future','self','camera','unlocalized','closed','sleep','link']) {
    const f=fixture(t,'fixed'); f.anchor(); f.clock.advanceTo(100.2); const old=f.frame();
    if(fault==='stale') f.clock.advanceTo(104);
    if(fault==='closed') f.status('closed');
    f.cue(1,{frame:fault==='future'?{...old,t:106}:old,selfCaused:fault==='self',cameraMotion:fault==='camera',point:fault==='unlocalized'?null:side});
    if(fault==='sleep') {projectNativeBodyVisualSleep(f.owner.port,true);projectNativeBodyVisualSleep(f.owner.port,false);}
    if(fault==='link') {assert.equal(f.connect('new-synthetic-session').outcome,'ADMITTED'); f.status('open');}
    const shown=f.view();
    if(fault==='closed') {assert.equal(shown,undefined);assert.throws(()=>f.act({action:'LOOK'}));}
    else {assert.notEqual(shown.unpointedLook.role,'inspect',fault); if(fault==='sleep'||fault==='link') assert.equal(shown.workTarget,null);}
    assert.equal(f.sent.filter(command=>command.kind==='look').length,0);
  }
  const off=fixture(t,null); assert.equal(off.view(),undefined);
  assert.throws(()=>captureVisualOrientConfig({version:'visual-orient/1',mode:'other'}));
});


test('an actual pending READ changes where the same next LOOK goes and releases the cost on its real read result', t => {
  for (const mode of ['fixed','state'] as const) {
    const f=fixture(t,mode); f.anchor();
    assert.equal(f.receive({iface:'edge-perception/0.3',kind:'text_arrival',device:'chat',item:'card-22',sender_label:'Synthetic reader',
      t_arrival:f.clock.sample(),clock:clockName,size:'short'}).outcome,'ADMITTED');
    const snapshot=f.owner.port.capture(), handle=snapshot.readableItems[0]; assert(handle);
    f.owner.port.commit({requestId:'read-card',snapshot,selectedOption:'ACT',action:{kind:'read',item:handle},validateBeforeSend:()=>true});
    const read=f.sent.at(-1); assert(read?.kind==='read');
    f.clock.advanceTo(100.1); f.cue(.88);
    assert.equal(f.view().hasTaskGoal,false);
    f.act({action:'LOOK'}); assert.deepEqual(f.last().gaze,mode==='fixed'?{...home,...side}:home);
    f.clock.advanceTo(100.15); f.reply(f.last(),f.frame());
    f.clock.advanceTo(100.2);
    assert.equal(f.receive({iface:'edge-perception/0.3',kind:'read_result',action:read.action,nonce:read.nonce,device:read.device,
      item:read.item,sender_label:'Synthetic reader',text:'K7',from:read.from,upto:read.from+2,total:read.from+2,complete:true,
      read_s:.1,interrupted_by:null,t_start:100,t_end:f.clock.sample(),clock:clockName}).outcome,'ADMITTED');
    f.clock.advanceTo(101.2); f.cue(.88);
    assert.equal(f.view().unpointedLook.role,mode==='fixed'?'return':'inspect');
    f.act({action:'LOOK'}); assert.deepEqual(f.last().gaze,mode==='fixed'?home:{...home,...side});
    assert.equal(f.sent.filter(c=>c.kind==='read').length,1); assert.equal(f.sent.filter(c=>c.kind==='look').length,2);
  }
});

test('actual crop evidence controls follow-up inspection under the same three fresh pulses and LOOKs', t => {
  // A large area can have a central centroid. Repeated moderate readings below the frozen native-cadence margin still return.
  const center={x:.5,y:.5};
  const plans=[
    {positives:0,fraction:1,expected:[center.x,home.x,center.x]},
    {positives:1,fraction:1,expected:[center.x,center.x,home.x]},
    {positives:2,fraction:.8,expected:[center.x,center.x,home.x]},
    {positives:2,fraction:1,expected:[center.x,center.x,center.x]},
  ];
  for (const {positives,fraction,expected} of plans) {
    const f=fixture(t,'fixed'); f.anchor(); const x:number[]=[];
    for (let i=0;i<3;i++) {
      const at=100.1+1.1*i; f.clock.advanceTo(at); f.cue(1,{point:center}); f.act({action:'LOOK'});
      const c=f.last(); x.push(c.gaze.x); f.clock.advanceTo(at+.04);
      assert.equal(f.reply(c,f.frame(),i<positives?center:home,i<positives?fraction:.1).outcome,'ADMITTED');
    }
    assert.deepEqual(x,expected); assert.equal(f.sent.filter(c=>c.kind==='look').length,3);
  }
});

test('a coordinate change between snapshot and commit cannot silently attach an unseen side proposal',t=>{
  const f=fixture(t,'fixed'); f.anchor();
  const shown=f.owner.port.capture();
  f.clock.advanceTo(100.12); f.cue(1); assert.equal(f.view().unpointedLook.role,'inspect');
  f.act({action:'LOOK'},true,shown);
  assert.deepEqual(f.last().gaze,home);
  f.clock.advanceTo(100.14); f.reply(f.last(),f.frame());
  assert.equal(f.view().returns.opportunities,0);
});

test('camera motion removes both the old crop and its return target; recapture on a different epoch cannot confirm a return',t=>{
  const moving=fixture(t,'fixed'); moving.anchor(); moving.clock.advanceTo(100.1); moving.cue(1);
  moving.clock.advanceTo(100.15); moving.cue(1,{cameraMotion:true});
  assert.equal(moving.view().workTarget,null); assert.equal(moving.view().unpointedLook.role,'current');
  const f=fixture(t,'fixed'); f.anchor(); f.clock.advanceTo(100.1); f.cue(1); f.act({action:'LOOK'});
  f.clock.advanceTo(100.14); f.reply(f.last(),f.frame()); f.clock.advanceTo(101.2); f.act({action:'LOOK'});
  f.clock.advanceTo(101.24); f.reply(f.last(),{...f.frame(),sourceEpoch:'restarted-camera'});
  assert.equal(f.view().returns.reoriented,0); assert.equal(f.view().returns.completedByTaskOwner,0);
});


test('evidence that expires in the final owner guard cannot direct an already-journalled LOOK or cause a retry',t=>{
  const f=fixture(t,'fixed'); f.anchor(); f.clock.advanceTo(100.1); f.cue(1);
  const input={requestId:'late-guard',snapshot:f.owner.port.capture(),action:{kind:'visual',action:{action:'LOOK'}},
    selectedOption:'ACT',validateBeforeSend:()=>{f.clock.advanceTo(102.5);return true;}} as const;
  assert.equal(f.owner.port.commit(input).commands[0]?.state,'NOT_SENT');
  assert.equal(f.owner.port.commit(input).commands[0]?.state,'NOT_SENT');
  assert.equal(f.sent.filter(c=>c.kind==='look').length,0); assert.equal(f.view().returns.opportunities,0);
});


test('task actions issued before the return frame or explicitly unsent cannot supply post-return completion',t=>{
  for(const timing of ['before-return','not-sent','no-attribution']){
    const f=fixture(t); f.goal(); f.anchor(); f.clock.advanceTo(100.1); f.cue(1); f.act({action:'LOOK'});
    f.clock.advanceTo(100.15); f.reply(f.last(),f.frame()); f.clock.advanceTo(101.2); f.act({action:'LOOK'});
    const back=f.last();
    const work=()=>f.owner.port.commit({requestId:'work-cause',snapshot:f.owner.port.capture(),selectedOption:'SPEAK',
      action:{kind:'output',option:'SPEAK',utterance:{mode:'WRITE',write:'K7'}},validateBeforeSend:()=>timing!=='not-sent'});
    const before=timing==='before-return'?work():null;
    f.clock.advanceTo(101.23); assert.equal(f.reply(back,f.frame()).outcome,'ADMITTED');
    const actual=before??work(); const cmd=actual.commands[0]!;
    assert.equal(cmd.state,timing==='not-sent'?'NOT_SENT':'HANDED_OVER');
    assert.equal(f.owner.observeTaskFeedback!({schema:'task-feedback-v1',kind:'task_result',goal:task,status:'achieved',
      cause:{requestId:'work-cause',actionId:timing==='no-attribution'?null:cmd.actionId,option:timing==='no-attribution'?null:'SPEAK'},
      sourceRef:{sourceId:'synthetic-work-observer',observationId:'done'}}).outcome,'ADMITTED');
    assert.deepEqual(f.view().returns,{opportunities:1,reoriented:1,completedByTaskOwner:0});
  }
});
