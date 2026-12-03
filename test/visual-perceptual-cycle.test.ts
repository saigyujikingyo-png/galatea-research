import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativeVisualSituation, takeNativeVisualInput,
  bindNativePerceptualAffectContinuous } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import type { VisualAct, VisualGaze } from '../src/visual-glance-decision.ts';
import { canonical, hash } from '../src/wf1-json.ts';
import type { LookGrant, LookOrigin, ReadCommittedLook } from '../src/committed-look.ts';
import type { IntradayJournal } from '../src/perceptual-cycle.ts';
import { captureVisualEnvelope, visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand, VisualReflexMode } from '../src/visual-glance-contract.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2, startLiveNetworkN2, readLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { nativeEventForN2 } from '../src/affect-feature-input.ts';
const B='synthetic-visual-body',S='synthetic-session',C='synthetic-camera-clock';
// Frame/scan headers exercise Core transport and state only; real pixel/N acceptance is separate.
function jpeg(w=384,h=216):string {
  return 'data:image/jpeg;base64,'+Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,
    255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');
}
function fixture(t:TestContext, mode:VisualReflexMode|null='ORIENT_AND_SEE',
  day:Pick<PerceptualCycleOptions,'intradayScope'|'bindIntradayJournal'|'captureIntradayPercepts'|'retainIntradayPercept'|'committedLook'> = {},
  sendOutcome:'handed_over'|'not_sent'='handed_over') {
  const directory=mkdtempSync(join(tmpdir(),'visual-native-')), clock=createManualLiveChoiceClock(100);
  const sent:EffectorCommand[]=[];
  const options:PerceptualCycleOptions={...day,instanceDirectory:directory,journalId:'synthetic-visual-journal',
    body:{body_id:B,label:'Synthetic'},clock:clock.sample,monotonic:clock.sample,observationVersion:'V2',affectNetwork:'n2',
    eyes:{clock:C,motion_threshold:{value:.15,source:'synthetic-calibration'}},
    ...(mode===null?{}:{visualGlance:{version:'visual-glance/2',reflex:mode}}),send(c){sent.push(c);return sendOutcome;}};
  let cycle=createPerceptualCycle(options),seq=1;
  t.after(()=>cycle.close());
  const f={get cycle(){return cycle;},clock,sent,directory,
    echo(){const p=cycle.probe();assert.equal(cycle.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:B,session:S,
      seq:seq++,nonce:p.nonce,clocks:{[C]:clock.sample()}}).outcome,'ADMITTED');},
    status(state:'open'|'closed'='open',command?:EffectorCommand){return cycle.receive({iface:'edge-perception/0.4',kind:'sensory_status',
      sense:'camera',body_id:B,session:S,seq:seq++,state,frame_ready:true,action:command?.action??null,nonce:command?.nonce??null,
      why:null,t:clock.sample(),clock:C});},
    act(action:VisualAct,id='visual-act'){return cycle.port.commit({requestId:id,snapshot:cycle.port.capture(),
      action:{kind:'visual',action},selectedOption:'ACT',validateBeforeSend:()=>true});},
    attention(extra:Record<string,unknown>={}){return cycle.receive({iface:'visual-glance/2',kind:'visual_attention',body_id:B,session:S,
      seq:seq++,frame:{source:'synthetic',sourceEpoch:'capture-epoch',sampleSeq:seq,t:clock.sample(),clock:C,width:640,height:480},
      cause:'motion',strength:.8,point:{x:.8,y:.25},selfCaused:false,cameraMotion:false,...extra});},
    result(command=sent.at(-1) as VisualCommand,frameSeq=1,gaze:VisualGaze=command.gaze){
      const crop=visualCrop(640,480,gaze);
      return {iface:'visual-glance/2',kind:'look_result',body_id:B,session:S,seq:seq++,action:command.action,nonce:command.nonce,
        status:command.kind==='set_gaze'?'gaze_set':'seen',why:null,t:clock.sample(),clock:C,gaze,
        frame:command.kind==='set_gaze'?null:{source:'synthetic',sourceEpoch:'capture-epoch',sampleSeq:frameSeq,t:100,clock:C,width:640,height:480},
        crop:command.kind==='set_gaze'?null:crop,
        features:command.kind==='set_gaze'?null:{sourceVersion:'edge-visual-features/1',sourceEpoch:'capture-epoch',sampleSeq:frameSeq,
          values:[.8,0,.2,0,.5,.3,.1,-.5,.5,2*gaze.x-1,2*gaze.y-1,crop.width*crop.height/(640*480)],
          known:[true,false,true,false,true,true,true,true,true,true,true,true]},
        lightReference:null,images:command.kind==='set_gaze'?null:[{type:'image_url',image_url:{url:jpeg()}},{type:'image_url',image_url:{url:jpeg(448,448)}}]};},
    cold(){cycle.close();cycle=createPerceptualCycle(options);return cycle;},
    records(){cycle.close();const journal=PerceptualJournal.open({instanceDirectory:directory,journalId:options.journalId,bodyId:B});
      try{return journal.recover().records;}finally{journal.close();}},
  };f.echo();f.status();return f;
}
test('committed LOOK binds the original native event and current grant through withdrawal and reopen', t => {
  let read!: ReadCommittedLook, grants: readonly LookGrant[] = [], intraday!: IntradayJournal;
  let onLookup: (() => void) | undefined;
  const origins: LookOrigin[] = [];
  const f = fixture(t, 'ORIENT_AND_SEE', {
    intradayScope: () => 'synthetic-consent', captureIntradayPercepts: true,
    retainIntradayPercept: r => r.kind === 'visual_result', bindIntradayJournal: j => { intraday = j; },
    committedLook: { bind: fn => { read = fn; }, grants: origin => {
      origins.push(origin);
      onLookup?.();
      return grants;
    } },
  });
  f.act({action:'LOOK'});
  const wire = f.result(), record = captureVisualEnvelope(wire).record;
  const recordHash = hash(canonical(record));
  const ref = {source_id:'public-camera', event_id:'look-01', version:1, epoch:2};
  const grant = {record_sha256:recordHash, ref, request_id:'public-turn', consent_revision:4, lexical_terms:['房间','77']};
  const expected = {request_id:grant.request_id, body_id:B, session:S, ref, consent_revision:4, seq:record.seq,
    action:record.action, nonce:record.nonce, source:record.frame!.source, source_epoch:record.frame!.sourceEpoch,
    sample_seq:record.frame!.sampleSeq};
  assert.equal(read(ref, expected), null);
  assert.equal(f.cycle.receive(wire).outcome, 'ADMITTED');
  assert.equal(read(ref, expected), null); // A real observation alone supplies no access.
  grants = [grant];
  const first = read(ref, expected);
  assert.ok(first);
  assert.notEqual(first.journal_seq, record.seq);
  assert.equal(first.journal_root, hash(JSON.stringify(['PERCEPTUAL_JOURNAL_V1','synthetic-visual-journal',B])));
  assert.equal(first.look_sha256, hash(canonical(expected) + '\n'));
  assert.equal(first.occurred_at_ms, 100000);
  assert.deepEqual(Object.keys(first).sort(), ['journal_root','journal_seq','lexical_terms','look_sha256','occurred_at_ms','ref']);
  assert.equal(origins.at(-1)?.record_sha256, recordHash);
  assert.equal('images' in origins.at(-1)!, false);
  for (const change of [{body_id:'other'},{session:'other'},{seq:99},{source:'camera'},{action:'other'},
    {nonce:'other'},{source_epoch:'other'},{sample_seq:99},{request_id:'other'},{consent_revision:5},{extra:true}]) {
    assert.equal(read(ref, {...expected,...change}), null);
  }
  for (const change of [{source_id:'other'},{event_id:'other'},{epoch:3},{version:2}]) {
    const other = {...ref,...change};
    assert.equal(read(other, {...expected,ref:other}), null);
  }
  grants = [grant, grant];
  assert.equal(read(ref, expected), null);
  grants = [{...grant,record_sha256:'0'.repeat(64)}];
  assert.equal(read(ref, expected), null);
  grants = [grant];
  const oldRead = read;
  f.cold();
  assert.equal(oldRead(ref,expected), null);
  assert.deepEqual(read(ref,expected), first);
  const percept = intraday.percepts(0, Date.now(), 'percept-' + recordHash);
  assert.equal(percept.length, 1);
  onLookup = () => intraday.withhold(percept[0]!.id, () => true);
  assert.equal(read(ref,expected), null);
  onLookup = undefined;
  assert.equal(read(ref,expected), null);
  f.cold();
  assert.equal(read(ref,expected), null);
  const records = f.records();
  const raw = records.find(row => row.stream === 'events'
    && (row.value as {record?: typeof record}).record?.nonce === record.nonce);
  assert.equal(raw?.sequence, first.journal_seq);
  t.diagnostic(JSON.stringify({kind:'committed-look-cpu', ref, expected, first,
    raw_sequence:raw.sequence, edge_sequence:record.seq, original_sha256:recordHash}));
});

test('an explicitly unsent LOOK cannot establish an owned capture', t => {
  let read!: ReadCommittedLook, grants: LookGrant[] = [];
  const f = fixture(t, 'ORIENT_AND_SEE', {committedLook:{bind:fn=>{read=fn;},grants:()=>grants}}, 'not_sent');
  f.act({action:'LOOK'});
  const wire=f.result(), record=captureVisualEnvelope(wire).record;
  const ref={source_id:'public-camera',event_id:'look-not-sent',version:1,epoch:2};
  grants=[{ref,request_id:'public-turn',consent_revision:4,record_sha256:hash(canonical(record)),lexical_terms:[]}];
  f.cycle.receive(wire);
  const expected={request_id:'public-turn',body_id:B,session:S,ref,consent_revision:4,seq:wire.seq,action:wire.action,
    nonce:wire.nonce,source:wire.frame!.source,source_epoch:wire.frame!.sourceEpoch,sample_seq:wire.frame!.sampleSeq};
  assert.equal(read(ref,expected),null);
});

test('committed LOOK omits an unanchored UTC, rejects staged and ambiguous positions', t => {
  const f = fixture(t);
  f.act({action:'LOOK'});
  const wire = f.result();
  assert.equal(f.cycle.receive(wire).outcome, 'ADMITTED');
  const raw = f.records().find(row => row.stream === 'events'
    && (row.value as {record?: {nonce?:string}}).record?.nonce === wire.nonce)!;
  const original = {...raw.value as Record<string,unknown>, observed:null};
  const directory = mkdtempSync(join(tmpdir(),'null-utc-look-'));
  const journal = PerceptualJournal.create({instanceDirectory:directory,journalId:'null-utc',bodyId:B,indexCommittedLooks:true});
  t.after(()=>journal.close());
  const locator = {body_id:B, session:S, seq:wire.seq};
  journal.transaction(() => {
    journal.stream('cycles').append({synthetic:'other-stream'});
    journal.stream('events').append(original);
    assert.equal(journal.committedLookAt(locator), null);
  });
  const selected = journal.committedLookAt(locator);
  assert.equal(selected?.journal_seq, 2);
  assert.equal(selected.occurred_at_ms, null);
  // Even a committed prior version cannot be offered from inside a later open transaction.
  journal.transaction(() => {
    assert.equal(journal.committedLookAt(locator), null);
    journal.stream('events').append(original);
  });
  assert.equal(journal.committedLookAt(locator), null);
});
test('intraday scene cue comes from an admitted actual visual result with its version and mask',async t=>{
  let journal: import('../src/perceptual-cycle.ts').IntradayJournal | undefined;
  const f=fixture(t,'ORIENT_AND_SEE',{intradayScope:()=>'synthetic-consent',captureIntradayPercepts:true,
    bindIntradayJournal:j=>{journal=j;},retainIntradayPercept:r=>r.kind==='visual_result' && r.session===S});
  f.act({action:'LOOK'}); assert.equal(f.cycle.receive(f.result()).outcome,'ADMITTED');
  const registered=journal!.percepts(0,Date.now());
  assert.equal(registered.length,1); assert.equal(registered[0]!.origin.kind,'visual_result');
  const frame=journal!.cue(f.cycle.port.capture())!.frame!;
  assert(frame.features);
  const {intradaySceneDistance}=await import('../src/intraday-buffer.ts');
  assert.equal(intradaySceneDistance(frame.features,frame.features),0);
  assert.equal(intradaySceneDistance(frame.features,{...frame.features,sourceEpoch:'another-epoch'}),null);
  assert.equal(intradaySceneDistance(frame.features,{...frame.features,values:frame.features.values.map(()=>0),known:frame.features.known.map(()=>false)}),null);
});
function neural(f:ReturnType<typeof fixture>) {
  const shape={hidden:2,projection:1,layers:1 as const,gainMode:'fixed' as const,visualProfile:'V12-frame-v1' as const};
  const layout=liveNetworkN2TensorLayout(shape),bytes=Buffer.alloc(4*layout.reduce((n,r)=>n+r.length,0));
  for(const r of layout)for(let i=0;i<r.length;i++)bytes.writeFloatLE(r.name.endsWith('.tauMs')?60000:
    r.name==='groups.V12.weight'&&i===0?1:r.name==='layers.0.weight_ih'&&i>=4?1:0,4*(r.offset+i));
  const sha=createHash('sha256').update(bytes).digest('hex');
  const w=loadLiveNetworkN2({format:'affect-live-n2',...shape,measurementProfile:'source-sample-v1',weightsSha256:sha,e64Binding:null,
    sourceVersions:{native19:'native',B12:'b',D6:'d',E64:'disabled',V12:'edge-visual-features/1'}},bytes,sha);
  let state=startLiveNetworkN2(w,100000),count=0;
  const binding=bindNativePerceptualAffectContinuous(f.cycle.port,{measurementProfile:'source-sample-v1',visualProfile:'V12-frame-v1',
    consume(input){const events=(input.n2Events??[]).map(e=>'arrivalMs' in e?e:nativeEventForN2(e));
      count+=events.filter(e=>e.groups.V12!==undefined).length;state=readLiveNetworkN2(w,state,input.asOfMs,events).session;},
    capture(at){return state=readLiveNetworkN2(w,state,at,[]).session;}});assert(binding);
  return {get state(){return state;},get count(){return count;}};
}
test('subject LOOK commits one request; one frame changes real neural state and only one main-call snapshot can take its JPEGs',t=>{
  const f=fixture(t),n=neural(f);const d=f.act({action:'LOOK'});assert.equal(d.commands[0]?.kind,'LOOK');
  const result=f.result();assert.equal(f.cycle.receive(result).salient,'visual');assert.equal(n.count,1);
  assert.equal(n.state.mode,'live');assert(n.state.hidden[0]![0]!>0);
  const a=f.cycle.port.capture(),b=f.cycle.port.capture();assert(readNativeVisualSituation(f.cycle.port,a)?.frameAvailable);
  assert.equal(a.text.includes('base64'),false);assert.equal(takeNativeVisualInput(f.cycle.port,a)?.length,3);
  assert.equal(takeNativeVisualInput(f.cycle.port,a),null);assert.equal(takeNativeVisualInput(f.cycle.port,b),null);
  assert.equal(f.cycle.receive(result).outcome,'DUPLICATE');assert.equal(n.count,1);
  assert.equal(f.act({action:'LOOK'},'visual-act').commands[0]?.actionId,d.commands[0]?.actionId);assert.equal(f.sent.length,1);
  const rows=JSON.stringify(f.records());assert.equal(rows.includes('base64'),false);assert.equal(rows.includes(jpeg()),false);
  assert(rows.includes('V12')===false);assert(rows.includes('edge-visual-features/1'));
});
test('new crop of one frame updates current gaze without double-writing the neural measurement',t=>{
  const f=fixture(t),n=neural(f);f.act({action:'LOOK'});assert.equal(f.cycle.receive(f.result()).outcome,'ADMITTED');
  f.clock.advanceTo(101.1);f.act({action:'LOOK',gaze:{x:.7,y:.2,zoom:2}},'recrop');
  const second=f.result();assert.equal(f.cycle.receive(second).outcome,'ADMITTED');assert.equal(n.count,1);assert.equal(n.state.mode,'live');
  assert.deepEqual(readNativeVisualSituation(f.cycle.port,f.cycle.port.capture())?.gaze,{x:.7,y:.2,zoom:2});
  f.cold();f.echo();f.status();const fresh=f.cycle.port.capture();assert.equal(takeNativeVisualInput(f.cycle.port,fresh),null);
  assert.deepEqual(readNativeVisualSituation(f.cycle.port,fresh)?.gaze,{x:.7,y:.2,zoom:2});
});
test('three reflex profiles have distinct actual sends; selected ORIENT_AND_SEE waits for the captured view before ignition',t=>{
  for(const mode of ['REPORT_ONLY','ORIENT_ONLY','ORIENT_AND_SEE'] as const){
    const f=fixture(t,mode),r=f.attention();assert.equal(r.outcome,'ADMITTED');
    assert.equal(r.salient,mode==='ORIENT_AND_SEE'?null:'visual');
    assert.equal(f.sent.at(-1)?.kind,mode==='REPORT_ONLY'?undefined:mode==='ORIENT_ONLY'?'set_gaze':'look');
    if(mode!=='REPORT_ONLY'){assert.deepEqual((f.sent[0] as VisualCommand).event,{session:S,seq:3});
      assert.equal(f.cycle.receive(f.result()).salient,mode==='ORIENT_ONLY'?null:'visual');}
  }
});
test('default-off, closed, sleeping, own-light and camera motion produce no visual reflex',t=>{
  const off=fixture(t,null);assert.equal(off.attention().outcome,'REFUSED');assert.equal(off.sent.length,0);
  assert.equal(readNativeVisualSituation(off.cycle.port,off.cycle.port.capture()),null);
  for(const why of ['closed','sleep','self','camera']){
    const f=fixture(t);if(why==='closed')f.status('closed');
    if(why==='sleep')f.cycle.eyes!.inject({kind:'sleep',value:{bound:true,asleep:true,source:'synthetic-sleep'}});
    assert.equal(f.attention({selfCaused:why==='self',cameraMotion:why==='camera'}).salient,null);assert.equal(f.sent.length,0);
  }
});
test('one model OPEN/CLOSE uses original subject intent and only the actual OPEN receipt starts another opportunity',t=>{
  const f=fixture(t);f.status('closed');assert.equal(f.act({action:'OPEN_EYES'}).commands[0]?.kind,'OPEN_EYES');
  assert.equal(f.cycle.eyes!.read().intent.source,'subject');
  assert.equal(f.status('open',f.sent[0]).salient,'visual');
  f.echo();assert.equal(f.sent.length,1);f.act({action:'CLOSE_EYES'},'close');
  assert.equal(f.cycle.eyes!.read().intent.state,'CLOSED');assert.equal(f.sent[1]?.kind,'close_eyes');
});
test('expired frames and wrong action receipts cannot feed state or a later image call',t=>{
  const f=fixture(t),n=neural(f);f.act({action:'LOOK'});const r=f.result();
  assert.equal(f.cycle.receive({...r,nonce:'f'.repeat(32)}).outcome,'REFUSED');assert.equal(n.count,0);
  f.clock.advanceTo(106);assert.equal(f.cycle.receive(r).outcome,'REFUSED');assert.equal(n.count,0);
  assert.equal(takeNativeVisualInput(f.cycle.port,f.cycle.port.capture()),null);
});
test('COMMIT failure publishes neither same-frame neural observation nor RAM picture',t=>{
  const f=fixture(t),n=neural(f);f.act({action:'LOOK'});const r=f.result();
  const original=DatabaseSync.prototype.exec;
  const mocked=t.mock.method(DatabaseSync.prototype,'exec',function(this:DatabaseSync,sql:string){
    if(sql==='COMMIT')throw new Error('SYNTHETIC_VISUAL_COMMIT_LOSS');return original.call(this,sql);});
  try{assert.notEqual(f.cycle.receive(r).outcome,'ADMITTED');assert.equal(n.count,0);}
  finally{mocked.mock.restore();}
});
test('continuous same-region motion habituates, while a genuinely different region can attract attention',t=>{
  const f=fixture(t,'REPORT_ONLY');assert.equal(f.attention().salient,'visual');
  f.clock.advanceTo(100.2);assert.equal(f.attention().salient,null);
  f.clock.advanceTo(100.3);assert.equal(f.attention({point:{x:.1,y:.9}}).salient,'visual');
});


test('visual metadata does not consume noticed slots or manufacture null observations',t=>{
  const f=fixture(t,'REPORT_ONLY');
  assert.equal(f.cycle.receive({iface:'edge-perception/0.3',kind:'text_arrival',body_id:B,session:S,seq:999,
    device:'chat',item:'synthetic-letter',sender_label:null,t_arrival:100,clock:C,size:'short'}).outcome,'ADMITTED');
  for(let i=0;i<30;i++)f.attention();
  const text=JSON.parse(f.cycle.port.capture().text);
  assert(text.visual);assert(Array.isArray(text.now.noticed));assert(text.now.noticed.every((x:unknown)=>x!==null));
  assert(text.now.noticed.some((x:{what:string})=>x.what==='a message arrived'));
});
test('an unrelated fresh record cannot repeat the preceding eye-open or reflex opportunity',t=>{
  const f=fixture(t);f.status('closed');f.act({action:'OPEN_EYES'});
  assert.equal(f.status('open',f.sent.at(-1)).salient,'visual');
  // A link echo admits fresh transport identity without creating another visual event.
  const probe=f.cycle.probe();const echo={iface:'edge-perception/0.3',kind:'link_echo',body_id:B,session:S,seq:998,
    nonce:probe.nonce,clocks:{[C]:100}};
  assert.equal(f.cycle.receive(echo).salient,null);assert.equal(f.sent.length,1);
});
