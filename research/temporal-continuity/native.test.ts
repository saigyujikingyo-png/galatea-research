import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, mkdirSync, mkdtempSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { EventEmitter } from 'node:events';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import { OrientReturn } from '../attention-cone/orient-return.ts';
import { readRegulator } from '../attention-cone/orient-regulator.ts';
import { NativeLookPort } from '../attention-cone/orient-visual.ts';
import { captureVisualEnvelope, visualCrop } from '../../src/visual-glance-contract.ts';
import type { VisualCommand } from '../../src/visual-glance-contract.ts';
import { openWakingMemory, withWakingMemory } from '../../examples/cp1-waking-memory-profile.ts';
import { createCp1LocalBindings } from '../../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../../src/cp1-local-bindings.ts';
import { DECISION_OPTIONS } from '../../src/cognitive-decision-codec.ts';
import { EDGE_IFACE } from '../../src/edge-percept-contract.ts';
import { createRawTextHttpPortWithDiagnostics } from '../../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../../src/raw-text-http.ts';
import type { FormationEncoderIdentity } from '../../src/memory-formation.ts';
import { cp1BodyFixtureConfig } from '../../test/fixtures/cp1-body-config.ts';
import { AttentionFlow } from './flow.ts';
import { planReturn } from './reinspection.ts';
import { considerDayResumption, PendingEpisodes, pointerFor } from './resume.ts';
import type { ClaimPointer } from './resume.ts';

function reply(content: unknown) {
  const body = {choices:[{index:0, finish_reason:'stop', message:{role:'assistant',content:JSON.stringify(content)}}]};
  return new Response(JSON.stringify(body), {headers:{'content-type':'application/json'}});
}
function syntheticMemory(): NonNullable<Cp1LocalBindingsConfig['perceptualMemory']> {
  const rawConfig: RawTextHttpConfig = {endpoint:'https://formation.synthetic.invalid/v1/chat/completions',
    protocol:'openai-chat-completions', model:'synthetic-formation', maxTokens:4096};
  const transport = createRawTextHttpPortWithDiagnostics(rawConfig, {fetch: async (_url, init) => {
    const request = JSON.parse(JSON.parse(String(init!.body)).messages[1].content);
    const {dialogueId, date, turns} = request.dialogue;
    if (request.pageId !== undefined) return reply({version:1, dialogueId, pageId:request.pageId, relations:[]});
    const quote: string = turns[0].text;
    const value = quote.includes('absent') ? 'absent' : 'present';
    return reply({version:1, dialogueId, items:[{id:0, op:'assert', kind:'inference',
      statement:'The blue lamp might be '+value+'.', validFrom:date, validTo:date, targets:[],
      evidence:[{turn:0,quote}], semantics:{subject:{text:'blue lamp',kind:'description'}, relation:'presence',
        value:{kind:'text',text:value,unit:null}, polarity:value==='absent'?'negative':'positive', modality:'uncertain'}}]});
  }});
  const encoder: FormationEncoderIdentity = {modelId:'intfloat/multilingual-e5-small',
    revision:'614241f622f53c4eeff9890bdc4f31cfecc418b3', workerSha256:'a'.repeat(64), manifestSha256:'b'.repeat(64),
    dimension:384, maxLength:512, queryPrefix:'query: ', passagePrefix:'passage: ', pooling:'ATTENTION_MASK_MEAN', normalization:'L2'};
  const vector = Array.from({length:384}, (_, i) => Number(i===0));
  const calibration = {status:'QUALIFIED' as const, minimumTopScore:.1, minimumGap:0, counts:null};
  return {formation:{rawText:transport.port, rawConfig, encoder, bank:{sourceSha256:'c'.repeat(64),records:[],encoder,embeddings:[]},
    embedding:{async encode() { throw Error('empty synthetic bank'); }}, budget:{contextTokens:16384,countPromptTokens:()=>100},
    validateBeforeSend:()=>true, structuredOutput:'json-schema-v1', semanticMode:'subject-relation-v1'},
    permissions:{transientRawText:true,publish:true,invalidate:false,recall:true}, dayRecall:{authorizeOriginal:()=>false},
    recall:{scope:'native-4',modelId:'synthetic-encoder',limit:4,policy:{version:1,featureSchema:'memory-hybrid-bm25-dense-metadata-v1',
      coefficients:Array(10).fill(0), centers:Array(9).fill(0), scales:Array(9).fill(1),
      calibration:{lexical:calibration,dense:calibration,hybrid:calibration}},
      async encode(input) { assert(input.validateBeforeSend()); return {query:vector,candidates:input.candidates.map(c=>({ref:c.ref,embedding:vector}))}; }}};
}

async function lampClaims(active:ReturnType<typeof createCp1LocalBindings>,body:string,session:string) {
  const open=openWakingMemory(active,{day:'today',choose:()=>null});
  const statements=['The blue lamp might be absent.','The blue lamp might be present.'];
  for(const [index, statement] of statements.entries()) {
    const seq=index+2;
    const content=statement+' Private fixture tail '+seq+'.';
    assert.equal(active.perception.receive({iface:EDGE_IFACE,kind:'observed',sense:'mic',body_id:body,session,seq,
      artifact:{asr:'synthetic-asr'},label_ns:'synthetic',calib:{asr:null},t_start:99,t_end:100,clock:'edge',clock_unc:0,
      valid_until:null,stage:'final',segment:seq,content,confidence:.8,alternatives:[],lang:'en',affect_other:null,events:[],
      track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:.9},retain:'text',self_output:false,raw_ref:null}).outcome,'ADMITTED');
    const formed=await open.formAndApprove({historyIndex:index,requestId:'form-'+seq,date:new Date().toISOString().slice(0,10),
      language:'en',targetSourceRefs:[],signal:new AbortController().signal}, candidate=>{
        const item=candidate.memories[0]!;
        assert.equal(item.eligibility,'ELIGIBLE',item.exclusionReason??undefined);
        assert.equal(item.trace.statement,statement);
        return {itemIds:[item.itemId],invalidations:[]};
      });
    assert.equal(formed.status,'APPLIED');
  }
  const claims=new Map<string,ClaimPointer>();
  const page=openWakingMemory(active,{day:'today',choose:candidates=>{
    for(const item of candidates) claims.set(item.statement,pointerFor(item));
    return null;
  }});
  assert.equal(page.carry.status,'NOT_SELECTED'); assert.equal(claims.size,2);
  const old=claims.get(statements[0]!)!, corrected=claims.get(statements[1]!)!;
  assert.notDeepEqual(old.ref,corrected.ref);
  return {old,corrected,statements};
}

test('CP1 binds A, skips an unavailable B without a call, retains A for ordinary work, then reads only B in the next memory field', async t => {
  const root = mkdtempSync(join(tmpdir(), 'temporal-CP1-')), runDirectory=join(root,'run');
  mkdirSync(runDirectory, {mode:0o700});
  const {body: _body, ...config} = cp1BodyFixtureConfig(root, runDirectory);
  const profile = withWakingMemory({...config, perceptualMemory:syntheticMemory()});
  const sent: RawTextMessage[][] = [];
  const count = t.mock.method(childProcess, 'spawnSync', ((cmd: string, _args: unknown, options: {input:string}) => {
    assert.equal(cmd, profile.tokenizer.pythonPath);
    const req = JSON.parse(options.input);
    assert.equal(createHash('sha256').update(JSON.stringify(req.messages)).digest('hex'), req.messagesSha256);
    const stdout=JSON.stringify({tokens:req.messages.length,messagesSha256:req.messagesSha256});
    return {pid:0,status:0,stderr:'',stdout,signal:null,output:[null,stdout,'']};
  }) as typeof childProcess.spawnSync);
  syncBuiltinESMExports();
  let option: 'RECALL'|'SILENT' = 'RECALL';
  const originalFetch=globalThis.fetch;
  let owner: ReturnType<typeof createCp1LocalBindings> | undefined;
  t.after(async () => {
    try { await owner?.close(); } finally { globalThis.fetch=originalFetch; count.mock.restore(); syncBuiltinESMExports(); }
  });
  globalThis.fetch=async (url, init) => {
    assert.equal(String(url), profile.http.endpoint);
    sent.push(JSON.parse(String(init!.body)).messages);
    return reply({version:5,z:Object.fromEntries(DECISION_OPTIONS.map(current=>[current,current===option?4:-4])),
      payloads:option==='RECALL'?{RECALL:{query:'blue lamp'}}:{}});
  };
  owner=createCp1LocalBindings(profile,{send(){assert.fail('no selected effector');}});
  const active=owner, body=profile.perception.body.body_id, session='two-synthetic-lamp-claims';
  assert.equal(active.perception.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:body,session,seq:1,
    nonce:active.perception.probe().nonce,clocks:{edge:100}}).outcome,'ADMITTED');
  const {old,corrected,statements}=await lampClaims(active,body,session);
  const focus=new AttentionFlow(2);
  for(let i=0;i<5;i++) focus.observe({sequence:i,measuredAt:i*400,receivedAt:i*400,support:[1,0,0]});
  const pending=new PendingEpisodes(), key='lamp-question';
  const oldScene=focus.at(1800).situation;
  assert(pending.mark({key,order:1,at:1800,cues:[1,0],pointer:old},oldScene));
  async function settled() {
    for (let step=0; step<100 && active.host.snapshot().actualPending; step++)
      await new Promise<void>(done=>setImmediate(done));
    assert.equal(active.host.snapshot().actualPending,false);
  }
  // Two approved day items can support different unfinished questions with the same surface cue.
  // An independent new reading identifies which one to resume; issuing the question alone does not call the Host.
  const alternatives=new PendingEpisodes();
  alternatives.mark({key:'lamp-at-the-table',order:1,at:1100,cues:[1],pointer:old},[1,0,0]);
  alternatives.mark({key:'lamp-by-the-door',order:1,at:1400,cues:[1],pointer:corrected},[0,1,0]);
  const inspected=planReturn(alternatives,{id:'reinspect-the-lamp',at:1550,cues:[1],situation:[0,0,1],
    offered:[old,corrected],features:[{id:'table-mark',noMatchPositive:.10,
      positive:[{pointer:old,probability:.98},{pointer:corrected,probability:.02}]}]});
  assert.equal(inspected.kind,'inspect'); assert.equal(sent.length,0);
  const measured=inspected.finish(1800,[old,corrected],{request:inspected.request,feature:inspected.feature,
    measuredAt:1740,receivedAt:1800,positive:true});
  assert(measured.usedReading); assert.deepEqual(measured.pointer,pending.select([1,0],oldScene,1800));
  const first=await considerDayResumption(active,{day:'today',pointer:measured.pointer,requestId:'resume-original'});
  assert.equal(first.carry.status,'BOUND'); assert.deepEqual(first.carry.ref,old.ref);
  assert.equal(first.result?.kind==='SELECTED' && first.result.option,'RECALL');
  await settled();
  assert.equal(sent.length,1);

  focus.observe({sequence:5,measuredAt:1801,receivedAt:1801,support:[0,1,0]});
  const afterChange=focus.at(1810).situation;
  assert(afterChange[0]!>afterChange[1]!);
  assert(pending.mark({key,order:2,at:1810,cues:[1,0],pointer:corrected,replaces:old},afterChange));
  const pick=pending.select([1,0],afterChange,1810);
  const tokenCalls=count.mock.callCount();
  const empty=await considerDayResumption(active,{day:'yesterday',pointer:pick,requestId:'unavailable-replacement'});
  assert.equal(empty.carry.status,'EMPTY'); assert.equal(empty.result,null);
  const unlisted=await considerDayResumption(active,{day:'today',pointer:{...corrected,itemId:9},requestId:'missing-item'});
  assert.equal(unlisted.carry.status,'NOT_SELECTED'); assert.equal(unlisted.result,null);
  assert.equal(sent.length,1); assert.equal(count.mock.callCount(),tokenCalls);

  // Independent control in the same real CP1: a miss above does not release A's grant or forget the previous lookup.
  option='SILENT';
  const ordinary=await active.host.considerCognitive({requestId:'ordinary-still-authorized',selection:active.select()});
  assert.equal(ordinary.kind==='SELECTED' && ordinary.option,'SILENT');
  await settled();

  for (const next of ['RECALL','SILENT'] as const) {
    option=next;
    const again=await considerDayResumption(active,{day:'today',pointer:pick,requestId:'corrected-'+next.toLowerCase()});
    assert.equal(again.carry.status,'BOUND'); assert.deepEqual(again.carry.ref,corrected.ref);
    assert.equal(again.carry.hostUse,'NOT_OBSERVED');
    assert.equal(again.result?.kind==='SELECTED' && again.result.option,next);
    await settled();
  }
  assert(pending.close(key,3,corrected));
  const tokenCallsBeforeClose=count.mock.callCount();
  const closed=await considerDayResumption(active,{
    day:'today',pointer:pending.select([1,0],afterChange,2000),requestId:'finished-activity'
  });
  assert.equal(closed.carry.status,'NOT_SELECTED'); assert.equal(closed.result,null);
  assert.equal(count.mock.callCount(),tokenCallsBeforeClose);

  const contexts=sent.map(messages=>messages.flatMap(message=>{
    if(typeof message.content!=='string') return [];
    try {const data=JSON.parse(message.content);return data.purpose==='bounded-cognitive-cycle-context'?[data]:[];}
    catch {return [];}
  }));
  assert.equal(contexts.length,4);
  assert(contexts.every(context=>context.length===1));
  assert.deepEqual(contexts[0]![0].memory,[]);
  assert.deepEqual(contexts[1]![0].memory.map((item:{text:string})=>item.text),[statements[0]]);
  assert.deepEqual(contexts[2]![0].memory,[]);
  const used=contexts[3]![0].memory;
  assert.deepEqual(used.map((item:{text:string})=>item.text),[statements[1]]);
  assert.deepEqual(used[0].evidence,{form:'model_formed_statement',basis:'inference',channels:['heard'],polarity:'positive',modality:'uncertain'});
  assert(!JSON.stringify(used).includes('Private fixture tail'));
});

test('two later native LOOK frames can switch attention and only the original day source can bring the interrupted task back', async t=>{
  const root=mkdtempSync(join(tmpdir(),'orient-cp1-')), runDirectory=join(root,'run');mkdirSync(runDirectory);
  const {body:_body,...c}=cp1BodyFixtureConfig(root,runDirectory);
  const config=withWakingMemory({...c,perceptualMemory:syntheticMemory(),
    vault:{...c.vault,maxCalls:32},limits:{total:32,hourly:32,daily:32},
    perception:{journalId:c.perception.journalId,body:c.perception.body,
      eyes:{clock:'edge',motion_threshold:{value:.15,source:'synthetic'}},
      visualGlance:{version:'visual-glance/2' as const,reflex:'REPORT_ONLY' as const}},
    situated:{version:'situated-v1' as const,channels:{voice:true,text:false},declared:[]},
    http:{...c.http,imageInputProfile:'nemotron-look-pair-v2' as const},
    tokenizer:{...c.tokenizer,imageTokenization:{endpoint:'https://synthetic.invalid/tokenize',model:c.http.model,maxModelLen:16384,timeoutMs:1000}}});
  class Counter extends EventEmitter {
    memory:Int32Array;
    constructor(options:WorkerOptions){super();this.memory=new Int32Array(options.workerData.control);}
    ref(){return this;} unref(){return this;}
    postMessage(m:{kind:string;id:number}){
      if(m.kind==='close'){queueMicrotask(()=>this.emit('exit',0));return;}
      assert.equal(m.kind,'count');Atomics.store(this.memory,1,100);Atomics.store(this.memory,2,m.id);
      Atomics.store(this.memory,0,1);Atomics.notify(this.memory,0);
    }
  }
  const worker=t.mock.method(workerThreads,'Worker',function(_src:string|URL,options?:WorkerOptions){return new Counter(options!);});
  syncBuiltinESMExports();
  const originalFetch=globalThis.fetch, sent:VisualCommand[]=[], prompts:RawTextMessage[][]=[];
  let active:ReturnType<typeof createCp1LocalBindings>|undefined, option:'ACT'|'RECALL'|'SILENT'='ACT';
  let gaze={x:.5,y:.5,zoom:4};
  t.after(async()=>{try{await active?.close();}finally{globalThis.fetch=originalFetch;worker.mock.restore();syncBuiltinESMExports();}});
  globalThis.fetch=async (url,init)=>{
    assert.equal(String(url),config.http.endpoint);prompts.push(JSON.parse(String(init!.body)).messages);
    const payloads=option==='ACT'?{ACT:{action:'LOOK',gaze}}:option==='RECALL'?{RECALL:{query:'blue lamp'}}:{};
    return reply({version:5,z:Object.fromEntries(DECISION_OPTIONS.map(k=>[k,k===option?4:-4])),payloads});
  };
  let confirmDispatch:((cmd:VisualCommand,at:number)=>boolean)|null=null;
  active=createCp1LocalBindings(config,{send(cmd){
    assert.equal(cmd.kind,'look');assert(confirmDispatch?.(cmd as VisualCommand,performance.now()));
    sent.push(cmd as VisualCommand);return 'handed_over';
  }});
  const owner=active, body=c.perception.body.body_id,session='synthetic-orient-claims';
  const port=new NativeLookPort(body,session,'lamp-epoch');
  const probe=owner.perception.probe(), syncAt=performance.now();
  const edge=(ms:number)=>100+(ms-syncAt)/1000;
  assert.equal(owner.perception.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:body,session,seq:1,
    nonce:probe.nonce,clocks:{edge:100}}).outcome,'ADMITTED');
  const {old,corrected}=await lampClaims(owner,body,session);
  assert.equal(owner.perception.receive({iface:'edge-perception/0.4',kind:'sensory_status',sense:'camera',body_id:body,session,seq:4,
    state:'open',frame_ready:true,action:null,nonce:null,why:null,t:edge(performance.now()),clock:'edge'}).outcome,'ADMITTED');
  const weights=readRegulator(JSON.parse(readFileSync(new URL('../attention-cone/orient-weights.json',import.meta.url),'utf8')));
  const orient=new OrientReturn({episode:'native',beganAt:syncAt,anchor:old,regulator:weights,mode:'fixed',seed:11,cadence:'native-look'});
  const pending=new PendingEpisodes();
  pending.mark({key:'unfinished',order:1,at:syncAt,cues:[1,0],pointer:old},[1,0,0]);
  pending.mark({key:'other',order:1,at:syncAt,cues:[0,1],pointer:corrected},[0,1,0]);
  const wait=(ms:number)=>new Promise<void>(done=>setTimeout(done,ms));
  async function settle(){for(let i=0;i<100&&owner.host.snapshot().actualPending;i++)await new Promise<void>(r=>setImmediate(r));}
  const picture=(w:number,h:number)=>({type:'image_url',image_url:{url:'data:image/jpeg;base64,'+
    Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64')}});
  for(let i=0;i<2;i++){
    if(i>0) await wait(1100);
    const at=performance.now(),look=orient.look({seq:i,t:at,home:{x:0,y:0},sides:[{id:'lamp-view',x:.04,y:.04,salience:1}],state:null});
    assert(look);assert.equal(look.target,'lamp-view');
    gaze={x:(look.point.x+1)/2,y:(look.point.y+1)/2,zoom:4};
    const ticket=port.begin(look,gaze.zoom);confirmDispatch=ticket.confirm;
    const choose=await owner.host.considerCognitive({requestId:'orient-native-look-'+i,selection:owner.select()});
    assert(choose.kind==='SELECTED' && choose.option==='ACT',JSON.stringify(choose));await settle();
    assert.equal(sent.length,i+1);const cmd=sent[i]!;assert.deepEqual(cmd.gaze,gaze);
    await wait(12);const captured=performance.now(),crop=visualCrop(640,480,gaze), sampleSeq=i+1;
    const msg={iface:'visual-glance/2',kind:'look_result',body_id:body,session,seq:5+i,action:cmd.action,nonce:cmd.nonce,
      status:'seen',why:null,t:edge(captured),clock:'edge',gaze,frame:{source:'synthetic',sourceEpoch:'lamp-epoch',
        sampleSeq,t:edge(captured),clock:'edge',width:640,height:480},crop,lightReference:null,
      features:{sourceVersion:'edge-visual-features/1',sourceEpoch:'lamp-epoch',sampleSeq,
        values:[1,0,.2,.3,.5,.4,.4,0,0,2*gaze.x-1,2*gaze.y-1,crop.width*crop.height/(640*480)],
        known:[true,false,true,true,true,true,true,true,true,true,true,true]},images:[picture(384,216),picture(448,448)]};
    assert.equal(owner.perception.receive(msg).outcome,'ADMITTED');
    const record=captureVisualEnvelope(msg).record;
    // This fixture generated the synthetic exposure after observing the actual command.
    // Its clock is shared with the port owner. The probe detects whole-frame luma, never object identity.
    const f=record.frame!;
    const frameKey={source:f.source,epoch:f.sourceEpoch,sampleSeq,clock:f.clock,frameTime:f.t};
    const support={...frameKey,action:cmd.action,nonce:cmd.nonce,target:look.target,crop,value:2*record.features!.values[0]!-1};
    const window={...frameKey,earliestMs:captured,latestMs:captured},received=performance.now();
    assert.equal(ticket.project(record,{...support,sampleSeq:sampleSeq+2},window,received),null);
    assert.equal(ticket.project(record,{...support,crop:{...crop,x:crop.x+1}},window,received),null);
    assert.equal(ticket.project(record,support,{...window,frameTime:f.t-1},received),null);
    if(i===0){
      // Two visits to the same location, distinct native actions and a cached reflex in between.
      const order=new NativeLookPort(body,session,f.sourceEpoch);
      const first=order.begin({...look,id:'first',at:look.at-4},gaze.zoom);
      assert(first.confirm(cmd,look.at-3));
      const second=order.begin({...look,id:'second',at:look.at-2},gaze.zoom);
      const newer={...cmd,action:cmd.action+'-b',nonce:cmd.nonce+'-b'};
      assert(!second.confirm({...newer,event:{session,seq:4}},look.at-1));
      assert(!second.confirm(cmd,look.at-1));
      assert(second.confirm(newer,look.at));
      assert.equal(first.project(record,support,window,received),null);
      assert.equal(second.project(record,support,window,received),null);
      const recB={...record,action:newer.action,nonce:newer.nonce};
      const scoreB={...support,action:newer.action,nonce:newer.nonce};
      assert.equal(second.project(recB,scoreB,{...window,earliestMs:look.at-1},received),null);
      assert.equal(second.project(recB,scoreB,window,received)?.lookId,'second');
      assert.equal(second.project(recB,scoreB,window,received),null);
    }
    const fresh=ticket.project(record,support,window,received);assert(fresh);
    const request=orient.expose(fresh);
    assert.equal(orient.expose(fresh),null);
    if(i===0)assert.equal(request,null);else{assert(request);assert(orient.accept(request,performance.now()));}
  }
  assert.equal(orient.foreground,'lamp-view');
  const input=()=>({completed:'lamp-view',at:performance.now(),pending,cues:[1,0],situation:[1,0,0],offered:[corrected,old]});
  const count=prompts.length;assert.equal(orient.resume({...input(),offered:[corrected]}),null);
  assert.equal(prompts.length,count);const wanted=orient.resume(input());assert.deepEqual(wanted,old);
  option='RECALL';const recalled=await considerDayResumption(owner,{day:'today',pointer:wanted,requestId:'orient-original'});
  assert.equal(recalled.carry.status,'BOUND');assert(recalled.result?.kind==='SELECTED'&&recalled.result.option==='RECALL');await settle();
  assert.equal(orient.foreground,'lamp-view');option='SILENT';
  const next=await owner.host.considerCognitive({requestId:'orient-consumed',selection:owner.host.select({goal:null,adoptedConclusion:null,openQuestion:old.ref,nextStep:null})});
  assert(next.kind==='SELECTED'&&next.option==='SILENT');
  assert.deepEqual(next.observation?.diagnostic?.context?.memoryFeeling?.presentedRefs,[old.ref]);
  assert(orient.commitReturn(input(),wanted!));assert.equal(orient.foreground,null);assert(!orient.commitReturn(input(),wanted!));
});
