import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough, Writable } from 'node:stream';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { checkSpeechPreparationMessage, checkEffectorCommand, EDGE_IFACE, SPEECH_PREPARATION_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, SayCommand, SpeechPreparationMessage } from '../src/edge-percept-contract.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { runPerceptualStdio } from '../src/perceptual-stdio.ts';
import type { PerceptualBindingsFactory } from '../src/perceptual-stdio.ts';

const BODY='preparation-body', SESSION='preparation-session', CLOCK='preparation-clock';
const tick=()=>new Promise<void>(resolve=>setImmediate(resolve));
function directory(t:TestContext) {
  const path=mkdtempSync(join(tmpdir(),'say-preparation-'));t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+path);return path;
}
const scope={iface:SPEECH_PREPARATION_IFACE,body_id:BODY,session:SESSION,parent_action:'parent',parent_nonce:'a'.repeat(32),
  next_action:'future',next_nonce:'b'.repeat(32)};
const packet:SpeechPreparationMessage={...scope,kind:'prepare_say',text:' Tail.',lang:'en',ttl_ms:1000};
function fixture(t:TestContext,options:{enabled?:boolean;send?:PerceptualCycleOptions['sendSpeechPreparation'];
  bindFirstReply?:PerceptualCycleOptions['bindFirstReply']}={}) {
  const path=directory(t),clock=createManualLiveChoiceClock(100),sent:EffectorCommand[]=[],packets:SpeechPreparationMessage[]=[];
  const config:PerceptualCycleOptions={instanceDirectory:path,journalId:'preparation-journal',body:{body_id:BODY,label:'Synthetic'},
    clock:clock.sample,monotonic:clock.sample,send:c=>{sent.push(c);return 'handed_over';},
    ...(options.enabled===false?{}:{speechPreparation:true}),
    ...(options.bindFirstReply && {bindFirstReply:options.bindFirstReply}),
    sendSpeechPreparation:message=>{packets.push(message);return options.send?.(message)??'handed_over';}};
  const owner=createPerceptualCycle(config);t.after(()=>owner.close());let sequence=0;
  const connect=(session=SESSION)=>owner.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:BODY,session,seq:sequence++,
    nonce:owner.probe().nonce,clocks:{[CLOCK]:clock.read()}});
  assert.equal(connect().outcome,'ADMITTED');
  const commit=(id='one')=>{
    const result=owner.port.commit({requestId:id,snapshot:owner.port.capture(),firstClause:true,
      action:{kind:'output',option:'SPEAK',utterance:{mode:'SAY',say:'First.',lang:'en',prosody:{rate:-.3},priority:'urgent'}},validateBeforeSend:()=>true});
    const head=sent.at(-1)!;assert.equal(head.kind,'say');assert(result.sayContinuation);
    return {result,head,continuation:result.sayContinuation};
  };
  const played=(head:SayCommand,complete=true)=>owner.receive({iface:EDGE_IFACE,kind:'playback',body_id:BODY,session:head.session,
    seq:sequence++,action:head.action,nonce:head.nonce,played_units:complete?[...head.text].length:0,total_units:[...head.text].length,
    complete,interrupted_by:complete?null:'stopped',t_start:100,t_end:100,clock:CLOCK});
  return {owner,clock,sent,packets,config,path,connect,commit,played};
}
function files(path:string) {
  return readdirSync(path).sort().map(name=>[name,readFileSync(join(path,name)).toString('hex')]);
}

test('preparation wire keeps original text/voice rules and remains outside the effector action union',()=>{
  const value=checkSpeechPreparationMessage({...packet,text:' 保留\n spaces. ',lang:'zh-CN',prosody:{pitch:1},priority:'urgent'});
  assert.equal(value.kind,'prepare_say');assert.equal(value.text,' 保留\n spaces. ');
  assert.deepEqual(checkSpeechPreparationMessage({...scope,kind:'drop_prepared_say'}),{...scope,kind:'drop_prepared_say'});
  assert.throws(()=>checkEffectorCommand(packet as unknown as EffectorCommand));
  for(const patch of [{key:'invented'},{action:'action'},{ttl_ms:0},{ttl_ms:300001},{ttl_ms:1.5},{next_nonce:'A'.repeat(32)},
    {parent_action:' padded'},{next_action:'a'.repeat(129)},{text:'界'.repeat(342)},{text:'\ud800'},{lang:'EN'},
    {prosody:{}},{prosody:{energy:Infinity}},{priority:'high'}])assert.throws(()=>checkSpeechPreparationMessage({...packet,...patch}));
  assert.throws(()=>checkSpeechPreparationMessage({...scope,kind:'drop_prepared_say',text:'extra'}));
  assert.throws(()=>checkSpeechPreparationMessage({...packet,get text(){throw new Error('GETTER_NOT_ALLOWED');}}),/SHAPE/);
});

test('disabled owner has original port shape and sends no preparation',t=>{
  const f=fixture(t,{enabled:false}),h=f.commit();assert.equal(f.owner.port.prepareSay,undefined);assert.equal(f.owner.port.dropPreparedSay,undefined);
  f.played(h.head);f.owner.port.appendSay!({continuation:h.continuation,text:' Tail.',validateBeforeSend:()=>true});
  assert.equal(f.sent.length,2);assert.equal(f.packets.length,0);
});

test('prepare writes no journal or output and normal completion reuses its exact original future SAY once',t=>{
  const f=fixture(t),h=f.commit(),before=files(f.path),cut=readNativePerceptualCommit(f.owner.port,'one');
  const input={continuation:h.continuation,text:' Tail.',ttlMs:1000,validateBeforeSend:()=>true};
  f.owner.port.prepareSay!(input);const p=f.packets[0]!;assert.equal(p.kind,'prepare_say');
  assert.deepEqual(files(f.path),before);assert.equal(f.sent.length,1);assert.equal(f.owner.port.capture().text.includes('Tail.'),false);
  assert.equal(p.parent_action,h.head.action);assert.equal(p.parent_nonce,h.head.nonce);assert.equal(p.lang,h.head.lang);
  assert.deepEqual(p.prosody,h.head.prosody);assert.equal(p.priority,h.head.priority);
  f.owner.port.prepareSay!({...input,ttlMs:2000});assert.equal(f.packets.length,1);
  assert.throws(()=>f.owner.port.prepareSay!({...input,text:' Changed.'}),/CONFLICT/);
  assert.equal(f.played(h.head).outcome,'ADMITTED');assert.equal(f.packets.length,1,'normal completion is not a drop');
  const result=f.owner.port.appendSay!({continuation:h.continuation,text:' Tail.',validateBeforeSend:()=>true});
  const actual=f.sent[1]!;assert.equal(actual.kind,'say');assert.equal(actual.action,p.next_action);assert.equal(actual.nonce,p.next_nonce);
  assert.equal(actual.text,p.text);assert.equal(actual.lang,p.lang);assert.deepEqual(actual.prosody,p.prosody);assert.equal(actual.priority,p.priority);
  assert.deepEqual(readNativePerceptualCommit(f.owner.port,'one'),cut);
  f.owner.port.dropPreparedSay!(h.continuation);assert.equal(f.packets.length,1,'late drop cannot cancel committed SAY');
  assert.deepEqual(f.owner.port.appendSay!({continuation:h.continuation,text:' Tail.',validateBeforeSend:()=>true}),result);
  assert.equal(f.sent.length,2);
});

test('guard time shortens the preparation lease and fractional milliseconds cannot renew it',async t=>{
  for(const [guardEnd,expectedTtl] of [[100.4,600],[100.4005,599],[100.9995,0]] as const)await t.test(String(guardEnd),st=>{
    const f=fixture(st),h=f.commit();
    const input={continuation:h.continuation,text:' Tail.',ttlMs:1000,
      validateBeforeSend:()=>{f.clock.advanceTo(guardEnd);return true;}};
    f.owner.port.prepareSay!(input);
    if(expectedTtl===0){
      assert.deepEqual(f.packets.map(p=>p.kind),['drop_prepared_say']);
    }else{
      const p=f.packets[0]!;assert.equal(p.kind,'prepare_say');assert.equal(p.ttl_ms,expectedTtl);
      assert.equal(f.packets.length,1);
      f.clock.advanceTo(100.999);f.owner.port.capture();assert.equal(f.packets.length,1);
      f.clock.advanceTo(101);f.owner.port.capture();
      assert.deepEqual(f.packets.map(p=>p.kind),['prepare_say','drop_prepared_say'],'original expiry stays at 101 seconds');
    }
    f.owner.port.prepareSay!({...input,ttlMs:2000});
    assert.equal(f.packets.length,expectedTtl===0?1:2,'discarded candidate cannot restart with a new lease');
  });
});

test('interruption, session change, expiry, foreground replacement and close discard exactly once',async t=>{
  for(const reason of ['interrupt','session','expiry','replace','close'] as const)await t.test(reason,st=>{
    const f=fixture(st),h=f.commit();f.owner.port.prepareSay!({continuation:h.continuation,text:' Tail.',ttlMs:1000,validateBeforeSend:()=>true});
    if(reason==='interrupt')f.played(h.head,false);
    else if(reason==='session')f.connect('new-session');
    else if(reason==='expiry'){f.clock.advanceTo(101);f.owner.port.capture();}
    else if(reason==='replace')f.commit('new-foreground');
    else f.owner.close();
    assert.deepEqual(f.packets.map(p=>p.kind),['prepare_say','drop_prepared_say']);
    const p=f.packets[0]!,drop=f.packets[1]!;assert.equal(drop.next_action,p.next_action);assert.equal(drop.next_nonce,p.next_nonce);
    f.owner.port.dropPreparedSay!(h.continuation);assert.equal(f.packets.length,2);
    if(reason!=='close'){f.owner.port.prepareSay!({continuation:h.continuation,text:' Tail.',ttlMs:2000,validateBeforeSend:()=>true});assert.equal(f.packets.length,2);}
  });
});

test('not-sent and ambiguous preparation are not retried and ordinary append keeps the reserved identity',async t=>{
  for(const failure of ['not_sent','throw'] as const)await t.test(failure,st=>{
    const f=fixture(st,{send:()=>{if(failure==='throw')throw new Error('UNKNOWN_TRANSPORT');return 'not_sent';}}),h=f.commit();
    const input={continuation:h.continuation,text:' Tail.',ttlMs:1000,validateBeforeSend:()=>true};f.owner.port.prepareSay!(input);f.owner.port.prepareSay!(input);
    assert.equal(f.packets.length,1);f.played(h.head);f.owner.port.appendSay!({...input});
    const actual=f.sent[1]!;assert.equal(actual.kind,'say');assert.equal(actual.action,f.packets[0]!.next_action);assert.equal(actual.nonce,f.packets[0]!.next_nonce);
  });
});

test('parent already completed starts no new speculative work; shared text budget is unchanged',t=>{
  const f=fixture(t),h=f.commit();f.played(h.head);
  f.owner.port.prepareSay!({continuation:h.continuation,text:' Tail.',ttlMs:1000,validateBeforeSend:()=>true});assert.equal(f.packets.length,0);
  f.owner.port.appendSay!({continuation:h.continuation,text:' Tail.',validateBeforeSend:()=>true});assert.equal(f.sent.length,2);
  const other=f.commit('long');assert.throws(()=>f.owner.port.prepareSay!({continuation:other.continuation,text:'x'.repeat(1024),
    ttlMs:1000,validateBeforeSend:()=>true}),/CONTINUATION/);assert.equal(f.packets.length,0);
});

test('prepare callback close is ordered prepare then drop; callback cannot reenter original append',t=>{
  let callback:(message:SpeechPreparationMessage)=>void=()=>{};
  const f=fixture(t,{send:p=>{callback(p);return 'handed_over';}}),h=f.commit();
  const observed:string[]=[];callback=p=>{observed.push(p.kind);if(p.kind==='prepare_say'){
    f.played(h.head);assert.throws(()=>f.owner.port.appendSay!({continuation:h.continuation,text:' Tail.',validateBeforeSend:()=>true}),/REENTRANT/);
    f.owner.close();assert.equal(f.packets.length,1,'drop waits until the in-progress prepare callback returned');
  }};
  f.owner.port.prepareSay!({continuation:h.continuation,text:' Tail.',ttlMs:1000,validateBeforeSend:()=>true});
  assert.deepEqual(observed,['prepare_say','drop_prepared_say']);assert.equal(f.sent.length,1);
});

test('a cold owner restores no candidate or live continuation capability',t=>{
  const f=fixture(t),h=f.commit();f.owner.port.prepareSay!({continuation:h.continuation,text:' Tail.',ttlMs:1000,validateBeforeSend:()=>true});
  f.owner.close();const packets:SpeechPreparationMessage[]=[],cold=createPerceptualCycle({...f.config,sendSpeechPreparation:p=>{packets.push(p);return 'handed_over';}});
  t.after(()=>cold.close());assert.equal(packets.length,0);
  assert.throws(()=>cold.port.prepareSay!({continuation:h.continuation,text:' Tail.',ttlMs:1000,validateBeforeSend:()=>true}),/CONTINUATION/);
  assert.equal(packets.length,0);
});

function cp1Config(t:TestContext):Cp1LocalBindingsConfig {
  const path=directory(t),runDirectory=join(path,'run');mkdirSync(runDirectory);
  return {mode:'create',run:null,runDirectory,
    authority:{mode:'create',directory:join(path,'authority'),authorityId:'synthetic-authority',custodyDomain:'synthetic-custody'},
    vault:{vaultId:'synthetic-vault',identity:'synthetic-instance',storageDomain:'synthetic-storage',keys:generateKeySet(),maxCalls:2},
    identity:{tenantId:'synthetic-tenant',subjectId:'synthetic-subject',personaId:'synthetic-persona',relationshipId:'synthetic-relationship'},
    contact:{publicOrigin:'https://synthetic.invalid',routeLease:'synthetic-route',sender:{id:'synthetic-sender',displayName:'Synthetic'},channel:{id:'synthetic-channel',displayName:'Synthetic'}},
    perception:{journalId:'synthetic-journal',body:{body_id:BODY,label:'Synthetic'}},disclosure:'BOUND_ROUTE',
    expectedModel:{repository:STUDENT_TARGET.repo,revision:STUDENT_TARGET.revision},
    http:{endpoint:'https://synthetic.invalid/v1/chat/completions',protocol:'openai-chat-completions',model:'synthetic-uncontacted',maxRequestBytes:32768,maxTokens:256,
      requestRecipe:{kind:'nemotron-3.5-vllm-text-v1',thinking:'off',temperature:.6,topP:.95}},
    tokenizer:{pythonPath:join(path,'MUST_NOT_EXECUTE'),assetRoot:join(path,'MUST_NOT_READ'),runtime:{python:'synthetic',tokenizers:'synthetic',jinja2:'synthetic',markupsafe:'synthetic'}},
    memory:{minimumAvailableBytes:1024,maxSampleAgeMs:1000},limits:{total:2,hourly:2,daily:2},timeoutMs:5000,maxInputTokens:8192,
    decision:{parameters:MODEL_ONLY_DECISION_POLICY,seed:1,initiative:false,modulation:{explorationTemperature:.5,proactiveThreshold:.5,restBias:.5,verbosity:.1,riskAversion:.5}}};
}

test('CP1 preparation requires explicit first-clause and its transport before creating authority',t=>{
  const base=cp1Config(t),send=()=> 'not_sent' as const;
  for(const decisionWire of [undefined,'compact-v6'] as const){
    const config={...base,speechPreparation:true as const,...(decisionWire===undefined?{}:{decisionWire})};
    assert.throws(()=>createCp1LocalBindings(config,{send,sendSpeechPreparation:send}),/REQUIRES_STREAM_PORT/);
  }
  assert.throws(()=>createCp1LocalBindings({...base,decisionWire:'first-clause-v1',speechPreparation:true},{send}),/REQUIRES_STREAM_PORT/);
  assert.throws(()=>createCp1LocalBindings({...base,get speechPreparation():true{throw new Error('GETTER');}},{send}),/SPEECH_PREPARATION_CONFIG/);
  assert.equal(existsSync(base.authority.directory),false);
});

test('CP1 opt-in is connected to the real owner and stdio uses the original nonblocking envelope',async t=>{
  const input=new PassThrough(),chunks:string[]=[];let hold=false;
  const captured:{ports:Parameters<PerceptualBindingsFactory>[0]|null;held:(()=>void)|null}={ports:null,held:null};
  const output=new Writable({write(chunk,_encoding,callback){chunks.push(chunk.toString());if(hold)captured.held=callback;else callback();}});
  const config=cp1Config(t);
  const done=runPerceptualStdio({input,output,createBindings(ports){captured.ports=ports;
    const bindings=createCp1LocalBindings({...config,decisionWire:'first-clause-v1',speechPreparation:true},ports);
    assert.equal(typeof bindings.perception.port.prepareSay,'function');
    const log=readdirSync(config.runDirectory).find(name=>name.startsWith('cp1-observations-'));assert(log);
    const start=JSON.parse(readFileSync(join(config.runDirectory,log),'utf8').trim().split('\n')[0]!);
    assert.equal(start.speechPreparation,'speech-preparation/1');return bindings;}});
  await tick();assert(captured.ports);const send=captured.ports.sendSpeechPreparation;assert(send);
  assert.equal(send(packet),'handed_over');assert.deepEqual(JSON.parse(chunks.at(-1)!),{type:'command',command:packet});
  hold=true;output.write('synthetic blocked bytes');assert.equal(send(packet),'not_sent');assert(captured.held);captured.held();hold=false;
  input.end();assert.equal((await done).reason,'EOF');assert.equal(send(packet),'not_sent');
});


test('default CP1 START has no preparation field and the native port stays absent',t=>{
  const config=cp1Config(t),bindings=createCp1LocalBindings(config,{send:()=> 'not_sent'});t.after(()=>bindings.close());
  const log=readdirSync(config.runDirectory).find(name=>name.startsWith('cp1-observations-'));assert(log);
  const start=JSON.parse(readFileSync(join(config.runDirectory,log),'utf8').trim().split('\n')[0]!);
  assert.equal(Object.hasOwn(start,'speechPreparation'),false);assert.equal(Object.hasOwn(start,'firstReplyPreparation'),false);assert.equal(bindings.perception.port.prepareSay,undefined);
});

test('a prepared first reply binds the original first SAY once and leaves final authorization with the foreground', async t => {
  for (const mode of ['match', 'changed-guard', 'hint-failed'] as const) await t.test(mode, st => {
    const order: string[] = [];
    let allowed = true;
    const bound: SayCommand[] = [];
    const f = fixture(st, {
      bindFirstReply(id, command) {
        assert.equal(id, 'heard-once');
        bound.push(command);
        order.push('bind');
        if (mode === 'changed-guard') allowed = false;
        if (mode === 'hint-failed') throw new Error('synthetic-unavailable');
      },
    });
    const request = { requestId: 'heard-once', snapshot: f.owner.port.capture(), firstClause: true as const,
      action: { kind: 'output' as const, option: 'SPEAK' as const,
        utterance: { mode: 'SAY' as const, say: '我听到了。', lang: 'zh' } },
      validateBeforeSend() { order.push('guard'); return allowed; } };
    const row = f.owner.port.commit(request);
    assert.equal(bound.length, 1);
    assert.equal(bound[0]!.action, row.commands[0]!.actionId);
    assert.deepEqual(order, ['bind', 'guard']);
    if (mode === 'changed-guard') {
      assert.equal(row.commands[0]!.state, 'NOT_SENT');
      assert.equal(f.sent.length, 0);
    } else {
      assert.deepEqual(f.sent, bound);
      assert.equal(row.commands[0]!.state, 'HANDED_OVER');
    }
    assert.deepEqual(f.owner.port.commit(request), row);
    assert.deepEqual(order, ['bind', 'guard']);
  });
});

test('private, written and ordinary non-streamed selections do not bind a prepared first reply', t => {
  const bindings: string[] = [];
  const f = fixture(t, { bindFirstReply: id => { bindings.push(id); } });
  f.owner.port.commit({requestId: 'quiet', snapshot: f.owner.port.capture(), action: null, validateBeforeSend: () => true});
  f.owner.port.commit({requestId: 'write', snapshot: f.owner.port.capture(), action: {kind: 'output', option: 'SPEAK',
    utterance: {mode: 'WRITE', write: '书面回复。'}}, validateBeforeSend: () => true});
  f.owner.port.commit({requestId: 'ordinary', snapshot: f.owner.port.capture(), action: {kind: 'output', option: 'SPEAK',
    utterance: {mode: 'SAY', say: '普通语音。'}}, validateBeforeSend: () => true});
  assert.deepEqual(f.sent.map(c => c.kind), ['write', 'say']);
  assert.deepEqual(bindings, []);
});

test('CP1 first-reply opt-in requires its own port and emits ordered, disposable stdio messages', async t => {
  const config = cp1Config(t);
  assert(config.http.maxTokens !== undefined && config.http.requestRecipe !== undefined);
  const auditoryPreparation = { endpoint: config.http.endpoint, model: config.http.model,
    maxTokens: config.http.maxTokens, requestRecipe: config.http.requestRecipe,
    targetKey: 'synthetic-service', vocabularySize: 1000, visual: false, maxDraftTokens: 32,
    budgetMs: 200, computePrice: 0, firstReply: true as const,
    branches: [{intent:'greeting',anticipatedInput:'你好',firstReply:'auditory-only' as const,estimatedSavedMs:50,estimatedPreparationMs:1},
      {intent:'look',anticipatedInput:'这是什么',estimatedSavedMs:50,estimatedPreparationMs:1}],
    examples:[{intent:'greeting',text:'你好'},{intent:'look',text:'这是什么'}] };
  const assembled = {...config, decisionWire:'first-clause-v1' as const, auditoryPreparation};
  assert.throws(() => createCp1LocalBindings(assembled, {send: () => 'not_sent'}), /FIRST_REPLY_PREPARATION_PORT/);
  assert.equal(existsSync(config.authority.directory), false);
  const input = new PassThrough();
  const chunks: string[] = [];
  let hold = false;
  const capture: { ports?: Parameters<PerceptualBindingsFactory>[0]; drained?: () => void } = {};
  const output = new Writable({write(chunk, _encoding, callback) {
    chunks.push(chunk.toString());
    if (hold) capture.drained = callback; else callback();
  }});
  const done = runPerceptualStdio({input, output, createBindings(ports) {
    capture.ports = ports;
    const bindings = createCp1LocalBindings(assembled, ports);
    assert.equal(bindings.auditoryPreparation?.firstReply, true);
    const log = readdirSync(config.runDirectory).find(name => name.startsWith('cp1-observations-'));
    assert(log);
    const start = JSON.parse(readFileSync(join(config.runDirectory, log), 'utf8').trim().split('\n')[0]!);
    assert.equal(start.firstReplyPreparation, 'first-reply-preparation/1');
    return bindings;
  }});
  await tick();
  const send = capture.ports?.sendFirstReply;
  assert(send);
  const scope = {iface:'first-reply-preparation/1' as const, body_id:BODY, session:SESSION, job_id:1,
    speech_on:2, t_observed:3, proposal:'f'.repeat(32)};
  const prepare = {...scope,kind:'prepare_first_reply' as const,text:'你好。',lang:'zh'};
  const bind = {...scope,kind:'bind_first_reply' as const,action:'original-first-say',nonce:'a'.repeat(32)};
  assert.equal(send(prepare), 'handed_over');
  assert.equal(send(bind), 'handed_over');
  assert.deepEqual(chunks.slice(-2).map(line => JSON.parse(line)),
    [{type:'command',command:prepare},{type:'command',command:bind}]);
  hold = true;
  output.write('synthetic blocked bytes');
  assert.equal(send({...scope,kind:'drop_first_reply'}), 'not_sent');
  assert(capture.drained); capture.drained(); hold = false;
  input.end(); assert.equal((await done).reason, 'EOF');
  assert.equal(send(prepare), 'not_sent');
});
