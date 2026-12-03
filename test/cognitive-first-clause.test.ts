import assert from 'node:assert/strict';
import { createHash, generateKeyPairSync } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createFirstClauseDecoder, firstClauseProtocol, firstClauseResponseFormat } from '../src/cognitive-first-clause.ts';
import type { FirstClauseFrame } from '../src/cognitive-first-clause.ts';
import { compactDecisionResponseFormat } from '../src/cognitive-compact-decision.ts';
import { createRawTextHttpPort, createRawTextHttpPortWithDiagnostics, createWorkerReceiptedRawTextHttpPort,
  readRawTextRequestObservation, serializeRawTextRequest } from '../src/raw-text-http.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import { PerceptualJournal, PerceptualJournalError } from '../src/perceptual-journal.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, SayCommand } from '../src/edge-percept-contract.ts';
import { readListeningHead } from '../src/first-reply-preparation.ts';
import type { SayContinuation } from '../src/perceptual-cycle-port.ts';

const head = (say = 'First clause.', extra: Record<string, unknown> = {}) => JSON.stringify({ version: 6,
  z: [-4,-4,4,-4,-4,-4,-4], payloads: { SPEAK: { mode: 'SAY', say }, ...extra } });
const start = (raw = head()) => '{"stream_version":1,"head":' + raw;
const tail = (text = ' Second clause.', option = 'SPEAK') => JSON.stringify({ option, text });
const whole = (raw = head(), tails: string[] = [tail()]) => start(raw) + ',"tails":[' + tails.join(',') + ']}';
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
async function until(predicate: () => boolean) { const end = performance.now() + 2000;
  while (!predicate()) { assert(performance.now() < end); await tick(); } }

test('listening preferences and spoken functions are closed model fields, independent of incidental candidates', () => {
  const raw = (z: number[], payloads: object, tails: object[]=[]) => JSON.stringify({stream_version:1,head:{version:6,z,payloads},tails});
  const say = {mode:'SAY',say:'Does that fit?',floor_function:'answer'};
  const ask = raw([0,0,0,3,0,0,0],{SPEAK:{mode:'SAY',say:'Unselected speech.'},ASK:{...say,purpose:'clarify_input'}});
  assert.deepEqual(readListeningHead(ask,false),{stance:'willing',floorFunction:'answer',voice:{text:'Does that fit?',lang:null}});
  assert.equal(readListeningHead(ask.slice(0,ask.indexOf('Does that fit?')),false),null);
  assert.equal(readListeningHead(raw([0,0,0,0,0,0,0],{SPEAK:say}),false),null);
  assert.equal(readListeningHead(raw([0,0,4,0,0,0,0],{SPEAK:{mode:'WRITE',write:'Only writing.'}}),false),null);
  assert.deepEqual(readListeningHead(raw([0,0,0,0,0,0,4],{SPEAK:say}),false),{stance:'silent'});
  const complete = (value: string, enabled: boolean) => {
    const decoder=createFirstClauseDecoder({functionalFloor:enabled,onFrame:()=>{}});decoder.push(value);return decoder.finish(value);
  };
  assert.throws(()=>complete(ask,false));
  assert.throws(()=>complete(ask.replace('"floor_function":"answer"','"floor_function":"thinking","floor_function":"answer"'),true));
  assert.throws(()=>complete(raw([0,0,4,0,0,0,0],{SPEAK:{mode:'BOTH',say:'One',write:'Two',floor_function:'thinking'}}),true));
  assert.throws(()=>complete(raw([0,0,4,0,0,0,0],{SPEAK:say},[{option:'SPEAK',text:' More.',floor_function:'thinking'}]),true));
});

test('complete head and tail emit before their outer envelope and EOF, with exact Unicode fragments', () => {
  const frames: FirstClauseFrame[] = [], decoder = createFirstClauseDecoder({ onFrame: f => frames.push(f) });
  const raw = head('第一句😀。'), prefix = start(raw);
  for (const char of prefix.slice(0,-1)) decoder.push(char);
  assert.equal(frames.length,0); decoder.push(prefix.at(-1)!);
  assert.deepEqual(frames,[{kind:'head',raw}]);
  const continuation = ',"tails":[' + tail(' 后一句。'); decoder.push(continuation);
  assert.equal(frames.length,2); assert.equal(frames[1]?.kind,'tail');
  assert.throws(() => decoder.finish(prefix + continuation));
  decoder.push(']}'); assert.equal(decoder.finish(prefix + continuation + ']}'),raw);
});

test('head validation preserves complete original scores, visual grammar and candidate payload rules', () => {
  for (const raw of [head().replace('[-4,-4,4,-4,-4,-4,-4]','[4]'),head().replace('"version":6','"version":5'),
    head().replace('"say":"First clause."','"say":"x","say":"y"'),head('\ud800'),head().replace('"mode":"SAY"','"mode":"WRITE"')]) {
    const frames: FirstClauseFrame[] = [], d = createFirstClauseDecoder({onFrame:f=>frames.push(f)});
    assert.throws(()=>d.push(start(raw))); assert.equal(frames.length,0);
  }
  const raw = JSON.stringify({version:6,z:[0,0,0,0,4,0,0],payloads:{ACT:{action:'LOOK'}}});
  assert.throws(()=>createFirstClauseDecoder({onFrame(){}}).push(whole(raw,[])));
  const d=createFirstClauseDecoder({visual:true,onFrame(){}}); d.push(whole(raw,[])); assert.equal(d.finish(whole(raw,[])),raw);
});

test('late malformed, duplicated and changed frames cannot undo the already emitted head', () => {
  for(const suffix of [',"head":'+head('Changed.')+',"tails":[]}', ',"tails":['+tail()+','+tail('Changed.')+']}',
    ',"tails":['+tail('x','ACT')+']}', ',"tails":[],"extra":0}', ',"tails":[],}', ',"tails":['+tail()+',]}']) {
    const frames:FirstClauseFrame[]=[];const d=createFirstClauseDecoder({onFrame:f=>frames.push(f)});
    d.push(start());assert.throws(()=>d.push(suffix));assert.equal(frames[0]?.kind,'head');
    assert.throws(()=>d.push(',"tails":[]}'));
  }
});

test('tail selection cannot enlarge per-candidate speech, add a tail to BOTH, or silently normalize text', () => {
  for(const [raw,t] of [[head('x'.repeat(1024)),tail('x')],[head(),tail('\u0000')],
    [head(),tail('\ud800')],[head(),tail(' ')],
    [JSON.stringify({version:6,z:[0,0,4,0,0,0,0],payloads:{SPEAK:{mode:'BOTH',say:'First.',write:'Whole.'}}}),tail()]] as const)
    assert.throws(()=>createFirstClauseDecoder({onFrame(){}}).push(whole(raw,[t])));
  const frames:FirstClauseFrame[]=[];const d=createFirstClauseDecoder({onFrame:f=>frames.push(f)}), wire=whole(head('a'.repeat(1023)),[tail('!')]);
  d.push(wire);assert.equal(d.finish(wire),head('a'.repeat(1023)));assert.equal(frames.length,2);
});

test('reordered complete fields still bind tails to the head; reentry and final substitution are rejected', () => {
  const frames:FirstClauseFrame[]=[];const d=createFirstClauseDecoder({onFrame:f=>frames.push(f)});
  const wire='{"tails":['+tail()+'],"head":'+head()+',"stream_version":1}';
  d.push(wire);assert.deepEqual(frames.map(f=>f.kind),['head','tail']);assert.equal(d.finish(wire),head());
  assert.throws(()=>d.finish(wire+' '));
  let reentrant:ReturnType<typeof createFirstClauseDecoder>;
  reentrant=createFirstClauseDecoder({onFrame(){assert.throws(()=>reentrant.push(' '));}});
  assert.throws(()=>reentrant.push(start()));
});

test('tail-free schema retains exact V6 head and the protocol does not promise action-first', () => {
  for(const visual of [false,true]) {
    const format=firstClauseResponseFormat(visual);
    const branches=format.json_schema.schema.anyOf as readonly {properties:Record<string,unknown>}[];
    const props=branches[0]!.properties;
    assert.deepEqual(props.head,compactDecisionResponseFormat(visual).json_schema.schema);
    assert.match(firstClauseProtocol(visual),/fields in order: stream_version \(1\), head \(the complete decision\), tails \(an array\)/);
    assert.match(firstClauseProtocol(visual),/original policy/);
    assert(!firstClauseProtocol(visual).includes('Return exactly one JSON object'));
  }
});

const http={endpoint:'http://127.0.0.1:1/v1/chat/completions',model:'synthetic',protocol:'openai-chat-completions' as const,maxTokens:128};
const request=():Parameters<RawTextPort['generate']>[0]=>({requestId:'synthetic-stream',messages:[{role:'user',content:'Synthetic.'}],
  signal:new AbortController().signal,validateBeforeSend:()=>true});
const event=(content:string|null,finish:string|null=null)=>'data: '+JSON.stringify({id:'synthetic',object:'chat.completion.chunk',model:'synthetic',
  choices:[{index:0,delta:{content},finish_reason:finish}]})+'\n\n';
function streamFixture(cancel?:()=>Promise<void>, contentLength?:number) {
  let writer!:ReadableStreamDefaultController<Uint8Array>; const bodies:string[]=[];
  const body=new ReadableStream<Uint8Array>({start(c){writer=c;},...(cancel?{cancel}:{})});
  const raw=createRawTextHttpPort(http,{fetch:async(_url,init)=>{bodies.push(String(init?.body));return new Response(body,{headers:{'content-type':'text/event-stream',
    ...(contentLength===undefined?{}:{'content-length':String(contentLength)})}});}});
  return {raw,bodies,write(text:string){writer.enqueue(Buffer.from(text));},bytes(bytes:Uint8Array){writer.enqueue(bytes);},end(){writer.close();}};
}

test('actual native Raw Promise stays pending through complete frames and DONE until EOF',async()=>{
  const f=streamFixture(),frames:FirstClauseFrame[]=[],d=createFirstClauseDecoder({onFrame:x=>frames.push(x)});
  let done=false;const p=f.raw.generate({...request(),stream:{kind:'first-clause-v1',onContent:x=>d.push(x)}});
  assert.equal(Object.getPrototypeOf(p),Promise.prototype);assert(Object.isFrozen(p));void p.then(()=>{done=true;});
  const wire=whole(head('第一句。'));
  const bytes=Buffer.from(event(wire));const index=bytes.indexOf(Buffer.from('第一'))+1;
  f.bytes(bytes.subarray(0,index));f.bytes(bytes.subarray(index));await until(()=>frames.length===2);
  assert.equal(done,false);assert.equal(JSON.parse(f.bodies[0]!).stream,true);
  assert.deepEqual(JSON.parse(f.bodies[0]!).stream_options,{include_usage:true});
  f.write(event(null,'stop')+'data: [DONE]\n\n');await tick();assert.equal(done,false);
  f.end();assert.equal(await p,wire);assert.equal(d.finish(wire),head('第一句。'));
});

test('same 957-byte content survives ordinary and character SSE framing under either legacy JSON cap',async()=>{
  const first='First.',rest=' '+'x'.repeat(799),wire=whole(head(first),[tail(rest)]);
  assert.equal(Buffer.byteLength(first+rest),806);assert.equal(Buffer.byteLength(wire),957);
  const terminal=event(null,'stop')+'data: [DONE]\n\n';
  for(const responseLimit of [65536,131072])for(const chunks of [[wire],[...wire]]) {
    const events=chunks.map(x=>event(x)),transport=events.join('')+terminal;
    if(chunks.length>1)assert.equal(Buffer.byteLength(transport),141831);
    let writer!:ReadableStreamDefaultController<Uint8Array>;let sentBody='';
    const body=new ReadableStream<Uint8Array>({start(c){writer=c;}});
    const handle=createRawTextHttpPortWithDiagnostics({...http,...(responseLimit===65536?{}:{maxResponseBytes:responseLimit})},
      {fetch:async(_url,init)=>{sentBody=String(init?.body);return new Response(body,{headers:{
        'content-type':'text/event-stream','content-length':String(Buffer.byteLength(transport))}});}});
    const frames:FirstClauseFrame[]=[],decoder=createFirstClauseDecoder({onFrame:f=>frames.push(f)});
    let settled=false;const p=handle.port.generate({...request(),stream:{kind:'first-clause-v1',onContent:x=>decoder.push(x)}});
    void p.then(()=>{settled=true;},()=>{settled=true;});
    for(const frame of events)writer.enqueue(Buffer.from(frame));
    await until(()=>frames.length===2||settled);assert.equal(settled,false);assert.equal(frames.length,2);
    assert.deepEqual(frames[1],{kind:'tail',option:'SPEAK',text:rest});
    writer.enqueue(Buffer.from(terminal));writer.close();assert.equal(await p,wire);assert.equal(decoder.finish(wire),head(first));
    const observation=readRawTextRequestObservation(handle.port,p);assert(observation);
    assert.equal(observation.responseBodyBytes,Buffer.byteLength(transport));
    assert.equal(observation.responseBodySha256,createHash('sha256').update(transport).digest('hex'));
    assert.equal(observation.returnedContentUtf8Bytes,957);
    assert.equal(observation.diagnostic?.bytesRead,Math.min(Buffer.byteLength(transport),responseLimit+1));
    assert.equal(observation.diagnostic?.bytesSaturated,Buffer.byteLength(transport)>responseLimit+1);
    assert.equal(JSON.parse(sentBody).max_tokens,128);
  }
});

test('first-clause wire overflow retains physical pending cancellation for declared and single-chunk bodies',async()=>{
  const wireLimit=16384*(6+512)+65536;assert.equal(wireLimit,8552448);
  for(const declared of [false,true]) {
    let release!:()=>void,cancels=0;const pending=new Promise<void>(r=>{release=r;});
    const f=streamFixture(()=>{cancels++;return pending;},declared?wireLimit+1:undefined);
    let failed=false,settled=false,contents=0;
    const p=f.raw.generate({...request(),stream:{kind:'first-clause-v1',onContent(){contents++;},onFailure(){failed=true;}}});
    const rejected=assert.rejects(p,/RAW_TEXT_RESPONSE_TOO_LARGE/);void p.then(()=>{settled=true;},()=>{settled=true;});
    if(!declared)f.bytes(Buffer.alloc(wireLimit+1,32));
    try {
      await until(()=>failed);assert.equal(contents,0);assert.equal(cancels,1);assert.equal(settled,false);
      await assert.rejects(f.raw.generate(request()),/RAW_TEXT_BUSY/);
    } finally {release();}
    await rejected;assert.equal(settled,true);
  }
});

test('the larger SSE wire allowance does not enlarge final content or legacy nonstream response limits',async()=>{
  const f=streamFixture();let contents=0;
  const p=f.raw.generate({...request(),stream:{kind:'first-clause-v1',onContent(){contents++;}}});
  const rejected=assert.rejects(p,/RAW_TEXT_RESPONSE_TOO_LARGE/);f.write(event(' '.repeat(16385)));f.end();await rejected;
  assert.equal(contents,0);
  let cancelled=0;const body=new ReadableStream<Uint8Array>({start(c){c.enqueue(Buffer.alloc(65537,32));},cancel(){cancelled++;}});
  const raw=createRawTextHttpPort(http,{fetch:async()=>new Response(body,{headers:{'content-type':'application/json'}})});
  await assert.rejects(raw.generate(request()),/RAW_TEXT_RESPONSE_TOO_LARGE/);assert.equal(cancelled,1);
});

test('known SSE failure stops continuation before pending cancel, without releasing Raw busy',async()=>{
  let release!:()=>void;const pending=new Promise<void>(r=>{release=r;});const f=streamFixture(()=>pending);
  let failed=false,settled=false;const p=f.raw.generate({...request(),stream:{kind:'first-clause-v1',onContent(){},onFailure(){failed=true;}}});
  const rejected=assert.rejects(p,/RAW_TEXT_RESPONSE_INVALID/);void p.then(()=>{settled=true;},()=>{settled=true;});
  f.write('data: {bad}\n\n');await until(()=>failed);assert.equal(settled,false);
  await assert.rejects(f.raw.generate(request()),/RAW_TEXT_BUSY/);release();await rejected;assert.equal(settled,true);
});

test('missing DONE, length finish, post-stop content and invalid UTF8 stay rejected',async()=>{
  for(const bytes of [Buffer.from(event('x')+event(null,'stop')),Buffer.from(event('x','length')+'data: [DONE]\n\n'),
    Buffer.from(event('x','stop')+event('late')+'data: [DONE]\n\n'),Buffer.from([0xff])]) {
    const f=streamFixture(),p=f.raw.generate({...request(),stream:{kind:'first-clause-v1',onContent(){}}});
    const rejected=assert.rejects(p);f.bytes(bytes);f.end();await rejected;
  }
});

test('default serialization is exact and worker-receipted stream rejects before transport preparation',async()=>{
  assert.equal(serializeRawTextRequest({model:'synthetic',maxTokens:128,messages:request().messages}),
    '{"model":"synthetic","stream":false,"max_tokens":128,"messages":[{"role":"user","content":"Synthetic."}]}');
  let prepares=0;const {publicKey}=generateKeyPairSync('ed25519');
  const raw=createWorkerReceiptedRawTextHttpPort({...http,endpoint:'https://synthetic.invalid/chat'},
    {generation:new AbortController().signal,prepare:async()=>{prepares++;return null;}},publicKey.export({type:'spki',format:'der'}).toString('base64url'));
  await assert.rejects(raw.generate({...request(),stream:{kind:'first-clause-v1',onContent(){}}}),/RAW_TEXT_STREAM_WORKER_UNSUPPORTED/);
  assert.equal(prepares,0);
});

function cycleFixture(t:TestContext,send?:(c:EffectorCommand)=>void) {
  const directory=mkdtempSync(join(tmpdir(),'first-clause-cycle-'));t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const clock=createManualLiveChoiceClock(100),sent:EffectorCommand[]=[];
  const options={instanceDirectory:directory,journalId:'first-clause',body:{body_id:'body',label:'Synthetic'},clock:clock.read,monotonic:clock.read,
    send(c:EffectorCommand){sent.push(c);send?.(c);return 'handed_over' as const;}};
  const owner=createPerceptualCycle(options);t.after(()=>owner.close());let seq=0;
  const connect=(session='session')=>owner.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:'body',session,seq:++seq,
    nonce:owner.probe().nonce,clocks:{edge:100}});
  assert.equal(connect().outcome,'ADMITTED');
  const commit=(firstClause=true,text='First.')=>owner.port.commit({requestId:'parent',snapshot:owner.port.capture(),
    action:{kind:'output',option:'SPEAK',utterance:{mode:'SAY',say:text,lang:'en',prosody:{energy:.2}}},
    ...(firstClause?{firstClause:true as const}:{}),validateBeforeSend:()=>true});
  const played=(c:SayCommand,complete=true)=>owner.receive({iface:EDGE_IFACE,kind:'playback',body_id:'body',session:c.session,
    seq:++seq,action:c.action,nonce:c.nonce,played_units:complete?[...c.text].length:0,total_units:[...c.text].length,
    complete,interrupted_by:complete?null:'stopped',t_start:100,t_end:100,clock:'edge'});
  return {directory,owner,options,sent,connect,commit,played,clock};
}

test('tail waits actual first playback and appends once with parent cuts, voice and original cycle',async t=>{
  const f=cycleFixture(t),root=f.commit(),before=readNativePerceptualCommit(f.owner.port,'parent');assert(root.sayContinuation);
  const c=f.sent[0]!;assert.equal(c.kind,'say');
  let completed=false;const wait=f.owner.port.waitSay!(c.action,new AbortController().signal).then(x=>{completed=true;return x;});
  await tick();assert.equal(completed,false);
  assert.throws(()=>f.owner.port.appendSay!({continuation:root.sayContinuation!,text:' Tail.',validateBeforeSend:()=>true}),/NOT_COMPLETED/);
  assert.equal(f.played(c).outcome,'ADMITTED');assert.equal(await wait,'COMPLETED');
  const input={continuation:root.sayContinuation,text:' Tail.',validateBeforeSend:()=>true};
  const appended=f.owner.port.appendSay!(input);assert.equal(appended.commands.length,2);assert.equal(f.sent.length,2);
  const last=f.sent[1]!;assert.equal(last.kind,'say');assert.equal(last.lang,c.lang);assert.deepEqual(last.prosody,c.prosody);
  assert.deepEqual(readNativePerceptualCommit(f.owner.port,'parent'),before);
  assert.deepEqual(f.owner.port.appendSay!(input),appended);assert.equal(f.sent.length,2);
  assert.throws(()=>f.owner.port.appendSay!({...input,text:' Changed.'}),/CONFLICT/);
  f.owner.close();const journal=PerceptualJournal.open({instanceDirectory:f.directory,journalId:'first-clause',bodyId:'body'});
  const rows=journal.recover().records.filter(r=>r.stream==='cycles').map(r=>r.value as Record<string,unknown>);journal.close();
  assert.equal(rows.length,2);assert.equal(rows[1]!.appendTo,'parent');assert.equal(rows[1]!.cycle,rows[0]!.cycle);
  assert(!Object.hasOwn(rows[1]!,'historyCut'));assert(!Object.hasOwn(rows[1]!,'eventCut'));
});

test('interrupted, cancelled and reconnected playback never authorizes a tail',async t=>{
  for(const kind of ['interrupted','cancelled','reconnected'] as const) await t.test(kind,async st=>{
    const f=cycleFixture(st),root=f.commit(),c=f.sent[0]!;assert.equal(c.kind,'say');assert(root.sayContinuation);
    const signal=new AbortController(),p=f.owner.port.waitSay!(c.action,signal.signal);
    if(kind==='interrupted')f.played(c,false);else if(kind==='cancelled')signal.abort();else f.connect('new-session');
    assert.equal(await p,kind==='interrupted'?'INTERRUPTED':'UNKNOWN');
    assert.throws(()=>f.owner.port.appendSay!({continuation:root.sayContinuation!,text:' No.',validateBeforeSend:()=>true}));
    assert.equal(f.sent.length,1);
  });
});

test('default has no continuation; forged, cold and oversized continuations do not dispatch',async t=>{
  const old=cycleFixture(t);assert.equal(old.commit(false).sayContinuation,undefined);
  const f=cycleFixture(t),root=f.commit(true,'x'.repeat(1024)),c=f.sent[0]!;assert.equal(c.kind,'say');f.played(c);
  assert.throws(()=>f.owner.port.appendSay!({continuation:{} as SayContinuation,text:'x',validateBeforeSend:()=>true}),/CONTINUATION/);
  assert.throws(()=>f.owner.port.appendSay!({continuation:root.sayContinuation!,text:'x',validateBeforeSend:()=>true}),/CONTINUATION/);
  f.owner.close();const cold=createPerceptualCycle(f.options);t.after(()=>cold.close());
  const recovered=cold.port.commit({requestId:'parent',snapshot:cold.port.capture(),action:null,validateBeforeSend:()=>true});
  assert.equal(recovered.sayContinuation,undefined);assert.equal(f.sent.length,1);
  assert.throws(()=>cold.port.appendSay!({continuation:root.sayContinuation!,text:'x',validateBeforeSend:()=>true}),/CONTINUATION/);
});

test('a committed tail restores as original-parent history, never as a recovery send or new choice',t=>{
  const f=cycleFixture(t),root=f.commit(),c=f.sent[0]!;assert.equal(c.kind,'say');f.played(c);
  f.owner.port.appendSay!({continuation:root.sayContinuation!,text:' Tail.',validateBeforeSend:()=>true});
  const last=f.sent[1]!;assert.equal(last.kind,'say');f.played(last);f.owner.close();
  const cold=createPerceptualCycle(f.options);t.after(()=>cold.close());
  const recovered=cold.port.commit({requestId:'parent',snapshot:cold.port.capture(),action:null,validateBeforeSend:()=>true});
  assert.equal(recovered.commands.length,2);assert.equal(recovered.sayContinuation,undefined);assert.equal(f.sent.length,2);
  assert(cold.port.capture().text.includes('Tail.'));
});

test('post-COMMIT unknown fences warm continuation and cold recovery never replays it',t=>{
  const f=cycleFixture(t),root=f.commit(),c=f.sent[0]!;assert.equal(c.kind,'say');f.played(c);
  const original=PerceptualJournal.prototype.transaction;
  const mock=t.mock.method(PerceptualJournal.prototype,'transaction',function<T>(this:PerceptualJournal,apply:()=>T):T {
    original.call(this,apply);throw new PerceptualJournalError('COMMIT_UNKNOWN');
  });
  assert.throws(()=>f.owner.port.appendSay!({continuation:root.sayContinuation!,text:' Committed unknown.',validateBeforeSend:()=>true}),/COMMIT_UNKNOWN/);
  mock.mock.restore();assert.equal(f.sent.length,1);assert.throws(()=>f.owner.port.capture());f.owner.close();
  const cold=createPerceptualCycle(f.options);t.after(()=>cold.close());
  const recovered=cold.port.commit({requestId:'parent',snapshot:cold.port.capture(),action:null,validateBeforeSend:()=>true});
  assert.equal(recovered.commands.length,2);assert.equal(recovered.commands[1]!.state,'UNKNOWN');assert.equal(f.sent.length,1);
});
