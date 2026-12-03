import assert from 'node:assert/strict';
import { createHash, generateKeyPairSync, sign } from 'node:crypto';
import test from 'node:test';
import { processClock } from '../src/passive-time.ts';
import { createRawTextHttpPortWithDiagnostics, createOwnedRawTextHttpPort, createWorkerReceiptedRawTextHttpPort,
  readRawTextRequestObservation, serializeRawTextRequest } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort, RawTextPreparedCandidate, OwnedRawTextPost } from '../src/raw-text-http.ts';

const config:RawTextHttpConfig = { endpoint:'https://127.0.0.1:1/v1/chat/completions', model:'synthetic/model',
  protocol:'openai-chat-completions', maxTokens:64,
  requestRecipe:{ kind:'nemotron-3.5-vllm-text-v1', thinking:'medium', temperature:1, topP:.95 } };
const schema = { type:'json_schema' as const, json_schema:{ name:'synthetic', strict:true as const,
  schema:{ type:'object', properties:{ answer:{ type:'string' } }, required:['answer'], additionalProperties:false } } };
const envelope = JSON.stringify({ choices:[{ index:0, finish_reason:'stop', message:{ role:'assistant', content:'synthetic final' } }] });
const reply = () => new Response(envelope, { headers:{ 'content-type':'application/json' } });
const sha = (s:string) => createHash('sha256').update(s).digest('hex');
const candidate = (extra:Partial<RawTextPreparedCandidate> = {}):RawTextPreparedCandidate => ({ version:1,
  targetKey:'synthetic/exact-target', tokens:[1,2,3,4,5], vocabularySize:100, expiresAtProcessMs:processClock()+10_000, ...extra });
const input = (extra:Partial<Parameters<RawTextPort['generate']>[0]> = {}):Parameters<RawTextPort['generate']>[0] => ({
  requestId:'synthetic-request', messages:[{ role:'user', content:'Final correction: the synthetic circle is blue.' }],
  signal:new AbortController().signal, validateBeforeSend:() => true, ...extra });

test('native raw keeps exact prompt, effective target, original Promise and one post; default body is unchanged', async () => {
  const bodies:string[] = [], selectors:string[] = [];
  const port = createRawTextHttpPortWithDiagnostics(config, { fetch:async (_url, init) => { bodies.push(String(init?.body)); return reply(); } }).port;
  const base = input({ effort:{ maxTokens:16, thinking:'off' }, responseFormat:schema });
  await port.generate(base);
  const mutable = [1,2,3,4,5];
  const raw = port.generate({ ...base, responsePreparation:target => {
    assert(Object.isFrozen(target)); assert(Object.isFrozen(target.messages)); assert(Object.isFrozen(target.messages[0]));
    assert.equal(target.maxTokens, 16); assert.equal(target.requestRecipe?.thinking, 'off');
    assert.equal(target.model, config.model); assert.equal(JSON.stringify(target.responseFormat), JSON.stringify(schema));
    assert.equal(Reflect.set(target.messages[0]!, 'content', 'changed'), false);
    selectors.push(JSON.stringify(target.messages)); return candidate({ tokens:mutable });
  }, validateBeforeSend:() => { mutable[0]=99; return true; } });
  assert(Object.isFrozen(raw)); assert.equal(Object.getPrototypeOf(raw), Promise.prototype);
  assert(readRawTextRequestObservation(port, raw));
  const adopted = raw.then(value => value, () => ''); assert.equal(readRawTextRequestObservation(port, adopted), null);
  assert.equal(await raw, 'synthetic final'); await adopted;
  const [off,on] = bodies.map(value => JSON.parse(value));
  assert.deepEqual(on.vllm_xargs, { response_preparation_version:1, response_preparation_tokens:[1,2,3,4,5],
    response_preparation_target_key:'synthetic/exact-target' });
  delete on.vllm_xargs; assert.equal(JSON.stringify(on), bodies[0]);
  assert.equal(selectors[0], JSON.stringify(off.messages)); assert.equal(bodies.length, 2);
  const seen=readRawTextRequestObservation(port,raw)!; assert.equal(seen.postInvocationCount,1);
  assert.equal(seen.actualBodyUtf8Sha256,sha(bodies[1]!)); assert.equal(seen.actualBodyUtf8,bodies[1]);
  assert.equal(bodies[0],serializeRawTextRequest({ model:config.model,messages:base.messages,maxTokens:16,
    requestRecipe:{ ...config.requestRecipe!,thinking:'off' },responseFormat:schema }));
});

test('selection follows the original body-free owned prepare and precedes its only gate/post', async () => {
  const order:string[]=[]; let resolve!:(post:OwnedRawTextPost)=>void; let body='';
  const port=createOwnedRawTextHttpPort(config,{ generation:new AbortController().signal, prepare:route=>{
    order.push('prepare'); assert.deepEqual(Object.keys(route).sort(),['endpoint','requestId','signal']);
    return new Promise<OwnedRawTextPost>(yes=>{resolve=yes;}); } });
  const raw=port.generate(input({ responsePreparation:()=>{order.push('select');return candidate();},
    validateBeforeSend:()=>{order.push('gate');return true;} }));
  assert.deepEqual(order,['prepare']);
  resolve(call=>{order.push('post');body=call.bodyUtf8;return Promise.resolve(reply());});
  await raw; assert.deepEqual(order,['prepare','select','gate','post']); assert(JSON.parse(body).vllm_xargs);
});

test('expired during owned preparation or during the original gate uses the one intact baseline', async () => {
  for(const phase of ['prepare','gate'] as const){
    let resolve!:(post:OwnedRawTextPost)=>void;let body='',posts=0,gates=0,expires=processClock()+5;
    const port=createOwnedRawTextHttpPort(config,{ generation:new AbortController().signal,
      prepare:()=>new Promise<OwnedRawTextPost>(yes=>{resolve=yes;}) });
    const raw=port.generate(input({ responsePreparation:()=>candidate({expiresAtProcessMs:expires}),
      validateBeforeSend:()=>{gates++;if(phase==='gate')while(processClock()<expires){}return true;} }));
    if(phase==='prepare')while(processClock()<expires){}else expires=processClock()+5;
    resolve(call=>{posts++;body=call.bodyUtf8;return Promise.resolve(reply());}); await raw;
    assert.equal(JSON.parse(body).vllm_xargs,undefined); assert.equal(posts,1);assert.equal(gates,1);
    assert.equal(body,serializeRawTextRequest({model:config.model,messages:input().messages,maxTokens:64,requestRecipe:config.requestRecipe!}));
  }
});

test('metadata overflow does not trim the prompt or reserve another call',async()=>{
  const baseline=serializeRawTextRequest({model:config.model,messages:input().messages,maxTokens:64,requestRecipe:config.requestRecipe!});
  let calls=0,body='',gates=0;
  const port=createRawTextHttpPortWithDiagnostics({...config,maxRequestBytes:Buffer.byteLength(baseline)},
    {fetch:async(_url,init)=>{calls++;body=String(init?.body);return reply();}}).port;
  await port.generate(input({responsePreparation:()=>candidate(),validateBeforeSend:()=>{gates++;return true;}}));
  assert.equal(body,baseline);assert.equal(calls,1);assert.equal(gates,1);
});

test('strict candidates reject getters, async selection, invalid vocabulary and oversized arrays without a post',async()=>{
  let calls=0,touched=0;const port=createRawTextHttpPortWithDiagnostics(config,{fetch:async()=>{calls++;return reply();}}).port;
  const getter=Object.defineProperty({...candidate()},'tokens',{enumerable:true,get(){touched++;throw Error('private');}});
  const bad=[getter,candidate({tokens:[100]}),candidate({tokens:[-1]}),candidate({tokens:[1.5]}),
    candidate({tokens:Array(65).fill(1)}),candidate({tokens:[]}),candidate({expiresAtProcessMs:Infinity}),
    candidate({vocabularySize:0}),new Proxy(candidate(),{})];
  for(const value of bad)await assert.rejects(port.generate(input({responsePreparation:()=>value})),/RAW_TEXT_/u);
  await assert.rejects(port.generate(input({responsePreparation:(async()=>candidate()) as never})),/RAW_TEXT_PREPARATION/u);
  assert.equal(calls,0);assert.equal(touched,0);
});

test('selector cancellation and gate rejection never post or retry',async()=>{
  for(const mode of ['cancel','deny'] as const){
    let posts=0,gates=0,selected=0;const stop=new AbortController();
    const port=createOwnedRawTextHttpPort(config,{generation:new AbortController().signal,
      prepare:async()=>()=>{posts++;return Promise.resolve(reply());}});
    await assert.rejects(port.generate(input({signal:stop.signal,responsePreparation:()=>{selected++;if(mode==='cancel')stop.abort();return candidate();},
      validateBeforeSend:()=>{gates++;return false;}})),/RAW_TEXT_(?:ABORTED|SEND_DENIED)/u);
    assert.equal(posts,0);assert.equal(selected,1);assert.equal(gates,mode==='cancel'?0:1);
  }
});

test('original enrolled worker receipt authenticates the actually selected candidate or expired baseline bytes',async()=>{
  const keys=generateKeyPairSync('ed25519'),spki=keys.publicKey.export({format:'der',type:'spki'}).toString('base64url');
  for(const expired of [false,true]){
    let posts=0,posted='';const expires=processClock()+5;
    const port=createWorkerReceiptedRawTextHttpPort(config,{generation:new AbortController().signal,prepare:async()=>call=>{
      posts++;posted=call.bodyUtf8;
      const h=call.headers,prefix=['galatea-raw-text-worker-completed-v1','POST',call.endpoint,h['x-galatea-worker-key-id'],
        h['x-galatea-request-ref'],h['x-galatea-request-nonce'],sha(call.bodyUtf8),200,sha(envelope)];
      const signature=sign(null,Buffer.from(JSON.stringify(prefix)),keys.privateKey).toString('base64url');
      return Promise.resolve(new Response(envelope,{headers:{'content-type':'application/json','x-galatea-worker-receipt':signature}}));
    }},spki);
    await port.generate(input({responsePreparation:()=>candidate({expiresAtProcessMs:expired?expires:processClock()+10_000}),
      validateBeforeSend:()=>{if(expired)while(processClock()<expires){}return true;}}));
    assert.equal(posts,1);assert.equal(Boolean(JSON.parse(posted).vllm_xargs),!expired);
  }
});
