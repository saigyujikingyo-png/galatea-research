import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { spawnSync } from 'node:child_process';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createPersistentExactCounter } from '../src/cp1-token-counter.ts';
import type { ImageTokenizationOptions } from '../src/cp1-token-counter.ts';
import type { TokenizerConfig } from '../scripts/cognitive-eval.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';

// This suite starts only a local synthetic HTTP responder and the real stdlib child.
// No official assets, model, GPU, external service or tokenizer approximation.
function messages(label = 'synthetic'):readonly RawTextMessage[] {
  const bytes = Buffer.from([255,216,255,226,0,2,255,192,0,11,8,0,1,0,1,1,1,17,0,255,218,0,8,1,1,0,0,63,0,63,255,217]);
  const url = 'data:image/jpeg;base64,' + bytes.toString('base64');
  return [{ role:'system',content:'Synthetic context.' },{ role:'user',content:[{type:'text',text:label},
    {type:'image_url',image_url:{url}},{type:'image_url',image_url:{url}}] }];
}
function config(root:string):TokenizerConfig {
  const pythonPath = process.env.CP1_IMAGE_COUNTER_PYTHON ?? (process.platform === 'win32' ? 'python' : 'python3');
  const version = spawnSync(pythonPath,['-I','-B','-c','import platform; print(platform.python_version())'],
    { encoding:'utf8',timeout:5000,maxBuffer:1024,windowsHide:true });
  assert.equal(version.status,0,'stdlib Python required; set CP1_IMAGE_COUNTER_PYTHON explicitly');
  return { pythonPath,assetRoot:join(root,'assets-must-not-be-read'),runtime:{ python:version.stdout.trim(),tokenizers:'unused',jinja2:'unused',markupsafe:'unused' } };
}
function fixture(t:TestContext) {
  const root = mkdtempSync(join(tmpdir(),'image-counter-'));
  writeFileSync(join(root,'INDEX.json'),JSON.stringify({synthetic:true,modelCalls:0,retained:true})+'\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+root); return root;
}
type ChildEvent = {event:string;pid:number;code?:number|null;signal?:string|null};
function observeChild(t:TestContext, root:string) {
  const path = join(root,'owned-child.ndjson'), preload = join(root,'observe.mjs'); writeFileSync(path,'',{flag:'wx'});
  writeFileSync(preload,`import cp from 'node:child_process'; import {appendFileSync} from 'node:fs'; import {basename} from 'node:path'; import {syncBuiltinESMExports} from 'node:module';
const original=cp.spawn,path=${JSON.stringify(path)};
cp.spawn=function(...args){const child=Reflect.apply(original,this,args); if(args[1]?.some(x=>typeof x==='string'&&basename(x)==='image-token-counter.py')){
 const pid=child.pid;appendFileSync(path,JSON.stringify({event:'spawn',pid})+'\\n');child.once('close',(code,signal)=>appendFileSync(path,JSON.stringify({event:'close',pid,code,signal})+'\\n'));}return child;};syncBuiltinESMExports();`,{flag:'wx'});
  const Original = workerThreads.Worker; let starts = 0;
  class Observed extends Original { constructor(filename:string|URL, options?:WorkerOptions) {
    if (String(filename).endsWith('/image-token-counter.mjs')) starts++;
    super(filename,{...options,execArgv:[...(options?.execArgv ?? []),'--import',pathToFileURL(preload).href]});
  }}
  const replacement = t.mock.method(workerThreads,'Worker',Observed); syncBuiltinESMExports();
  t.after(()=>{replacement.mock.restore();syncBuiltinESMExports();});
  return { starts:()=>starts,events:():ChildEvent[]=>readFileSync(path,'utf8').split('\n').filter(Boolean).map(x=>JSON.parse(x)) };
}
async function server(t:TestContext, mode = 'valid') {
  // A separate event loop is necessary: countMessages deliberately blocks its caller.
  const worker = new workerThreads.Worker(`const {parentPort,workerData}=require('node:worker_threads'); const http=require('node:http'); const crypto=require('node:crypto');
let calls=0,seen=[];const sockets=new Set();
const server=http.createServer((req,res)=>{let raw='';req.setEncoding('utf8');req.on('data',c=>raw+=c);req.on('end',()=>{
 const r=JSON.parse(raw); calls++; seen.push({path:req.url,model:r.model,keys:Object.keys(r).sort(),kwargs:r.chat_template_kwargs,
 generation:r.add_generation_prompt,special:r.add_special_tokens,continueFinal:r.continue_final_message,
 messagesSha256:crypto.createHash('sha256').update(JSON.stringify(r.messages)).digest('hex')});
 if(workerData==='timeout')return;
 if(workerData==='redirect'){res.writeHead(307,{location:'/v1/chat/completions'});return res.end();}
 let value={count:3,max_model_len:16384,tokens:[7,8,9],token_strs:null};
 if(workerData==='varying'){const n=3+r.messages[1].content[0].text.length%11;value={count:n,max_model_len:16384,tokens:Array.from({length:n},(_,i)=>7+i),token_strs:null};}
 if(workerData==='count')value.count=4;if(workerData==='modelLen')value.max_model_len=8192;if(workerData==='ids')value.tokens=[true,8,9];
 if(workerData==='tokenStrings')value.token_strs=['not retained'];
 const text=workerData==='oversize'?' '.repeat(524289):JSON.stringify(value);
 res.writeHead(200,{'content-type':'application/json','content-length':Buffer.byteLength(text)});res.end(text);
 });});server.on('connection',s=>{sockets.add(s);s.on('close',()=>sockets.delete(s));});
parentPort.on('message',x=>{if(x==='snapshot')parentPort.postMessage({snapshot:true,calls,seen});if(x==='close'){for(const s of sockets)s.destroy();server.close(()=>parentPort.close());}});
server.listen(0,'127.0.0.1',()=>parentPort.postMessage({endpoint:'http://127.0.0.1:'+server.address().port+'/tokenize'}));`,
    {eval:true,workerData:mode,resourceLimits:{maxOldGenerationSizeMb:32}});
  const endpoint = await new Promise<string>((resolve,reject)=>{worker.once('message',m=>resolve(m.endpoint));worker.once('error',reject);});
  t.after(async()=>{const exit=new Promise<void>(resolve=>worker.once('exit',()=>resolve()));worker.postMessage('close');await exit;});
  return { endpoint,snapshot:()=>new Promise<{calls:number;seen:Record<string,unknown>[]}>(resolve=>{worker.once('message',resolve);worker.postMessage('snapshot');}) };
}
function options(endpoint:string,timeoutMs=3000):ImageTokenizationOptions { return {endpoint,model:'fixture/model',maxModelLen:16384,timeoutMs}; }
function closed(events:ChildEvent[], success:boolean) {
  assert.equal(events.length,2); assert.equal(events[0]!.event,'spawn'); assert.equal(events[1]!.event,'close');
  assert(events[0]!.pid>0);assert.equal(events[0]!.pid,events[1]!.pid);
  if(success){assert.equal(events[1]!.code,0);assert.equal(events[1]!.signal,null);}
}

test('image option is explicit, captured, bounded and lazy; missing opt-in fails without a child', async t=>{
  const root=fixture(t),cfg=config(root),observed=observeChild(t,root);
  const counter=createPersistentExactCounter(cfg,'off');
  assert.throws(()=>counter.countMessages(messages()),/TOKENIZER_UNAVAILABLE/);await counter.close();
  for(const bad of [null,undefined,{},options('http://example.com/tokenize'),options('http://127.0.0.1:1/v1/chat/completions'),
    {...options('http://127.0.0.1:1/tokenize'),maxModelLen:8192},options('http://127.0.0.1:1/tokenize',15001)])
    assert.throws(()=>createPersistentExactCounter(cfg,'off',{imageTokenization:bad as ImageTokenizationOptions}),/TOKENIZER_CONFIG/);
  const lazy=createPersistentExactCounter(cfg,'off',{imageTokenization:options('http://127.0.0.1:1/tokenize')});await lazy.close();await lazy.close();
  assert.equal(observed.starts(),0);assert.deepEqual(observed.events(),[]);
});

test('real stdlib child counts the exact full prepared messages, same thinking kwargs, cache only repeats, close is witnessed', async t=>{
  const root=fixture(t),cfg=config(root),http=await server(t),observed=observeChild(t,root),image=options(http.endpoint);
  const counter=createPersistentExactCounter(cfg,'medium',{maxMissAttempts:3,imageTokenization:image});
  (image as {model:string}).model='mutated';
  try { assert.equal(counter.countMessages(messages()),3);assert.equal(counter.countMessages(messages()),3);
    assert.equal(counter.countMessages(messages('second')),3);assert.equal(counter.missAttempts(),2);
  } finally {await counter.close();}
  const snapshot=await http.snapshot();assert.equal(snapshot.calls,2);assert.equal(observed.starts(),1);closed(observed.events(),true);
  for(const row of snapshot.seen){assert.equal(row.path,'/tokenize');assert.equal(row.model,'fixture/model');
    assert.deepEqual(row.kwargs,{enable_thinking:true,medium_effort:true});assert.equal(row.generation,true);assert.equal(row.special,false);assert.equal(row.continueFinal,false);
    assert.deepEqual(row.keys,['add_generation_prompt','add_special_tokens','chat_template_kwargs','continue_final_message','messages','model','return_token_strs']);}
  const {createHash}=await import('node:crypto');assert.equal(snapshot.seen[0]!.messagesSha256,createHash('sha256').update(JSON.stringify(messages())).digest('hex'));
  assert.throws(()=>counter.countMessages(messages()),/TOKENIZER_UNAVAILABLE/);assert.equal(observed.starts(),1);
});

test('count, context size, token IDs, token strings, response bound and redirects fail closed with no restart', async t=>{
  for(const mode of ['count','modelLen','ids','tokenStrings','oversize','redirect']) await t.test(mode,async st=>{
    const root=fixture(st),cfg=config(root),http=await server(st,mode),observed=observeChild(st,root);
    const counter=createPersistentExactCounter(cfg,'off',{imageTokenization:options(http.endpoint)});
    try {assert.throws(()=>counter.countMessages(messages()),/TOKENIZER_UNAVAILABLE/);
      assert.throws(()=>counter.countMessages(messages('no retry')),/TOKENIZER_UNAVAILABLE/);
    } finally {await counter.close();}
    assert.equal((await http.snapshot()).calls,1);assert.equal(counter.missAttempts(),1);assert.equal(observed.starts(),1);closed(observed.events(),false);
  });
});

test('timeout stops the owned child within the finite cleanup window and never retries', async t=>{
  const root=fixture(t),cfg=config(root),http=await server(t,'timeout'),observed=observeChild(t,root);
  const counter=createPersistentExactCounter(cfg,'off',{imageTokenization:options(http.endpoint,800)}),started=performance.now();
  assert.throws(()=>counter.countMessages(messages()),/TOKENIZER_UNAVAILABLE/);await counter.close();
  assert(performance.now()-started<5000);assert.equal((await http.snapshot()).calls,1);closed(observed.events(),false);
  assert.throws(()=>counter.countMessages(messages()),/TOKENIZER_UNAVAILABLE/);assert.equal(observed.starts(),1);
});

test('finite image miss cap shares original accounting and refuses the next miss without sending', async t=>{
  const root=fixture(t),cfg=config(root),http=await server(t),observed=observeChild(t,root);
  const counter=createPersistentExactCounter(cfg,'high',{maxMissAttempts:1,imageTokenization:options(http.endpoint)});
  try {assert.equal(counter.countMessages(messages()),3);assert.equal(counter.countMessages(messages()),3);
    assert.throws(()=>counter.countMessages(messages('over cap')),/TOKENIZER_LIMIT/);assert.equal(counter.missAttempts(),2);
    assert.throws(()=>counter.countMessages(messages()),/TOKENIZER_UNAVAILABLE/);
  } finally {await counter.close();}
  const snapshot=await http.snapshot();assert.equal(snapshot.calls,1);assert.deepEqual(snapshot.seen[0]!.kwargs,{enable_thinking:true,medium_effort:false});
  assert.equal(observed.starts(),1);closed(observed.events(),true);
});


test('unlimited image misses cross both former caps, retain 192 FIFO entries and recount evictions through the real child', async t=>{
  const root=fixture(t),cfg=config(root),http=await server(t,'varying'),observed=observeChild(t,root);
  const settings:{maxMissAttempts:number|null;imageTokenization:ImageTokenizationOptions}={maxMissAttempts:null,imageTokenization:options(http.endpoint)};
  const counter=createPersistentExactCounter(cfg,'medium',settings);settings.maxMissAttempts=1;
  const label=(i:number)=>'unlimited-image-'+i;
  const expected=(i:number)=>3+label(i).length%11;
  try {
    for(let i=0;i<1082;i++) assert.equal(counter.countMessages(messages(label(i))),expected(i));
    assert.equal(counter.missAttempts(),1082);
    assert.equal(counter.countMessages(messages(label(890))),expected(890));
    assert.equal(counter.countMessages(messages(label(1081))),expected(1081));
    assert.equal(counter.missAttempts(),1082);
    assert.equal(counter.countMessages(messages(label(0))),expected(0));
    assert.equal(counter.missAttempts(),1083);
    assert.equal(counter.countMessages(messages(label(890))),expected(890));
    assert.equal(counter.missAttempts(),1084);
    assert.equal(counter.countMessages(messages(label(890))),expected(890));
    assert.equal(counter.missAttempts(),1084);
  } finally { await counter.close(); }
  const snapshot=await http.snapshot();assert.equal(snapshot.calls,1084);
  const {createHash}=await import('node:crypto');
  const digest=(i:number)=>createHash('sha256').update(JSON.stringify(messages(label(i)))).digest('hex');
  assert.equal(snapshot.seen[1082]!.messagesSha256,digest(0));
  assert.equal(snapshot.seen[1083]!.messagesSha256,digest(890));
  assert.equal(observed.starts(),1);closed(observed.events(),true);
  assert.throws(()=>counter.countMessages(messages()),/TOKENIZER_UNAVAILABLE/);
  assert.equal(counter.missAttempts(),1084);await counter.close();assert.equal(observed.starts(),1);
});
