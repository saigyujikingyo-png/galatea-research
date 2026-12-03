import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync,readFileSync,readdirSync,writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { canonical,hash } from '../src/wf1-json.ts';
import { createArtifactBroker } from '../src/wf1-storage.ts';
import { FORMAL_TEACHER_PROFILE_DIGEST,formalTeacherRoute,prepareFormalTeacherRequest } from '../src/formal-teacher-routes.ts';
import { FormalTeacherTransport,readFormalGenerationSource,withFormalGenerationSource } from '../src/formal-teacher-transport.ts';
import { inspectFormalCandidate,retainFormalCandidate } from '../src/formal-candidate-intake.ts';
import type { FormalTeacherHost,FormalTeacherResult,FormalGenerationSource } from '../src/formal-teacher-transport.ts';
import type { FormalCandidateReceipt,FormalCandidateEnvelope } from '../src/formal-candidate-intake.ts';
import type { FormalTeacherOperation,FormalTeacherRole } from '../src/formal-teacher-routes.ts';
import type { ArtifactPort } from '../src/wf1-storage.ts';
import type { ArtifactRef } from '../src/wf1-types.ts';

const answer={answer:'SYNTHETIC invented final'};
const schema={type:'object',properties:{answer:{type:'string',minLength:1,maxLength:64}},required:['answer'],additionalProperties:false};
const batch={batchId:'synthetic.batch',contractDigest:hash('SYNTHETIC frozen contract')};
const facts={status:'INCOMING_UNVERIFIED',durableOnce:'NOT_BOUND',formalQA:'NOT_EVALUATED',truth:'UNKNOWN',trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'};
const credentials={deepseek:{accountRef:'synthetic.account',key:'SYNTHETIC-NOT-A-REAL-CREDENTIAL'},minimax:{accountRef:'synthetic.account',key:'SYNTHETIC-NOT-A-REAL-CREDENTIAL'},qwen:{accountRef:'synthetic.account',key:'SYNTHETIC-NOT-A-REAL-CREDENTIAL'},together_ai:{accountRef:'synthetic.account',key:'SYNTHETIC-NOT-A-REAL-CREDENTIAL'}};
function request(role:FormalTeacherRole='main',operation:FormalTeacherOperation='generate'){return prepareFormalTeacherRequest({role,operation,accountRef:'synthetic.account',system:'SYNTHETIC test only',payload:{question:'SYNTHETIC question'},schemaName:'synthetic_answer',schema});}
function envelope(role:FormalTeacherRole='main'):any{return {model:formalTeacherRoute(role).model,choices:[{index:0,finish_reason:'stop',message:{role:'assistant',content:' \n'+canonical(answer)+'\t',reasoning_content:'SYNTHETIC reasoning is never a candidate'}}],usage:{prompt_tokens:10,completion_tokens:10,total_tokens:20}};}
function response(body:unknown=envelope()){return new Response(canonical(body),{headers:{'content-type':'application/json'}});}
function storage(){const root=mkdtempSync(join(tmpdir(),'formal-candidate-synthetic-')),port=createArtifactBroker(root,'synthetic.campaign',Buffer.alloc(32,19)).train;return {root,port};}
function host(artifacts:ArtifactPort,overrides:Partial<FormalTeacherHost>={}):FormalTeacherHost{return {artifacts,signal:new AbortController().signal,decodeFinal:()=>true,authorizeSend:send=>send(),registerNativeCompletion:()=>{},...overrides};}
async function generation(role:FormalTeacherRole='main',assertCurrent=()=>{}){
 const original=storage();let sends=0;const provider=new FormalTeacherTransport(credentials,{fetch:async()=>{sends++;return response(envelope(role));}});
 const req=request(role),result=await provider.submit(req,host(original.port));assert.equal(result.outcome,'VALIDATED');
 const source=provider.openGenerationSource(result,assertCurrent);return {provider,req,result,source,original,sends:()=>sends};
}
function retained(g:Awaited<ReturnType<typeof generation>>){const output=storage(),receipt=retainFormalCandidate(g.source,batch,output.port);return {output,receipt};}
function tamper(root:string,ref:ArtifactRef){const path=join(root,ref.partition+'-'+ref.id+'.bin'),bytes=readFileSync(path);bytes[bytes.length-1]=bytes[bytes.length-1]!^1;writeFileSync(path,bytes);}
function rewrite(output:ArtifactPort,r:FormalCandidateReceipt,change:(e:FormalCandidateEnvelope)=>void){
 const e=JSON.parse(output.read(r.artifact).toString()) as FormalCandidateEnvelope;change(e);const raw=canonical(e);
 return {...r,artifact:output.put('formal-candidate-incoming',raw),bytes:Buffer.byteLength(raw),digest:hash(raw),sourceDigest:e.sourceDigest,transportLane:e.source.transportLane};
}
const tick=()=>new Promise<void>(resolve=>setImmediate(resolve));

test('public generation opener must bind the actual settled transport result, not its JSON copy',async()=>{
 const g=await generation();assert.equal(g.provider.nativeOperationSettled,true);assert.equal(typeof g.provider.openGenerationSource,'function');
 for(const fake of [{...g.result},JSON.parse(JSON.stringify(g.result)),{},null,new Proxy(g.result,{})])assert.throws(()=>g.provider.openGenerationSource(fake as FormalTeacherResult,()=>{}),/FCI_RESULT_IDENTITY/);
 const other=new FormalTeacherTransport(credentials,{fetch:async()=>{assert.fail('no replay');}});assert.throws(()=>other.openGenerationSource(g.result,()=>{}),/FCI_RESULT_IDENTITY/);
 for(const fake of [{...g.source},JSON.parse(JSON.stringify(g.source)),g.result,{},new Proxy(g.source,{})]){
  assert.throws(()=>readFormalGenerationSource(fake as FormalGenerationSource),/FCI_SOURCE_IDENTITY/);
  assert.throws(()=>retainFormalCandidate(fake as FormalGenerationSource,batch,storage().port),/FCI_SOURCE_IDENTITY/);
 }
 g.source.close();assert.throws(()=>readFormalGenerationSource(g.source),/FCI_SOURCE_CLOSED/);assert.equal(g.sends(),1);
});

for(const role of ['main','emotion','chinese','style'] as const)test(role+' retains only final bytes with frozen protocol provenance and every quarantine boundary',async()=>{
 const g=await generation(role),{output,receipt}=retained(g),view=inspectFormalCandidate(receipt,batch,output.port,()=>{}),s=view.envelope.source;
 assert.equal(view.authentication,'RECORDED_CLAIMS_ONLY');assert.equal(receipt.transportLane,'SYNTHETIC_FIXTURE');
 for(const [key,value]of Object.entries(facts)){assert.equal((receipt as any)[key],value);assert.equal((view.envelope as any)[key],value);}
 assert.equal(s.request.digest,hash(canonical(g.req)));assert.equal(s.request.profileDigest,FORMAL_TEACHER_PROFILE_DIGEST);assert.equal(s.request.schemaDigest,g.req.schemaDigest);assert.equal(s.request.bodyDigest,g.req.bodyDigest);assert.equal(s.request.payloadDigest,g.req.payloadDigest);
 assert.equal(s.modelFamily,formalTeacherRoute(role).modelFamily);assert.equal(s.role,role);assert.equal(s.provider,formalTeacherRoute(role).provider);assert.equal(s.requestedModel,s.returnedModel);
 assert.equal(canonical(s.final.artifact),canonical(g.result.finalRef));assert.equal(s.final.valueDigest,hash(canonical(answer)));
 assert.equal(view.envelope.finalText,envelope(role).choices[0].message.content);assert.equal(hash(view.envelope.finalText),s.final.digest);
 assert.equal(receipt.digest,hash(output.port.read(receipt.artifact)));assert.notEqual(receipt.artifact.id,g.result.finalRef!.id);
 assert.equal(readdirSync(output.root).length,1);assert.equal(readdirSync(g.original.root).length,3);
 assert.ok(!canonical(view).includes('SYNTHETIC reasoning'));assert.ok(!canonical(view).includes('reasoningRef'));assert.ok(!canonical(view).includes('rawRef'));assert.ok(!canonical(view).includes('SYNTHETIC question'));
 assert.throws(()=>{(receipt as any).status='ACCEPTED';});assert.throws(()=>{(view.envelope.source as any).transportLane='NATIVE_FETCH';});
 assert.throws(()=>g.provider.openGenerationSource(view as any,()=>{}),/FCI_RESULT_IDENTITY/);assert.equal(g.sends(),1);
});

test('public result changes cannot relabel injected transport, replace final text or rewrite provenance',async()=>{
 const g=await generation(),expected=canonical(readFormalGenerationSource(g.source));
 g.result.transportLane='NATIVE_FETCH';g.result.requestedModel='forged';g.result.returnedModel='forged';g.result.value={answer:'forged'};g.result.finalRef=g.result.reasoningRef;
 const source=g.provider.openGenerationSource(g.result,()=>{});assert.equal(canonical(readFormalGenerationSource(source)),expected);
 const output=storage(),receipt=retainFormalCandidate(source,batch,output.port);assert.equal(receipt.transportLane,'SYNTHETIC_FIXTURE');assert.equal(inspectFormalCandidate(receipt,batch,output.port,()=>{}).envelope.source.modelFamily,'deepseek');assert.equal(g.sends(),1);
});

test('an unstable dependency getter cannot label the actual injected fetch as native',async()=>{
 let reads=0,sends=0;const fetcher:typeof fetch=async()=>{sends++;return response();};
 const provider=new FormalTeacherTransport(credentials,{get fetch(){return ++reads===1?fetcher:undefined;}} as {fetch:typeof fetch});
 const result=await provider.submit(request(),host(storage().port));assert.equal(result.outcome,'VALIDATED');assert.equal(result.transportLane,'SYNTHETIC_FIXTURE');
 assert.equal(readFormalGenerationSource(provider.openGenerationSource(result,()=>{})).binding.transportLane,'SYNTHETIC_FIXTURE');assert.equal(reads,1);assert.equal(sends,1);
});

test('in-flight caller request, host methods and decoder-retained values cannot replace the captured source',async()=>{
 const original=storage(),replacement=storage();let finish!:(response:Response)=>void,kept:any;const originalPort={put:original.port.put,read:original.port.read};
 const h=host(originalPort,{decodeFinal:value=>{kept=value;queueMicrotask(()=>{kept.answer='mutated by decoder after validation';});return true;}});
 const provider=new FormalTeacherTransport(credentials,{fetch:()=>new Promise<Response>(resolve=>{finish=resolve;})});
 const input=JSON.parse(canonical(request())),before=canonical(input),pending=provider.submit(input,h);
 input.input.role='emotion';input.body='forged';h.artifacts=replacement.port;h.decodeFinal=()=>{throw Error('replacement decoder');};originalPort.read=()=>{throw Error('replacement read');};originalPort.put=()=>{throw Error('replacement put');};
 finish(response());const result=await pending;assert.equal(result.outcome,'VALIDATED');assert.equal(canonical(result.value),canonical(answer));
 const snapshot=readFormalGenerationSource(provider.openGenerationSource(result,()=>{}));assert.equal(snapshot.binding.request.digest,hash(before));assert.equal(snapshot.binding.role,'main');assert.equal(snapshot.binding.final.valueDigest,hash(canonical(answer)));assert.equal(readdirSync(replacement.root).length,0);
});

test('a retained mutable artifact reference cannot change provenance during native cleanup',async()=>{
 const original=storage();let kept:ArtifactRef|undefined;
 const port:ArtifactPort={put(kind,bytes){const ref=original.port.put(kind,bytes);if(kind==='native-final'){kept=ref;queueMicrotask(()=>{ref.kind='native-reasoning';ref.digest='0'.repeat(64);});}return ref;},read:original.port.read};
 const provider=new FormalTeacherTransport(credentials,{fetch:async()=>response()}),result=await provider.submit(request(),host(port));
 assert.equal(kept!.kind,'native-reasoning');assert.equal(result.outcome,'VALIDATED');const snapshot=readFormalGenerationSource(provider.openGenerationSource(result,()=>{}));assert.equal(snapshot.binding.final.artifact.kind,'native-final');assert.notEqual(snapshot.binding.final.artifact.digest,kept!.digest);
});

test('curriculum and review successes, protocol failures, rejected sends and UNKNOWN cannot issue sources',async()=>{
 for(const [role,operation]of [['main','curriculum'],['main','subject-review'],['independent-reviewer','independent-review']] as const){const provider=new FormalTeacherTransport(credentials,{fetch:async()=>response(envelope(role))}),result=await provider.submit(request(role,operation),host(storage().port));assert.equal(result.outcome,'VALIDATED');assert.throws(()=>provider.openGenerationSource(result,()=>{}),/FCI_RESULT_IDENTITY/);}
 for(const mode of ['malformed','unfinished','unknown','not-sent']){
  let sends=0;const e=envelope();if(mode==='malformed')e.model='different';if(mode==='unfinished')e.choices[0].finish_reason='length';
  const provider=new FormalTeacherTransport(credentials,{fetch:async()=>{sends++;if(mode==='unknown')throw Error('synthetic network failure');return response(e);}});
  const result=await provider.submit(request(),host(storage().port,mode==='not-sent'?{authorizeSend:()=>{throw Error('denied');}}:{}));assert.notEqual(result.outcome,'VALIDATED');result.outcome='VALIDATED';result.value=answer;
  assert.throws(()=>provider.openGenerationSource(result,()=>{}),/FCI_RESULT_IDENTITY/);assert.equal(sends,mode==='not-sent'?0:1);
 }
});

test('unfinished native cancellation cannot acquire a capability, even after an UNKNOWN later settles',async()=>{
 let finish!:(response:Response)=>void,release!:()=>void,probe!:(()=>boolean),sends=0;const controller=new AbortController();
 const provider=new FormalTeacherTransport(credentials,{fetch:()=>{sends++;return new Promise<Response>(resolve=>{finish=resolve;});}});
 const pending=provider.submit(request(),host(storage().port,{signal:controller.signal,registerNativeCompletion:p=>{probe=p;}}));assert.throws(()=>provider.openGenerationSource(pending as any,()=>{}),/FCI_RESULT_IDENTITY/);
 controller.abort();const result=await pending;assert.equal(result.outcome,'SUBMIT_UNKNOWN');assert.equal(probe(),false);assert.throws(()=>provider.openGenerationSource(result,()=>{}),/FCI_RESULT_IDENTITY/);
 finish(new Response(new ReadableStream<Uint8Array>({cancel(){return new Promise<void>(resolve=>{release=resolve;});}}),{headers:{'content-type':'application/json'}}));await tick();assert.equal(probe(),false);
 release();await tick();assert.equal(probe(),true);assert.throws(()=>provider.openGenerationSource(result,()=>{}),/FCI_RESULT_IDENTITY/);assert.equal(sends,1);
});

test('abort queued after bounded success preserves observed completion but issues no source',async()=>{
 const controller=new AbortController(),signal=controller.signal,remove=signal.removeEventListener.bind(signal);let sends=0;
 // bounded removes the caller-signal listener only when its local result settles.
 // Queue abort before its successful resolve resumes submit's await continuation.
 signal.removeEventListener=(...args:Parameters<AbortSignal['removeEventListener']>)=>{remove(...args);queueMicrotask(()=>controller.abort());};
 const provider=new FormalTeacherTransport(credentials,{fetch:async()=>{sends++;return response();}});
 const result=await provider.submit(request(),host(storage().port,{signal}));
 assert.equal(signal.aborted,true);assert.equal(provider.nativeOperationSettled,true);assert.equal(result.outcome,'VALIDATED');
 assert.throws(()=>provider.openGenerationSource(result,()=>{}),/FCI_RESULT_IDENTITY/);assert.equal(sends,1);
});

test('a valid decoded response waits for its actual native cleanup before returning a sourceable result',async()=>{
 let release!:()=>void,read=0,done=false,sends=0;const reply=response(),raw=Buffer.from(canonical(envelope()));
 Object.defineProperty(reply,'body',{value:{getReader:()=>({read:async()=>++read===1?{done:false,value:raw}:{done:true},cancel:()=>new Promise<void>(resolve=>{release=resolve;})})}});
 const provider=new FormalTeacherTransport(credentials,{fetch:async()=>{sends++;return reply;}}),pending=provider.submit(request(),host(storage().port));
 void pending.then(()=>{done=true;});await tick();assert.equal(typeof release,'function');assert.equal(done,false);assert.equal(provider.nativeOperationSettled,false);
 assert.throws(()=>provider.openGenerationSource(pending as any,()=>{}),/FCI_RESULT_IDENTITY/);release();const result=await pending;
 assert.equal(result.outcome,'VALIDATED');assert.equal(provider.nativeOperationSettled,true);assert.equal(readFormalGenerationSource(provider.openGenerationSource(result,()=>{})).binding.operation,'generate');assert.equal(sends,1);
});

for(const denial of ['read','retain','expired','purpose'] as const)test('current '+denial+' denial permanently closes the handle without a write or resend',async()=>{
 let read=true,retain=true,now=10,purpose='formal-intake';const assertCurrent=()=>{if(!read||!retain||now>=20||purpose!=='formal-intake')throw Error('synthetic current rights denied');};const g=await generation('main',assertCurrent),output=storage();
 if(denial==='read')read=false;if(denial==='retain')retain=false;if(denial==='expired')now=20;if(denial==='purpose')purpose='other';
 assert.throws(()=>retainFormalCandidate(g.source,batch,output.port));read=true;retain=true;now=10;purpose='formal-intake';
 assert.throws(()=>readFormalGenerationSource(g.source),/FCI_SOURCE_CLOSED/);assert.throws(()=>retainFormalCandidate(g.source,batch,output.port),/FCI_SOURCE_CLOSED/);assert.equal(readdirSync(output.root).length,0);assert.equal(g.sends(),1);
});

test('permissions must return exactly undefined; promises, thenables, booleans and throws fail closed',async()=>{
 const g=await generation();for(const check of [()=>true,()=>false,async()=>{},async()=>{throw Error('async denial');},()=>({then(){}}),()=>{throw Error('denied');}])assert.throws(()=>g.provider.openGenerationSource(g.result,check as ()=>void));
 let returned:unknown=undefined;const source=g.provider.openGenerationSource(g.result,()=>returned as void);returned=Promise.resolve();assert.throws(()=>readFormalGenerationSource(source),/FCI_CURRENT_RIGHTS/);returned=undefined;assert.throws(()=>readFormalGenerationSource(source),/FCI_SOURCE_CLOSED/);await tick();assert.equal(g.sends(),1);
});

test('closing or revoking from a source read, destination write or readback prevents a receipt',async()=>{
 for(const boundary of ['source-read','put','readback'])for(const action of ['close','revoke']){
  let armed=false,allowed=true,source:FormalGenerationSource|undefined;const original=storage(),output=storage();const trip=()=>{if(!armed)return;if(action==='close')source!.close();else allowed=false;};
  const sourcePort:ArtifactPort={put:original.port.put,read:ref=>{const bytes=original.port.read(ref);if(boundary==='source-read')trip();return bytes;}};
  const provider=new FormalTeacherTransport(credentials,{fetch:async()=>response()}),result=await provider.submit(request(),host(sourcePort));source=provider.openGenerationSource(result,()=>{if(!allowed)throw Error('revoked');});armed=true;
  const destination:ArtifactPort={put(kind,bytes){const ref=output.port.put(kind,bytes);if(boundary==='put')trip();return ref;},read(ref){const bytes=output.port.read(ref);if(boundary==='readback')trip();return bytes;}};
  assert.throws(()=>retainFormalCandidate(source!,batch,destination));armed=false;allowed=true;assert.throws(()=>readFormalGenerationSource(source!),/FCI_SOURCE_CLOSED/);assert.equal(readdirSync(output.root).length,boundary==='source-read'?0:1);
 }
});

test('source ciphertext tampering, read substitution and output corruption all refuse and latch',async()=>{
 const g=await generation(),output=storage();tamper(g.original.root,g.result.finalRef!);assert.throws(()=>retainFormalCandidate(g.source,batch,output.port),/WF1_ARTIFACT_CHANGED/);assert.throws(()=>readFormalGenerationSource(g.source),/FCI_SOURCE_CLOSED/);assert.equal(readdirSync(output.root).length,0);
 for(const corruption of ['write','readback','put-error','read-error','wrong-kind']){
  const next=await generation(),target=storage();let writes=0;
  const bad:ArtifactPort={put(kind,bytes){writes++;if(corruption==='put-error')throw Error('synthetic uncertain write');return target.port.put(corruption==='wrong-kind'?'other-kind':kind,corruption==='write'?'{}':bytes);},read(ref){if(corruption==='read-error')throw Error('synthetic read error');const bytes=target.port.read(ref);return corruption==='readback'?Buffer.from('{}'):bytes;}};
  assert.throws(()=>retainFormalCandidate(next.source,batch,bad));assert.throws(()=>retainFormalCandidate(next.source,batch,bad),/FCI_SOURCE_CLOSED/);assert.equal(writes,1);assert.equal(next.sends(),1);
 }
 let changed=false;const original=storage(),provider=new FormalTeacherTransport(credentials,{fetch:async()=>response()}),result=await provider.submit(request(),host({put:original.port.put,read:ref=>changed?Buffer.from('substitute'):original.port.read(ref)}));
 const source=provider.openGenerationSource(result,()=>{});changed=true;assert.throws(()=>readFormalGenerationSource(source),/FCI_SOURCE_CHANGED/);changed=false;assert.throws(()=>readFormalGenerationSource(source),/FCI_SOURCE_CLOSED/);
});

test('the output port is separate; close, reentrancy and swallowed failures cannot revive a handle',async()=>{
 const g=await generation();assert.throws(()=>retainFormalCandidate(g.source,batch,g.original.port),/FCI_SEPARATE_ARTIFACT_PORT/);assert.throws(()=>readFormalGenerationSource(g.source),/FCI_SOURCE_CLOSED/);
 let allowed=true;const next=await generation('main',()=>{if(!allowed)throw Error('denied');});assert.throws(()=>withFormalGenerationSource(next.source,(_snapshot,check)=>{allowed=false;assert.throws(check);allowed=true;return true;}),/FCI_SOURCE_CLOSED/);
 const third=await generation();assert.throws(()=>withFormalGenerationSource(third.source,()=>{assert.throws(()=>readFormalGenerationSource(third.source),/FCI_SOURCE_REENTRANT/);return true;}),/FCI_SOURCE_CLOSED/);
 const fourth=await generation();assert.throws(()=>withFormalGenerationSource(fourth.source,async()=>{}),/FCI_SYNCHRONOUS/);assert.throws(()=>readFormalGenerationSource(fourth.source),/FCI_SOURCE_CLOSED/);
});

test('cold inspection validates the closed receipt, batch, hashes, bounds and preserved lane',async()=>{
 const g=await generation(),{output,receipt}=retained(g);const cases=[{...receipt,transportLane:'NATIVE_FETCH'},{...receipt,digest:'0'.repeat(64)},{...receipt,bytes:receipt.bytes+1},{...receipt,bytes:262145},{...receipt,sourceDigest:'0'.repeat(64)},{...receipt,extra:true},{...receipt,artifact:{...receipt.artifact,kind:'native-reasoning'}},...Object.keys(facts).map(key=>({...receipt,[key]:'PROMOTED'}))];
 for(const bad of cases)assert.throws(()=>inspectFormalCandidate(bad,batch,output.port,()=>{}));
 assert.throws(()=>inspectFormalCandidate(receipt,{...batch,contractDigest:'0'.repeat(64)},output.port,()=>{}),/FCI_BATCH_BINDING/);assert.throws(()=>inspectFormalCandidate(receipt,{...batch,batchId:'other.batch'},output.port,()=>{}),/FCI_BATCH_BINDING/);
 tamper(output.root,receipt.artifact);assert.throws(()=>inspectFormalCandidate(receipt,batch,output.port,()=>{}),/WF1_ARTIFACT_CHANGED/);assert.equal(g.sends(),1);
});

test('rehashing an altered cold envelope cannot skip closed schema, final, route or quarantine checks',async()=>{
 const g=await generation(),{output,receipt}=retained(g);
 const changes:Array<(e:any)=>void>=[e=>e.extra=true,e=>e.finalText='{}',e=>e.source.operation='subject-review',e=>e.source.requestedModel='forged',e=>e.source.modelFamily='forged',e=>e.source.role='independent-reviewer',e=>e.source.request.profileDigest='0'.repeat(64),e=>e.source.request.bodyDigest='invalid',e=>e.source.final.artifact.kind='native-reasoning',e=>e.source.final.bytes++,e=>e.source.final.valueDigest='0'.repeat(64),e=>e.source.final.digest='0'.repeat(64),e=>e.finalText='x'.repeat(65537),e=>e.status='ACCEPTED',e=>e.trainingReady=true,e=>e.durableOnce='BOUND',e=>e.batch.batchId='other'];
 for(const change of changes){const changed=rewrite(output.port,receipt,e=>{change(e);e.sourceDigest=hash(canonical(e.source));});assert.throws(()=>inspectFormalCandidate(changed,batch,output.port,()=>{}));}
 const raw=output.port.read(receipt.artifact);for(const bytes of [Buffer.concat([raw,Buffer.from(' ')]),Buffer.from([255,254]),Buffer.from('{"version":1,"version":2}')]){
  const forged={...receipt,artifact:output.port.put('formal-candidate-incoming',bytes),bytes:bytes.length,digest:hash(bytes)};assert.throws(()=>inspectFormalCandidate(forged,batch,output.port,()=>{}));
 }
});

test('cold read rights are current and synchronous before and after reading retained bytes',async()=>{
 const g=await generation(),{output,receipt}=retained(g);let reads=0,allowed=true;const port={read(ref:ArtifactRef){reads++;const bytes=output.port.read(ref);allowed=false;return bytes;}};
 const check=()=>{if(!allowed)throw Error('current cold rights denied');};assert.throws(()=>inspectFormalCandidate(receipt,batch,port,check));assert.equal(reads,1);assert.throws(()=>inspectFormalCandidate(receipt,batch,port,check));assert.equal(reads,1);
 for(const bad of [()=>true,async()=>{},async()=>{throw Error('async cold denial');}])assert.throws(()=>inspectFormalCandidate(receipt,batch,output.port,bad as ()=>void),/FCI_CURRENT_RIGHTS/);await tick();assert.equal(g.sends(),1);
});

test('coherent caller-written cold claims remain claims and never become a live generation source',async()=>{
 const g=await generation(),{output,receipt}=retained(g);
 const forged=rewrite(output.port,receipt,e=>{e.finalText=canonical({answer:'caller-written claim'});e.source.request.digest='1'.repeat(64);e.source.final.bytes=Buffer.byteLength(e.finalText);e.source.final.digest=hash(e.finalText);e.source.final.valueDigest=hash(e.finalText);e.sourceDigest=hash(canonical(e.source));});
 const view=inspectFormalCandidate(forged,batch,output.port,()=>{});assert.equal(view.authentication,'RECORDED_CLAIMS_ONLY');assert.equal(view.envelope.trainingReady,false);
 assert.throws(()=>g.provider.openGenerationSource(view as any,()=>{}),/FCI_RESULT_IDENTITY/);assert.throws(()=>readFormalGenerationSource(view as any),/FCI_SOURCE_IDENTITY/);assert.equal(g.sends(),1);
});

test('fresh process checks retained bytes as RECORDED_CLAIMS_ONLY and restores no live capability or network request',async()=>{
 const g=await generation(),{output,receipt}=retained(g),input=join(output.root,'synthetic-cold-input.json');writeFileSync(input,canonical({receipt,batch,result:g.result,handle:JSON.parse(JSON.stringify(g.source))}));
 const fixture=fileURLToPath(new URL('./fixtures/formal-candidate-cold.ts',import.meta.url));const result=JSON.parse(execFileSync(process.execPath,[fixture,output.root,input],{encoding:'utf8',timeout:15000,maxBuffer:1024*1024}));
 assert.deepEqual(result,{authentication:'RECORDED_CLAIMS_ONLY',status:'INCOMING_UNVERIFIED',transportLane:'SYNTHETIC_FIXTURE',trainingReady:false,forgedCapabilitiesRejected:3,sends:0});assert.equal(g.sends(),1);
});
