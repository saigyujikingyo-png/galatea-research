import test from 'node:test';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { canonical,hash } from '../src/wf1-json.ts';
import { corpusTransportCompletion } from '../src/corpus-response-policy.ts';
import { FORMAL_TEACHER_PROFILE,FORMAL_TEACHER_PROFILE_DIGEST,FORMAL_TEACHER_RESPONSE_POLICY,FORMAL_TEACHER_RESPONSE_POLICY_DIGEST,formalTeacherAccount,formalTeacherRoute,prepareFormalTeacherRequest,validateFormalTeacherRequest,validateFormalTeacherSchema } from '../src/formal-teacher-routes.ts';
import { decodeFormalTeacherResponse } from '../src/formal-teacher-response.ts';
import { FormalTeacherTransport } from '../src/formal-teacher-transport.ts';
import type { FormalTeacherRole } from '../src/formal-teacher-routes.ts';
import type { FormalFinalDecoder } from '../src/formal-teacher-response.ts';
import type { FormalTeacherHost } from '../src/formal-teacher-transport.ts';
import type { ArtifactPort } from '../src/wf1-storage.ts';
import type { ArtifactRef } from '../src/wf1-types.ts';

const schema={type:'object',properties:{answer:{type:'string',minLength:1,maxLength:64},score:{type:'integer',minimum:0,maximum:5}},required:['answer','score'],additionalProperties:false};
const answer={answer:'SYNTHETIC invented answer',score:3};
const decoder:FormalFinalDecoder=(value)=>{assert.equal((value as typeof answer).score,3);return true;};
function request(role:FormalTeacherRole='main'){return prepareFormalTeacherRequest({role,operation:role==='independent-reviewer'?'independent-review':'generate',accountRef:formalTeacherRoute(role).provider==='dashscope'?'synthetic.shared':'synthetic.account',system:'SYNTHETIC test role only',payload:{question:'SYNTHETIC invented question'},schemaName:'synthetic_answer',schema});}
function envelope(role:FormalTeacherRole='main'):any{return {id:'synthetic-response',object:'chat.completion',created:1,model:formalTeacherRoute(role).model,choices:[{index:0,finish_reason:'stop',logprobs:null,message:{role:'assistant',content:canonical(answer),[role==='style'?'reasoning':'reasoning_content']:'SYNTHETIC reasoning; never final'}}],usage:{prompt_tokens:100,completion_tokens:20,total_tokens:120,completion_tokens_details:{reasoning_tokens:8}}};}
function minimaxEnvelope():any{const e=envelope('emotion');Object.assign(e,{base_resp:{status_code:0,status_msg:''},input_sensitive:false,output_sensitive:false,input_sensitive_type:0,output_sensitive_type:0,output_sensitive_int:0});e.usage.total_characters=0;e.choices[0].message.reasoning_details=[{type:'reasoning.text',text:e.choices[0].message.reasoning_content,id:'synthetic-reasoning-id',format:'MiniMax-response-v1',index:0}];return e;}
function port(){const blobs=new Map<string,Buffer>();const artifacts:ArtifactPort={put(kind,bytes){const b=Buffer.from(bytes),ref:ArtifactRef={id:randomUUID(),kind,partition:'train',bytes:b.length,digest:hash(b)};blobs.set(ref.id,b);return ref;},read(ref){return Buffer.from(blobs.get(ref.id)!);}};return {artifacts,blobs};}
function host(overrides:Partial<FormalTeacherHost>={}):FormalTeacherHost{return {artifacts:port().artifacts,signal:new AbortController().signal,decodeFinal:decoder,authorizeSend:send=>send(),registerNativeCompletion:()=>{},...overrides};}
function transport(fetcher:typeof fetch,role:FormalTeacherRole='main'){return new FormalTeacherTransport({[formalTeacherRoute(role).credential]:{accountRef:request(role).input.accountRef,key:'SYNTHETIC-NOT-A-REAL-CREDENTIAL'}},{fetch:fetcher,wallNow:()=>0});}
function response(body:unknown,status=200,headers:Record<string,string>={}){return new Response(typeof body==='string'?body:canonical(body),{status,headers:{'content-type':'application/json',...headers}});}
const tick=()=>new Promise<void>(resolve=>setImmediate(resolve));

test('international MiniMax route rejects the historical 0.4 binding before any authorization or send',async()=>{
 assert.equal(FORMAL_TEACHER_PROFILE.version,'FormalTeacherRoutes/0.5');assert.equal(formalTeacherRoute('emotion').endpoint,'https://api.minimax.io/v1/chat/completions');
 assert.equal(FORMAL_TEACHER_RESPONSE_POLICY_DIGEST,'1bf92c017273b59f88693259612a195e885aafcc799dd434a62ab6e92c869af9');
 const r=request('emotion'),old={...r,profileDigest:'9adc453ad0ede53f5cec5cdeb657bc5f72edc1bcd7f7b782c0298dfbaa72d1e9'};let authorizations=0,sends=0;
 const t=transport(async()=>{sends++;return response(minimaxEnvelope());},'emotion');await assert.rejects(t.submit(old,host({authorizeSend:send=>{authorizations++;return send();}})),{code:'FTR_REQUEST_BINDING'});assert.deepEqual([authorizations,sends],[0,0]);
});

test('role profile is immutable, versioned, constrained per exact route and preserves shared account identity',()=>{
 assert.equal(FORMAL_TEACHER_PROFILE_DIGEST,hash(canonical(FORMAL_TEACHER_PROFILE)));
 const expected={main:['deepseek-flash','JSON_OBJECT'],emotion:['MiniMax-M3','PROMPT_JSON'],chinese:['qwen3.8-27b','JSON_OBJECT'],style:['openai/gpt-oss-120b','JSON_SCHEMA'],'independent-reviewer':['kimi/kimi-k3.1-pro','JSON_OBJECT']};
 for(const role of Object.keys(expected) as FormalTeacherRole[]){const r=request(role),body=JSON.parse(r.body),profile=formalTeacherRoute(role);assert.equal(body.model,expected[role][0]);assert.equal(profile.remoteConstraint,expected[role][1]);assert.equal(body.stream,false);assert.equal(body.messages.length,2);assert.ok(body.messages[0].content.includes(canonical(schema)));assert.deepEqual(validateFormalTeacherRequest(r),r);}
 assert.deepEqual(formalTeacherAccount(request('chinese')),formalTeacherAccount(request('independent-reviewer')));
 const kimi=JSON.parse(request('independent-reviewer').body);assert.equal(kimi.reasoning_effort,'max');assert.ok(kimi.max_tokens>=16384);assert.equal(kimi.enable_thinking,undefined);assert.equal(kimi.thinking_budget,undefined);
 const mm=JSON.parse(request('emotion').body);assert.deepEqual(mm.thinking,{type:'adaptive'});assert.equal(mm.reasoning_split,true);assert.equal(mm.response_format,undefined);assert.equal(mm.reasoning_effort,undefined);
 const style=JSON.parse(request('style').body);assert.equal(style.response_format.json_schema.strict,true);assert.equal(style.reasoning_effort,'high');assert.throws(()=>prepareFormalTeacherRequest({...request('style').input,operation:'subject-review'}));
 assert.throws(()=>{(FORMAL_TEACHER_PROFILE.routes.main as any).model='different';});
});

test('route profile 0.5 preserves response policy 0.4 and all five frozen request bodies',()=>{
 assert.equal(FORMAL_TEACHER_PROFILE.version,'FormalTeacherRoutes/0.5');assert.equal(FORMAL_TEACHER_RESPONSE_POLICY.version,'FormalTeacherResponsePolicy/0.4');
 assert.equal(FORMAL_TEACHER_RESPONSE_POLICY_DIGEST,hash(canonical(FORMAL_TEACHER_RESPONSE_POLICY)));assert.deepEqual(FORMAL_TEACHER_PROFILE.responsePolicy,{version:FORMAL_TEACHER_RESPONSE_POLICY.version,digest:FORMAL_TEACHER_RESPONSE_POLICY_DIGEST});
 const oldProfiles=['9adc453ad0ede53f5cec5cdeb657bc5f72edc1bcd7f7b782c0298dfbaa72d1e9','915bddda793d557bf5e240845a88e108d63b8d3d066c43996246cf7be1b295a1','e885abc77318df9265473337a5c4499e481a4d8c068220eec4682c5b85dc2e05','5ebbb140cbbd84b195913d911edcbdacc582297c6d1f1d8f123cfc06ab1b4339'];for(const oldProfile of oldProfiles)assert.notEqual(FORMAL_TEACHER_PROFILE_DIGEST,oldProfile);
 // These synthetic request hashes were measured on frozen commit 2f6c145.
 const bodies={main:'d99e6986d406ee033961e79829728a600fb3ac8b42f18f3eb22cb677c2290425',emotion:'9edd3e645ef1291dd78dde7ecd70f1e98be7ff301add99dd9cd3a4c4f582fb13',chinese:'bec5191190dbd19836071e027f1df924f2b74e5d790e4b777114a3d8712a865a',style:'8c5a30d5a261fdc86d56adba66c4b2eb37f5d530fc3ce81c4bc1eba60e4e177b','independent-reviewer':'2ec84eee1de14e61c8410b71138c0a8ec68f837aa1dea3c49c6455db94a2b00e'};
 for(const role of Object.keys(bodies) as FormalTeacherRole[]){const r=request(role);assert.equal(hash(r.body),bodies[role]);for(const oldProfile of oldProfiles)assert.throws(()=>validateFormalTeacherRequest({...r,profileDigest:oldProfile}));}
 assert.throws(()=>{(FORMAL_TEACHER_RESPONSE_POLICY.minimax.envelopeOptional as any).push('unknown');});
});

test('bound request tampering and invalid closed schemas are rejected before authorization or fetch',async()=>{
 let sends=0,authorizations=0,registrations=0;const provider=transport(async()=>{sends++;return response(envelope());});
 const h=host({authorizeSend:send=>{authorizations++;return send();},registerNativeCompletion:()=>{registrations++;}});
 const original=request();
 for(const changed of [{...original,profileDigest:'0'.repeat(64)},{...original,body:original.body.replace('deepseek-flash','forged-model')},{...original,endpoint:'https://example.invalid'},{...original,input:{...original.input,system:'forged'}},{...original,input:{...original.input,payload:{question:'changed'}}}])await assert.rejects(provider.submit(changed as any,h));
 for(const bad of [{...schema,additionalProperties:true},{...schema,required:['answer']},{...schema,$ref:'https://example.invalid'},{...schema,properties:{answer:{type:'string'},score:schema.properties.score}},{...schema,properties:{answer:{type:'string',minLength:1,maxLength:10,default:'x'}}}])assert.throws(()=>validateFormalTeacherSchema(bad));
 await assert.rejects(provider.submit(prepareFormalTeacherRequest({...original.input,accountRef:'other.account'}),h));
 await assert.rejects(provider.submit(original,{...h,decodeFinal:undefined} as any));
 assert.deepEqual([authorizations,sends,registrations],[0,0,0]);
});

for(const role of ['main','emotion','chinese','style','independent-reviewer'] as const)test(role+' uses real codec through injected HTTP and separates artifact custody',async()=>{
 const f=port(),r=request(role);let sends=0,probe:(()=>boolean)|undefined;
 const provider=transport(async(url,init)=>{sends++;assert.equal(url,formalTeacherRoute(role).endpoint);assert.equal(init?.redirect,'error');assert.equal(init?.method,'POST');assert.equal(init?.body,r.body);assert.equal(new Headers(init.headers).get('user-agent'),FORMAL_TEACHER_PROFILE.userAgent);assert.equal(new Headers(init.headers).get('accept-encoding'),'identity');return response(envelope(role));},role);
 const result=await provider.submit(r,host({artifacts:f.artifacts,registerNativeCompletion:p=>{probe=p;assert.equal(p(),false);}}));
 assert.equal(sends,1);assert.equal(result.outcome,'VALIDATED');assert.equal(result.transportLane,'SYNTHETIC_FIXTURE');assert.equal(result.usage.status,'REPORTED_VALID');assert.equal(result.diagnostic.stage,'COMPLETE');assert.equal(probe?.(),true);assert.deepEqual(JSON.parse(canonical(result.value)),answer);
 assert.equal(f.artifacts.read(result.finalRef!).toString(),canonical(answer));assert.equal(f.artifacts.read(result.reasoningRef!).toString(),'SYNTHETIC reasoning; never final');assert.equal(f.artifacts.read(result.rawRef!).toString(),canonical(envelope(role)));assert.equal(f.blobs.size,3);
});

test('usage absence remains UNKNOWN and malformed subcounts stay INVALID; subtotals are not added',()=>{
 for(const missing of [undefined,null]){const e=envelope();if(missing===undefined)delete e.usage;else e.usage=null;const result=decodeFormalTeacherResponse(request(),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.usage.status,'UNKNOWN');assert.equal(result.value,null);assert.equal(result.diagnostic.code,'MISSING_USAGE');}
 for(const mutate of [(u:any)=>u.total_tokens=121,(u:any)=>u.completion_tokens_details.reasoning_tokens=21,(u:any)=>u.prompt_tokens_details={cached_tokens:101},(u:any)=>u.completion_tokens_details.accepted_prediction_tokens=-1,(u:any)=>{u.prompt_cache_hit_tokens=90;u.prompt_cache_miss_tokens=20;}]){const e=envelope();mutate(e.usage);const result=decodeFormalTeacherResponse(request(),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.usage.status,'INVALID');assert.equal(result.value,null);}
 const e=envelope();e.usage.prompt_cache_hit_tokens=60;e.usage.prompt_cache_miss_tokens=40;e.usage.prompt_tokens_details={cached_tokens:60};const result=decodeFormalTeacherResponse(request(),canonical(e),decoder);assert.equal(result.accepted,true);assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});
});

test('protocol failure diagnostics report fixed field names/counts only, never unknown names or values',async()=>{
 const e=envelope();e.base_resp={status_code:0,status_msg:'SYNTHETIC private body'};e['SYNTHETIC-PRIVATE-KEY-NAME']='SYNTHETIC-PRIVATE-VALUE';
 const result=await transport(async()=>response(e)).submit(request(),host());
 assert.equal(result.outcome,'FAILED');assert.equal(result.diagnostic.stage,'ENVELOPE_FIELDS');assert.equal(result.diagnostic.code,'UNKNOWN_FIELDS');assert.equal(result.diagnostic.unknownFieldCount,2);assert.deepEqual(result.diagnostic.knownFieldNames,['base_resp']);assert.ok(result.rawRef);assert.equal(result.value,null);assert.ok(!JSON.stringify(result).includes('SYNTHETIC-PRIVATE'));
});

test('wrong models, ambiguous choices, tool/refusal outputs, truncation, bad JSON and closed schema failures never succeed',()=>{
 const cases:[string,(e:any)=>void][]=[['MODEL_IDENTITY',e=>e.model='SYNTHETIC-SECRET-MODEL'],['CHOICE_FIELDS',e=>e.choices.push(e.choices[0])],['MESSAGE_FIELDS',e=>e.choices[0].message.reasoning='alternate private reasoning'],['FINISH',e=>e.choices[0].finish_reason='length'],['FINISH',e=>e.choices[0].message.refusal='refusal'],['FINISH',e=>e.choices[0].message.tool_calls=[{id:'tool'}]],['FINAL_JSON',e=>e.choices[0].message.content='{"answer":'],['FINAL_JSON',e=>e.choices[0].message.content='{"answer":"x","answer":"y","score":3}'],['FINAL_SCHEMA',e=>e.choices[0].message.content='[]'],['FINAL_SCHEMA',e=>e.choices[0].message.content=canonical({...answer,extra:true})],['FINAL_SCHEMA',e=>e.choices[0].message.content=canonical({...answer,score:6})]];
 for(const [stage,change]of cases){const e=envelope();change(e);const result=decodeFormalTeacherResponse(request(),canonical(e),decoder);assert.equal(result.accepted,false,stage);assert.equal(result.diagnostic.stage,stage);assert.equal(result.value,null);assert.ok(!JSON.stringify(result.diagnostic).includes('private'));}
});

test('mandatory final decoder is a validator, never a repair or empty-success adapter',()=>{
 const decoders=[()=>{throw Error('SYNTHETIC decoder body');},()=>[],()=>undefined,()=>false,(value:any)=>{value.score=4;return true;},async()=>{throw Error('SYNTHETIC async decoder');}];
 for(const invalid of decoders){const result=decodeFormalTeacherResponse(request(),canonical(envelope()),invalid as unknown as FormalFinalDecoder);assert.equal(result.accepted,false);assert.equal(result.value,null);assert.equal(result.diagnostic.stage,'FINAL_DECODER');}
});

test('HTTP 429 yields shared-account backoff metadata, no retry and raw error remains private',async()=>{
 for(const role of ['chinese','independent-reviewer'] as const){let calls=0;const f=port(),provider=transport(async()=>{calls++;return response({error:{message:'SYNTHETIC-private-error'}},429,{'retry-after':'7'});},role);const result=await provider.submit(request(role),host({artifacts:f.artifacts}));assert.equal(result.outcome,'FAILED');assert.equal(result.httpStatus,429);assert.equal(result.retryAfterMs,7000);assert.equal(result.retryAfterStatus,'VALID');assert.equal(result.usage.status,'UNKNOWN');assert.equal(calls,1);assert.ok(!JSON.stringify(result).includes('private-error'));assert.ok(f.artifacts.read(result.rawRef!).toString().includes('private-error'));}
});

test('headers, invalid UTF-8, byte caps and artifact corruption reject without accepted value',async()=>{
 for(const make of [()=>response(envelope(),200,{'content-length':'999999'}),()=>response(envelope(),200,{'content-type':'text/plain'}),()=>response(envelope(),200,{'content-length':'1'}),()=>new Response(new Uint8Array([255,254]),{headers:{'content-type':'application/json'}}),()=>response('x'.repeat(FORMAL_TEACHER_PROFILE.responseBytes+1))]){const result=await transport(async()=>make()).submit(request(),host());assert.equal(result.outcome,'FAILED');assert.equal(result.value,null);}
 const good=port().artifacts;const result=await transport(async()=>response(envelope())).submit(request(),host({artifacts:{put:good.put,read:()=>Buffer.from('different')}}));assert.equal(result.outcome,'FAILED');assert.equal(result.diagnostic.stage,'ARTIFACT_WRITE');assert.equal(result.value,null);
});

test('absent, duplicate and async authorization cannot silently send another request',async()=>{
 let calls=0;const provider=transport(async()=>{calls++;return response(envelope());});
 const denied=await provider.submit(request(),host({authorizeSend:()=>{throw Error('SYNTHETIC gate denial');}}));assert.equal(denied.outcome,'NOT_SENT');assert.equal(calls,0);
 const twice=await provider.submit(request(),host({authorizeSend:send=>{send();return send();}}));assert.equal(twice.outcome,'SUBMIT_UNKNOWN');assert.equal(calls,1);assert.equal(provider.nativeOperationSettled,true);
 const asyncGate=(async(send:()=>unknown)=>{await tick();return send();}) as FormalTeacherHost['authorizeSend'];const late=await provider.submit(request(),host({authorizeSend:asyncGate}));assert.equal(late.outcome,'NOT_SENT');await tick();assert.equal(calls,1);
 const alreadyAborted=new AbortController();alreadyAborted.abort();const aborted=await provider.submit(request(),host({signal:alreadyAborted.signal}));assert.equal(aborted.outcome,'NOT_SENT');assert.equal(calls,1);
});

test('abort returns UNKNOWN promptly but shared native completion stays occupied through late fetch and cancellation',async()=>{
 let resolveFetch!:(response:Response)=>void,releaseCancel!:()=>void,cancelled=0,calls=0;
 const provider=transport(async()=>{calls++;return new Promise<Response>(resolve=>{resolveFetch=resolve;});});
 const completion=corpusTransportCompletion(),controller=new AbortController();
 const pending=completion.observe(register=>provider.submit(request(),host({signal:controller.signal,registerNativeCompletion:register})));
 await tick();controller.abort();const result=await pending;assert.equal(result.outcome,'SUBMIT_UNKNOWN');assert.equal(completion.released(true),false);assert.equal(provider.nativeOperationSettled,false);
 await assert.rejects(provider.submit(request(),host()),/FTR_IN_FLIGHT/);
 resolveFetch(new Response(new ReadableStream<Uint8Array>({cancel(){cancelled++;return new Promise<void>(resolve=>{releaseCancel=resolve;});}}),{headers:{'content-type':'application/json'}}));
 await tick();assert.equal(cancelled,1);assert.equal(completion.released(true),false);assert.equal(provider.nativeOperationSettled,false);releaseCancel();await tick();assert.equal(completion.released(true),true);assert.equal(calls,1);
});

test('abort during response read retains the first pending cancellation, never a second fast cancel',async()=>{
 let release!:()=>void,cancels=0;const controller=new AbortController(),completion=corpusTransportCompletion();
 const provider=transport(async()=>new Response(new ReadableStream<Uint8Array>({cancel(){cancels++;return new Promise<void>(resolve=>{release=resolve;});}}),{headers:{'content-type':'application/json'}}));
 const pending=completion.observe(register=>provider.submit(request(),host({signal:controller.signal,registerNativeCompletion:register})));await tick();controller.abort();const result=await pending;
 assert.equal(result.outcome,'SUBMIT_UNKNOWN');assert.equal(cancels,1);assert.equal(completion.released(true),false);release();await tick();assert.equal(cancels,1);assert.equal(completion.released(true),true);
});

test('network rejection and incomplete response delivery stay SUBMIT_UNKNOWN without retries',async()=>{
 for(const fetcher of [async()=>{throw Error('SYNTHETIC network details');},async()=>new Response(new ReadableStream<Uint8Array>({start(controller){controller.error(Error('SYNTHETIC broken body'));}}),{headers:{'content-type':'application/json'}})]){
  let calls=0;const provider=transport(async()=>{calls++;return fetcher();});const result=await provider.submit(request(),host());assert.equal(result.outcome,'SUBMIT_UNKNOWN');assert.equal(result.usage.status,'UNKNOWN');assert.equal(result.value,null);assert.equal(calls,1);assert.equal(provider.nativeOperationSettled,true);assert.ok(!JSON.stringify(result).includes('SYNTHETIC network'));assert.ok(!JSON.stringify(result).includes('SYNTHETIC broken'));
 }
});

test('fetch starts inside the synchronous host authorization fence',async()=>{
 let inGate=false,observed=false,calls=0;
 const provider=transport(()=>{observed=inGate;calls++;return Promise.resolve(response(envelope()));});
 const result=await provider.submit(request(),host({authorizeSend:send=>{inGate=true;try{return send();}finally{inGate=false;}}}));
 assert.equal(observed,true);assert.equal(calls,1);assert.equal(result.outcome,'VALIDATED');
});

test('synchronous fetch throw stays UNKNOWN and releases only after the tracked rejection settles',async()=>{
 let inGate=false,observed=false,calls=0;const completion=corpusTransportCompletion();
 const provider=transport(()=>{observed=inGate;calls++;throw Error('SYNTHETIC synchronous fetch failure');});
 const result=await completion.observe(register=>provider.submit(request(),host({registerNativeCompletion:register,authorizeSend:send=>{inGate=true;try{return send();}finally{inGate=false;}}})));
 assert.equal(observed,true);assert.equal(calls,1);assert.equal(result.outcome,'SUBMIT_UNKNOWN');assert.equal(completion.released(true),true);assert.equal(result.value,null);
});

test('authorization failure after send preserves UNKNOWN and occupancy through late cancellation',async()=>{
 for(const mode of ['throw','wrong-return'] as const){
  let resolveFetch!:(value:Response)=>void,releaseCancel!:()=>void,calls=0,cancels=0;const completion=corpusTransportCompletion();
  const provider=transport(()=>{calls++;return new Promise<Response>(resolve=>{resolveFetch=resolve;});});
  const authorizeSend:FormalTeacherHost['authorizeSend']=send=>{const pending=send();if(mode==='throw')throw Error('SYNTHETIC after-send rejection');void pending;return undefined as never;};
  const pending=completion.observe(register=>provider.submit(request(),host({authorizeSend,registerNativeCompletion:register})));
  await tick();assert.equal(calls,1);assert.equal(completion.released(true),false);await assert.rejects(provider.submit(request(),host()),/FTR_IN_FLIGHT/);
  resolveFetch(new Response(new ReadableStream<Uint8Array>({cancel(){cancels++;return new Promise<void>(resolve=>{releaseCancel=resolve;});}}),{headers:{'content-type':'application/json'}}));
  await tick();assert.equal(cancels,1);assert.equal(completion.released(true),false);releaseCancel();const result=await pending;
  assert.equal(result.outcome,'SUBMIT_UNKNOWN');assert.equal(result.value,null);assert.equal(result.diagnostic.stage,'AUTHORIZATION');assert.equal(completion.released(true),true);assert.equal(calls,1);
 }
});

test('wrong-model rejection retains valid reported usage without accepting content',async()=>{
 const e=envelope();e.model='SYNTHETIC wrong model';let decoded=0;
 const f=port(),result=await transport(()=>Promise.resolve(response(e))).submit(request(),host({artifacts:f.artifacts,decodeFinal:()=>{decoded++;return true;}}));
 assert.equal(result.outcome,'FAILED');assert.equal(result.diagnostic.stage,'MODEL_IDENTITY');assert.equal(result.diagnostic.code,'MODEL_MISMATCH');assert.equal(result.usage.status,'REPORTED_VALID');assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});assert.equal(result.value,null);assert.equal(result.finalRef,null);assert.equal(decoded,0);assert.ok(result.rawRef);assert.equal(f.artifacts.read(result.rawRef!).toString(),canonical(e));
});

test('MiniMax documented metadata accepts only the observed clear state and never bills characters twice',async()=>{
 const e=minimaxEnvelope();e.base_resp.status_msg='SYNTHETIC-PRIVATE-STATUS';e.usage.total_characters=900;e.usage.prompt_tokens_details={cached_tokens:60};
 const f=port(),result=await transport(()=>Promise.resolve(response(e)),'emotion').submit(request('emotion'),host({artifacts:f.artifacts}));
 assert.equal(result.outcome,'VALIDATED');assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});assert.equal(result.diagnostic.stage,'COMPLETE');assert.ok(!JSON.stringify(result).includes('SYNTHETIC-PRIVATE-STATUS'));
 assert.equal(f.artifacts.read(result.rawRef!).toString(),canonical(e));assert.equal(f.artifacts.read(result.finalRef!).toString(),canonical(answer));
});

test('MiniMax failed metadata and model retain valid usage without reaching final decoding',()=>{
 const changes:[string,(e:any)=>void][]=[['MODEL_IDENTITY',e=>e.model='SYNTHETIC wrong model'],['ENVELOPE_FIELDS',e=>e.base_resp.status_code=1001],['ENVELOPE_FIELDS',e=>e.base_resp.status_code='0'],['ENVELOPE_FIELDS',e=>e.base_resp.status_msg=null],['ENVELOPE_FIELDS',e=>e.base_resp.status_msg='x'.repeat(1025)],['ENVELOPE_FIELDS',e=>delete e.base_resp.status_msg],['ENVELOPE_FIELDS',e=>e.base_resp=null],['ENVELOPE_FIELDS',e=>e.base_resp['SYNTHETIC-PRIVATE-KEY']='SYNTHETIC-PRIVATE-VALUE']];
 for(const key of ['input_sensitive','output_sensitive'])for(const value of [true,0,'false',null])changes.push(['ENVELOPE_FIELDS',e=>e[key]=value]);
 for(const key of ['input_sensitive_type','output_sensitive_type','output_sensitive_int'])for(const value of [1,-1,'0',false,null])changes.push(['ENVELOPE_FIELDS',e=>e[key]=value]);
 for(const [stage,change]of changes){const e=minimaxEnvelope();change(e);let decoded=0;const result=decodeFormalTeacherResponse(request('emotion'),canonical(e),()=>{decoded++;return true;});assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,stage);assert.equal(result.usage.status,'REPORTED_VALID');assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});assert.equal(result.value,null);assert.equal(result.final,null);assert.equal(decoded,0);assert.ok(!JSON.stringify(result.diagnostic).includes('SYNTHETIC-PRIVATE'));}
});

test('MiniMax character count is typed metadata and unknown envelope, usage and message fields remain closed',()=>{
 for(const value of [-1,'0',null,false]){const e=minimaxEnvelope();e.usage.total_characters=value;const result=decodeFormalTeacherResponse(request('emotion'),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,'USAGE');assert.equal(result.usage.status,'INVALID');}
 for(const [stage,change]of [['ENVELOPE_FIELDS',(e:any)=>e.input_sensitive_int=0],['USAGE',(e:any)=>e.usage['SYNTHETIC-PRIVATE-KEY']=0],['MESSAGE_FIELDS',(e:any)=>e.choices[0].message.name='synthetic'],['MESSAGE_FIELDS',(e:any)=>e.choices[0].message.audio_content=''],['MESSAGE_FIELDS',(e:any)=>e.choices[0].message['SYNTHETIC-PRIVATE-KEY']='SYNTHETIC-PRIVATE-VALUE']] as const){const e=minimaxEnvelope();change(e);const result=decodeFormalTeacherResponse(request('emotion'),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,stage);assert.equal(result.diagnostic.code,'UNKNOWN_FIELDS');assert.equal(result.value,null);assert.ok(!JSON.stringify(result.diagnostic).includes('SYNTHETIC-PRIVATE'));}
 // Absence is not filled with invented provider metadata or an attested clear state.
 assert.equal(decodeFormalTeacherResponse(request('emotion'),canonical(envelope('emotion')),decoder).accepted,true);
});

test('MiniMax metadata allowance is isolated from the other four routes',()=>{
 for(const role of ['main','chinese','style','independent-reviewer'] as const){
  for(const [stage,change]of [['ENVELOPE_FIELDS',(e:any)=>e.base_resp={status_code:0,status_msg:''}],['ENVELOPE_FIELDS',(e:any)=>e.output_sensitive_int=0],['USAGE',(e:any)=>e.usage.total_characters=0],['MESSAGE_FIELDS',(e:any)=>e.choices[0].message.reasoning_details=minimaxEnvelope().choices[0].message.reasoning_details]] as const){const e=envelope(role);change(e);const result=decodeFormalTeacherResponse(request(role),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,stage);assert.equal(result.diagnostic.code,'UNKNOWN_FIELDS');assert.equal(result.value,null);}
 }
});

test('MiniMax observed duplicate reasoning channel retains one reasoning artifact and token subtotal',async()=>{
 const e=minimaxEnvelope(),f=port();let decoded=0;
 const result=await transport(()=>Promise.resolve(response(e)),'emotion').submit(request('emotion'),host({artifacts:f.artifacts,decodeFinal:value=>{decoded++;assert.equal(canonical(value),canonical(answer));return true;}}));
 assert.equal(result.outcome,'VALIDATED');assert.equal(decoded,1);assert.equal(f.blobs.size,3);assert.equal(f.artifacts.read(result.reasoningRef!).toString(),e.choices[0].message.reasoning_content);assert.equal(f.artifacts.read(result.finalRef!).toString(),canonical(answer));assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});assert.ok(!JSON.stringify(result).includes('synthetic-reasoning-id'));
});

test('MiniMax reasoning detail rejects missing, extra, mismatched and unsupported channels without repair',()=>{
 const changes:((m:any)=>void)[]=[m=>delete m.reasoning_content,m=>m.reasoning_content=null,m=>m.reasoning_content='',m=>m.reasoning_details=null,m=>m.reasoning_details={},m=>m.reasoning_details=[],m=>m.reasoning_details.push(m.reasoning_details[0]),m=>m.reasoning_details=[null],m=>m.reasoning_details=[[]]];
 for(const key of ['type','text','id','format','index'])changes.push(m=>delete m.reasoning_details[0][key]);
 for(const key of ['data','signature','summary','SYNTHETIC-PRIVATE-KEY'])changes.push(m=>m.reasoning_details[0][key]='SYNTHETIC-PRIVATE-VALUE');
 for(const value of ['reasoning.encrypted','reasoning.summary','reasoning.text ',null,0])changes.push(m=>m.reasoning_details[0].type=value);
 for(const value of ['MiniMax-response-v2','MiniMax-response-v1 ',null,0])changes.push(m=>m.reasoning_details[0].format=value);
 for(const value of [1,-1,'0',null,false])changes.push(m=>m.reasoning_details[0].index=value);
 for(const value of ['',null,0,'x'.repeat(257),'é'.repeat(129)])changes.push(m=>m.reasoning_details[0].id=value);
 for(const value of ['',null,0,'SYNTHETIC different reasoning',canonical(answer)])changes.push(m=>m.reasoning_details[0].text=value);
 changes.push(m=>m.reasoning_details[0].text+=' ',m=>{m.reasoning_details[0].text='é';m.reasoning_content='e\u0301';});
 for(const change of changes){const e=minimaxEnvelope();change(e.choices[0].message);let decoded=0;const result=decodeFormalTeacherResponse(request('emotion'),canonical(e),()=>{decoded++;return true;});assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,'MESSAGE_FIELDS');assert.equal(result.usage.status,'REPORTED_VALID');assert.equal(result.reasoning,null);assert.equal(result.final,null);assert.equal(result.value,null);assert.equal(decoded,0);assert.ok(!JSON.stringify(result.diagnostic).includes('SYNTHETIC-PRIVATE'));}
 const oversized=minimaxEnvelope();oversized.choices[0].message.reasoning_details[0].text='x'.repeat(65537);assert.equal(decodeFormalTeacherResponse(request('emotion'),canonical(oversized),decoder).accepted,false);
});

test('DashScope input text subtotal preserves total usage and does not sum overlapping cache counts',async()=>{
 for(const role of ['chinese','independent-reviewer'] as const){
  const e=envelope(role);e.usage.prompt_tokens_details={cached_tokens:0,text_tokens:100};
  const result=await transport(()=>Promise.resolve(response(e)),role).submit(request(role),host());
  assert.equal(result.outcome,'VALIDATED');assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});
  for(const [text,cached]of [[60,90],[100,100],[0,0]]){e.usage.prompt_tokens_details={text_tokens:text,cached_tokens:cached};const decoded=decodeFormalTeacherResponse(request(role),canonical(e),decoder);assert.equal(decoded.accepted,true);assert.deepEqual(decoded.usage.tokens,{input:100,completion:20,reasoning:8});}
  delete e.usage.prompt_tokens_details.text_tokens;assert.equal(decodeFormalTeacherResponse(request(role),canonical(e),decoder).accepted,true);
 }
});

test('DashScope rejects invalid input text subtotal values and missing parent totals',()=>{
 for(const role of ['chinese','independent-reviewer'] as const){
  for(const value of [-1,0.5,Number.MAX_SAFE_INTEGER+1,'100',101,null,false]){const e=envelope(role);e.usage.prompt_tokens_details={cached_tokens:0,text_tokens:value};let decoded=0;const result=decodeFormalTeacherResponse(request(role),canonical(e),()=>{decoded++;return true;});assert.equal(result.accepted,false);assert.equal(result.value,null);assert.equal(decoded,0);assert.equal(result.diagnostic.stage,value===0.5||value===Number.MAX_SAFE_INTEGER+1?'ENVELOPE_JSON':'USAGE');}
  const e=envelope(role);e.usage.prompt_tokens_details={text_tokens:100};delete e.usage.prompt_tokens;const result=decodeFormalTeacherResponse(request(role),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.usage.status,'INVALID');assert.equal(result.diagnostic.stage,'USAGE');
 }
});

test('DashScope input subtotal is isolated by provider and detail location; other fields remain closed',()=>{
 for(const role of ['main','emotion','style'] as const){const e=envelope(role);e.usage.prompt_tokens_details={cached_tokens:0,text_tokens:100};const result=decodeFormalTeacherResponse(request(role),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,'USAGE');assert.equal(result.diagnostic.code,'UNKNOWN_FIELDS');assert.equal(result.usage.status,'INVALID');}
 for(const role of ['chinese','independent-reviewer'] as const){
  for(const change of [(e:any)=>e.usage.completion_tokens_details.text_tokens=20,(e:any)=>e.usage.prompt_tokens_details.audio_tokens=null,(e:any)=>e.usage.prompt_tokens_details.image_tokens=0,(e:any)=>e.usage.prompt_tokens_details.cache_creation={},(e:any)=>e.usage.prompt_tokens_details['SYNTHETIC-PRIVATE-KEY']='SYNTHETIC-PRIVATE-VALUE',(e:any)=>e.usage.text_tokens=100]){const e=envelope(role);e.usage.prompt_tokens_details={cached_tokens:0,text_tokens:100};change(e);const result=decodeFormalTeacherResponse(request(role),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,'USAGE');assert.equal(result.diagnostic.code,'UNKNOWN_FIELDS');assert.equal(result.diagnostic.unknownFieldCount,1);assert.ok(!JSON.stringify(result.diagnostic).includes('SYNTHETIC-PRIVATE'));}
 }
});

test('DashScope rejected model retains valid usage after input subtotal validation',()=>{
 for(const role of ['chinese','independent-reviewer'] as const){const e=envelope(role);e.usage.prompt_tokens_details={cached_tokens:90,text_tokens:60};e.model='SYNTHETIC wrong model';let decoded=0;const result=decodeFormalTeacherResponse(request(role),canonical(e),()=>{decoded++;return true;});assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,'MODEL_IDENTITY');assert.equal(result.usage.status,'REPORTED_VALID');assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});assert.equal(result.value,null);assert.equal(decoded,0);}
});

test('Together reasoning aliases accept absent, null, empty, single or exactly equal nonempty strings',()=>{
 const reason='SYNTHETIC reasoning 中文\n';
 for(const first of [undefined,null,'',reason])for(const second of [undefined,null,'',reason]){const e=envelope('style'),m=e.choices[0].message;delete m.reasoning;delete m.reasoning_content;if(first!==undefined)m.reasoning=first;if(second!==undefined)m.reasoning_content=second;const result=decodeFormalTeacherResponse(request('style'),canonical(e),decoder);assert.equal(result.accepted,true);assert.equal(result.reasoning,first||second||null);assert.equal(result.final,canonical(answer));assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});}
 for(const reason of [' ','é'.repeat(32768)]){const e=envelope('style');e.choices[0].message.reasoning=reason;e.choices[0].message.reasoning_content=reason;const result=decodeFormalTeacherResponse(request('style'),canonical(e),decoder);assert.equal(result.accepted,true);assert.equal(result.reasoning,reason);}
});

test('Together equal reasoning aliases produce one original reasoning artifact without extra tokens',async()=>{
 const e=envelope('style');e.choices[0].message.reasoning_content=e.choices[0].message.reasoning;const f=port();let decoded=0;
 const result=await transport(()=>Promise.resolve(response(e)),'style').submit(request('style'),host({artifacts:f.artifacts,decodeFinal:value=>{decoded++;assert.equal(canonical(value),canonical(answer));return true;}}));
 assert.equal(result.outcome,'VALIDATED');assert.equal(decoded,1);assert.equal(f.blobs.size,3);assert.equal(f.artifacts.read(result.reasoningRef!).toString(),e.choices[0].message.reasoning);assert.equal(f.artifacts.read(result.finalRef!).toString(),canonical(answer));assert.equal(f.artifacts.read(result.rawRef!).toString(),canonical(e));assert.deepEqual(result.usage.tokens,{input:100,completion:20,reasoning:8});
});

test('Together reasoning aliases reject malformed, oversized or conflicting strings without fallback',()=>{
 for(const key of ['reasoning','reasoning_content'])for(const value of [0,false,[],{},'\0','x'.repeat(65537),'é'.repeat(32769)]){const e=envelope('style');e.choices[0].message.reasoning=e.choices[0].message.reasoning_content='SYNTHETIC valid other alias';e.choices[0].message[key]=value;let decoded=0;const result=decodeFormalTeacherResponse(request('style'),canonical(e),()=>{decoded++;return true;});assert.equal(result.accepted,false);assert.equal(result.value,null);assert.equal(result.reasoning,null);assert.equal(result.final,null);assert.equal(decoded,0);assert.equal(result.diagnostic.stage,typeof value==='string'&&Buffer.byteLength(value)>65536?'ENVELOPE_JSON':'MESSAGE_FIELDS');}
 for(const [first,second]of [['SYNTHETIC-PRIVATE-FIRST','SYNTHETIC-PRIVATE-SECOND'],['same','same '],['same','\nsame'],['é','e\u0301']]){const e=envelope('style');e.choices[0].message.reasoning=first;e.choices[0].message.reasoning_content=second;const result=decodeFormalTeacherResponse(request('style'),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,'MESSAGE_FIELDS');assert.equal(result.usage.status,'REPORTED_VALID');assert.equal(result.reasoning,null);assert.equal(result.final,null);assert.equal(result.value,null);assert.ok(!JSON.stringify(result.diagnostic).includes('SYNTHETIC-PRIVATE'));}
});

test('Together aliases never replace final content or widen other providers and message fields',()=>{
 for(const content of [null,'','not JSON']){const e=envelope('style');e.choices[0].message.content=content;e.choices[0].message.reasoning=e.choices[0].message.reasoning_content=canonical(answer);let decoded=0;const result=decodeFormalTeacherResponse(request('style'),canonical(e),()=>{decoded++;return true;});assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,content==='not JSON'?'FINAL_JSON':'FINISH');assert.equal(result.value,null);assert.equal(decoded,0);}
 for(const role of ['main','emotion','chinese','independent-reviewer'] as const){const e=envelope(role);e.choices[0].message.reasoning=e.choices[0].message.reasoning_content;const result=decodeFormalTeacherResponse(request(role),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.diagnostic.stage,'MESSAGE_FIELDS');assert.equal(result.value,null);}
 const e=envelope('style');e.choices[0].message.reasoning_extra='SYNTHETIC-PRIVATE';const result=decodeFormalTeacherResponse(request('style'),canonical(e),decoder);assert.equal(result.accepted,false);assert.equal(result.diagnostic.code,'UNKNOWN_FIELDS');assert.equal(result.diagnostic.unknownFieldCount,1);assert.ok(!JSON.stringify(result.diagnostic).includes('reasoning_extra'));
});
