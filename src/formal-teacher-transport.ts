import { bounded } from './runtime.ts';
import { types } from 'node:util';
import { canonical,copyJson,hash,id,stop } from './wf1-json.ts';
import { artifactRef } from './wf1-contract.ts';
import { productionRetryAfter } from './wf1-provider.ts';
import { FORMAL_TEACHER_PROFILE,formalTeacherRoute,validateFormalTeacherRequest } from './formal-teacher-routes.ts';
import { decodeFormalTeacherResponse,formalDiagnostic } from './formal-teacher-response.ts';
import type { FormalTeacherCredential,FormalTeacherProvider,FormalTeacherRequest,FormalTeacherRole } from './formal-teacher-routes.ts';
import type { FormalDiagnostic,FormalFinalDecoder,FormalUsage } from './formal-teacher-response.ts';
import type { ArtifactPort } from './wf1-storage.ts';
import type { ArtifactRef,Json } from './wf1-types.ts';
import type { RegisterNativeCompletion } from './corpus-response-policy.ts';

export type FormalTeacherResult={outcome:'VALIDATED'|'FAILED'|'NOT_SENT'|'SUBMIT_UNKNOWN';diagnostic:FormalDiagnostic;transportLane:'NATIVE_FETCH'|'SYNTHETIC_FIXTURE';httpStatus:number|null;requestedModel:string;returnedModel:string|null;usage:FormalUsage;rawRef:ArtifactRef|null;reasoningRef:ArtifactRef|null;finalRef:ArtifactRef|null;value:Json|null;retryAfterMs:number|null;retryAfterStatus:'MISSING'|'VALID'|'INVALID'};
export type FormalTeacherHost={artifacts:ArtifactPort;signal:AbortSignal;decodeFinal:FormalFinalDecoder;authorizeSend:<T>(send:()=>T)=>T;registerNativeCompletion:RegisterNativeCompletion};

export type FormalGenerationBinding={
 version:'FormalGenerationBinding/0.1';transportLane:FormalTeacherResult['transportLane'];role:FormalTeacherRole;operation:'generate';
 provider:FormalTeacherProvider;endpoint:string;modelFamily:string;requestedModel:string;returnedModel:string;accountRef:string;
 request:{version:FormalTeacherRequest['version'];digest:string;profileDigest:string;payloadDigest:string;schemaDigest:string;bodyDigest:string};
 final:{artifact:ArtifactRef;bytes:number;digest:string;valueDigest:string};
};
export type FormalGenerationSnapshot={binding:FormalGenerationBinding;finalText:string};
export type FormalReviewSnapshot={binding:Omit<FormalGenerationBinding,'operation'>&{operation:'subject-review'|'independent-review'};finalText:string};
declare const generationSourceBrand:unique symbol;
export type FormalGenerationSource={readonly [generationSourceBrand]:true;readonly close:()=>void};
type CapturedFinal={ref:ArtifactRef;text:string;valueDigest:string};
type Generation={snapshot:FormalGenerationSnapshot|FormalReviewSnapshot;artifacts:ArtifactPort;put:ArtifactPort['put'];read:ArtifactPort['read'];readFinal:()=>Buffer};
type GenerationHandle={generation:Generation;assertCurrent:()=>void;closed:boolean;busy:boolean};
const generationHandles=new WeakMap<FormalGenerationSource,GenerationHandle>();
function freeze<T>(value:T):T{if(value!==null&&typeof value==='object'){Object.values(value).forEach(freeze);Object.freeze(value);}return value;}
function refuseAsync(value:unknown):void{if(types.isPromise(value))void Promise.prototype.then.call(value,undefined,()=>{});}
function rights(state:GenerationHandle):void{
 if(state.closed)stop('FCI_SOURCE_CLOSED');
 const result:unknown=state.assertCurrent();
 if(result!==undefined){refuseAsync(result);stop('FCI_CURRENT_RIGHTS');}
 if(state.closed)stop('FCI_SOURCE_CLOSED');
}
/** Registered identity lookup only; there is deliberately no public issuer or
 * registration callback. The synchronous visitor gets final text, never a port
 * or reasoning. All failures, including storage failures, close this handle. */
export function withFormalGenerationSource<T>(source:FormalGenerationSource,visit:(snapshot:FormalGenerationSnapshot,check:()=>void)=>T,destination?:ArtifactPort):T{
 const state=generationHandles.get(source);if(!state)stop('FCI_SOURCE_IDENTITY');
 return visitResult(state,(snapshot,check)=>visit(snapshot as FormalGenerationSnapshot,check),destination);
}
function visitResult<T>(state:GenerationHandle,visit:(snapshot:Generation['snapshot'],check:()=>void)=>T,destination?:ArtifactPort):T{
 if(state.busy){state.closed=true;stop('FCI_SOURCE_REENTRANT');}
 state.busy=true;let active=true;
 const check=()=>{
  try{
   if(!active)stop('FCI_SOURCE_CLOSED');
   rights(state);
   const bytes=state.generation.readFinal();
   rights(state);
   const final=state.generation.snapshot;
   if(!bytes.equals(Buffer.from(final.finalText,'utf8'))||bytes.length!==final.binding.final.bytes||hash(bytes)!==final.binding.final.digest)stop('FCI_SOURCE_CHANGED');
  }catch(error){state.closed=true;throw error;}
 };
 try{
  if(destination&&(destination===state.generation.artifacts||destination.put===state.generation.put||destination.read===state.generation.read))stop('FCI_SEPARATE_ARTIFACT_PORT');
  check();const result=visit(state.generation.snapshot,check);
  if(types.isPromise(result)||result!==null&&typeof result==='object'&&typeof (result as {then?:unknown}).then==='function'){refuseAsync(result);stop('FCI_SYNCHRONOUS');}
  check();return result;
 }catch(error){state.closed=true;throw error;}
 finally{active=false;state.busy=false;}
}
export function readFormalGenerationSource(source:FormalGenerationSource):FormalGenerationSnapshot{return withFormalGenerationSource(source,snapshot=>snapshot);}
type Credential={accountRef:string;key:string};
/** Callable transport seam only. The existing trusted runner must still own
 * intent/consume/settle, account leases, source gates and role-quality decisions.
 * A successful host callback is not represented as durable once authorization. */
export class FormalTeacherTransport{
 #credentials:Partial<Record<FormalTeacherCredential,Credential>>={};#fetch:typeof fetch;#busy=false;#lane:'NATIVE_FETCH'|'SYNTHETIC_FIXTURE';#wallNow:()=>number;
 #generations=new WeakMap<object,Generation>();
 #reviews=new WeakMap<object,Generation>();
 constructor(credentials:Partial<Record<FormalTeacherCredential,Credential>>,dependencies:{fetch?:typeof fetch;wallNow?:()=>number}={}){
  for(const [name,value]of Object.entries(credentials)){
   if(!['deepseek','minimax','qwen','together_ai'].includes(name)||!value||typeof value.key!=='string'||!value.key.length||value.key.length>4096||/[^\x21-\x7e]/.test(value.key))stop('FTR_CREDENTIAL');
   id(value.accountRef);this.#credentials[name as FormalTeacherCredential]={accountRef:value.accountRef,key:value.key};
  }
  const injectedFetch=dependencies.fetch;
  this.#fetch=injectedFetch??fetch;this.#lane=injectedFetch?'SYNTHETIC_FIXTURE':'NATIVE_FETCH';this.#wallNow=dependencies.wallNow??Date.now;
 }
 get nativeOperationSettled(){return !this.#busy;}
 /** Trusted host current read/retain/purpose gate, not author authentication.
  * A copied result or a result from another transport cannot open this source. */
 openGenerationSource(result:FormalTeacherResult,assertCurrent:()=>void):FormalGenerationSource{
  const generation=this.#generations.get(result);if(!generation)stop('FCI_RESULT_IDENTITY');
  if(typeof assertCurrent!=='function')stop('FCI_CURRENT_RIGHTS');
  artifactRef(generation.snapshot.binding.final.artifact);
  const state:GenerationHandle={generation,assertCurrent,closed:false,busy:false};
  const source=Object.freeze({close(){state.closed=true;}}) as unknown as FormalGenerationSource;
  generationHandles.set(source,state);readFormalGenerationSource(source);return source;
 }
 /** Review identity is issued only by this instance's actual settled submit.
  * This is a final-only synchronous read scope, never a public registration API. */
 withValidatedReview<T>(result:FormalTeacherResult,request:FormalTeacherRequest,assertCurrent:()=>void,visit:(snapshot:FormalReviewSnapshot,check:()=>void)=>T):T{
  const generation=this.#reviews.get(result);if(!generation||generation.snapshot.binding.request.digest!==hash(canonical(validateFormalTeacherRequest(request))))stop('FCI_RESULT_IDENTITY');
  this.#reviews.delete(result);if(typeof assertCurrent!=='function')stop('FCI_CURRENT_RIGHTS');
  return visitResult({generation,assertCurrent,closed:false,busy:false},(snapshot,check)=>visit(snapshot as FormalReviewSnapshot,check));
 }
 async submit(input:FormalTeacherRequest,host:FormalTeacherHost):Promise<FormalTeacherResult>{
  // Nothing can be consumed before complete local binding and capability validation.
  const request=validateFormalTeacherRequest(input),route=formalTeacherRoute(request.input.role),credential=this.#credentials[route.credential];
  if(!credential||credential.accountRef!==request.input.accountRef)stop('FTR_CREDENTIAL_ACCOUNT');
  if(!host||!(host.signal instanceof AbortSignal)||typeof host.authorizeSend!=='function'||typeof host.decodeFinal!=='function'||typeof host.registerNativeCompletion!=='function'||typeof host.artifacts?.put!=='function'||typeof host.artifacts?.read!=='function')stop('FTR_HOST');
  if(this.#busy)stop('FTR_IN_FLIGHT');
  // Capture the actual capabilities before any await or host callback. Later
  // replacement of the host object/methods cannot substitute the source port.
  const artifacts=host.artifacts,put=artifacts.put,read=artifacts.read;
  host={artifacts:Object.freeze({put:put.bind(artifacts),read:read.bind(artifacts)}),signal:host.signal,decodeFinal:host.decodeFinal,authorizeSend:host.authorizeSend.bind(host),registerNativeCompletion:host.registerNativeCompletion.bind(host)};
  const base:FormalTeacherResult={outcome:'NOT_SENT',diagnostic:formalDiagnostic('REQUEST'),transportLane:this.#lane,httpStatus:null,requestedModel:route.model,returnedModel:null,usage:{status:'UNKNOWN',tokens:null},rawRef:null,reasoningRef:null,finalRef:null,value:null,retryAfterMs:null,retryAfterStatus:'MISSING'};
  this.#busy=true;let operation:Promise<FormalTeacherResult>|undefined,captured:CapturedFinal|undefined;
  try{
   host.registerNativeCompletion(()=>this.nativeOperationSettled);
   const result=await bounded(host.signal,FORMAL_TEACHER_PROFILE.requestMs,signal=>{
    operation=this.#request(request,credential.key,host,signal,base,final=>{captured=final;}).finally(()=>{this.#busy=false;});return operation;
   });
   // #request's asynchronous body cancellation has actually settled, and bounded
   // returned this success (not an earlier timeout/UNKNOWN). Only this path issues.
   // A later caller abort denies a new capability; it must not rewrite an
   // already observed successful completion into UNKNOWN or imply another send.
   if(result.outcome==='VALIDATED'&&request.input.operation!=='curriculum'&&captured&&!host.signal.aborted){
    const final=captured;
    const binding:Generation['snapshot']['binding']={version:'FormalGenerationBinding/0.1',transportLane:this.#lane,role:request.input.role,operation:request.input.operation,provider:route.provider,endpoint:route.endpoint,modelFamily:route.modelFamily,requestedModel:route.model,returnedModel:route.model,accountRef:request.input.accountRef,
     request:{version:request.version,digest:hash(canonical(request)),profileDigest:request.profileDigest,payloadDigest:request.payloadDigest,schemaDigest:request.schemaDigest,bodyDigest:request.bodyDigest},
     final:{artifact:final.ref,bytes:Buffer.byteLength(final.text),digest:hash(final.text),valueDigest:final.valueDigest}};
    const registry=request.input.operation==='generate'?this.#generations:this.#reviews;
    registry.set(result,{snapshot:freeze({binding,finalText:final.text}) as Generation['snapshot'],artifacts,put,read,readFinal:()=>Buffer.from(read.call(artifacts,final.ref))});
   }
   return result;
  }catch{return {...base,value:null,diagnostic:formalDiagnostic(base.outcome==='NOT_SENT'?'AUTHORIZATION':'TRANSPORT',host.signal.aborted?'ABORTED':'UNKNOWN')};}
  finally{if(!operation)this.#busy=false;}
 }
 async #request(request:FormalTeacherRequest,key:string,host:FormalTeacherHost,signal:AbortSignal,base:FormalTeacherResult,capture:(final:CapturedFinal)=>void):Promise<FormalTeacherResult>{
  const route=formalTeacherRoute(request.input.role);let pending:Promise<Response>|undefined,gateOpen=true,gateValid=false,gateViolation=false,sendStarted=false,response:Response|undefined,reader:ReadableStreamDefaultReader<Uint8Array>|undefined,cancellation:Promise<void>|undefined;
  const cancel=()=>cancellation??=reader!.cancel();
  const stage=(name:FormalDiagnostic['stage'],code:FormalDiagnostic['code']='REJECTED')=>{base.diagnostic=formalDiagnostic(name,code);};
  const put=(kind:string,bytes:string|Uint8Array):ArtifactRef=>{stage('ARTIFACT_WRITE');const ref=freeze(copyJson(host.artifacts.put(kind,bytes))) as ArtifactRef;if(ref.kind!==kind||ref.partition!=='train'||!Buffer.from(host.artifacts.read(ref)).equals(Buffer.from(bytes)))stop('FTR_ARTIFACT');return ref;};
  try{
   stage('AUTHORIZATION');signal.throwIfAborted();
   try{
    const authorized=host.authorizeSend(()=>{
     if(!gateOpen||sendStarted){gateViolation=true;stop('FTR_AUTHORIZATION');}signal.throwIfAborted();sendStarted=true;base.outcome='SUBMIT_UNKNOWN';stage('TRANSPORT','UNKNOWN');
     // Start fetch synchronously while the host source/consume fence is open.
     // A synchronous throw becomes the same tracked rejection, not a fresh send.
     try{pending=Promise.resolve(this.#fetch(route.endpoint,{method:'POST',redirect:'error',headers:{'content-type':'application/json',accept:'application/json','accept-encoding':'identity','user-agent':FORMAL_TEACHER_PROFILE.userAgent,authorization:'Bearer '+key},body:request.body,signal}));}
     catch{pending=Promise.reject(new Error('FTR_NATIVE_START'));}return pending;
    });
    gateValid=!gateViolation&&pending!==undefined&&authorized===pending;
    // A mistaken async host wrapper is refused; consume its rejection silently.
    if(authorized instanceof Promise&&authorized!==pending)void authorized.catch(()=>{});
   }catch{stage('AUTHORIZATION');stop('FTR_AUTHORIZATION');}finally{gateOpen=false;}
   if(!pending)stop('FTR_AUTHORIZATION');
   response=await pending;if(response.body)reader=response.body.getReader();
   if(!gateValid){stage('AUTHORIZATION');stop('FTR_AUTHORIZATION');}signal.throwIfAborted();
   base.httpStatus=Number.isInteger(response.status)&&response.status>=100&&response.status<=599?response.status:null;
   if(response.status===429)Object.assign(base,productionRetryAfter(response.headers.get('retry-after'),this.#wallNow()));
   stage('HEADERS');const declared=response.headers.get('content-length');
   if(declared!==null&&(!/^\d+$/.test(declared)||!Number.isSafeInteger(Number(declared))||Number(declared)>FORMAL_TEACHER_PROFILE.responseBytes)){stage('HEADERS','LIMIT');stop('FTR_LIMIT');}
   if(!reader)stop('FTR_BODY');
   const chunks:Uint8Array[]=[];let bytes=0;
   const abort=()=>{void cancel().catch(()=>{});};signal.addEventListener('abort',abort,{once:true});
   try{while(true){stage('TRANSPORT','UNKNOWN');signal.throwIfAborted();const part=await reader.read();signal.throwIfAborted();if(part.done)break;bytes+=part.value.byteLength;if(bytes>FORMAL_TEACHER_PROFILE.responseBytes){stage('HEADERS','LIMIT');stop('FTR_LIMIT');}chunks.push(part.value);}}
   finally{signal.removeEventListener('abort',abort);}
   const raw=Buffer.concat(chunks);if(raw.length)base.rawRef=put('provider-raw',raw);
   stage('HTTP');if(response.status!==200)stop('FTR_HTTP');
   stage('HEADERS');if(!/^application\/json(?:;|$)/i.test(response.headers.get('content-type')??'')||declared!==null&&Number(declared)!==raw.length)stop('FTR_HEADERS');
   stage('ENVELOPE_JSON');const decoded=decodeFormalTeacherResponse(request,new TextDecoder('utf-8',{fatal:true}).decode(raw),host.decodeFinal);
   // Detach from objects a trusted decoder may have retained before artifact
   // callbacks or asynchronous cleanup can run. Public result mutation is inert.
   const value=copyJson(decoded.value),valueDigest=hash(canonical(value));
   base.usage=decoded.usage;base.returnedModel=decoded.returnedModel;
   if(decoded.reasoning)base.reasoningRef=put('native-reasoning',decoded.reasoning);
   if(decoded.final)base.finalRef=put('native-final',decoded.final);
   base.diagnostic=decoded.diagnostic;signal.throwIfAborted();
   if(decoded.accepted&&base.finalRef&&decoded.final)capture({ref:base.finalRef,text:decoded.final,valueDigest});
   return {...base,outcome:decoded.accepted?'VALIDATED':'FAILED',value};
  }catch{
   // If authorization throws after invoking send, wait for that original native
   // operation and cancel its body before allowing any later use of this instance.
   if(pending&&!response)try{response=await pending;if(response.body)reader=response.body.getReader();}catch{/* Fixed diagnostic only. */}
   return {...base,outcome:base.outcome==='NOT_SENT'?'NOT_SENT':!gateValid||signal.aborted||!response||base.diagnostic.stage==='TRANSPORT'?'SUBMIT_UNKNOWN':'FAILED',value:null};
  }finally{if(reader)try{await cancel();}catch{/* Permit stays held until cancellation has settled. */}}
 }
}
