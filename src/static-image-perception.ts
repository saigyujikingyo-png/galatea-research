import { types } from 'node:util';
import { frozenCopy } from './curation-types.ts';
import { validateMultimodalObservation } from './multimodal-observation.ts';
import { canonical, fields, hash, integer, oneOf, parseJson, shape, text, Wf1Error } from './wf1-json.ts';
import { CoreError, fail } from './validation.ts';
import { bounded, timeoutMs as checkedTimeout } from './runtime.ts';
import { dispatchRawText } from './endogenous-text.ts';
import type { RawTextPort } from './raw-text-http.ts';
import type { Frozen } from './curation-types.ts';
import type { MultimodalObservationDeclaration, MultimodalObservationValidation } from './multimodal-observation.ts';
import type { SceneBinding, SceneConsumer, SceneFrame, SceneSourceAuthority, SceneSourceSnapshot } from './scene-authority-types.ts';
import { SceneAuthorityService } from './scene-authority.ts';
import { RawOperationPermit } from './interaction.ts';

export type StaticImageRequest = Pick<MultimodalObservationDeclaration,'id'|'epoch'|'sourceRefs'|'media'|'validUntil'> & {
  version:1; kind:'static_image_request'; model:{id:string;version:string}; question:string;
  task:'directed_qa'|'caption'; normalization:null|'NFC'|'NFKC';
};
export type ImageSourceCapability = Readonly<{
  service:SceneAuthorityService; binding:SceneBinding; consumer:SceneConsumer; frame:SceneFrame;
}>;
export type ImageSourceView = Frozen<{
  authority:SceneSourceAuthority; asOf:number; roots:SceneSourceSnapshot['roots'];
  frame:{barrier:number;revision:number};
}>;
export type ImageAuthorizationContext = Frozen<{
  phase:'before'|'after'; request:StaticImageRequest; requestDigest:string; source:ImageSourceView;
}>;
export type StaticImageWorkerCall = Readonly<{
  requestId:string;requestDigest:string;mediaSha256:string;model:Frozen<{id:string;version:string}>;
  question:string;task:'directed_qa'|'caption';bytes:Uint8Array;signal:AbortSignal;validateBeforeUse:()=>void;
}>;
export type StaticImageWorker = Readonly<{
  id:string;model:Readonly<{id:string;version:string}>;generation:AbortSignal;
  process:(call:StaticImageWorkerCall)=>Promise<string>;
}>;
export type StaticImageWorkerReceipt = {
  version:1;kind:'static_image_worker_receipt';workerId:string;requestId:string;requestDigest:string;
  mediaSha256:string;model:{id:string;version:string};question:string;
} & ({status:'COMPLETED';literalText:string}|{status:'UNKNOWN'|'FAILED'});
export type StaticImagePerceptionResult = Readonly<{
  status:'COMPLETED';observation:Extract<MultimodalObservationValidation,{ok:true}>;receiptSha256:string;requestDigest:string;
}> | Readonly<{status:'NOT_STARTED'|'REJECTED'|'UNKNOWN';code:string}>;
export type StaticImagePerceptionConfig = Readonly<{
  source:ImageSourceCapability;permit:RawOperationPermit;worker:StaticImageWorker;
  authorize:(context:ImageAuthorizationContext)=>unknown;requestJson:string;bytes:Uint8Array;timeoutMs:number;
}>;
export type StaticImagePerceptionOperation = Readonly<{
  execute:(signal:AbortSignal)=>Promise<StaticImagePerceptionResult>;
  snapshot:()=>Readonly<{state:'READY'|'RUNNING'|StaticImagePerceptionResult['status'];permitBusy:boolean}>;
}>;

/** Internal owner composition only. These hooks never enter the public request or config. */
export type AnchoredImageHooks = Readonly<{
  requestId:string;
  physicalDeadline:number;
  external<T>(operation:()=>T):T;
  prepared(digest:string,read:()=>void,tail:(wall:number)=>void):void;
  beforeProcess(read:()=>void,tail:(wall:number)=>void):void;
  validate(read:()=>void,tail:(wall:number)=>void):void;
  beforeOutput(read:()=>void,tail:(wall:number)=>void):void;
}>;
export type AnchoredImageWorkerBinding = Readonly<{
  assertCurrent():void;
  create(config:Omit<StaticImagePerceptionConfig,'worker'|'authorize'>,hooks:AnchoredImageHooks):StaticImagePerceptionOperation;
}>;

export const STATIC_IMAGE_LIMITS = Object.freeze({imageBytes:1_048_576,jsonBytes:65_536});
const nativeResolve=SceneAuthorityService.prototype.resolve, nativeRun=RawOperationPermit.prototype.run;
const permitActive=Object.getOwnPropertyDescriptor(RawOperationPermit.prototype,'active')!.get!;
const signalAborted=Object.getOwnPropertyDescriptor(AbortSignal.prototype,'aborted')!.get!;
const typedArray=Object.getPrototypeOf(Uint8Array.prototype) as object;
const arrayBuffer=Object.getOwnPropertyDescriptor(typedArray,'buffer')!.get!;
const arrayOffset=Object.getOwnPropertyDescriptor(typedArray,'byteOffset')!.get!;
const arrayLength=Object.getOwnPropertyDescriptor(typedArray,'byteLength')!.get!;
const bufferResizable=Object.getOwnPropertyDescriptor(ArrayBuffer.prototype,'resizable')!.get!;
const monotonicNow=performance.now.bind(performance);
const aborted=(signal:AbortSignal):boolean=>Reflect.apply(signalAborted,signal,[]) as boolean;
function signal(value:unknown):AbortSignal {
  if(!value || typeof value!=='object' || types.isProxy(value) || Object.getPrototypeOf(value)!==AbortSignal.prototype ||
    ['aborted','addEventListener','removeEventListener','throwIfAborted','constructor'].some(k=>Object.hasOwn(value,k))) fail('IMAGE_SIGNAL');
  try { Reflect.apply(signalAborted,value,[]); } catch { fail('IMAGE_SIGNAL'); }
  return value as AbortSignal;
}
function pngCopy(value:Uint8Array):Uint8Array {
  if(types.isProxy(value) || !types.isUint8Array(value) ||
    ![Uint8Array.prototype,Buffer.prototype].includes(Object.getPrototypeOf(value))) fail('IMAGE_BYTES');
  const backing=Reflect.apply(arrayBuffer,value,[]) as ArrayBuffer;
  if(types.isSharedArrayBuffer(backing) || Reflect.apply(bufferResizable,backing,[])) fail('IMAGE_BYTES');
  const length=Reflect.apply(arrayLength,value,[]) as number, offset=Reflect.apply(arrayOffset,value,[]) as number;
  integer(length,8,STATIC_IMAGE_LIMITS.imageBytes);
  const copy=new Uint8Array(length); Uint8Array.prototype.set.call(copy,new Uint8Array(backing,offset,length));
  if(![137,80,78,71,13,10,26,10].every((n,i)=>copy[i]===n)) fail('IMAGE_PNG_SIGNATURE');
  return copy;
}
function observation(request:Frozen<StaticImageRequest>,observedAt:number,literalText:string) {
  const {id,epoch,sourceRefs,media,validUntil,model,question,task,normalization}=request;
  return {version:1,kind:'multimodal_observation',id,epoch,sourceRefs,media,observedAt,validUntil,
    consent:{status:'UNKNOWN',purposes:[],receiptHash:null},retention:{mode:'none'},provenance:{kind:'derived',parents:[]},
    evidence:{kind:'model_claim',task,model,question,literalText,
      normalization:normalization===null ? null : {form:normalization,text:literalText.normalize(normalization)}}};
}
function requestValue(raw:string):Frozen<StaticImageRequest> {
  const r=shape(parseJson(raw,{bytes:STATIC_IMAGE_LIMITS.jsonBytes,depth:12,nodes:1024,stringBytes:8192}),
    ['version','kind','id','epoch','sourceRefs','media','validUntil','model','question','task','normalization']);
  if(r.version!==1 || r.kind!=='static_image_request') fail('IMAGE_REQUEST');
  oneOf(r.task,['directed_qa','caption']);if(r.normalization!==null)oneOf(r.normalization,['NFC','NFKC']);
  // Reuse the declaration validator for all shared fields. This sentinel is never exposed as an observation.
  const media=shape(r.media,['sha256','modality','acquisition','sourceRef','capturedAt','acquiredAt']);
  if(media.modality!=='image' || media.acquisition!=='synthetic') fail('IMAGE_SYNTHETIC_ONLY');
  const asOf=integer(media.acquiredAt), checked=validateMultimodalObservation(JSON.stringify(observation(r as StaticImageRequest,asOf,'pending')),asOf);
  if(!checked.ok) fail('IMAGE_REQUEST');
  return frozenCopy(r as StaticImageRequest);
}
function observeDenied(value:unknown):void {
  if(types.isPromise(value) && Object.getPrototypeOf(value)===Promise.prototype &&
    !Object.hasOwn(value,'constructor') && !Object.hasOwn(value,'then')) void Promise.prototype.then.call(value,()=>{},()=>{});
}
function errorCode(error:unknown):string {
  if(!error || typeof error!=='object' || types.isProxy(error))return 'IMAGE_FAILED';
  const prototype=Object.getPrototypeOf(error);
  if(prototype!==CoreError.prototype && prototype!==Wf1Error.prototype)return 'IMAGE_FAILED';
  const descriptor=Object.getOwnPropertyDescriptor(error,'code');
  return descriptor && Object.hasOwn(descriptor,'value') && typeof descriptor.value==='string' && /^[A-Z][A-Z0-9_]{0,63}$/.test(descriptor.value)
    ? descriptor.value : 'IMAGE_FAILED';
}

function pinWorker(workerObject:StaticImageWorker,authorize:StaticImagePerceptionConfig['authorize'],owned=false) {
  const worker=shape(workerObject,['id','model','generation','process']);
  const modelObject=worker.model,model=shape(modelObject,['id','version']);
  text(worker.id,128);text(model.id,256);text(model.version,256);
  if(typeof worker.process!=='function'||types.isProxy(worker.process)||typeof authorize!=='function'||types.isProxy(authorize)) fail('IMAGE_CALLBACK');
  const generation=signal(worker.generation),process=worker.process as StaticImageWorker['process'];
  const workerId=worker.id as string,pinnedModel=frozenCopy(model as {id:string;version:string});
  const current=()=>{
    const w=shape(workerObject,['id','model','generation','process']),m=shape(w.model,['id','version']);
    if(w.id!==workerId||w.generation!==generation||w.process!==process||(owned&&w.model!==modelObject)||
      m.id!==pinnedModel.id||m.version!==pinnedModel.version||aborted(generation)) fail('IMAGE_WORKER_CHANGED');
  };
  return {workerObject,workerId,pinnedModel,generation,process,authorize,current};
}

/** Pins the original object and functions at trusted launch, before any asynchronous setup. */
export function bindAnchoredImageWorker(config:Pick<StaticImagePerceptionConfig,'worker'|'authorize'>):AnchoredImageWorkerBinding {
  const c=shape(config,['worker','authorize']);
  const pinned=pinWorker(c.worker as StaticImageWorker,c.authorize as StaticImagePerceptionConfig['authorize'],true);
  return Object.freeze({assertCurrent:pinned.current,
    create:(input:Omit<StaticImagePerceptionConfig,'worker'|'authorize'>,hooks:AnchoredImageHooks)=>
      createImageOperation({...input,worker:pinned.workerObject,authorize:pinned.authorize},hooks,pinned)});
}

/** Explicit, single-use trusted-local seam. Only the injected worker owns image decoding/inference. */
export function createStaticImagePerception(config:StaticImagePerceptionConfig):StaticImagePerceptionOperation {
  return createImageOperation(config);
}
function createImageOperation(config:StaticImagePerceptionConfig,owner?:AnchoredImageHooks,pin?:ReturnType<typeof pinWorker>):StaticImagePerceptionOperation {
  const c=shape(config,['source','permit','worker','authorize','requestJson','bytes','timeoutMs']);
  const s=shape(c.source,['service','binding','consumer','frame']);
  if(!s.service || types.isProxy(s.service) || Object.getPrototypeOf(s.service)!==SceneAuthorityService.prototype ||
    !c.permit || types.isProxy(c.permit) || Object.getPrototypeOf(c.permit)!==RawOperationPermit.prototype) fail('IMAGE_NATIVE_REQUIRED');
  const source=Object.freeze({...s}) as ImageSourceCapability,permit=c.permit as RawOperationPermit;
  const busy=()=>Reflect.apply(permitActive,permit,[]) as boolean;
  try { busy(); } catch { fail('IMAGE_NATIVE_REQUIRED'); }
  const {workerObject,workerId,pinnedModel,generation,process,authorize,current:currentWorker}=
    pin??pinWorker(c.worker as StaticImageWorker,c.authorize as StaticImagePerceptionConfig['authorize']);
  const external=<T>(operation:()=>T):T=>owner?owner.external(operation):operation();
  const duration=checkedTimeout(c.timeoutMs as number);
  const request=requestValue(c.requestJson as string),inputBytes=c.bytes as Uint8Array;
  if(owner&&request.id!==owner.requestId)fail('IMAGE_REQUEST_ID_MISMATCH');
  if(canonical(request.model)!==canonical(pinnedModel)) fail('IMAGE_MODEL_MISMATCH');
  let state: 'READY'|'RUNNING'|StaticImagePerceptionResult['status']='READY', used=false;
  let sourceTime:{asOf:number;from:number|null;to:number|null}|null=null;
  const finish=(result:StaticImagePerceptionResult):StaticImagePerceptionResult=>{state=result.status;return Object.freeze(result);};
  const readSource=():ImageSourceView=>{
    const resolved=external(()=>Reflect.apply(nativeResolve,source.service,[source.binding,source.consumer,source.frame])) as ReturnType<SceneAuthorityService['resolve']>;
    if(!('data' in resolved) || resolved.info.operation!=='replace') fail('IMAGE_SOURCE_NOT_READY');
    const d=resolved.data;
    if(canonical(request.epoch)!==canonical({id:d.authority.id,generation:d.authority.generation,consentRevision:d.authority.consentRevision})) fail('IMAGE_SCOPE_MISMATCH');
    const order=(refs:readonly {id:string;revision:number}[])=>[...refs].sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0);
    if(canonical(order(request.sourceRefs))!==canonical(order(d.sources.map(x=>x.ref)))) fail('IMAGE_SOURCE_MISMATCH');
    const v=validateMultimodalObservation(JSON.stringify(observation(request,d.asOf,'pending')),d.asOf);
    if(!v.ok || v.freshness!=='CURRENT') fail('IMAGE_NOT_CURRENT');
    sourceTime={asOf:d.asOf,...d.view.packet.applicability};
    return frozenCopy({authority:d.authority,asOf:d.asOf,roots:d.sources,frame:{barrier:resolved.info.barrier,revision:resolved.info.revision}});
  };
  const operation:StaticImagePerceptionOperation=Object.freeze({
    snapshot:()=>Object.freeze({state,permitBusy:busy()}),
    async execute(callerSignal:AbortSignal):Promise<StaticImagePerceptionResult> {
      if(used)return Object.freeze({status:'NOT_STARTED',code:'ALREADY_USED'});
      used=true;const deadline=Math.min(monotonicNow()+duration,owner?.physicalDeadline??Infinity);
      const timeFence=()=>{if(monotonicNow()>=deadline)fail('INFERENCE_TIMEOUT');};
      let dispatched=false,workerBytes:Uint8Array|undefined,privateBytes:Uint8Array|undefined;
      let joined:AbortSignal|undefined,receiptText:string,requestDigest='',changedBytes=false;
      const wipe=()=>{for(const bytes of [workerBytes,privateBytes])try{if(bytes)Uint8Array.prototype.fill.call(bytes,0);}catch{/* detached worker buffer */}};
      try {
        joined=AbortSignal.any([signal(callerSignal),generation]);
        if(aborted(joined))fail('IMAGE_CANCELLED');currentWorker();
        const initial=readSource();if(busy())fail('INTERACTION_BACKPRESSURE');
        privateBytes=pngCopy(inputBytes);
        if(hash(privateBytes)!==request.media.sha256)fail('IMAGE_HASH_MISMATCH');
        workerBytes=new Uint8Array(privateBytes);
        requestDigest=hash(canonical({request,workerId,source:{authority:initial.authority,roots:initial.roots,frame:initial.frame},bytes:privateBytes.byteLength}));
        let checking=false,fenced=false;
        const current=(phase:'before'|'after',inner:AbortSignal):ImageSourceView=>{
          if(checking){fenced=true;fail('IMAGE_REENTRANT');}
          if(fenced||aborted(inner)||aborted(joined!))fail('IMAGE_CANCELLED');
          timeFence();checking=true;
          try {
            currentWorker();const before=readSource();timeFence();
            const allowed=external(()=>authorize(frozenCopy({phase,request,requestDigest,source:before})));
            if(allowed!==true){observeDenied(allowed);fail('IMAGE_USE_DENIED');}
            if(fenced||aborted(inner)||aborted(joined!))fail('IMAGE_CANCELLED');
            currentWorker();const after=readSource();timeFence();return after;
          } finally {checking=false;}
        };
        const tail=(inner:AbortSignal)=>(wall:number):void=>{
          currentWorker();timeFence();
          if(fenced||aborted(inner)||aborted(joined!))fail('IMAGE_CANCELLED');
          if(!Number.isSafeInteger(wall)||sourceTime===null||wall<sourceTime.asOf||
            (sourceTime.from!==null&&wall<sourceTime.from)||(sourceTime.to!==null&&wall>=sourceTime.to)||
            (request.validUntil!==null&&wall>=request.validUntil))fail('IMAGE_NOT_CURRENT');
        };
        if(owner){
          current('before',joined);
          external(()=>owner.prepared(requestDigest,()=>{current('before',joined!);},tail(joined!)));
        }
        state='RUNNING';
        timeFence();
        receiptText=await bounded(joined,Math.max(1,Math.ceil(deadline-monotonicNow())),inner=>{
          current('before',inner);
          const workerController=new AbortController();
          const cancel=()=>workerController.abort();
          inner.addEventListener('abort',cancel,{once:true});
          const facade:RawTextPort={generate:()=>{
            // Only a proven pre-process refusal gets a rejected native witness. A real
            // process throw/thenable below must keep the original bridge conservatively held.
            try{
              timeFence();
              if(owner)external(()=>owner.beforeProcess(()=>{current('before',inner);},tail(inner)));
            }catch{return Promise.reject(new CoreError(owner?'IMAGE_DISPATCH_REFUSED':'INFERENCE_TIMEOUT'));}
            dispatched=true;
            return external(()=>Reflect.apply(process,workerObject,[Object.freeze({requestId:request.id,requestDigest,mediaSha256:request.media.sha256,
              model:pinnedModel,question:request.question,task:request.task,bytes:workerBytes!,signal:workerController.signal,
              validateBeforeUse:()=>{
                if(owner)external(()=>owner.validate(()=>{current('before',inner);},tail(inner)));
                else current('before',inner);
              }})])) as Promise<string>;
          }};
          // The existing bridge owns a private native settlement witness. A thrown call or thenable stays held.
          return Reflect.apply(nativeRun,permit,[inner,()=>{
            const raw=dispatchRawText(facade,{decisionId:request.id,signal:inner,validateCurrent:()=>{current('before',inner);return true;}},[]);
            return raw.then(value=>{
              try{changedBytes=hash(workerBytes!)!==request.media.sha256;}catch{changedBytes=true;}
              return value;
            },error=>{if(dispatched)fail('IMAGE_WORKER_FAILED');throw error;}).finally(()=>{inner.removeEventListener('abort',cancel);wipe();});
          }]) as Promise<string>;
        });
        if(changedBytes)fail('IMAGE_BYTES_CHANGED');
        const r=fields(parseJson(receiptText,{bytes:STATIC_IMAGE_LIMITS.jsonBytes,depth:8,nodes:128,stringBytes:8192}),
          ['version','kind','workerId','requestId','requestDigest','mediaSha256','model','question','status'],['literalText']);
        const m=shape(r.model,['id','version']);
        if(r.version!==1||r.kind!=='static_image_worker_receipt'||r.workerId!==workerId||r.requestId!==request.id||
          r.requestDigest!==requestDigest||r.mediaSha256!==request.media.sha256||canonical(m)!==canonical(pinnedModel)||r.question!==request.question) fail('IMAGE_RECEIPT_MISMATCH');
        const resultStatus=oneOf(r.status,['COMPLETED','FAILED','UNKNOWN']);
        if(resultStatus!=='COMPLETED') {
          if(Object.hasOwn(r,'literalText'))fail('IMAGE_RECEIPT_INVALID');
          return finish({status:resultStatus==='UNKNOWN'?'UNKNOWN':'REJECTED',code:'IMAGE_WORKER_'+resultStatus});
        }
        const literal=text(r.literalText,8192),latest=current('after',joined);
        const output=validateMultimodalObservation(JSON.stringify(observation(request,latest.asOf,literal)),latest.asOf);
        if(!output.ok || output.freshness!=='CURRENT')fail('IMAGE_OUTPUT_INVALID');
        const receiptSha256=hash(canonical(r));
        if(owner)external(()=>owner.beforeOutput(()=>{current('after',joined!);},tail(joined!)));
        timeFence();if(aborted(joined))fail('IMAGE_CANCELLED');
        return finish({status:'COMPLETED',observation:output,receiptSha256,requestDigest});
      } catch(error) {
        if(!dispatched)wipe();
        const uncertain=dispatched&&(busy() || (joined!==undefined && aborted(joined)));
        return finish({status:!dispatched?'NOT_STARTED':uncertain?'UNKNOWN':'REJECTED',code:errorCode(error)});
      }
    },
  });
  return operation;
}
