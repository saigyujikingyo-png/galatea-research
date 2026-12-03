import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createStaticImagePerception } from '../src/static-image-perception.ts';
import type { StaticImageRequest, StaticImageWorkerCall, StaticImageWorkerReceipt, StaticImagePerceptionConfig } from '../src/static-image-perception.ts';
import { RawOperationPermit } from '../src/interaction.ts';
import { hash } from '../src/wf1-json.ts';
import { CoreError } from '../src/validation.ts';
import { ready, reset, replace, epoch } from './scene-authority-fixtures.ts';

function deferred<T>() {
  let resolve!:(value:T)=>void; const promise=new Promise<T>(yes=>{resolve=yes;}); return {promise,resolve};
}
function receipt(call:StaticImageWorkerCall,literalText='e\u0301 synthetic image claim'):string {
  const value:StaticImageWorkerReceipt={version:1,kind:'static_image_worker_receipt',workerId:'synthetic-worker',
    requestId:call.requestId,requestDigest:call.requestDigest,mediaSha256:call.mediaSha256,model:{...call.model},
    question:call.question,status:'COMPLETED',literalText};
  return JSON.stringify(value);
}
function fixture(t:TestContext) {
  const f=ready(t,'observation'),consumer=f.service.register(f.binding);reset(f.service,f.binding,consumer);
  const frame=replace(f.service,f.binding,consumer).frame;
  const bytes=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=','base64');
  const model={id:'synthetic-image-model',version:'1'},root={id:f.root.id,revision:f.root.revision};
  const request:StaticImageRequest={version:1,kind:'static_image_request',id:'synthetic-image-request',epoch:epoch(f.scope),sourceRefs:[root],
    media:{sha256:hash(bytes),modality:'image',acquisition:'synthetic',sourceRef:root,capturedAt:100_000,acquiredAt:100_000},
    validUntil:200_000,model,question:'Describe the synthetic test pixel.',task:'caption',normalization:'NFC'};
  const generation=new AbortController(),permit=new RawOperationPermit();let calls=0;
  const config:StaticImagePerceptionConfig={source:{service:f.service,binding:f.binding,consumer,frame},permit,bytes,
    worker:{id:'synthetic-worker',model,generation:generation.signal,process:async call=>{calls++;call.validateBeforeUse();return receipt(call);}},
    authorize:()=>true,requestJson:JSON.stringify(request),timeoutMs:500};
  return {...f,consumer,frame,bytes,request,generation,permit,config,calls:()=>calls};
}
const live=()=>new AbortController().signal;
function noBody(result:unknown) {assert.deepEqual(Object.keys(result as object).sort(),['code','status']);}

test('trusted synthetic image invocation yields only a derived declaration, with separate literal and normalization',async t=>{
  const f=fixture(t),original=Buffer.from(f.bytes),writes=f.persisted();let workerCopy:Uint8Array|undefined;
  const process=f.config.worker.process;
  const op=createStaticImagePerception({...f.config,worker:{...f.config.worker,process:call=>{workerCopy=call.bytes;return process(call);}}});
  const result=await op.execute(live());assert.equal(result.status,'COMPLETED');if(result.status!=='COMPLETED')return;
  const output=result.observation;
  assert.equal(output.authorization,'NOT_GRANTED');assert.equal(output.factAdmission,'NOT_ESTABLISHED');
  assert.equal(output.sourceAuthentication,'NOT_AUTHENTICATED');assert.equal(output.lineage,'NOT_VERIFIED');
  assert.equal(output.declaration.evidence.literalText,'e\u0301 synthetic image claim');
  assert.deepEqual(output.declaration.evidence.normalization,{form:'NFC',text:'é synthetic image claim'});
  assert.deepEqual(output.declaration.consent,{status:'UNKNOWN',purposes:[],receiptHash:null});
  assert.deepEqual(output.declaration.retention,{mode:'none'});assert.deepEqual(output.declaration.provenance,{kind:'derived',parents:[]});
  assert.equal(Object.isFrozen(output.declaration.evidence),true);assert.equal(f.calls(),1);
  assert.equal(f.persisted(),writes);assert.deepEqual(f.bytes,original);
  assert.ok(workerCopy);assert.ok(workerCopy.every(x=>x===0));assert.notEqual(workerCopy.buffer,f.bytes.buffer);
  assert.deepEqual(op.snapshot(),{state:'COMPLETED',permitBusy:false});
  assert.deepEqual(await op.execute(live()),{status:'NOT_STARTED',code:'ALREADY_USED'});assert.equal(f.calls(),1);
});

for(const mode of ['hash','source','expired','denied'] as const)test(`pre-dispatch ${mode} rejection performs no work`,async t=>{
  const f=fixture(t);let config=f.config;
  if(mode==='hash')f.request.media.sha256='f'.repeat(64);
  if(mode==='source')f.store.revoke(f.scope,f.root);
  if(mode==='expired')f.setWall(200_001);
  if(mode==='denied')config={...config,authorize:()=>false};
  const op=createStaticImagePerception({...config,requestJson:JSON.stringify(f.request)}),result=await op.execute(live());
  assert.equal(result.status,'NOT_STARTED');assert.equal(f.calls(),0);assert.equal(f.permit.active,false);noBody(result);
});

for(const phase of ['before','after'] as const)test(`revocation inside ${phase} authorization callback is rechecked`,async t=>{
  const f=fixture(t);let revoked=false;
  const op=createStaticImagePerception({...f.config,authorize:context=>{
    if(context.phase===phase&&!revoked){revoked=true;f.store.revoke(f.scope,f.root);}return true;
  }});
  const result=await op.execute(live());assert.equal(result.status,phase==='before'?'NOT_STARTED':'REJECTED');
  assert.equal(f.calls(),phase==='before'?0:1);assert.equal(f.permit.active,false);noBody(result);
});

test('worker receipt cannot substitute model identity, and worker mutation cannot change caller bytes',async t=>{
  for(const mutation of ['model','bytes'] as const){
    const f=fixture(t),original=Buffer.from(f.bytes);
    const worker={...f.config.worker,process:async (call:StaticImageWorkerCall)=>{
      const output=JSON.parse(receipt(call));if(mutation==='model')output.model.version='other';else call.bytes[9]=call.bytes[9]!^1;
      return JSON.stringify(output);
    }};
    const result=await createStaticImagePerception({...f.config,worker}).execute(live());
    assert.equal(result.status,'REJECTED');noBody(result);assert.deepEqual(f.bytes,original);assert.equal(f.permit.active,false);
  }
});

for(const end of ['cancel','timeout','generation'] as const)test(`${end} drops late body while shared permit follows actual promise settlement`,async t=>{
  const f=fixture(t),pending=deferred<string>(),entered=deferred<StaticImageWorkerCall>(),caller=new AbortController();
  const worker={...f.config.worker,process:(call:StaticImageWorkerCall)=>{entered.resolve(call);return pending.promise;}};
  const op=createStaticImagePerception({...f.config,worker,timeoutMs:end==='timeout'?25:500});
  const work=op.execute(caller.signal),call=await entered.promise;
  assert.deepEqual(op.snapshot(),{state:'RUNNING',permitBusy:true});
  if(end==='cancel')caller.abort();if(end==='generation')f.generation.abort();
  const result=await work;assert.equal(result.status,'UNKNOWN');noBody(result);
  assert.equal(f.permit.active,true);assert.equal(call.signal.aborted,true);assert.throws(()=>call.validateBeforeUse());
  const second=await createStaticImagePerception(f.config).execute(live());assert.equal(second.status,'NOT_STARTED');assert.equal(f.calls(),0);
  pending.resolve(receipt(call,'late body'));await f.permit.waitForIdle(live());
  assert.deepEqual(op.snapshot(),{state:'UNKNOWN',permitBusy:false});assert.ok(call.bytes.every(x=>x===0));noBody(result);
});

for(const kind of ['throw','thenable'] as const)test(`${kind} without a native lifetime witness stays held after logical timeout`,async t=>{
  const f=fixture(t);let called=0;
  const worker={...f.config.worker,process:((call:StaticImageWorkerCall)=>{
    called++;if(kind==='throw')throw new Error('synthetic dispatch outcome unknown');
    return {then:(yes:(value:string)=>void)=>yes(receipt(call))};
  }) as StaticImagePerceptionConfig['worker']['process']};
  const result=await createStaticImagePerception({...f.config,worker,timeoutMs:25}).execute(live());
  assert.equal(result.status,'UNKNOWN');assert.equal(called,1);assert.equal(f.permit.active,true);noBody(result);
});

test('settled UNKNOWN receipt releases physical permit but never becomes an observation',async t=>{
  const f=fixture(t),worker={...f.config.worker,process:async (call:StaticImageWorkerCall)=>{
    const value=JSON.parse(receipt(call));delete value.literalText;value.status='UNKNOWN';return JSON.stringify(value);
  }};
  const result=await createStaticImagePerception({...f.config,worker}).execute(live());
  assert.equal(result.status,'UNKNOWN');assert.equal(f.permit.active,false);noBody(result);
});
for(const phase of ['before-initial','before-dispatch','after'] as const)test(`original deadline survives synchronous ${phase} authorization`,async t=>{
  const f=fixture(t);let checks=0,blocked=false;
  const op=createStaticImagePerception({...f.config,timeoutMs:250,authorize:context=>{
    if(context.phase==='before')checks++;
    if(!blocked && (phase==='after'?context.phase==='after':context.phase==='before'&&checks===(phase==='before-initial'?1:2))){
      blocked=true;const until=performance.now()+275;while(performance.now()<until){/* deterministic synchronous trusted hook */}
    }
    return true;
  }});
  const result=await op.execute(live());assert.equal(blocked,true);
  assert.equal(result.status,phase==='after'?'REJECTED':'NOT_STARTED');assert.equal(f.calls(),phase==='after'?1:0);
  assert.equal(f.permit.active,false);noBody(result);
});

test('arbitrary native worker rejections and authorization errors are never unpacked',async t=>{
  for(const kind of ['worker-proxy','worker-code-getter','authorization-proxy'] as const){
    const f=fixture(t);let touches=0;
    const error=kind==='worker-code-getter'?new CoreError('NOT_PUBLIC'):
      new Proxy({}, {getPrototypeOf(){touches++;throw new Error('must not inspect');}});
    if(kind==='worker-code-getter')Object.defineProperty(error,'code',{get(){touches++;throw new Error('must not read');}});
    const config=kind==='authorization-proxy'?{...f.config,authorize:()=>{throw error;}}:
      {...f.config,worker:{...f.config.worker,process:()=>Promise.reject(error)}};
    const result=await createStaticImagePerception(config).execute(live());
    assert.equal(result.status,kind==='authorization-proxy'?'NOT_STARTED':'REJECTED');noBody(result);
    assert.equal(touches,0);assert.equal(f.permit.active,false);
  }
});