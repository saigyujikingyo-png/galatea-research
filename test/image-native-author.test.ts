import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceConfig, TextInstanceCloseReport, TextInstanceImageRequest } from '../src/text-instance-launcher.ts';
import type { StaticImageRequest, StaticImageWorker, StaticImageWorkerCall, StaticImageWorkerReceipt } from '../src/static-image-perception.ts';
import { hash } from '../src/wf1-json.ts';
import { scene } from './scene-authority-fixtures.ts';
import { admission, authorityConfig, configFor, decision, freePort, provision, scriptedRaw, tempRoot, until, VAULT_ID } from './fixtures/text-instance-launcher-child.ts';

const model=Object.freeze({id:'synthetic-image-model',version:'1'});
function receipt(call:StaticImageWorkerCall):string {
  const result:StaticImageWorkerReceipt={version:1,kind:'static_image_worker_receipt',workerId:'synthetic-image-worker',
    requestId:call.requestId,requestDigest:call.requestDigest,mediaSha256:call.mediaSha256,model:{...call.model},
    question:call.question,status:'COMPLETED',literalText:'synthetic private pixel claim'};
  return JSON.stringify(result);
}
function worker(process:StaticImageWorker['process']):StaticImageWorker {
  return Object.freeze({id:'synthetic-image-worker',model,generation:new AbortController().signal,process});
}
async function fixture(t:TestContext,image?:NonNullable<TextInstanceConfig['image']>) {
  const root=tempRoot(),keys=generateKeySet(),raw=scriptedRaw(),memory=admission();
  let instance:TextInstance|undefined;
  t.diagnostic('owned synthetic fixture: '+root);
  t.after(async()=>{await instance?.close();memory.close();});
  provision(root);
  const config:TextInstanceConfig={...configFor({mode:'create',root,keys,raw:raw.raw,memory,scopeId:null,
    port:await freePort(),maxCalls:2}),...(image===undefined?{}:{image})};
  instance=await launchTextInstance(config);
  return {root,keys,raw,memory,instance};
}
type Fixture=Awaited<ReturnType<typeof fixture>>;
async function prepared(f:Fixture) {
  const nativeId='synthetic-image-source',text='Synthetic image source for the local pixel fixture.';
  const root=f.instance.admitSelected({nativeId,exactText:text});
  f.instance.approveQuote({nativeId,sourceRef:root,exactText:text});
  const memory=f.instance.recall({query:text,limit:4})[0];assert(memory);
  const ref={id:memory.id,revision:memory.revision};
  f.instance.replaceContextGrant({purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',refs:[ref],read:true,choiceUse:true,disclosure:'NONE'});
  const selection=f.instance.select({goal:ref,adoptedConclusion:null,openQuestion:null,nextStep:null});
  f.raw.answer(decision('ENTER'));
  const enter=await f.instance.consider({requestId:'synthetic-enter',selection});
  assert.equal(enter.kind,'DECIDED');assert.equal(f.instance.snapshot().live.state,'PARTICIPATING');
  const epoch={id:memory.scopeId,generation:memory.generation,consentRevision:memory.consentRevision};
  const declarations=scene(epoch,root),bytes=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=','base64');
  const at=Date.now();
  return (id:string):TextInstanceImageRequest=>{
    const request:StaticImageRequest={version:1,kind:'static_image_request',id,epoch,sourceRefs:[root],
      media:{sha256:hash(bytes),modality:'image',acquisition:'synthetic',sourceRef:root,capturedAt:at,acquiredAt:at},
      validUntil:at+60_000,model,question:'Describe the synthetic pixel.',task:'caption',normalization:null};
    return {requestId:id,selection,requestJson:JSON.stringify(request),bytes,
      catalogJson:JSON.stringify(declarations.catalog),packetJson:JSON.stringify(declarations.packet)};
  };
}
function durableSafety(f:Fixture) {
  const authority=LocalSqliteAuthority.open(authorityConfig(f.root));
  try{
    const capacity=AnchoredVault.inspectCapacity({authority,vaultId:VAULT_ID,maxCalls:2,
      keys:{version:2,keyEpoch:f.keys.keyEpoch,storageDEK:Buffer.from(f.keys.storageDEK),ingressKey:Buffer.from(f.keys.ingressKey)}});
    assert.equal(capacity.status,'ACTIVE');assert(capacity.safety);
    return capacity.safety;
  }finally{authority.close();}
}

test('image is disabled without trusted launch configuration, before touching a request',async t=>{
  const f=await fixture(t);let reads=0;
  const request=Object.freeze({get requestId(){reads++;throw new Error('BODY_MUST_NOT_BE_READ');}}) as unknown as TextInstanceImageRequest;
  assert.deepEqual(await f.instance.imageOnce(request),{status:'NOT_STARTED',code:'IMAGE_DISABLED'});
  assert.equal(reads,0);assert.equal(f.raw.calls.length,0);assert.equal(f.instance.snapshot().live.callsConsumed,0);
});

test('one native image uses the remaining original allowance and returns only a private model claim',async t=>{
  let allowed=false,calls=0,validations=0;
  const f=await fixture(t,{worker:worker(call=>{
    calls++;call.validateBeforeUse();call.validateBeforeUse();return Promise.resolve(receipt(call));
  }),authorize:context=>{validations++;assert.equal(context.source.roots.length,1);return allowed;}});
  const request=await prepared(f),baseline=f.instance.snapshot().live;
  assert.deepEqual(await f.instance.imageOnce(request('synthetic-denied')),{status:'NOT_STARTED',code:'IMAGE_USE_DENIED'});
  assert.equal(calls,0);assert.equal(f.instance.snapshot().live.callsConsumed,1);
  assert.deepEqual(f.instance.reconcileReceipt('synthetic-denied'),{kind:'UNCHANGED',receipt:null});
  allowed=true;
  const result=await f.instance.imageOnce(request('synthetic-image'));
  assert.equal(result.status,'COMPLETED',JSON.stringify(result));if(result.status!=='COMPLETED')return;
  assert.equal(calls,1);assert(validations>1);assert.equal(result.observation.factAdmission,'NOT_ESTABLISHED');
  assert.equal(result.observation.authorization,'NOT_GRANTED');assert.equal(result.observation.declaration.evidence.literalText,'synthetic private pixel claim');
  assert.deepEqual(result.observation.declaration.retention,{mode:'none'});
  const after=f.instance.snapshot().live;
  assert.equal(after.callsConsumed,2);assert.equal(after.actualPending,false);assert.equal(after.logicalPending,false);
  assert.equal(after.state,'PARTICIPATING');assert.strictEqual(after.lastCycle,baseline.lastCycle);
  assert.equal(f.raw.calls.length,1,'image must not call the text provider');
  assert.deepEqual(f.instance.reconcileReceipt('synthetic-image'),{kind:'UNCHANGED',receipt:{state:'completed_no_output',reserved:true,deliveryId:null}});
});

test('synchronous close after the real claim commit waits for the original UNKNOWN finally',async t=>{
  const original=AnchoredVault.prototype.claim,closes:Promise<TextInstanceCloseReport>[]=[];
  let instance:TextInstance|undefined,intercepts=0,imageCalls=0;
  t.mock.method(AnchoredVault.prototype,'claim',function(this:AnchoredVault,id:string,fingerprint:string){
    const result=Reflect.apply(original,this,[id,fingerprint]);
    if(id==='synthetic-claim-close'){intercepts++;assert(instance);closes.push(instance.close());}
    return result;
  });
  const f=await fixture(t,{worker:worker(call=>{imageCalls++;return Promise.resolve(receipt(call));}),authorize:()=>true});
  instance=f.instance;
  const request=await prepared(f),result=await instance.imageOnce(request('synthetic-claim-close'));
  assert.equal(result.status,'UNKNOWN');assert.equal(intercepts,1);assert.equal(imageCalls,0);
  assert.equal(closes.length,1);await closes[0];assert.equal(instance.snapshot().state,'CLOSED');
  const durable=durableSafety(f);
  assert.equal(durable.unknownCount,1,'inspect before any boot could rewrite pending');assert.equal(durable.reserved,1);
});

test('close is latched before synchronous abort reentry and retains the original image witness',async t=>{
  const closes:Promise<TextInstanceCloseReport>[]=[];
  let instance:TextInstance|undefined,call:StaticImageWorkerCall|undefined,release!:(value:string)=>void;
  const physical=new Promise<string>(resolve=>{release=resolve;});
  t.after(()=>release('{}'));
  const f=await fixture(t,{worker:worker(input=>{
    call=input;assert(instance);
    input.signal.addEventListener('abort',()=>{closes.push(instance!.close());},{once:true});
    closes.push(instance.close());
    return physical;
  }),authorize:()=>true});
  instance=f.instance;
  const request=await prepared(f),result=await instance.imageOnce(request('synthetic-process-close'));
  assert.equal(result.status,'UNKNOWN');assert.equal(closes.length,2);assert.strictEqual(closes[0],closes[1]);
  const report=await closes[0];assert(report);assert.equal(report.physicalPendingAtClose,true);
  assert.equal(instance.snapshot().live.actualPending,true);assert.equal(durableSafety(f).unknownCount,1);
  assert(call);release(receipt(call));
  await until(()=>!instance!.snapshot().live.actualPending,'ORIGINAL_IMAGE_WITNESS_NOT_SETTLED');
  assert.equal(instance.snapshot().live.callsConsumed,2);assert.equal(instance.snapshot().state,'CLOSED');
});
