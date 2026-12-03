import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { appendFileSync, lstatSync, mkdtempSync, realpathSync, rmSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { tmpdir } from 'node:os';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { SceneAuthorityService } from '../src/scene-authority.ts';
import { RawOperationPermit } from '../src/interaction.ts';
import { createStaticImagePerception } from '../src/static-image-perception.ts';
import type { StaticImageRequest, StaticImageWorkerCall, StaticImagePerceptionResult, ImageSourceCapability } from '../src/static-image-perception.ts';
import { proposeMultimodalLearning, type MultimodalLearningProposal } from '../src/multimodal-learning-adapter.ts';
import type { CurationPolicy } from '../src/curation-rules.ts';
import type { Epoch, SourceRef } from '../src/contracts.ts';
import { CoreError } from '../src/validation.ts';
import { hash } from '../src/wf1-json.ts';
import { epoch, scene, reset, replace } from './scene-authority-fixtures.ts';
import { admission, decision, emptySlots, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

// Composition-only coverage missing from c507's declaration fixtures and f303's worker tests.
// The explicit fixture Store job below publishes a belief; worker output grants no publication,
// learning or RECALL authority. No network listener, decoder, actual model or device is used.
const policy:CurationPolicy={version:1,curationVersion:'synthetic-worker-recall',annotationVersion:'synthetic-worker-recall',
  selectionVersion:'synthetic-worker-recall',cutoff:200_000};
const grant=(refs:readonly SourceRef[]=[])=>({purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const,
  refs,read:true as const,choiceUse:true as const,disclosure:'NONE' as const});
const code=(expected:string)=>(error:unknown)=>error instanceof CoreError && error.code===expected;
type Completed=Extract<StaticImagePerceptionResult,{status:'COMPLETED'}>;
function completed(result:StaticImagePerceptionResult):Completed {
  if(result.status!=='COMPLETED')assert.fail(JSON.stringify(result));return result;
}
function deferred<T>() {let resolve!:(value:T)=>void;const promise=new Promise<T>(yes=>{resolve=yes;});return {promise,resolve};}

function fixture(t:TestContext,learning:boolean) {
  const parent=realpathSync(process.env.GALATEA_SYNTHETIC_TEST_ROOT??tmpdir());
  assert(!parent.toLowerCase().includes('onedrive'));
  const root=mkdtempSync(join(parent,'perception-recall-')),owned=realpathSync(root),inode=lstatSync(root);
  if(process.env.GALATEA_SYNTHETIC_TEST_ROOT)appendFileSync(join(parent,'created-roots.jsonl'),JSON.stringify({root:owned})+'\n');
  const keys=generateKeySet(),clock=createManualLiveChoiceClock(100_000),memory=admission();
  const authority=LocalSqliteAuthority.create({directory:join(root,'authority'),authorityId:'synthetic-worker-recall',custodyDomain:'synthetic-worker-recall-authority'});
  const vault=AnchoredVault.create({directory:join(root,'vault'),vaultId:'synthetic-worker-recall',identity:'synthetic-worker-recall',
    storageDomain:'synthetic-worker-recall-storage',authority,keys},16,{clock:{wall:clock.read,monotonic:clock.read}});
  const store=vault.store;let scope=store.setLearningConsent(store.ensureScope(WHO),learning),clean=false;
  const proposals:MultimodalLearningProposal[]=[],owners:Array<{close():Promise<void>}>=[],releases:Array<()=>void>=[];
  const operations:Promise<StaticImagePerceptionResult>[]=[],permits:RawOperationPermit[]=[],sources:ImageSourceCapability[]=[];
  t.after(async()=>{
    try {
      for(const release of releases)release();await Promise.allSettled(operations);
      await until(()=>permits.every(permit=>!permit.active),'IMAGE_LIFETIME_NOT_SETTLED');
      for(const proposal of proposals)proposal.close();
      for(const owner of owners)await owner.close();
      for(const source of sources)source.service.unbind(source.binding);
      vault.close();authority.close();memory.close();keys.storageDEK.fill(0);keys.ingressKey.fill(0);
      if(!clean||t.signal.aborted){t.diagnostic(`PERCEPTION_RECALL_TEMP_RETAINED: ${owned}`);return;}
      assert.equal(realpathSync(root),owned);assert.equal(dirname(owned),parent);
      assert.match(basename(owned),/^perception-recall-[A-Za-z0-9]+$/u);
      const current=lstatSync(owned);assert(current.isDirectory()&&!current.isSymbolicLink());
      assert.equal(current.dev,inode.dev);assert.equal(current.ino,inode.ino);rmSync(owned,{recursive:true});
    } catch(error){t.diagnostic(`PERCEPTION_RECALL_TEMP_RETAINED: ${owned}`);throw error;}
  });
  const received=store.acceptEvent(scope,{source:'synthetic-worker-recall',eventKey:'selected-png',evidence:{
    speakerId:'synthetic-sensor',speakerRole:'sensor',mode:'observation',selectedText:'SYNTHETIC selected PNG fixture; no depicted facts established',occurredAt:99_999}});
  const mediaRoot={id:received.id,revision:1};
  // Explicit trusted fixture publication, not behavior of the worker or quarantine adapter.
  function publish(statement:string,at:Epoch=scope):SourceRef {
    clock.advanceTo(clock.read()+1);
    const job=store.beginJob(at,[mediaRoot]),lease=store.claimLease(at,job.id);
    store.propose(at,job.id,lease.token,{kind:'belief',basis:'inference',statement,validFrom:null,validTo:190_000});
    return {id:store.publish(at,job.id,lease.token).id,revision:1};
  }
  const seed=publish('SYNTHETIC metadata selection seed, not image contents');
  function source():ImageSourceCapability {
    const declarations=scene(scope,mediaRoot,'observation'),service=new SceneAuthorityService(store);
    const binding=service.bind({epoch:epoch(scope),publishedRefs:[seed],catalogJson:JSON.stringify(declarations.catalog)});
    service.stage(binding,JSON.stringify(declarations.packet));const consumer=service.register(binding);reset(service,binding,consumer);
    const capability={service,binding,consumer,frame:replace(service,binding,consumer).frame};sources.push(capability);return capability;
  }
  function image(source:ImageSourceCapability,id:string,task:'caption'|'directed_qa') {
    const bytes=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=','base64');
    const model={id:'synthetic-local-image-worker',version:'1'},lifetime=deferred<string>(),entered=deferred<StaticImageWorkerCall>();
    const request:StaticImageRequest={version:1,kind:'static_image_request',id,epoch:epoch(scope),sourceRefs:[mediaRoot],
      media:{sha256:hash(bytes),modality:'image',acquisition:'synthetic',sourceRef:mediaRoot,capturedAt:clock.read(),acquiredAt:clock.read()},
      validUntil:180_000,model,question:'What does this synthetic worker claim?',task,normalization:'NFC'};
    const permit=new RawOperationPermit();permits.push(permit);let call:StaticImageWorkerCall|undefined,calls=0;
    const operation=createStaticImagePerception({source,permit,requestJson:JSON.stringify(request),bytes,timeoutMs:5_000,authorize:()=>true,
      worker:{id:'synthetic-local-image-worker',model,generation:new AbortController().signal,process(input){
        input.validateBeforeUse();calls++;call=input;entered.resolve(input);return lifetime.promise;
      }}});
    const receipt=(literalText:string)=>{assert.ok(call);return JSON.stringify({version:1,kind:'static_image_worker_receipt',
      workerId:'synthetic-local-image-worker',requestId:call.requestId,requestDigest:call.requestDigest,mediaSha256:call.mediaSha256,
      model:call.model,question:call.question,status:'COMPLETED',literalText});};
    releases.push(()=>lifetime.resolve('{}'));
    return {operation,permit,entered:entered.promise,request,calls:()=>calls,
      start(){const work=operation.execute(t.signal);operations.push(work);return work;},
      receipt,settle:(value:string)=>lifetime.resolve(value)};
  }
  async function observe(source:ImageSourceCapability,id:string,task:'caption'|'directed_qa',literal:string) {
    const step=image(source,id,task),work=step.start();await step.entered;
    step.settle(step.receipt(literal));const result=completed(await work);assert.equal(step.permit.active,false);return result;
  }
  function prepare(ref:SourceRef,result:Completed,at:Epoch=scope) {
    const proposal=proposeMultimodalLearning(store,{epoch:at,publishedRef:ref,policy},JSON.stringify(result.observation.declaration));
    proposals.push(proposal);return proposal;
  }
  function host() {
    const run=store.beginRun(scope),script=scriptedRaw(),service=createChatHttpService({publicOrigin:'https://localhost:7777',
      sender:{id:'sender',displayName:'Synthetic sender'},channel:{id:'channel',displayName:'Synthetic channel'}});
    const control=createAnchoredSelectedTextControl({vault,run,identity:WHO,
      sourceBinding:{namespace:'synthetic-worker-recall',speakerId:'external',speakerRole:'third_party',mode:'quotation'},
      permissions:{admit:false,publishQuote:false,recall:true,correct:false,revoke:false}});
    const worker=createAnchoredLiveChoiceWorker({vault,raw:script.raw,memory,limits:{total:16,hourly:16,daily:16}});
    const live=createAnchoredPublishedMemoryLiveDeliveryHost({worker,run,identity:WHO,service,
      route:{lease:'synthetic-worker-recall-route',senderId:'sender',channelId:'channel',decide:true,takeInput:false,express:true},
      contextGrant:grant(),timeoutMs:5_000},control);
    let closed=false;
    const owner={live,script,async close(){if(closed)return;live.close();control.close();service.owner.close();
      await until(()=>!live.snapshot().actualPending);closed=true;},
      async enter(id:string){script.answer(decision('ENTER'));
        assert.equal((await live.consider({requestId:id,selection:live.select(emptySlots())})).kind,'DECIDED');
        await until(()=>!live.snapshot().actualPending);},
      async recall(id:string){script.answer(JSON.stringify({version:1,option:'RECALL'}));
        const result=await live.considerSeven({requestId:id,selection:live.select(emptySlots()),recall:{query:'violet',limit:1}});
        await until(()=>!live.snapshot().actualPending);assert.equal(result.kind,'SELECTED');
        if(result.kind!=='SELECTED'||result.option!=='RECALL')assert.fail('RECALL_NOT_SELECTED');return result.candidates;}};
    owners.push(owner);return owner;
  }
  return {store,mediaRoot,publish,source,image,observe,prepare,host,current:()=>scope,
    learning(allowed:boolean){scope=store.setLearningConsent(scope,allowed);return scope;},complete(){clean=true;}};
}
function attributed(f:ReturnType<typeof fixture>,result:Completed,ref:SourceRef,task:'caption'|'directed_qa',literal:string) {
  const declaration=result.observation.declaration;
  assert.equal(declaration.evidence.kind,'model_claim');assert.equal(declaration.evidence.task,task);
  assert.equal(declaration.evidence.literalText,literal);assert.deepEqual(declaration.provenance,{kind:'derived',parents:[]});
  assert.equal(result.observation.factAdmission,'NOT_ESTABLISHED');assert.equal(result.observation.authorization,'NOT_GRANTED');
  assert.deepEqual(declaration.consent,{status:'UNKNOWN',purposes:[],receiptHash:null});
  const memory=f.store.read(f.current(),ref);assert.ok(memory);assert.equal(memory.kind,'belief');assert.equal(memory.basis,'inference');
  assert.equal(memory.statement,literal);assert.deepEqual(memory.sourceRefs,[f.mediaRoot]);
}

test('native caption lifetime feeds quarantine and a fresh bounded recall grant without becoming a fact',{timeout:20_000},async t=>{
  const f=fixture(t,true),source=f.source(),sibling=f.publish('violet SYNTHETIC nongranted older sibling');
  const step=f.image(source,'caption-composed','caption'),before=f.store.snapshot(),work=step.start();let delivered=false;
  void work.then(()=>{delivered=true;});const call=await step.entered;
  const literal='violet SYNTHETIC caption: Ａ e\u0301 is an unverified model claim',early=step.receipt(literal);
  // Receipt text exists, but its covering native lifetime has not settled.
  await new Promise<void>(resolve=>setImmediate(resolve));assert.equal(delivered,false);assert.equal(step.permit.active,true);
  assert.equal(hash(call.bytes),step.request.media.sha256);assert.deepEqual(f.store.snapshot(),before);
  step.settle(early);const result=completed(await work);assert.equal(step.permit.active,false);
  const ref=f.publish(result.observation.declaration.evidence.literalText);attributed(f,result,ref,'caption',literal);
  const proposal=f.prepare(ref,result),view=proposal.read();assert.equal(view.status,'QUARANTINED');
  assert.equal(view.curation.report.counts.admitted,0);assert.equal(view.curation.manifest.rows[0]!.text,literal);
  assert.deepEqual(view.observation.declaration,result.observation.declaration);
  assert.equal(view.observation.declaration.evidence.normalization?.text,literal.normalize('NFC'));
  const host=f.host();await host.enter('caption-enter');
  assert.deepEqual(host.live.readRecallCandidates(await host.recall('caption-no-grant')),[]);
  host.live.replaceContextGrant(grant([ref]));
  assert.deepEqual(host.live.readRecallCandidates(await host.recall('caption-fresh-grant')),[ref]);
  assert.notDeepEqual(ref,sibling);assert(host.script.calls.every(call=>!call.messages.includes(literal)));
  assert.equal(proposal.read().trainingReady,false);f.complete();
});

test('actual QA output keeps learning consent separate from recall, and consent changes require fresh native authority',{timeout:20_000},async t=>{
  const f=fixture(t,false),source=f.source(),literal='violet SYNTHETIC QA answer remains uncertain';
  const result=await f.observe(source,'qa-learning-off','directed_qa',literal),ref=f.publish(result.observation.declaration.evidence.literalText);
  attributed(f,result,ref,'directed_qa',literal);const old=f.host();old.live.replaceContextGrant(grant([ref]));
  await old.enter('qa-off-enter');const oldCandidates=await old.recall('qa-off-recall');
  assert.deepEqual(old.live.readRecallCandidates(oldCandidates),[ref]);
  assert.throws(()=>f.prepare(ref,result),code('LEARNING_NOT_ALLOWED'));
  const stale=f.image(source,'qa-old-frame-after-on','directed_qa');f.learning(true);
  const staleResult=await stale.start();assert.equal(staleResult.status,'NOT_STARTED');assert.equal(stale.calls(),0);
  assert.throws(()=>old.live.readRecallCandidates(oldCandidates));
  assert.throws(()=>f.prepare(ref,result),code('MULTIMODAL_LEARNING_EPOCH_MISMATCH'));await old.close();
  const freshSource=f.source(),fresh=await f.observe(freshSource,'qa-fresh-after-on','directed_qa',literal),freshRef=f.publish(fresh.observation.declaration.evidence.literalText);
  attributed(f,fresh,freshRef,'directed_qa',literal);const proposal=f.prepare(freshRef,fresh);
  assert.equal(proposal.read().curation.report.counts.admitted,0);
  const next=f.host();await next.enter('qa-on-enter');
  assert.deepEqual(next.live.readRecallCandidates(await next.recall('qa-learning-no-recall-grant')),[]);
  const stopped=f.image(freshSource,'qa-frame-after-off','directed_qa');f.learning(false);
  assert.throws(()=>proposal.read(),code('STALE_CONSENT'));
  assert.equal((await stopped.start()).status,'NOT_STARTED');assert.equal(stopped.calls(),0);f.complete();
});

test('the same original media-root revocation closes worker entry, quarantine and already-issued recall candidates',{timeout:20_000},async t=>{
  const f=fixture(t,true),source=f.source(),result=await f.observe(source,'caption-before-revocation','caption','violet SYNTHETIC revocable claim');
  const ref=f.publish(result.observation.declaration.evidence.literalText),proposal=f.prepare(ref,result),host=f.host();
  host.live.replaceContextGrant(grant([ref]));await host.enter('revocation-enter');const candidates=await host.recall('revocation-recall');
  assert.deepEqual(host.live.readRecallCandidates(candidates),[ref]);assert.equal(proposal.read().status,'QUARANTINED');
  assert('data' in source.service.resolve(source.binding,source.consumer,source.frame));
  const prepared=f.image(source,'caption-after-root-revocation','caption');f.store.revoke(f.current(),f.mediaRoot);
  const denied=await prepared.start();assert.equal(denied.status,'NOT_STARTED');assert.equal(prepared.calls(),0);
  assert.deepEqual(Object.keys(denied).sort(),['code','status']);assert.equal(prepared.permit.active,false);
  assert.throws(()=>proposal.read(),code('STALE_SOURCE'));assert.throws(()=>host.live.readRecallCandidates(candidates));
  assert.equal(f.store.read(f.current(),ref),null);assert.equal(host.script.calls.length,2);f.complete();
});