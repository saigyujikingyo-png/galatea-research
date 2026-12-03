import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { appendFileSync, mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { isAbsolute, join } from 'node:path';
import { tmpdir } from 'node:os';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceConfig, TextInstanceImageRequest } from '../src/text-instance-launcher.ts';
import type { ImageAuthorizationContext, StaticImageRequest, StaticImageWorker, StaticImageWorkerReceipt } from '../src/static-image-perception.ts';
import { proposeMultimodalLearning } from '../src/multimodal-learning-adapter.ts';
import type { MultimodalLearningProposal } from '../src/multimodal-learning-adapter.ts';
import type { SourceRef } from '../src/contracts.ts';
import { CoreError } from '../src/validation.ts';
import { hash } from '../src/wf1-json.ts';
import { epoch, scene } from './scene-authority-fixtures.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

// This unique memory exit starts at TextInstance.imageOnce, not the standalone image seam.
// Only the local synthetic image/text models are supplied. Native owner, selection, source,
// quarantine, explicit fixture publication and recall consumption remain the original code.
const LITERAL='violet SYNTHETIC inferred square sun: Ａ e\u0301; not an established fact';
const model=Object.freeze({id:'synthetic-imageonce-memory',version:'1'});
const grant=(refs:readonly SourceRef[])=>({purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const,
  refs,read:true as const,choiceUse:true as const,disclosure:'NONE' as const});
const code=(expected:string)=>(error:unknown)=>error instanceof CoreError&&error.code===expected;

async function fixture(t:TestContext) {
  const configured=process.env.GALATEA_TEST_ROOT??process.env.GALATEA_SYNTHETIC_TEST_ROOT;
  if(configured!==undefined)assert(configured.trim().length>0&&isAbsolute(configured),'INVALID_TEST_ROOT');
  const parent=realpathSync(configured??tmpdir());assert(!parent.toLowerCase().includes('onedrive'));
  const root=mkdtempSync(join(parent,'imageonce-memory-')),owned=realpathSync(root),startedAt=new Date().toISOString();
  const writeIndex=(name:string,value:unknown)=>writeFileSync(join(owned,name),JSON.stringify(value,null,2),{flag:'wx',mode:0o600});
  writeIndex('fixture-start.json',{project:'Galatea',owner:'imageonce-memory-test',startedAt,status:'PREPARING',
    ownedSubdirectories:[join(owned,'authority'),join(owned,'vault')]});
  if(configured!==undefined)appendFileSync(join(parent,'created-roots.jsonl'),JSON.stringify({root:owned})+'\n',{mode:0o600});
  const keys=generateKeySet(),memory=admission(),raw=scriptedRaw(),authorizations:ImageAuthorizationContext[]=[];
  const imageCalls:Array<{requestId:string;actualHash:string}>=[];
  const worker:StaticImageWorker=Object.freeze({id:'synthetic-imageonce-memory',model,generation:new AbortController().signal,
    async process(call){
      call.validateBeforeUse();imageCalls.push({requestId:call.requestId,actualHash:hash(call.bytes)});
      const receipt:StaticImageWorkerReceipt={version:1,kind:'static_image_worker_receipt',workerId:'synthetic-imageonce-memory',
        requestId:call.requestId,requestDigest:call.requestDigest,mediaSha256:call.mediaSha256,model:{...call.model},
        question:call.question,status:'COMPLETED',literalText:LITERAL};
      return JSON.stringify(receipt); // This native Promise covers all local work; no early reply/background work.
    }});
  let instance:TextInstance|undefined,vault:AnchoredVault|undefined,complete=false;
  const proposals:MultimodalLearningProposal[]=[];
  t.after(async()=>{
    try {
      for(const proposal of proposals)proposal.close();
      const closed=await instance?.close();if(closed)assert.equal(closed.physicalPendingAtClose,false);
      memory.close();keys.storageDEK.fill(0);keys.ingressKey.fill(0);
      writeIndex('fixture-final.json',{finishedAt:new Date().toISOString(),status:complete&&!t.signal.aborted?'PASS_ONCE_RETAINED':'FAILED_RETAINED',
        physicalPendingAtClose:closed?.physicalPendingAtClose??null});
    } finally {t.diagnostic(`IMAGEONCE_MEMORY_ONCE_RETAINED: ${owned}`);}
    // Keep the original native once receipt and any failure, even after successful synthetic work.
  });
  provision(root);
  const originalCreate=AnchoredVault.create;
  const capture=t.mock.method(AnchoredVault,'create',(...args:Parameters<typeof originalCreate>)=>{
    const actual=Reflect.apply(originalCreate,AnchoredVault,args) as AnchoredVault;
    if(args[0].directory===join(root,'vault')){
      vault=actual;
      // Explicit native fixture setup before the launcher takes its run; not authority inferred from an image.
      actual.store.setLearningConsent(actual.store.ensureScope(WHO),true);
    }
    return actual;
  });
  try {
    const config:TextInstanceConfig={...configFor({mode:'create',root,keys,raw:raw.raw,memory,scopeId:null,port:await freePort(),maxCalls:12}),
      image:{worker,authorize:context=>{authorizations.push(context);return true;}}};
    instance=await launchTextInstance(config);
  } finally {capture.mock.restore();}
  assert.ok(vault);const original=vault,client=instance,store=original.store,scope=store.scope(client.descriptor.scopeId);
  assert.equal(Object.getPrototypeOf(original),AnchoredVault.prototype);assert.equal(scope.learningAllowed,true);
  function admit(nativeId:string,exactText:string) {
    const root=client.admitSelected({nativeId,exactText}),receipt=client.approveQuote({nativeId,sourceRef:root,exactText});
    const ref={id:receipt.id,revision:1};assert.ok(store.read(scope,ref));return {nativeId,root:{...root},ref};
  }
  async function recall(requestId:string) {
    raw.answer(JSON.stringify({version:1,option:'RECALL'}));
    const result=await client.considerSeven({requestId,selection:client.select(emptySlots()),recall:{query:'violet',limit:1}});
    await until(()=>!client.snapshot().live.actualPending);
    if(result.kind!=='SELECTED'||result.option!=='RECALL')assert.fail(JSON.stringify(result));return result.candidates;
  }
  return {client,vault:original,store,scope,raw,authorizations,imageCalls,admit,recall,proposals,complete(){complete=true;}};
}

test('actual imageOnce output crosses quarantine, explicit original-vault publication and selected recall under the same media root',
  {timeout:30_000},async t=>{
  const f=await fixture(t),a=f.admit('media-a','SYNTHETIC selected PNG source A'),b=f.admit('media-b','SYNTHETIC unselected PNG source B');
  f.client.replaceContextGrant(grant([a.ref,b.ref]));
  const selection=f.client.select({...emptySlots(),goal:a.ref,nextStep:a.ref});
  f.raw.answer(decision('ENTER'));assert.equal((await f.client.consider({requestId:'memory-enter',selection})).kind,'DECIDED');
  await until(()=>!f.client.snapshot().live.actualPending);
  const bytes=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=','base64');
  const at=Date.now(),declarations=scene(f.scope,a.root,'quotation');
  const request:StaticImageRequest={version:1,kind:'static_image_request',id:'memory-image-once',epoch:epoch(f.scope),sourceRefs:[a.root],
    media:{sha256:hash(bytes),modality:'image',acquisition:'synthetic',sourceRef:a.root,capturedAt:at,acquiredAt:at},
    validUntil:at+120_000,model:{...model},question:'What does this synthetic model claim?',task:'directed_qa',normalization:'NFC'};
  const input:TextInstanceImageRequest={requestId:request.id,selection,requestJson:JSON.stringify(request),bytes,
    catalogJson:JSON.stringify(declarations.catalog),packetJson:JSON.stringify(declarations.packet)};
  const before=f.store.snapshot(),result=await f.client.imageOnce(input);
  if(result.status!=='COMPLETED')assert.fail(JSON.stringify(result));
  assert.deepEqual(f.store.snapshot(),before,'image output alone must not insert a Store event or memory');
  assert.deepEqual(f.imageCalls,[{requestId:request.id,actualHash:request.media.sha256}]);
  assert(f.authorizations.some(view=>view.phase==='before')&&f.authorizations.some(view=>view.phase==='after'));
  for(const view of f.authorizations){
    assert.deepEqual(view.request.sourceRefs,[a.root]);assert.deepEqual(view.source.roots.map(root=>root.ref),[a.root]);
    assert.equal(view.source.authority.id,f.scope.id);assert.equal(view.source.authority.runtimeEpoch,f.scope.runtimeEpoch);
  }
  const observation=result.observation;
  assert.deepEqual(observation.declaration.sourceRefs,[a.root]);assert.equal(observation.declaration.evidence.literalText,LITERAL);
  assert.equal(observation.declaration.evidence.kind,'model_claim');assert.equal(observation.declaration.evidence.task,'directed_qa');
  assert.deepEqual(observation.declaration.provenance,{kind:'derived',parents:[]});
  assert.equal(observation.factAdmission,'NOT_ESTABLISHED');assert.equal(observation.authorization,'NOT_GRANTED');
  assert.deepEqual(observation.declaration.consent,{status:'UNKNOWN',purposes:[],receiptHash:null});
  assert.deepEqual(observation.declaration.retention,{mode:'none'});
  const policy={version:1 as const,curationVersion:'synthetic-imageonce-memory',annotationVersion:'synthetic-imageonce-memory',
    selectionVersion:'synthetic-imageonce-memory',cutoff:at+60_000};
  const encoded=JSON.stringify(observation.declaration);
  assert.throws(()=>proposeMultimodalLearning(f.store,{epoch:f.scope,publishedRef:b.ref,policy},encoded),code('MULTIMODAL_LEARNING_SOURCE_MISMATCH'));
  const quarantined=proposeMultimodalLearning(f.store,{epoch:f.scope,publishedRef:a.ref,policy},encoded);f.proposals.push(quarantined);
  const checked=quarantined.read();assert.equal(checked.status,'QUARANTINED');assert.equal(checked.execution,'NOT_AUTHORIZED');
  assert.equal(checked.trainingReady,false);assert.equal(checked.curation.report.counts.admitted,0);
  assert.equal(checked.curation.manifest.rows[0]!.text,LITERAL);assert.deepEqual(checked.observation.declaration,observation.declaration);
  assert.deepEqual(f.store.snapshot(),before,'quarantine is not publication approval or an insertion operation');
  // Explicit trusted fixture approval: refresh the native proposal, then call the existing Store job/publish API.
  // There is no automatic quarantine-approval API or reusable grant hidden in the result.
  const approved=quarantined.read().observation.declaration;
  const job=f.store.beginJob(f.scope,approved.sourceRefs.map(ref=>({...ref}))),lease=f.store.claimLease(f.scope,job.id);
  f.store.propose(f.scope,job.id,lease.token,{kind:'belief',basis:'inference',statement:approved.evidence.literalText,validFrom:null,validTo:at+120_000});
  const published=f.store.publish(f.scope,job.id,lease.token),ref={id:published.id,revision:1};
  const stored=f.vault.store.read(f.scope,ref);assert.ok(stored);assert.equal(stored.kind,'belief');assert.equal(stored.basis,'inference');
  assert.equal(stored.statement,LITERAL);assert.deepEqual(stored.sourceRefs,[a.root]);
  assert.deepEqual(f.store.curationSnapshot(f.scope,[ref]).selected[0]!.rootEventRefs,[a.root]);
  // Invalid selection permanently fences its owner; use native bounded RECALL to test the absent grant.
  assert.deepEqual(f.client.readRecallCandidates(await f.recall('memory-ungranted-recall')),[]);
  f.client.replaceContextGrant(grant([ref]));
  const candidates=await f.recall('memory-granted-recall');assert.deepEqual(f.client.readRecallCandidates(candidates),[ref]);
  const adopted=f.client.select({...emptySlots(),adoptedConclusion:ref});f.raw.answer(JSON.stringify({version:1,option:'SILENT'}));
  const used=await f.client.considerSeven({requestId:'memory-consume',selection:adopted});
  await until(()=>!f.client.snapshot().live.actualPending);assert.equal(used.kind,'SELECTED');
  assert.equal(f.raw.calls.length,4);assert(f.raw.calls[3]!.messages.includes(LITERAL));
  assert.deepEqual(f.client.readRecallCandidates(candidates),[ref],'candidate is still usable immediately before native revocation');
  f.client.revokeSource({nativeId:a.nativeId,sourceRef:a.root});
  assert.throws(()=>quarantined.read(),code('STALE_SOURCE'));
  assert.throws(()=>f.client.readRecallCandidates(candidates));
  assert.deepEqual(await f.client.considerSeven({requestId:'memory-revoked-consume',selection:adopted}),{kind:'NOT_STARTED',code:'CLOSED'});
  assert.equal(f.store.read(f.scope,ref),null);assert.ok(f.store.read(f.scope,b.ref),'unselected B remains a live native Store source');
  assert.equal(f.raw.calls.length,4);assert.equal(f.imageCalls.length,1);f.complete();
});