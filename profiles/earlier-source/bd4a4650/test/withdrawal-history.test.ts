import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempDisposableSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredFault } from '../src/anchored-vault.ts';
import { CoupledSession } from '../src/coupled-runtime.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import { createManualLiveChoiceClock, systemWall } from '../src/passive-time.ts';
import type { WithdrawalCell } from '../src/withdrawal-history.ts';
import { publish } from './retrieval-fixtures.ts';

const who = { tenantId:'synthetic', subjectId:'subject', personaId:'persona', relationshipId:'original' };

function fixture(context: TestContext, schemaVersion: 1 | 2 = 1, fault?: (point: AnchoredFault) => void) {
  const temp = mkdtempDisposableSync(join(tmpdir(), 'withdrawal-history-')), root = temp.path;
  const authorityConfig = { directory:join(root,'authority'), authorityId:'synthetic-anchor', custodyDomain:'separate' };
  const authority = LocalSqliteAuthority.create(authorityConfig), keys = generateKeySet();
  const config = { directory:join(root,'vault'), vaultId:'synthetic-vault', identity:'synthetic', storageDomain:'live', keys, authority, schemaVersion };
  const wall = createManualLiveChoiceClock(1_000), mono = createManualLiveChoiceClock();
  const vault = AnchoredVault.create(config, 2, { clock:{wall:wall.read, monotonic:mono.read}, ...(fault && {fault}) });
  context.after(() => { try { vault.close(); authority.close(); } finally { temp.remove(); } });
  const scope = vault.store.ensureScope(who), foreign = vault.store.ensureScope({...who,relationshipId:'other'});
  let calls = 0;
  const options = { durable:vault, clock:mono.read, provider:{ interact:async () => { calls++; throw new Error('UNEXPECTED_REQUEST'); } },
    resources:new InteractionResources(new RequestBudget({total:2,hourly:2,daily:2},mono.read)) };
  const session = new CoupledSession(vault.store, scope, options);
  const cold = (wallMs: number, scopeId = scope.id, directory = config.directory) => {
    const script = `import {LocalSqliteAuthority} from './src/local-sqlite-authority.ts';
      import {AnchoredVault} from './src/anchored-vault.ts'; import {createManualLiveChoiceClock} from './src/passive-time.ts';
      const chunks=[]; for await (const chunk of process.stdin) chunks.push(chunk); const input=JSON.parse(Buffer.concat(chunks));
      const authority=LocalSqliteAuthority.open(input.authority), clock=createManualLiveChoiceClock(input.wallMs);
      const keys={...input.keys,storageDEK:Buffer.from(input.keys.storageDEK,'hex'),ingressKey:Buffer.from(input.keys.ingressKey,'hex')};
      let vault; try {vault=AnchoredVault.open({...input.config,authority,keys},2,{clock:{wall:clock.read,monotonic:clock.read}});
        process.stdout.write(JSON.stringify({value:vault.lastWithdrawal(input.scopeId),runtimeEpoch:vault.store.scope(input.scopeId).runtimeEpoch,reserved:vault.reserved}));
      } catch(error){process.stdout.write(JSON.stringify({error:error.code}));} finally {vault?.close();authority.close();}`;
    const result = spawnSync(process.execPath,['--input-type=module','-e',script],{encoding:'utf8',timeout:20_000,windowsHide:true,
      input:JSON.stringify({wallMs,scopeId,config:{...config,directory,keys:undefined,authority:undefined},authority:authorityConfig,
        keys:{...keys,storageDEK:Buffer.from(keys.storageDEK).toString('hex'),ingressKey:Buffer.from(keys.ingressKey).toString('hex')}})});
    assert.equal(result.error,undefined); assert.equal(result.status,0,result.stderr); return JSON.parse(result.stdout);
  };
  return {vault,session,scope,foreign,wall,mono,options,config,root,cold,calls:()=>calls};
}

for (const schema of [1,2] as const) test(`schema ${schema}: a new process reads only the original owner's last observation`, context => {
  const fixtureState = fixture(context,schema), {vault,scope,foreign,session,wall,mono,cold} = fixtureState;
  assert.equal(vault.lastWithdrawal(scope.id),null);
  const capture = vault.bindWithdrawalHistory(scope.id,session);
  assert.throws(capture,/WITHDRAWAL_OWNER_INACTIVE/);
  session.resume(); mono.advanceTo(60_000);
  const original = session.background(); const expected = Math.round(original.latent.withdrawal*1000);
  assert.notEqual(expected,100); original.latent.withdrawal=1;
  Object.defineProperty(session,'background',{value:()=>original});
  capture();
  const stored = vault.lastWithdrawal(scope.id);
  assert.deepEqual(stored,{kind:'last-observation',field:'withdrawal',current:false,source:'coupled-background-state-v1',
    bindingId:original.bindingId,scopeId:scope.id,generation:scope.generation,consentRevision:scope.consentRevision,
    observedRunEpoch:scope.runtimeEpoch,withdrawalPermille:expected,observedAtWallMs:1_000,expiresAtWallMs:301_000});
  assert.ok(Object.isFrozen(stored)); assert.equal(vault.lastWithdrawal(foreign.id),null);
  session.pause(); assert.throws(capture,/WITHDRAWAL_OWNER_INACTIVE/);
  wall.advanceTo(2_000); vault.close();
  const reopened = cold(2_000); assert.deepEqual(reopened.value,stored);
  assert.ok(reopened.runtimeEpoch>scope.runtimeEpoch); assert.equal(reopened.reserved,0);
  assert.equal(cold(2_001,foreign.id).value,null); assert.equal(fixtureState.calls(),0);
});

test('a native-looking view, proxy, wrong scope, wrong store, or second owner cannot mint history', context => {
  const {vault,session,scope,foreign,options} = fixture(context);
  let traps = 0;
  const imitation = Object.create(CoupledSession.prototype,{background:{get(){traps++; throw Error();}}});
  for (const fake of [imitation,new Proxy(session,{get(){traps++; throw Error();}}),{withdrawal:1,scopeId:scope.id}])
    assert.throws(() => vault.bindWithdrawalHistory(scope.id,fake as CoupledSession),/WITHDRAWAL_OWNER_MISMATCH/);
  assert.equal(traps,0);
  const raw = new MemoryStore(':memory:',{image:vault.store.snapshot()}); context.after(()=>raw.close());
  assert.throws(()=>vault.bindWithdrawalHistory(scope.id,new CoupledSession(raw,scope,options)),/WITHDRAWAL_OWNER_MISMATCH/);
  assert.throws(()=>vault.bindWithdrawalHistory(scope.id,new CoupledSession(vault.store,scope,{...options,durable:{...options.durable} as typeof vault})),/WITHDRAWAL_OWNER_MISMATCH/);
  assert.throws(()=>vault.bindWithdrawalHistory(foreign.id,session),/WITHDRAWAL_OWNER_MISMATCH/);
  assert.throws(()=>vault.bindWithdrawalHistory(scope.id,new CoupledSession(vault.store,scope,{...options,clock:()=>123})),/WITHDRAWAL_CLOCK_UNVERIFIED/);
  const capture = vault.bindWithdrawalHistory(scope.id,session);
  assert.throws(()=>vault.bindWithdrawalHistory(scope.id,new CoupledSession(vault.store,scope,options)),/WITHDRAWAL_OWNER_ALREADY_BOUND/);
  assert.throws(()=>(capture as (untrusted:unknown)=>void)(imitation),/WITHDRAWAL_CAPTURE_ARGUMENTS/); assert.equal(traps,0);
  assert.equal(vault.lastWithdrawal(scope.id),null);
  session.resume(); capture(); assert.equal(vault.lastWithdrawal(scope.id)?.withdrawalPermille,100);
});

test('the background owner itself must have the same original ticket as its enclosing session', context => {
  const {vault,scope,foreign,options} = fixture(context);
  let count = 0;
  Object.defineProperty(vault.store,'beginRun',{configurable:true,value:(epoch: typeof scope) =>
    MemoryStore.prototype.beginRun.call(vault.store,++count === 2 ? foreign : epoch)});
  let mixed: CoupledSession;
  try { mixed=new CoupledSession(vault.store,scope,options); } finally { Reflect.deleteProperty(vault.store,'beginRun'); }
  mixed.resume();
  assert.throws(()=>vault.bindWithdrawalHistory(scope.id,mixed)(),/WITHDRAWAL_OWNER_MISMATCH/);
  assert.equal(vault.lastWithdrawal(scope.id),null); assert.equal(vault.lastWithdrawal(foreign.id),null);
});

test('a passive system wall is not a monotonic source clock',context=>{
  const {vault,scope,options,cold,calls}=fixture(context);
  const owner=new CoupledSession(vault.store,scope,{...options,clock:systemWall}); owner.resume();
  assert.throws(()=>vault.bindWithdrawalHistory(scope.id,owner),/WITHDRAWAL_CLOCK_UNVERIFIED/);
  vault.close(); assert.equal(cold(1_001).value,null); assert.equal(calls(),0);
});

test('a real child cannot resurrect the observation after expiry or rewind a previous read', context => {
  const {vault,scope,session,wall,cold} = fixture(context);
  session.resume(); vault.bindWithdrawalHistory(scope.id,session)();
  wall.advanceTo(100_000); assert.equal(vault.lastWithdrawal(scope.id)?.withdrawalPermille,100);
  vault.close(); assert.equal(cold(99_999).error,'ANCHOR_CLOCK_ROLLBACK');
  assert.equal(cold(300_999).value?.current,false);
  assert.equal(cold(301_000).value,null);
  assert.equal(cold(300_999).error,'ANCHOR_CLOCK_ROLLBACK'); assert.equal(cold(301_001).value,null);
});

test('even a separately obtained native sampler refuses a revoked run', context => {
  const {vault,scope,session} = fixture(context);
  session.resume(); const sample = CoupledSession.bindWithdrawalSource(session,vault.store,vault,scope.id);
  assert.equal(sample().permille,100); vault.store.purge(scope);
  assert.throws(sample,/STALE_SCOPE|STALE_RUN/);
});

test('the storage transaction compares the sampled fence rather than stamping the current epoch',context=>{
  const {vault,session,scope,foreign}=fixture(context);
  session.resume(); const sample=CoupledSession.bindWithdrawalSource(session,vault.store,vault,scope.id)();
  let cell!:WithdrawalCell;
  const image=vault.store.snapshot(), raw=new MemoryStore(':memory:',{image,bindWithdrawalCell:capability=>{cell=capability;}});
  try {
    const current=raw.scope(scope.id), currentSample={...sample,observedRunEpoch:current.runtimeEpoch};
    assert.ok(current.runtimeEpoch>sample.observedRunEpoch);
    for(const stale of [sample,{...currentSample,scopeId:foreign.id},{...currentSample,generation:current.generation+1},
      {...currentSample,consentRevision:current.consentRevision+1}]) assert.throws(()=>cell.write(scope.id,stale,'fixture'),/STALE_RUN/);
    assert.equal(cell.read(current),null); cell.write(scope.id,currentSample,'fixture'); assert.equal(cell.read(current),'fixture');
    assert.equal(vault.lastWithdrawal(scope.id),null);
  } finally { raw.close(); image.fill(0); }
});

test('read and checkpoint do not dispatch through public method call properties',context=>{
  const {vault,session,scope,wall,cold}=fixture(context);
  session.resume(); vault.bindWithdrawalHistory(scope.id,session)(); wall.advanceTo(2_000);
  const methods=[vault.store.scope,vault.store.snapshot,vault.store.revocationHighWater];
  try {
    for(const method of methods) Object.defineProperty(method,'call',{configurable:true,get(){assert.fail('shadow call invoked');}});
    assert.equal(vault.lastWithdrawal(scope.id)?.withdrawalPermille,100);
  } finally { for(const method of methods) Reflect.deleteProperty(method,'call'); }
  vault.close(); assert.equal(cold(1_999).error,'ANCHOR_CLOCK_ROLLBACK'); assert.equal(cold(2_000).value?.current,false);
});

for (const action of ['revoke','correct','consent','purge'] as const) test(`scope ${action} atomically removes history without a cold rebind`, context => {
  const {vault,scope,session,foreign,cold} = fixture(context);
  const evidence = {speakerId:who.subjectId,speakerRole:'subject' as const,mode:'self_report' as const,selectedText:'synthetic',occurredAt:null};
  const event = vault.store.acceptEvent(scope,{source:'fixture',eventKey:action,evidence});
  const capture = vault.bindWithdrawalHistory(scope.id,session); session.resume(); capture();
  vault.store.purge(foreign); assert.equal(vault.lastWithdrawal(scope.id)?.current,false);
  if (action==='revoke') vault.store.revoke(scope,event);
  else if (action==='correct') vault.store.reviseEvent(scope,event,{...evidence,selectedText:'replacement'});
  else if (action==='consent') vault.store.setLearningConsent(scope,!scope.learningAllowed);
  else vault.store.purge(scope);
  assert.equal(vault.lastWithdrawal(scope.id),null); assert.throws(capture);
  vault.close(); assert.equal(cold(1_001).value,null);
});

test('a backup activated under a new owner cannot authenticate the original observation', context => {
  const {vault,session,root,scope,config,cold} = fixture(context);
  const capture = vault.bindWithdrawalHistory(scope.id,session); session.resume(); capture();
  const backupDirectory=join(root,'backup'), targetDirectory=join(root,'restored'); vault.exportBackup(backupDirectory);
  const receipt=AnchoredVault.restoreBackup({backupDirectory,targetDirectory,storageDomain:config.storageDomain,
    authority:config.authority,keys:config.keys,maxCalls:2,operationId:'synthetic-withdrawal-restore'});
  assert.notEqual(receipt.oldHead?.instanceId,receipt.newHead.instanceId);
  assert.throws(capture,/ANCHOR_FENCED/); assert.throws(()=>vault.lastWithdrawal(scope.id),/ANCHOR_FENCED/);
  vault.close(); assert.equal(cold(1_001,scope.id,targetDirectory).error,'WITHDRAWAL_HISTORY_INVALID');
});

test('a skipped participating boot cannot bless a signed slot across an unexplained epoch change', context => {
  const {vault,session,scope} = fixture(context);
  session.resume(); vault.bindWithdrawalHistory(scope.id,session)();
  const oldWriter=new MemoryStore(':memory:',{image:vault.store.snapshot()});
  const image=oldWriter.snapshot(); oldWriter.close();
  let cell!: WithdrawalCell;
  const next=new MemoryStore(':memory:',{image,bindWithdrawalCell:capability=>{cell=capability;}});
  try { assert.equal(cell.read(next.scope(scope.id)),null); } finally { image.fill(0); next.close(); }
});

for (const path of ['read','capture-expiry','revoked-method-shadow'] as const) test(`an expiring recalled ancestor controls history: ${path}`,async context => {
  const {vault,scope,options,mono,wall,cold} = fixture(context);
  const event=vault.store.acceptEvent(scope,{source:'test',eventKey:'ancestor',evidence:{speakerId:who.subjectId,
    speakerRole:'subject',mode:'self_report',selectedText:'synthetic input',occurredAt:null}});
  const proposal={kind:'episode' as const,statement:'older ancestor',basis:'self_report' as const,validFrom:null,validTo:null};
  const parent=publish(vault.store,scope,[event],{...proposal,validTo:9_000});
  const selected=publish(vault.store,scope,[parent],{...proposal,statement:'amberquartz'});
  let probes=0;
  const session=new CoupledSession(vault.store,scope,{...options,provider:{interact:async()=>{probes++;return {version:1,responseText:'fixture',
    appraisal:{kind:'appraisal-hypothesis',confidence:1,valence:-1,arousal:1,uncertainty:1,fatigue:1},memoryProposal:null};}}});
  session.setHostContext({quiet:false,available:true,ttlMs:200_000}); session.resume();
  const result=await session.submit({id:'synthetic-seed',sessionId:session.sessionId,selectedText:'seed',recallQuery:'amberquartz'});
  assert.equal(result.appraisalStatus,'applied'); assert.ok(session.background().sourceRefs.some(ref=>ref.id===selected.id));
  mono.advanceTo(60_000); const capture=vault.bindWithdrawalHistory(scope.id,session); capture();
  const observation=vault.lastWithdrawal(scope.id)!; assert.equal(observation.expiresAtWallMs,9_000);
  assert.equal(observation.withdrawalPermille,Math.round(session.background().latent.withdrawal*1000)); assert.ok(observation.withdrawalPermille>170);
  if (path==='read') {
    wall.advanceTo(8_999); vault.close(); assert.deepEqual(cold(8_999).value,observation);
    assert.equal(cold(9_000).value,null);
  } else if(path==='capture-expiry') {
    wall.advanceTo(9_000); assert.throws(capture,/STALE_SOURCE/); vault.close();
    assert.equal(cold(8_999).error,'ANCHOR_CLOCK_ROLLBACK'); assert.equal(cold(9_000).value,null);
  } else {
    vault.store.revoke(scope,event); assert.equal(vault.lastWithdrawal(scope.id),null);
    const fresh=vault.store.beginRun(vault.store.scope(scope.id)), method=vault.store.receiptSourceWindow;
    let refused=false, intercepted=false;
    Object.defineProperty(method,'call',{configurable:true,value:(store:MemoryStore)=>{intercepted=true;return Reflect.apply(method,store,[fresh,[]]);}});
    try { capture(); } catch(error) { if(!/STALE_RUN|STALE_SCOPE|STALE_SOURCE/.test(String(error))) throw error; refused=true; }
    finally { Reflect.deleteProperty(method,'call'); }
    vault.close(); assert.deepEqual({refused,intercepted,history:cold(1_001).value},{refused:true,intercepted:false,history:null});
  }
  assert.equal(probes,1);
});

test('expiry crossed in the final checkpoint returns no value and cannot revive after restart', context => {
  let onFinalize: (() => void) | undefined;
  const {vault,session,scope,wall,cold} = fixture(context,1,point=>{if(point==='finalized') onFinalize?.();});
  session.resume(); vault.bindWithdrawalHistory(scope.id,session)();
  wall.advanceTo(2_000); onFinalize=()=>{onFinalize=undefined;wall.advanceTo(301_000);};
  assert.equal(vault.lastWithdrawal(scope.id),null); vault.close();
  assert.equal(cold(300_999).error,'ANCHOR_CLOCK_ROLLBACK'); assert.equal(cold(301_001).value,null);
});

for (const operation of ['capture','read'] as const) test(`cold open refuses a rollback below the wall observed after ${operation} publication`,context => {
  let advance: (()=>void) | undefined;
  const {vault,scope,session,wall,cold}=fixture(context,1,point=>{if(point==='finalized')advance?.();});
  session.resume(); const capture=vault.bindWithdrawalHistory(scope.id,session);
  if(operation==='read'){capture();wall.advanceTo(2_000);}
  advance=()=>{advance=undefined;wall.advanceTo(8_000);};
  if(operation==='capture')capture(); else assert.equal(vault.lastWithdrawal(scope.id)?.current,false);
  vault.close(); assert.equal(cold(7_999).error,'ANCHOR_CLOCK_ROLLBACK'); assert.equal(cold(8_000).value?.current,false);
});

test('a later capture replaces the value; changing the active artifact removes it', context => {
  const {vault,scope,options,mono,wall,cold} = fixture(context);
  const allowed=vault.store.setLearningConsent(scope,true);
  const session=new CoupledSession(vault.store,allowed,options); session.resume();
  const capture=vault.bindWithdrawalHistory(scope.id,session); capture();
  wall.advanceTo(2_000); mono.advanceTo(60_000); capture();
  const last=vault.lastWithdrawal(scope.id); assert.equal(last?.observedAtWallMs,2_000); assert.notEqual(last?.withdrawalPermille,100);
  const event=vault.store.acceptEvent(allowed,{source:'test',eventKey:'artifact',evidence:{speakerId:who.subjectId,
    speakerRole:'subject',mode:'self_report',selectedText:'synthetic',occurredAt:null}});
  const job=vault.store.beginJob(allowed,[event],'training'),lease=vault.store.claimLease(allowed,job.id);
  const artifact=vault.store.registerArtifact(allowed,job.id,lease.token,{sha256:'a'.repeat(64),implementation:'synthetic-registration-only'});
  vault.store.activateArtifact(allowed,artifact.id); assert.throws(capture,/STALE_RUN/); assert.equal(vault.lastWithdrawal(scope.id),null);
  vault.close(); assert.equal(cold(2_001).value,null);
});

test('no-state ablation, a retired backend and missing data stay unavailable; history never starts a provider',async context => {
  const first=fixture(context), second=fixture(context);
  const ablated=new CoupledSession(first.vault.store,first.scope,{...first.options,backend:'no-state'}); ablated.resume();
  assert.throws(first.vault.bindWithdrawalHistory(first.scope.id,ablated),/WITHDRAWAL_OWNER_INACTIVE/);
  first.vault.close(); assert.equal(first.cold(1_001).value,null);
  const capture=second.vault.bindWithdrawalHistory(second.scope.id,second.session); second.session.resume();
  await second.session.switchBackend('baseline'); second.session.resume();
  assert.throws(capture,/WITHDRAWAL_OWNER_INACTIVE/); assert.equal(second.vault.lastWithdrawal(second.scope.id),null);
  assert.equal(first.calls()+second.calls(),0);
});

test('the default native clocks work offline and a public snapshot override cannot supply the anchored image',context=>{
  const {root,config,options,calls}=fixture(context);
  const nativeConfig={...config,directory:join(root,'native'),vaultId:'native-clock'};
  const vault=AnchoredVault.create(nativeConfig,2);
  let scopeId: string, value: number;
  try {
    const scope=vault.store.ensureScope(who); scopeId=scope.id;
    const session=new CoupledSession(vault.store,scope,{durable:vault,resources:options.resources,provider:options.provider});
    session.resume(); vault.bindWithdrawalHistory(scopeId,session)();
    Object.defineProperty(vault.store,'snapshot',{get(){assert.fail('shadow snapshot invoked');}});
    value=vault.lastWithdrawal(scopeId)!.withdrawalPermille;
  } finally { vault.close(); }
  const reopened=AnchoredVault.open(nativeConfig,2);
  try { assert.equal(reopened.lastWithdrawal(scopeId)?.withdrawalPermille,value); assert.equal(reopened.reserved,0); }
  finally { reopened.close(); }
  assert.equal(calls(),0);
});
