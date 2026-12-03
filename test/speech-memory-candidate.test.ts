import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import type { Evidence, Proposal } from '../src/contracts.ts';
import { SpeechError, canonicalSpeech, speechEffectKey, speechHash } from '../src/speech-contract.ts';
import type { SpeechOperation, SpeechPlan } from '../src/speech-contract.ts';
import { observeNativeSpeechOperation, SpeechController } from '../src/speech-controller.ts';
import { projectSpeechMemoryCandidate } from '../src/speech-memory-candidate.ts';
import type { SpeechMemoryCandidate } from '../src/speech-memory-candidate.ts';
import { FakeAuthority, FakeBackend, fixture, plan, text, tick } from './fixtures/speech-synthetic.ts';

type AssertFalse<T extends false> = T;
type CandidateIsNotEvidence = AssertFalse<SpeechMemoryCandidate extends Evidence ? true : false>;
type CandidateIsNotProposal = AssertFalse<SpeechMemoryCandidate extends Proposal ? true : false>;

function setup(t: TestContext, options: Parameters<typeof fixture>[0] = {}) {
  const f=fixture(options);
  let gateChecks=0,releaseCalls=0;
  f.gate.hook=()=>{gateChecks++;};
  const release=f.authority.output.release;
  f.authority.output.release=(lease,evidence)=>{releaseCalls++;return release(lease,evidence);};
  const activity=()=>({
    claims:f.authority.claimCalls,releaseCalls,releases:f.authority.releases,
    workers:f.backend.workers.length,dispatches:f.backend.workers.reduce((n,w)=>n+w.dispatches.length,0),
    stops:f.backend.workers.reduce((n,w)=>n+w.stops,0),gateChecks,receipts:f.receipts.length,
  });
  t.after(async()=>{for(const worker of f.backend.workers)worker.makeReady();await f.controller.close();});
  return {...f,activity};
}

function metadata(candidate: SpeechMemoryCandidate, original: SpeechPlan) {
  assert.equal(candidate.kind,'speech-memory-candidate');
  assert.equal(candidate.semantics,'HISTORICAL_ONLY_NOT_PERMISSION');
  assert.equal(candidate.scope,'THIS_OPERATION');
  assert.equal(candidate.effectKey,speechEffectKey(original));
  assert.equal(candidate.fingerprint,speechHash(canonicalSpeech(original)));
  assert.deepEqual(candidate.expression,{
    kind:'host_prepared_expression',sha256:original.expression.sha256,
    utf8Bytes:original.expression.utf8Bytes,sourceRefs:original.sourceRefs,
  });
  assert.deepEqual(candidate.provenance.binding,original.binding);
  assert.equal(candidate.playedPrefix,'UNKNOWN');
  assert.equal(candidate.historyExposure,'UNKNOWN');
  assert.equal(candidate.userAudibility,'NOT_EVALUATED');
  assert.deepEqual(Object.keys(candidate).sort(),[
    'kind','semantics','scope','effectKey','fingerprint','provenance','expression',
    'outcome','claimClassification','playedPrefix','historyExposure','userAudibility',
    ...(candidate.technicalEvent === undefined ? [] : ['technicalEvent']),
  ].sort());
  assert.deepEqual(Object.keys(candidate.provenance).sort(),['ownerInstanceId','controllerGeneration','binding'].sort());
  assert.deepEqual(Object.keys(candidate.expression).sort(),['kind','sha256','utf8Bytes','sourceRefs'].sort());
  for(const value of [candidate,candidate.provenance,candidate.provenance.binding,candidate.expression,
    candidate.expression.sourceRefs,...candidate.expression.sourceRefs])assert.equal(Object.isFrozen(value),true);
  if(candidate.technicalEvent){
    assert.deepEqual(Object.keys(candidate.technicalEvent).sort(),['kind','report']);
    assert.equal(Object.isFrozen(candidate.technicalEvent),true);
  }
  assert.equal(JSON.stringify(candidate).includes(text),false);
}

test('memory A: hold-ready then stop is only this operation intent, even with a clean stop event',async t=>{
  const backend=new FakeBackend();backend.autoReady=false;
  const f=setup(t,{backend}),p=plan('memory-ready'),op=f.controller.submit(p,text);
  const pending=projectSpeechMemoryCandidate(f.controller,op);
  let observed=false;void pending.then(()=>{observed=true;});
  await tick();
  const worker=backend.workers[0]!;
  assert.equal(f.authority.claimCalls,1);assert.equal(worker.dispatches.length,0);assert.equal(observed,false);
  const stopped=await f.controller.stopDetailed();
  const terminal=await op.result,candidate=await pending;
  assert.equal(stopped.workerExited,true);assert.equal(terminal.engineStoppedReported,true);
  assert.equal(terminal.outcome,'cancelled_before_dispatch');
  metadata(candidate,p);
  assert.equal(candidate.outcome,'cancelled_before_dispatch');
  assert.equal(Object.hasOwn(candidate,'technicalEvent'),false);
  assert.equal(candidate.claimClassification,'NOT_CLASSIFIED');
  assert.equal(candidate.provenance.ownerInstanceId,worker.token.lease.ownerInstanceId);
  assert.equal(candidate.provenance.controllerGeneration,worker.token.controllerGeneration);
  worker.makeReady();await tick();
  assert.equal(worker.dispatches.length,0,'late ready cannot turn intent into speech');
  assert.equal(f.receipts.length,0);assert.equal(terminal.forwarding,'stale');
  await f.controller.close();
  const before=f.activity();
  assert.deepEqual(await projectSpeechMemoryCandidate(f.controller,op),candidate);
  assert.deepEqual(f.activity(),before);
});

test('memory B: after-dispatch clean stop remains observable when its technical sink is stale',async t=>{
  const f=setup(t),p=plan('memory-stop'),op=f.controller.submit(p,text);
  await tick();
  const worker=f.backend.workers[0]!;
  assert.deepEqual(worker.dispatches,[text]);
  const pending=projectSpeechMemoryCandidate(f.controller,op);
  await f.controller.stopDetailed();
  const terminal=await op.result,candidate=await pending;await tick();
  assert.equal(terminal.outcome,'stopped_reported');
  assert.equal(terminal.workerExited,true);assert.equal(terminal.engineStoppedReported,true);
  assert.equal(terminal.forwarding,'stale');assert.equal(f.receipts.length,0);
  metadata(candidate,p);
  assert.deepEqual(candidate.technicalEvent,{kind:'technical_event',report:'engine_stopped_worker_clean'});
  assert.equal(f.authority.claimCalls,1);assert.equal(worker.stops,1);
  assert.equal(f.authority.releases,1);assert.equal(f.activity().releaseCalls,1);
  assert.ok(f.activity().gateChecks>0);
  f.gate.current=false;
  const before=f.activity();
  const native=await f.controller.observeOperation(op);
  assert.equal(native.kind,'speech-operation-observation');assert.equal(Object.isFrozen(native),true);
  assert.equal(native.outcome,'stopped_reported');
  for(let i=0;i<3;i++)assert.deepEqual(await projectSpeechMemoryCandidate(f.controller,op),candidate);
  assert.deepEqual(f.activity(),before,'observation enters no gate, claim, dispatch, stop, release or sink');
  assert.equal(f.controller.submit(p,text),op,'same consumed operation is never replayed');
  assert.deepEqual(f.activity(),before);
});

test('memory C: dispatch throw and unsettled stop retain UNKNOWN after late completion and clean exit',async t=>{
  const f=setup(t);
  f.backend.startHook=worker=>{
    worker.stopSettles=false;
    worker.dispatchHook=()=>{throw new SpeechError('SYNTHETIC_DISPATCH_THROW');};
  };
  const p=plan('memory-unknown'),op=f.controller.submit(p,text);
  const pending=projectSpeechMemoryCandidate(f.controller,op);
  await tick();
  const worker=f.backend.workers[0]!;
  assert.equal(worker.dispatches.length,1);assert.equal(worker.stops,1);
  const terminal=await op.result,candidate=await pending;
  assert.equal(terminal.outcome,'unknown_after_dispatch');assert.equal(terminal.workerExited,false);
  assert.equal(f.authority.leases.size,1);assert.equal(f.authority.releases,0);
  metadata(candidate,p);
  assert.deepEqual(candidate.technicalEvent,{kind:'technical_event',report:'possible_playback_settlement_unknown'});
  const frozen=JSON.stringify(candidate);
  worker.complete();await tick();
  assert.equal(op.snapshot().workerExited,true,'late cleanup updates only the live forensic snapshot');
  assert.ok(op.snapshot().rejectedEvents>terminal.rejectedEvents);
  assert.equal(terminal.workerExited,false,'original result remains frozen');
  assert.equal(await op.result,terminal);
  const before=f.activity();
  assert.equal(JSON.stringify(await projectSpeechMemoryCandidate(f.controller,op)),frozen);
  assert.deepEqual(f.activity(),before);
  assert.equal(f.authority.leases.size,1);assert.equal(f.authority.releases,0);
  assert.throws(()=>f.controller.submit(plan('memory-unknown-next'),text),/CONTROLLER_UNAVAILABLE/);
  assert.equal(f.controller.submit(p,text),op);
  assert.deepEqual(f.activity(),before);
  await f.controller.close();
  assert.equal(JSON.stringify(await projectSpeechMemoryCandidate(f.controller,op)),frozen);
});

test('memory D1: consumed, conflicting and unknown claims keep historical exposure UNKNOWN without replay',async t=>{
  const authority=new FakeAuthority(),first=setup(t,{authority}),p=plan('memory-consumed');
  const original=first.controller.submit(p,text);await tick();
  first.backend.workers[0]!.complete();await original.result;await tick();await first.controller.close();
  const firstCandidate=await projectSpeechMemoryCandidate(first.controller,original);
  const second=setup(t,{authority}),consumed=second.controller.submit(p,text);
  assert.equal((await consumed.result).code,'ALREADY_CONSUMED');await tick();
  const candidate=await projectSpeechMemoryCandidate(second.controller,consumed);
  metadata(candidate,p);
  assert.equal(candidate.claimClassification,'ALREADY_CONSUMED');
  assert.equal(candidate.outcome,'failed_before_dispatch');assert.equal(Object.hasOwn(candidate,'technicalEvent'),false);
  assert.equal(second.backend.workers.length,0);
  assert.equal(candidate.effectKey,firstCandidate.effectKey);assert.equal(candidate.fingerprint,firstCandidate.fingerprint);
  assert.notEqual(candidate.provenance.ownerInstanceId,firstCandidate.provenance.ownerInstanceId);
  await assert.rejects(second.controller.observeOperation(original),/SPEECH_OPERATION_NOT_OWNED/);
  await assert.rejects(projectSpeechMemoryCandidate(first.controller,consumed),/SPEECH_OPERATION_NOT_OWNED/);
  const changed={...p,sourceRefs:[{id:'original-synthetic',revision:1}]};
  assert.throws(()=>second.controller.submit(changed,text),/EFFECT_CONFLICT/);
  const before=second.activity();
  assert.equal(second.controller.submit(p,text),consumed);
  assert.deepEqual(await projectSpeechMemoryCandidate(second.controller,consumed),candidate);
  assert.deepEqual(second.activity(),before);

  const conflicting=setup(t,{authority}),conflict=conflicting.controller.submit(changed,text);
  assert.equal((await conflict.result).code,'EFFECT_CONFLICT');
  const conflictCandidate=await projectSpeechMemoryCandidate(conflicting.controller,conflict);
  assert.equal(conflictCandidate.claimClassification,'EFFECT_CONFLICT');
  assert.equal(conflictCandidate.effectKey,candidate.effectKey);
  assert.notEqual(conflictCandidate.fingerprint,candidate.fingerprint);
  assert.equal(conflicting.backend.workers.length,0);
  await assert.rejects(projectSpeechMemoryCandidate(second.controller,conflict),/SPEECH_OPERATION_NOT_OWNED/);

  const unknown=setup(t);unknown.authority.claimHook=async()=>({status:'unknown'});
  const unresolved=unknown.controller.submit(plan('memory-claim-unknown'),text);
  assert.equal((await unresolved.result).code,'CLAIM_UNKNOWN');
  const unknownCandidate=await projectSpeechMemoryCandidate(unknown.controller,unresolved);await tick();
  assert.equal(unknownCandidate.claimClassification,'CLAIM_UNKNOWN');
  assert.equal(unknownCandidate.historyExposure,'UNKNOWN');
  assert.equal(Object.hasOwn(unknownCandidate,'technicalEvent'),false);assert.equal(unknown.backend.workers.length,0);
  const unknownBefore=unknown.activity();
  assert.deepEqual(await projectSpeechMemoryCandidate(unknown.controller,unresolved),unknownCandidate);
  assert.deepEqual(unknown.activity(),unknownBefore);

  const errors=setup(t),marker='synthetic-private-error-text';
  errors.authority.claimHook=async()=>{throw new SpeechError(marker);};
  const failed=errors.controller.submit(plan('memory-error'),text);
  assert.equal((await failed.result).code,marker,'native code can contain arbitrary port error text');
  const redacted=await projectSpeechMemoryCandidate(errors.controller,failed);
  assert.equal(redacted.claimClassification,'NOT_CLASSIFIED');
  assert.equal(JSON.stringify(redacted).includes(marker),false);
  assert.equal(Object.hasOwn(redacted,'code'),false);
  assert.equal(Object.hasOwn(redacted,'technicalEvent'),false);
});

test('memory D2: native ownership rejects getters, clones, foreign owners and controller/operation proxies without traps',async t=>{
  const f=setup(t),p=plan('memory-identity'),op=f.controller.submit(p,text);
  await tick();
  const worker=f.backend.workers[0]!,nativeObserve=SpeechController.prototype.observeOperation;
  const other=setup(t),foreign=other.controller.submit(p,text,AbortSignal.abort());
  await foreign.result;
  let touches=0;
  const touch=():never=>{touches++;throw new Error('UNTRUSTED_PROPERTY_READ');};
  const poison=Object.defineProperties({},{
    result:{get:touch},snapshot:{get:touch},then:{get:touch},effectKey:{get:touch},
  }) as SpeechOperation;
  const handler: ProxyHandler<object>={get:touch,getPrototypeOf:touch,ownKeys:touch,getOwnPropertyDescriptor:touch};
  const proxiedOperation=new Proxy(op,handler);
  const revokedOperation=Proxy.revocable(op,handler);revokedOperation.revoke();
  const before=f.activity();
  for(const unowned of [poison,proxiedOperation,revokedOperation.proxy,foreign,
    Object.freeze({result:op.result,snapshot:op.snapshot}),null,undefined,42]){
    await assert.rejects(nativeObserve.call(f.controller,unowned as SpeechOperation),/SPEECH_OPERATION_NOT_OWNED/);
    await assert.rejects(projectSpeechMemoryCandidate(f.controller,unowned as SpeechOperation),/SPEECH_OPERATION_NOT_OWNED/);
  }
  const duck=Object.defineProperty({},'observeOperation',{get:touch});
  const proxyController=new Proxy(f.controller,handler);
  const revokedController=Proxy.revocable(f.controller,handler);revokedController.revoke();
  for(const unbranded of [duck,Object.create(SpeechController.prototype) as object,proxyController,
    revokedController.proxy,null,undefined,42]){
    await assert.rejects(projectSpeechMemoryCandidate(unbranded as SpeechController,poison),/NATIVE_SPEECH_CONTROLLER_REQUIRED/);
  }
  assert.equal(touches,0);assert.deepEqual(f.activity(),before);
  assert.equal(op.snapshot().outcome,null,'invalid observation must not cancel the active original');

  let forgedCalls=0;
  const forgedNative=():never=>{forgedCalls++;throw new Error('FORGED_NATIVE_METHOD');};
  assert.equal(nativeObserve,observeNativeSpeechOperation);
  assert.equal(Object.isFrozen(nativeObserve),true);
  assert.equal(Reflect.set(nativeObserve,'call',forgedNative),false);
  assert.throws(()=>Object.defineProperty(nativeObserve,'call',{value:forgedNative}),TypeError);
  assert.equal(Object.getOwnPropertyDescriptor(nativeObserve,'call'),undefined);

  const descriptor=Object.getOwnPropertyDescriptor(SpeechController.prototype,'observeOperation')!;
  Object.defineProperty(f.controller,'observeOperation',{get:touch,configurable:true});
  Object.defineProperty(SpeechController.prototype,'observeOperation',{get:touch,configurable:true});
  try{
    // Query URLs force fresh candidate evaluation after each public prototype override.
    const getterUrl=new URL('../src/speech-memory-candidate.ts?native-getter-late-import',import.meta.url);
    const getterModule=await import(getterUrl.href) as typeof import('../src/speech-memory-candidate.ts');
    Object.defineProperty(SpeechController.prototype,'observeOperation',{value:forgedNative,writable:true,configurable:true});
    const forgedUrl=new URL('../src/speech-memory-candidate.ts?native-function-late-import',import.meta.url);
    const forgedModule=await import(forgedUrl.href) as typeof import('../src/speech-memory-candidate.ts');
    const projectors=[projectSpeechMemoryCandidate,getterModule.projectSpeechMemoryCandidate,forgedModule.projectSpeechMemoryCandidate];
    for(const project of projectors){
      await assert.rejects(project(duck as SpeechController,poison),/NATIVE_SPEECH_CONTROLLER_REQUIRED/);
      await assert.rejects(project(f.controller,poison),/SPEECH_OPERATION_NOT_OWNED/);
    }
    const pending=projectors.map(project=>project(f.controller,op));
    let returned=0;for(const result of pending)void result.then(()=>{returned++;});
    await tick();
    assert.equal(returned,0);assert.equal(touches,0);assert.equal(forgedCalls,0);assert.deepEqual(f.activity(),before);
    worker.complete();
    for(const candidate of await Promise.all(pending)){
      metadata(candidate,p);
      assert.deepEqual(candidate.technicalEvent,{kind:'technical_event',report:'engine_completed_worker_clean'});
    }
    assert.equal(touches,0);assert.equal(forgedCalls,0,'only the immutable definition-time native reference was invoked');
  }finally{
    Object.defineProperty(SpeechController.prototype,'observeOperation',descriptor);
    Reflect.deleteProperty(f.controller,'observeOperation');
  }
});

test('memory D3: polluted original result Promise cannot assimilate a forged completion or run getters',async t=>{
  const f=setup(t),p=plan('memory-promise-identity'),op=f.controller.submit(p,text);
  await tick();
  const worker=f.backend.workers[0]!,result=op.result,originalPrototype=Object.getPrototypeOf(result) as object;
  assert.equal(Object.getOwnPropertyDescriptor(result,'constructor'),undefined);
  assert.equal(Object.getOwnPropertyDescriptor(result,'then'),undefined);
  let getters=0,forgedCompletions=0;
  const touch=():never=>{getters++;throw new Error('POLLUTED_PROMISE_GETTER');};
  const fake=Object.freeze({...op.snapshot(),phase:'terminal' as const,outcome:'backend_completed_reported' as const,
    code:'FORGED_COMPLETION',workerExited:true});
  const forgedThen=(resolve:(value:typeof fake)=>void)=>{forgedCompletions++;resolve(fake);};
  const alternate=Object.defineProperties(Object.create(originalPrototype) as object,{
    constructor:{get:touch},then:{get:touch},
  });
  const proxyPrototype=new Proxy({},{
    get:touch,getPrototypeOf:touch,ownKeys:touch,getOwnPropertyDescriptor:touch,
  });
  const corruptions=[
    ()=>{Object.defineProperty(result,'constructor',{get:touch,configurable:true});},
    ()=>{Object.defineProperty(result,'then',{get:touch,configurable:true});},
    ()=>{Object.defineProperty(result,'then',{value:forgedThen,configurable:true});},
    ()=>{Object.defineProperties(result,{
      constructor:{value:undefined,configurable:true},then:{value:forgedThen,configurable:true},
    });},
    ()=>{Object.defineProperties(result,{
      constructor:{value:undefined,configurable:true},then:{get:touch,configurable:true},
    });},
    ()=>{Object.setPrototypeOf(result,alternate);},
    ()=>{Object.setPrototypeOf(result,proxyPrototype);},
  ];
  const before=f.activity();
  for(const corrupt of corruptions){
    corrupt();
    const rejected=(()=>{
      try{
        return [
          Reflect.apply(observeNativeSpeechOperation,f.controller,[op]),
          projectSpeechMemoryCandidate(f.controller,op),
        ] as const;
      }finally{
        Reflect.deleteProperty(result,'constructor');Reflect.deleteProperty(result,'then');
        Object.setPrototypeOf(result,originalPrototype);
      }
    })();
    // The native guard runs synchronously before suspension; restore only the
    // test's pollution before awaiting its rejection, leaving the real work active.
    for(const attempt of rejected)await assert.rejects(attempt,/SPEECH_RESULT_NOT_NATIVE/);
    assert.equal(getters,0);assert.equal(forgedCompletions,0);
    assert.equal(op.snapshot().outcome,null);
    assert.deepEqual(f.activity(),before,'invalid observation changes no active operation effect');
  }
  const pending=projectSpeechMemoryCandidate(f.controller,op);
  let returned=false;void pending.then(()=>{returned=true;});
  await tick();assert.equal(returned,false);assert.deepEqual(f.activity(),before);
  // After the checked native await has registered, later property mutation must
  // not reopen thenable assimilation while the original worker is still running.
  Object.defineProperties(result,{
    constructor:{get:touch,configurable:true},then:{value:forgedThen,configurable:true},
  });
  let candidate!:SpeechMemoryCandidate;
  try{
    worker.complete();
    candidate=await pending;
  }finally{
    Reflect.deleteProperty(result,'constructor');Reflect.deleteProperty(result,'then');
  }
  const terminal=await op.result;
  assert.equal(terminal.code,'ENGINE_COMPLETED_REPORTED');
  metadata(candidate,p);
  assert.deepEqual(candidate.technicalEvent,{kind:'technical_event',report:'engine_completed_worker_clean'});
  assert.equal(getters,0);assert.equal(forgedCompletions,0);
});

test('memory E: original source/binding, frozen completion and repeated closed reads carry no current-use capability',async t=>{
  let releaseSink:()=>void=()=>{},sinkCalls=0;
  const f=setup(t,{sink:()=>{sinkCalls++;return new Promise<void>(resolve=>{releaseSink=resolve;});}});
  t.after(()=>{releaseSink();});
  const source={id:'synthetic-source-revision',revision:7};
  const base=plan('memory-source'),binding={...base.binding,contextRevision:4},expression={...base.expression};
  const p={...base,binding,expression,sourceRefs:[source]},expected=f.controller.prepare(p,text);
  const op=f.controller.submit(p,text),pending=projectSpeechMemoryCandidate(f.controller,op);
  source.revision=8;binding.contextRevision=5;expression.sha256=speechHash('changed source');expression.utf8Bytes=1;
  await tick();
  const worker=f.backend.workers[0]!;
  assert.deepEqual(worker.dispatches,[text]);
  worker.complete();
  const terminal=await op.result,candidate=await pending;await tick();
  metadata(candidate,expected);
  assert.equal(candidate.outcome,'backend_completed_reported');
  assert.deepEqual(candidate.technicalEvent,{kind:'technical_event',report:'engine_completed_worker_clean'});
  assert.equal(candidate.provenance.ownerInstanceId,worker.token.lease.ownerInstanceId);
  assert.equal(candidate.provenance.controllerGeneration,worker.token.controllerGeneration);
  assert.equal(candidate.expression.sourceRefs[0]!.revision,7);
  assert.equal(candidate.provenance.binding.contextRevision,4);
  assert.equal(sinkCalls,1);assert.equal(terminal.forwarding,'pending');
  assert.equal(f.authority.claimCalls,1);assert.equal(f.authority.releases,1);
  const serialized=JSON.stringify(candidate);
  assert.throws(()=>{(candidate.expression.sourceRefs[0] as {revision:number}).revision=100;},TypeError);
  assert.throws(()=>{(candidate.provenance.binding as {contextRevision:number}).contextRevision=100;},TypeError);
  assert.throws(()=>f.controller.prepare(candidate,text),/INVALID_SHAPE/);
  assert.throws(()=>f.controller.submit(candidate,text),/INVALID_SHAPE/);
  await f.controller.rebind('later-binding');
  f.gate.invalidate();await f.controller.close();
  releaseSink();worker.event('completed');await tick();
  assert.equal(op.snapshot().forwarding,'forwarded');
  assert.equal(terminal.forwarding,'pending','late sink settlement cannot rewrite the original result');
  assert.equal(await op.result,terminal);
  const before=f.activity(),beforeSink=sinkCalls;
  for(let i=0;i<5;i++){
    const native=await f.controller.observeOperation(op);
    assert.equal(native.provenance.binding.controllerBindingId,'binding');
    assert.equal(native.provenance.controllerGeneration,worker.token.controllerGeneration);
    assert.equal(JSON.stringify(await projectSpeechMemoryCandidate(f.controller,op)),serialized);
  }
  assert.deepEqual(f.activity(),before);assert.equal(sinkCalls,beforeSink);
  assert.throws(()=>f.controller.submit(plan('memory-current-use'),text),/CONTROLLER_UNAVAILABLE/);
  assert.deepEqual(f.activity(),before);
  assert.deepEqual(Object.keys(op).sort(),['result','snapshot'],'no body or current-use resolver is added to the operation');
});
