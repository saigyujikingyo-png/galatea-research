import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { BoundedSpeechBuffer } from '../src/speech-buffer.ts';
import type { SpeechBufferPump } from '../src/speech-buffer.ts';
import type { SpeechIdleSubmission } from '../src/speech-controller.ts';
import { canonicalSpeech, speechEffectKey, speechHash, speechResourceKey } from '../src/speech-contract.ts';
import type { SpeechOperation, SpeechPlan } from '../src/speech-contract.ts';
import { fixture, plan, text, tick } from './fixtures/speech-synthetic.ts';

function setup(t: TestContext, options: Parameters<typeof fixture>[0] = {}) {
  const f=fixture(options);
  t.after(async()=>{await f.controller.close();});
  return {...f,buffer:new BoundedSpeechBuffer(f.controller)};
}
function operation(result: SpeechBufferPump | SpeechIdleSubmission): SpeechOperation {
  assert.ok('operation' in result,'expected an original SpeechOperation');
  return result.operation;
}
function prepared(f: ReturnType<typeof setup>, id: string, publicText=text): SpeechPlan {
  const p=plan(id);
  return f.controller.prepare({...p,expression:{...p.expression,sha256:speechHash(publicText),
    utf8Bytes:Buffer.byteLength(publicText,'utf8')}},publicText);
}
function counts(f: ReturnType<typeof setup>) {
  return {claims:f.authority.claimCalls,effects:f.authority.effects.size,workers:f.backend.workers.length,
    dispatches:f.backend.workers.reduce((n,w)=>n+w.dispatches.length,0)};
}

test('buffer 1: atomic idle admission skips input and gates; default submit queue and reentry remain intact',async t=>{
  const f=setup(t);let gates=0,touches=0;f.gate.hook=()=>{gates++;};
  const a=plan('idle-a'),b=plan('idle-b');
  const first=operation(f.controller.submitIfIdle(a,text));await tick();
  const poison=new Proxy({}, {getPrototypeOf(){touches++;throw new Error('INPUT_TOUCHED');}});
  const before=counts(f),beforeGates=gates;
  assert.deepEqual(f.controller.submitIfIdle(poison,text),{status:'busy'});
  assert.deepEqual(f.controller.submitIfIdle(b,text),{status:'busy'});
  assert.deepEqual(f.controller.submitIfIdle(a,text),{status:'busy'});
  assert.equal(touches,0);assert.equal(gates,beforeGates);assert.deepEqual(counts(f),before);
  assert.equal(f.controller.submit(a,text),first,'legacy duplicate still returns its exact operation');
  f.backend.workers[0]!.complete();await first.result;await tick();
  // A changed fingerprint under the previously BUSY key proves no hidden record was consumed.
  const second=operation(f.controller.submitIfIdle({...b,turnId:'after-busy'},text));await tick();
  f.backend.workers[1]!.complete();await second.result;await tick();
  const third=f.controller.submit(plan('legacy-active'),text);
  const queued=f.controller.submit(plan('legacy-queued'),text);
  assert.equal(queued.snapshot().phase,'queued');
  assert.deepEqual(f.controller.submitIfIdle(poison,text),{status:'busy'});assert.equal(touches,0);
  await tick();f.backend.workers[2]!.complete();await third.result;await tick();
  assert.equal(f.backend.workers.length,4,'legacy submit still drains its own queue');
  f.backend.workers[3]!.complete();await queued.result;await tick();
  await f.controller.close();
  assert.throws(()=>f.controller.submitIfIdle(poison,text),/CONTROLLER_UNAVAILABLE/);assert.equal(touches,0);
  assert.equal(f.controller.submit(a,text),first,'legacy duplicate lookup still precedes unavailable');
  const invalid=setup(t);invalid.gate.invalidate();
  assert.throws(()=>invalid.controller.submitIfIdle(poison,text),/CONTROLLER_UNAVAILABLE/);
  const reentrant=setup(t);
  reentrant.gate.hook=()=>{assert.throws(()=>reentrant.controller.submitIfIdle(poison,text),/REENTRANT_PORT/);};
  assert.throws(()=>reentrant.controller.submitIfIdle(plan('outer'),text),/CURRENT_GATE_REJECTED/);
  assert.deepEqual(counts(reentrant),{claims:0,effects:0,workers:0,dispatches:0});assert.equal(touches,0);
});

test('buffer 2: one prepared whole utterance, original byte/chunk/budget limits, no admission or empty auto-pump',async t=>{
  const f=setup(t),b=f.buffer,token=b.capture();let gates=0;f.gate.hook=()=>{gates++;};
  assert.equal(Object.isFrozen(token),true);assert.equal(b.capture(),token);
  assert.deepEqual(b.pump(),{status:'EMPTY_WAIT'});assert.deepEqual(f.receipts,[]);
  const p=prepared(f,'bounded');
  assert.throws(()=>b.admit(token,{publicText:text} as unknown as SpeechPlan,text),/INVALID_SHAPE/);
  const over='语'.repeat(80)+'a',base=plan('oversize');
  assert.equal(over.length,81);assert.equal(Buffer.byteLength(over,'utf8'),241);
  assert.throws(()=>b.admit(token,{...base,expression:{...base.expression,sha256:speechHash(over),utf8Bytes:241}},over),/EXPRESSION_MISMATCH/);
  assert.throws(()=>b.admit(token,{...p,maxUtteranceMs:5001},text),/INVALID_NUMBER/);
  assert.throws(()=>b.admit(token,{...p,chunk:{mode:'whole-utterance',index:1,final:true}} as unknown as SpeechPlan,text),/UNSUPPORTED_CHUNK/);
  const edge='语'.repeat(80),accepted=prepared(f,'edge',edge);
  b.admit(token,accepted,edge);await tick();
  assert.deepEqual(counts(f),{claims:0,effects:0,workers:0,dispatches:0});assert.equal(gates,0);
  assert.throws(()=>b.admit(token,p,text),/SPEECH_BUFFER_BACKPRESSURE/);
  const op=operation(b.pump());assert.deepEqual(b.pump(),{status:'EMPTY_WAIT'});await tick();
  assert.deepEqual(f.backend.workers[0]!.dispatches,[edge]);
  assert.equal(f.backend.workers[0]!.token.fingerprint,speechHash(canonicalSpeech(accepted)));
  f.backend.workers[0]!.complete();const result=await op.result;await tick();
  assert.equal(result.outcome,'backend_completed_reported');assert.equal(result.deviceSilenceObserved,false);
  assert.equal(result.receipts[0]!.userAudibility,'NOT_EVALUATED');
  assert.deepEqual(b.pump(),{status:'EMPTY_WAIT'});assert.equal(f.backend.workers.length,1);
});

test('buffer 3: terminal result with pending release remains BUSY with zero effects; only a new pump starts the pending item',async t=>{
  const f=setup(t),b=f.buffer,token=b.capture();let gates=0;f.gate.hook=()=>{gates++;};
  let release!:()=>void,releaseEntered=false;
  const barrier=new Promise<void>(resolve=>{release=resolve;}),originalRelease=f.authority.output.release;
  f.authority.output.release=async(lease,evidence)=>{releaseEntered=true;await barrier;await originalRelease(lease,evidence);};
  t.after(()=>{release();});
  const firstPlan=prepared(f,'release-a'),pendingPlan=prepared(f,'release-b');
  b.admit(token,firstPlan,text);const first=operation(b.pump());await tick();
  b.admit(token,pendingPlan,text);
  let attempts=0;const submit=f.controller.submitIfIdle.bind(f.controller);
  f.controller.submitIfIdle=(...args)=>{attempts++;return submit(...args);};
  let before=counts(f),beforeGates=gates;
  assert.deepEqual(b.pump(),{status:'BUSY'});assert.equal(attempts,1);
  assert.deepEqual(counts(f),before);assert.equal(gates,beforeGates);
  f.backend.workers[0]!.complete();const result=await first.result;
  assert.equal(result.outcome,'backend_completed_reported');assert.equal(result.workerExited,true);
  assert.equal(releaseEntered,true);assert.equal(f.authority.leases.size,1);
  before=counts(f);beforeGates=gates;
  assert.deepEqual(b.pump(),{status:'BUSY'});assert.equal(attempts,2);
  assert.deepEqual(counts(f),before);assert.equal(gates,beforeGates);
  assert.equal(f.authority.effects.has(speechEffectKey(pendingPlan)),false);
  release();await tick();assert.equal(f.authority.leases.size,0);
  assert.deepEqual(counts(f),before,'release completion must not install a hidden queue or pump');
  const second=operation(b.pump());assert.equal(attempts,3);await tick();
  assert.equal(second.snapshot().fingerprint,speechHash(canonicalSpeech(pendingPlan)));
  assert.equal(f.backend.workers.length,2);assert.equal(f.authority.claimCalls,2);
  f.backend.workers[1]!.complete();await second.result;await tick();
});

test('buffer 4: release failure and post-dispatch UNKNOWN keep the original authority history and block pumping',async t=>{
  for (const failure of ['release','worker'] as const) {
    const f=setup(t),b=f.buffer,token=b.capture(),p=prepared(f,'failure-'+failure);
    if(failure==='release')f.authority.output.release=async()=>{throw new Error('synthetic release failure');};
    b.admit(token,p,text);const op=operation(b.pump());await tick();
    const next=prepared(f,'blocked-'+failure);b.admit(token,next,text);
    if(failure==='release')f.backend.workers[0]!.complete();else f.backend.workers[0]!.exit({exitCode:1});
    const result=await op.result;await tick();
    assert.equal(result.outcome,failure==='release'?'backend_completed_reported':'unknown_after_dispatch');
    const before=counts(f);let gateCalls=0;f.gate.hook=()=>{gateCalls++;};
    assert.throws(()=>b.pump(),/CONTROLLER_UNAVAILABLE/);
    assert.deepEqual(counts(f),before);assert.equal(gateCalls,0);
    assert.equal(f.authority.leases.get(speechResourceKey(p))!.blocked,true);
    assert.equal(f.authority.effects.get(speechEffectKey(p)),speechHash(canonicalSpeech(p)));
    assert.equal(f.authority.effects.has(speechEffectKey(next)),false);
    f.backend.workers[0]!.event('completed');await tick();
    assert.throws(()=>b.pump(),/CONTROLLER_UNAVAILABLE/);assert.equal(f.authority.leases.size,1);
    await b.stop();assert.throws(()=>b.admit(token,next,text),/SPEECH_BUFFER_STALE_TOKEN/);
    assert.deepEqual(b.pump(),{status:'EMPTY_WAIT'});assert.equal(f.authority.leases.size,1);
  }
});

test('buffer 5: owner token, stop before/after dispatch, and synchronous stop/capture/admit preserve the new pending identity',async t=>{
  const f=setup(t),other=setup(t),b=f.buffer,token=b.capture(),p=prepared(f,'token');
  assert.throws(()=>b.admit(Object.freeze({...token}),p,text),/SPEECH_BUFFER_STALE_TOKEN/);
  assert.throws(()=>b.admit(other.buffer.capture(),p,text),/SPEECH_BUFFER_STALE_TOKEN/);
  b.admit(token,p,text);const stopped=b.stop();
  assert.throws(()=>b.admit(token,p,text),/SPEECH_BUFFER_STALE_TOKEN/);
  assert.deepEqual(b.pump(),{status:'EMPTY_WAIT'});await stopped;assert.equal(f.backend.workers.length,0);
  const fresh=b.capture();assert.notEqual(fresh,token);assert.equal(fresh.generation,token.generation+1);
  b.admit(fresh,p,text);const op=operation(b.pump());await tick();
  const worker=f.backend.workers[0]!;worker.stopSettles=false;
  const stopping=b.stop();let resolved=false;void stopping.then(()=>{resolved=true;});
  assert.throws(()=>b.admit(fresh,p,text),/SPEECH_BUFFER_STALE_TOKEN/);
  const nextToken=b.capture(),next=prepared(f,'after-stop');b.admit(nextToken,next,text);
  assert.deepEqual(b.pump(),{status:'BUSY'});
  worker.event('stopped');await tick();assert.equal(resolved,false);assert.equal(f.authority.leases.size,1);
  assert.equal(op.snapshot().outcome,null,'engine stop alone is not settlement');
  worker.event('completed');assert.notEqual(op.snapshot().outcome,'backend_completed_reported');
  worker.exit();const report=await stopping;assert.equal(report.requestAccepted,true);assert.equal(report.workerExited,true);
  assert.equal(report.deviceSilenceObserved,false);assert.equal((await op.result).outcome,'stopped_reported');await tick();
  assert.equal(f.backend.workers.length,1,'settlement must not pump the newly admitted item');
  const after=operation(b.pump());await tick();f.backend.workers[1]!.complete();await after.result;await tick();

  const re=setup(t),rb=re.buffer,oldToken=rb.capture(),old=prepared(re,'reentrant-old'),replacement=prepared(re,'reentrant-new');
  rb.admit(oldToken,old,text);let checks=0,cleanup:Promise<unknown>|undefined;
  re.gate.hook=()=>{if(++checks===2){cleanup=rb.stop();const current=rb.capture();rb.admit(current,replacement,text);}};
  const cancelled=operation(rb.pump());await cleanup;
  assert.equal((await cancelled.result).outcome,'cancelled_before_dispatch');await tick();
  assert.throws(()=>rb.admit(oldToken,old,text),/SPEECH_BUFFER_STALE_TOKEN/);
  assert.equal(re.backend.workers.length,0);
  re.gate.hook=null;
  const replaced=operation(rb.pump());await tick();
  assert.equal(replaced.snapshot().effectKey,speechEffectKey(replacement));
  assert.equal(re.backend.workers.length,1);re.backend.workers[0]!.complete();await replaced.result;await tick();

  // Earlier than the gate hook: prepare reads the trusted backend capability accessor.
  const cap=setup(t),cb=cap.buffer,previousToken=cb.capture();
  const oldText='先前获准的公开测试句。',newText='停止后新获准的公开测试句。';
  const beforeStop=prepared(cap,'capability-old',oldText),afterStop=prepared(cap,'capability-new',newText);
  cb.admit(previousToken,beforeStop,oldText);
  const capabilities=cap.backend.capabilities;let armed=true,capabilityStops=0,capGates=0,capCleanup:Promise<unknown>|undefined;
  cap.gate.hook=()=>{capGates++;};
  Object.defineProperty(cap.backend,'capabilities',{configurable:true,get(){
    if(armed){armed=false;capabilityStops++;capCleanup=cb.stop();cb.admit(cb.capture(),afterStop,newText);}
    return capabilities;
  }});
  assert.throws(()=>cb.pump(),/CURRENT_GATE_REJECTED/);await capCleanup;await tick();
  assert.equal(capabilityStops,1);assert.equal(capGates,0);
  assert.deepEqual(counts(cap),{claims:0,effects:0,workers:0,dispatches:0});
  assert.throws(()=>cb.admit(previousToken,beforeStop,oldText),/SPEECH_BUFFER_STALE_TOKEN/);
  const current=operation(cb.pump());await tick();
  assert.equal(current.snapshot().effectKey,speechEffectKey(afterStop));
  assert.equal(cap.backend.workers.length,1);assert.deepEqual(cap.backend.workers[0]!.dispatches,[newText]);
  assert.equal(cap.authority.claimCalls,1);assert.equal(cap.authority.effects.has(speechEffectKey(beforeStop)),false);
  cap.backend.workers[0]!.complete();await current.result;await tick();
});

test('buffer 6: original deadline, current gate, signal, claim and duplicate outcomes remain operation-scoped',async t=>{
  let now=100;const expired=setup(t,{now:()=>now}),ep=plan('expired',{dispatchDeadlineMonotonicMs:20100});
  expired.buffer.admit(expired.buffer.capture(),expired.controller.prepare(ep,text),text);now=20101;
  assert.throws(()=>expired.buffer.pump(),/CURRENT_GATE_REJECTED/);assert.equal(expired.authority.claimCalls,0);
  const revoked=setup(t),rp=prepared(revoked,'revoked');
  revoked.buffer.admit(revoked.buffer.capture(),rp,text);revoked.gate.invalidate();
  assert.throws(()=>revoked.buffer.pump(),/CONTROLLER_UNAVAILABLE/);assert.equal(revoked.authority.claimCalls,0);
  await revoked.buffer.stop();assert.deepEqual(revoked.buffer.pump(),{status:'EMPTY_WAIT'});
  const aborted=setup(t),abort=new AbortController();
  aborted.buffer.admit(aborted.buffer.capture(),prepared(aborted,'aborted'),text,abort.signal);abort.abort();
  assert.equal(aborted.authority.claimCalls,0);assert.equal((await operation(aborted.buffer.pump()).result).outcome,'cancelled_before_dispatch');
  assert.equal(aborted.backend.workers.length,0);
  for (const status of ['existing','conflict','unknown'] as const) {
    const f=setup(t),b=f.buffer,token=b.capture(),p=prepared(f,'history-'+status),key=speechEffectKey(p);
    const prior=status==='conflict'?speechHash('different historical fingerprint'):speechHash(canonicalSpeech(p));
    f.authority.effects.set(key,prior);
    if(status==='unknown')f.authority.claimHook=async()=>({status:'unknown'});
    b.admit(token,p,text);const op=operation(b.pump()),result=await op.result;await tick();
    assert.equal(result.outcome,'failed_before_dispatch');
    assert.equal(result.code,status==='existing'?'ALREADY_CONSUMED':status==='conflict'?'EFFECT_CONFLICT':'CLAIM_UNKNOWN');
    assert.equal(f.backend.workers.length,0);assert.equal(f.authority.effects.get(key),prior);
    // No inference about historical speech: only this operation has no dispatch.
    assert.equal(result.receipts[0]!.userAudibility,'NOT_EVALUATED');
    b.admit(token,p,text);assert.equal(operation(b.pump()),op);assert.equal(f.authority.claimCalls,1);
    b.admit(token,{...p,turnId:'changed-fingerprint'},text);
    assert.throws(()=>b.pump(),/EFFECT_CONFLICT/);assert.equal(f.authority.effects.get(key),prior);
  }
});
