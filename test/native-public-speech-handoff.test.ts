import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { createServer } from 'node:https';
import type { Duplex } from 'node:stream';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createChatHttpService, bindLivePortForHost, CHAT_HTTP_LIMITS } from '../src/chat-http-service.ts';
import type { LiveReadCurrent } from '../src/chat-live-transport.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import { launchTextInstance, TextInstanceError } from '../src/text-instance-launcher.ts';
import type { CommittedPublicExpression, TextInstance, TextInstanceCommittedSpeechConfig } from '../src/text-instance-launcher.ts';
import { SpeechError, speechHash } from '../src/speech-contract.ts';
import type { SpeechPlan } from '../src/speech-contract.ts';
import { admission, CERT, KEY, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { FakeAuthority, FakeBackend, FakeGate, profile } from './fixtures/speech-synthetic.ts';

// Author-only NATIVE_TEXT_PROVENANCE_WITH_SYNTHETIC_SPEECH_ONLY.
// Real native in-process TLS/anchored retention; synthetic text answers, authority and backend.
// The invocation chooses and verifies its isolated temporary root; tests remain portable.
const seven = (option = 'SPEAK', text = 'Synthetic committed expression.') => JSON.stringify({ version: 1, option,
  ...(['SPEAK','ASK'].includes(option) ? { text } : {}) });
const code = (expected: string) => (error: unknown) => error instanceof SpeechError && error.code === expected;
function speechConfig() {
  const authority = new FakeAuthority(), backend = new FakeBackend(), gate = new FakeGate();
  let acquisitions = 0;
  const acquire = authority.output.acquire;
  authority.output.acquire = input => { acquisitions++; return acquire(input); };
  const config: TextInstanceCommittedSpeechConfig = { mode: 'synthetic-test',
    ports: { backend, gate, authority, sink: { forward() {} }, controllerBindingId: 'synthetic-native-bridge' },
    fixed: { effectNamespaceId: 'synthetic-native-expression', hostId: 'synthetic-host',
      hostGeneration: 0, permissionId: 'synthetic-speech-permission', permissionEpoch: 0, contextRevision: 0,
      profile, dispatchWithinMs: 20_000, maxUtteranceMs: 5000 } };
  return { config, authority, backend, gate, get acquisitions() { return acquisitions; } };
}
async function fixture(t: TestContext, options: { connected?: boolean; empty?: boolean; inbox?: boolean; receipt?: boolean;
  customize?: (speech: ReturnType<typeof speechConfig>) => void } = {}) {
  const root = tempRoot(), memory = admission(), keys = generateKeySet(), raw = scriptedRaw();
  t.diagnostic('RETAINED_SYNTHETIC_ROOT=' + root); provision(root);
  const instances: TextInstance[] = [];
  t.after(async () => { for (const i of instances) await i.close(); memory.close(); });
  const seed = await launchTextInstance(configFor({ root, keys, raw: raw.raw, memory, port: await freePort(), mode: 'create', scopeId: null }));
  instances.push(seed);
  const nativeId = 'synthetic-source', exactText = 'Synthetic selected reference for an explicit expression.';
  const sourceRef = seed.admitSelected({ nativeId, exactText });
  const publication = approveTextInstanceMemory(seed, { nativeId, sourceRef, exactText }, { query: exactText, limit: 4 });
  assert.equal(publication.kind, 'PUBLISHED_REFERENCE');
  if (publication.kind !== 'PUBLISHED_REFERENCE') throw new Error('REFERENCE_REQUIRED');
  const ref = publication.memoryRef, scopeId = seed.descriptor.scopeId;
  await seed.close();
  const speech = speechConfig(); options.customize?.(speech);
  const port = await freePort(), base = configFor({ root, keys, raw: raw.raw, memory, port, mode: 'open', scopeId,
    refs: options.empty ? [] : [ref], disclosure: 'BOUND_ROUTE' });
  if (options.inbox) mkdirSync(join(root,'inbox'), { mode: 0o700 });
  const instance = await launchTextInstance({ ...base, committedSpeech: speech.config,
    ...(options.inbox ? { inbox: { mode: 'create' as const, directory: join(root,'inbox'), journalId: 'synthetic-bridge-inbox', ttlMs: 60_000 } } : {}) });
  instances.push(instance); assert(instance.committedSpeech);
  const facade = instance.committedSpeech;
  const receiptContext = options.receipt ? instance.openReceiptContext() : undefined;
  const request = (requestId: string, empty = false) => ({ requestId, selection: instance.select({ ...emptySlots(), goal: options.empty || empty ? null : ref }) });
  raw.answer(decision('ENTER'));
  assert.equal((await instance.consider(request('enter'))).kind,'DECIDED');
  await until(() => !instance.snapshot().live.actualPending);
  const client = tlsClient(t,port);
  const session = await login(client, () => instance.issuePairingCode());
  const stream = options.connected === false ? null : await client.events(session);
  const ready = stream ? await stream.next('READY') : null;
  async function capture(id = 'expression', text = 'Synthetic committed expression.') {
    raw.answer(seven('SPEAK',text));
    const result = await facade.considerSevenWithExpression(request(id));
    await until(() => !instance.snapshot().live.actualPending);
    return result;
  }
  return { ...speech, speech, instance, facade, raw, ref, sourceRef, nativeId, request, capture, client, session, stream, ready, receiptContext,
    revoke() { instance.revokeSource({ nativeId, sourceRef }); } };
}
async function dispatched(f: Awaited<ReturnType<typeof fixture>>) {
  await until(() => f.backend.workers.some(w => w.dispatches.length > 0));
  return f.backend.workers.at(-1)!;
}
function noSpeech(f: Awaited<ReturnType<typeof fixture>>) {
  assert.equal(f.speech.acquisitions,0); assert.equal(f.authority.claimCalls,0); assert.equal(f.backend.workers.length,0);
}

test('native retained/taken text UNKNOWN needs explicit submit; exact frozen source and original result survive', async t => {
  const seen: SpeechPlan[] = [];
  const f = await fixture(t,{customize(s) { s.gate.check = (plan?: SpeechPlan) => { assert(plan); seen.push(plan); return true; }; }}), result = await f.capture();
  assert.equal(result.nativeResult.kind,'SELECTED'); assert(result.expression);
  if (result.nativeResult.kind !== 'SELECTED') throw new Error('SELECTED_REQUIRED');
  assert.equal(result.nativeResult.delivery?.kind,'UNKNOWN');
  const frame = await f.stream!.next('PUBLIC_TEXT');
  assert.deepEqual(f.instance.reconcileReceipt('expression'), { kind: 'UNCHANGED', receipt: { state:'taken', reserved:true, deliveryId:frame.operationId } });
  noSpeech(f); assert.equal(f.raw.calls.length,2);
  f.gate.hook = () => {}; // Existing gate object; bridge captured its actual method, not this data field.
  const originalStart = f.backend.start;
  // Method replacement after launch must not redirect the captured backend method.
  f.backend.start = () => { throw new Error('MUTATED_METHOD_MUST_NOT_RUN'); };
  f.backend.startHook = worker => { assert(worker); };
  const op = f.facade.submitCommittedSpeech(result.expression);
  const worker = await dispatched(f);
  assert.deepEqual(worker.dispatches,['Synthetic committed expression.']);
  assert.equal(f.authority.claimCalls,1); assert.equal(f.raw.calls.length,2);
  worker.complete(); assert.equal((await op.result).outcome,'backend_completed_reported');
  await until(() => f.authority.releases === 1);
  assert.equal(result.nativeResult.delivery?.kind,'UNKNOWN');
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
  f.backend.start = originalStart; assert(seen.length > 0);
  for (const plan of seen) { assert.deepEqual(plan.sourceRefs,[f.ref]); assert.equal(plan.turnId,frame.operationId); assert.equal(plan.sessionId,f.ready!.roomEpoch); assert.equal(plan.binding.scopeId,f.instance.descriptor.scopeId); }
});

test('same text/JSON/foreign identities cannot manufacture an expression, or steal the current slot', async t => {
  const a = await fixture(t), b = await fixture(t), first = await a.capture(), foreign = await b.capture();
  assert(first.expression && foreign.expression);
  for (const fake of [{}, JSON.parse(JSON.stringify(first.expression)), foreign.expression])
    assert.throws(() => a.facade.submitCommittedSpeech(fake as CommittedPublicExpression),code('INVALID_OR_CONSUMED_EXPRESSION'));
  noSpeech(a); noSpeech(b);
  const op = a.facade.submitCommittedSpeech(first.expression); (await dispatched(a)).complete(); await op.result;
});

test('one unconsumed slot; new selection cannot replace the consumed plan source association', async t => {
  const f = await fixture(t), first = await f.capture('first'), second = await f.capture('second');
  assert(first.expression && second.expression);
  assert.throws(() => f.facade.submitCommittedSpeech(first.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
  f.backend.autoReady = false;
  const op = f.facade.submitCommittedSpeech(second.expression);
  await until(() => f.backend.workers.length === 1);
  f.raw.answer(seven('SILENT'));
  const silent = await f.facade.considerSevenWithExpression(f.request('new-empty-selection',true));
  assert.equal(silent.expression,null); assert.equal(silent.nativeResult.kind,'SELECTED');
  f.backend.workers[0]!.makeReady(); const worker = await dispatched(f); worker.complete();
  assert.equal((await op.result).outcome,'backend_completed_reported');
});

test('NOT_CONNECTED before retention has no expression even with ready/taken attempted', async t => {
  const f = await fixture(t,{connected:false}), result = await f.capture();
  assert.equal(result.expression,null); assert.equal(result.nativeResult.kind,'SELECTED');
  if (result.nativeResult.kind === 'SELECTED') assert.equal(result.nativeResult.delivery?.kind,'NOT_SENT');
  noSpeech(f);
});

test('empty references and over-240-byte text remain text only; no invented refs or truncation', async t => {
  const empty = await fixture(t,{empty:true}), noRefs = await empty.capture();
  assert.equal(noRefs.expression,null); noSpeech(empty);
  const long = await fixture(t), result = await long.capture('long','界'.repeat(81));
  assert.equal(result.nativeResult.kind,'SELECTED'); assert.equal(result.expression,null); noSpeech(long);
  assert.equal((await long.stream!.next('PUBLIC_TEXT')).text,'界'.repeat(81));
});

test('receiptContext is explicitly text-only after native execution; null is not text failure', async t => {
  const f = await fixture(t,{receipt:true}), receiptContext = f.receiptContext!;
  f.raw.answer(seven());
  const result = await f.facade.considerSevenWithExpression({ ...f.request('receipt-expression'), receiptContext });
  assert.equal(result.nativeResult.kind,'SELECTED'); assert.equal(result.expression,null);
  assert.equal((await f.stream!.next('PUBLIC_TEXT')).text,'Synthetic committed expression.'); noSpeech(f);
});

test('selectedInbox executes original consumption and public text, but never signs a speech handle', async t => {
  const f = await fixture(t,{inbox:true});
  await receive(f.client,f.session,'New synthetic explicit inbox input.');
  const item = f.instance.inbox!.save(f.instance.inbox!.received()[0]!.reference).receipt;
  f.raw.answer(seven());
  const result = await f.facade.considerSevenWithExpression(f.request('inbox-expression'),item.identity);
  assert.equal(result.nativeResult.kind,'SELECTED'); assert.equal(result.expression,null);
  assert.equal((await f.stream!.next('PUBLIC_TEXT')).text,'Synthetic committed expression.'); noSpeech(f);
});


test('taken persistence fault before offer never issues a handle or starts speech', async t => {
  const terminal = AnchoredVault.prototype.terminal;
  let armed = false, faults = 0;
  t.mock.method(AnchoredVault.prototype,'terminal',function(this: AnchoredVault,...args: Parameters<AnchoredVault['terminal']>) {
    if (armed && args[0] === 'expression' && args[1] === 'taken') { faults++; throw new Error('SYNTHETIC_TAKEN_FAULT'); }
    return terminal.apply(this,args);
  });
  const f = await fixture(t); armed = true;
  const result = await f.capture();
  assert.equal(faults,1); assert.equal(result.nativeResult.kind,'UNKNOWN'); assert.equal(result.expression,null);
  assert.equal(f.stream!.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length,0); noSpeech(f);
});

test('retention alone with failed original receipt read cannot produce a handle', async t => {
  const receipt = AnchoredVault.prototype.requestReceipt;
  let armed = false, faults = 0;
  t.mock.method(AnchoredVault.prototype,'requestReceipt',function(this: AnchoredVault,id: string) {
    const value = receipt.call(this,id);
    if (armed && id === 'expression' && value?.state === 'taken') { faults++; throw new Error('SYNTHETIC_RECEIPT_READ_FAULT'); }
    return value;
  });
  const f = await fixture(t); armed = true;
  const result = await f.capture();
  assert(faults > 0); assert.equal(result.nativeResult.kind,'SELECTED'); assert.equal(result.expression,null);
  assert.equal((await f.stream!.next('PUBLIC_TEXT')).text,'Synthetic committed expression.'); noSpeech(f);
});

test('pre-retention raw UNKNOWN preserves physical hold and never falls back to voice', async t => {
  const f = await fixture(t), held = f.raw.hold(seven());
  const pending = f.facade.considerSevenWithExpression(f.request('held'));
  await until(() => f.raw.calls.length === 2);
  f.instance.pause(); const result = await pending;
  assert.equal(result.nativeResult.kind,'UNKNOWN'); assert.equal(result.expression,null);
  assert.equal(f.instance.snapshot().live.actualPending,true); noSpeech(f);
  held.release(); await until(() => !f.instance.snapshot().live.actualPending); // Physical settlement only, no replay.
});

test('source revocation during original claim await cancels without dispatch and still releases exact lease', async t => {
  const f = await fixture(t), result = await f.capture(); assert(result.expression);
  let resolve!: (value: {status:'claimed'}) => void;
  f.authority.claimHook = () => new Promise(r => { resolve = r; });
  const op = f.facade.submitCommittedSpeech(result.expression);
  await until(() => f.authority.claimCalls === 1);
  f.revoke(); resolve({status:'claimed'});
  assert.equal((await op.result).outcome,'cancelled_before_dispatch');
  await until(() => f.authority.releases === 1);
  assert.equal(f.backend.workers.length,0); assert.equal(f.authority.leases.size,0);
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('independent speech consent invalidation across ready await stops original worker without dispatch', async t => {
  const f = await fixture(t), result = await f.capture(); assert(result.expression);
  f.backend.autoReady = false;
  const op = f.facade.submitCommittedSpeech(result.expression);
  await until(() => f.backend.workers.length === 1);
  f.gate.invalidate(); f.backend.workers[0]!.makeReady();
  assert.equal((await op.result).outcome,'cancelled_before_dispatch');
  await until(() => f.authority.releases === 1);
  assert.equal(f.backend.workers[0]!.dispatches.length,0); assert(f.backend.workers[0]!.stops > 0);
});

for (const boundary of ['gate','now-after-gate','lease-isCurrent'] as const) test(`Host revoke in ${boundary} callback is closed at callback tail`, async t => {
  let trigger = () => {}, armed = false, gateRead = false;
  const f = await fixture(t,{customize(s) {
    s.gate.check = () => { gateRead = true; if (armed && boundary === 'gate') { armed=false; trigger(); } return true; };
    Object.assign(s.config, { ports: { ...s.config.ports, now: () => {
      if (armed && boundary === 'now-after-gate' && gateRead) { armed=false; trigger(); }
      return performance.now();
    } } });
    const current = s.authority.output.isCurrent;
    s.authority.output.isCurrent = lease => { const valid = current(lease);
      if (armed && boundary === 'lease-isCurrent') { armed=false; trigger(); }
      return valid;
    };
  } });
  const result = await f.capture(); assert(result.expression); trigger = () => f.revoke(); armed = true;
  let op: ReturnType<typeof f.facade.submitCommittedSpeech> | undefined;
  try { op = f.facade.submitCommittedSpeech(result.expression); } catch (error) { assert(error instanceof SpeechError); }
  if (op) await op.result;
  assert.equal(armed,false); assert.equal(f.backend.workers.reduce((n,w)=>n+w.dispatches.length,0),0);
  if (f.speech.acquisitions) await until(() => f.authority.releases === 1);
});

test('reentrant submit consumes once; synchronous gate refusal never refunds the original handle', async t => {
  const f = await fixture(t), result = await f.capture(); assert(result.expression);
  let reentered = 0;
  f.gate.hook = () => { reentered++; assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),code('REENTRANT_SPEECH_BRIDGE')); };
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),code('CURRENT_GATE_REJECTED'));
  assert.equal(reentered,1); noSpeech(f);
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('literal gate refusal and CLAIM_UNKNOWN are no-refund attempts, not instructions to retry', async t => {
  const denied = await fixture(t), first = await denied.capture(); assert(first.expression);
  denied.gate.current = false;
  assert.throws(() => denied.facade.submitCommittedSpeech(first.expression!),code('CURRENT_GATE_REJECTED'));
  assert.throws(() => denied.facade.submitCommittedSpeech(first.expression!),code('INVALID_OR_CONSUMED_EXPRESSION')); noSpeech(denied);
  const unknown = await fixture(t), second = await unknown.capture(); assert(second.expression);
  unknown.authority.claimHook = async () => ({status:'unknown'});
  const op = unknown.facade.submitCommittedSpeech(second.expression);
  assert.equal((await op.result).code,'CLAIM_UNKNOWN'); assert.equal(unknown.backend.workers.length,0);
  assert.throws(() => unknown.facade.submitCommittedSpeech(second.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('post-dispatch UNKNOWN blocks original device lease; close cannot release, replay or invent stopped evidence', async t => {
  const f = await fixture(t), result = await f.capture(); assert(result.expression);
  const op = f.facade.submitCommittedSpeech(result.expression), worker = await dispatched(f);
  worker.stopSettles = false;
  f.instance.pause();
  const ended = await op.result;
  assert.equal(ended.outcome,'unknown_after_dispatch'); assert.equal(ended.workerExited,false);
  assert.equal(f.authority.releases,0); assert.equal(f.authority.leases.size,1);
  assert.equal([...f.authority.leases.values()][0]!.blocked,true);
  await f.instance.close(); assert.equal(f.authority.releases,0); assert.equal(worker.dispatches.length,1);
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('business, verification, host-durable and non-synthetic backend fail parsing with zero authority/backend calls', async t => {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), raw = scriptedRaw();
  t.after(() => memory.close());
  const base = configFor({root,keys,memory,raw:raw.raw,port:await freePort(),mode:'create',scopeId:null});
  for (const variant of ['business','synthetic-native-verification','host-durable','native-backend']) {
    const s = speechConfig();
    const invalid = variant === 'host-durable' ? { ...s.config, ports: { ...s.config.ports, authority: { ...s.authority, assurance:'host-durable' } } }
      : variant === 'native-backend' ? { ...s.config, ports: { ...s.config.ports, backend: { capabilities: { ...s.backend.capabilities,kind:'windows-sapi' }, start: () => { throw new Error('BACKEND_CALLED'); } } } }
      : { ...s.config, mode:variant };
    await assert.rejects(launchTextInstance({ ...base, committedSpeech: invalid as TextInstanceCommittedSpeechConfig }),
      (error: unknown) => error instanceof TextInstanceError && error.code === 'INVALID_CONFIG');
    assert.equal(s.acquisitions,0); assert.equal(s.authority.claimCalls,0); assert.equal(s.backend.workers.length,0);
  }
});


for (const attempt of ['submit','consider'] as const) test(`queued/dispatch callback cannot reenter facade ${attempt} while internal Controller checks remain valid`, async t => {
  const f = await fixture(t), result = await f.capture(); assert(result.expression);
  const next = f.request('forbidden-reentrant-cycle');
  let nested: Promise<unknown> | undefined, rejected = 0;
  f.backend.startHook = worker => { worker.dispatchHook = () => {
    if (attempt === 'submit') {
      assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),code('REENTRANT_SPEECH_BRIDGE')); rejected++;
    } else {
      nested = assert.rejects(f.facade.considerSevenWithExpression(next),code('REENTRANT_SPEECH_BRIDGE')).then(() => { rejected++; });
    }
  }; };
  const operation = f.facade.submitCommittedSpeech(result.expression);
  await operation.result; await nested;
  assert.equal(rejected,1); assert.equal(f.raw.calls.length,2);
  assert.equal(f.speech.acquisitions,1); assert.equal(f.authority.claimCalls,1);
  assert.equal(f.backend.workers.length,1); assert.equal(f.backend.workers[0]!.dispatches.length,1);
  await until(() => f.authority.releases === 1);
});

test('speech clock uses its own origin; original plan freezes the grant and caller mutation cannot replace it', async t => {
  let time = 123_456_789;
  const seen: SpeechPlan[] = [];
  const f = await fixture(t,{customize(s) {
    Object.assign(s.config,{ports:{...s.config.ports,now:()=>time}});
    s.gate.check = (plan?: SpeechPlan) => { assert(plan); seen.push(plan); return true; };
  } });
  const captured = await f.capture(); assert(captured.expression);
  Object.assign(f.config.fixed,{permissionId:'late-unrelated-grant',dispatchWithinMs:1,profile:{...profile,deviceTokenId:'other-device'}});
  const operation = f.facade.submitCommittedSpeech(captured.expression), worker = await dispatched(f);
  worker.complete(); assert.equal((await operation.result).outcome,'backend_completed_reported');
  assert(seen.length > 0);
  for (const plan of seen) {
    assert.equal(plan.dispatchDeadlineMonotonicMs,time + 20_000);
    assert.equal(plan.binding.permissionId,'synthetic-speech-permission'); assert.equal(plan.profile.deviceTokenId,profile.deviceTokenId);
    assert.deepEqual(plan.sourceRefs,[f.ref]);
  }
});


for (const fault of ['ready-getter','dispatch-accessor'] as const) test(`startup wrapper ownership: ${fault} cannot lose an already-created worker or release its lease`, async t => {
  const f = await fixture(t), result = await f.capture(); assert(result.expression);
  let reads = 0;
  f.backend.startHook = worker => {
    worker.stopSettles = false;
    if (fault === 'ready-getter') Object.defineProperty(worker,'ready',{get() { reads++; throw new Error('SYNTHETIC_READY_GETTER'); }});
    else Object.defineProperty(worker,'dispatch',{get() { reads++; throw new Error('SYNTHETIC_DISPATCH_ACCESSOR'); }});
  };
  const operation = f.facade.submitCommittedSpeech(result.expression);
  await until(() => f.backend.workers.length === 1);
  await new Promise<void>(resolve => setImmediate(resolve));
  const worker = f.backend.workers[0]!;
  assert.equal(f.authority.releases,0,'created worker still has no physical settlement');
  assert.equal(f.authority.leases.size,1); assert.equal(worker.stops,1,'stop reaches original worker after wrapper failure');
  assert.equal(operation.snapshot().workerExited,false); assert.equal(operation.snapshot().outcome,null);
  assert.equal(worker.dispatches.length,0); assert.equal(reads,fault === 'ready-getter' ? 1 : 0);
  worker.exit(); // Only this original physical witness permits lease cleanup.
  assert.equal((await operation.result).workerExited,true);
  await until(() => f.authority.releases === 1); assert.equal(f.authority.leases.size,0);
  assert.throws(() => f.facade.submitCommittedSpeech(result.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
});


test('review clock: pause keeps reading the original increasing clock and cannot start another effect', async t => {
  let time = 70_000, paused = false, samplesAtPause = 0;
  const samples: Array<{at:number;paused:boolean}> = [];
  const f = await fixture(t,{customize(s) {
    Object.assign(s.config,{ports:{...s.config.ports,now:()=>{ const at=++time; samples.push({at,paused}); return at; }}});
  } });
  const captured = await f.capture(); assert(captured.expression);
  f.backend.startHook = worker => { worker.dispatchHook = () => {
    paused = true; samplesAtPause = samples.length; f.instance.pause();
  }; };
  const operation = f.facade.submitCommittedSpeech(captured.expression);
  assert.equal((await operation.result).outcome,'stopped_reported');
  await until(() => f.authority.releases === 1);
  assert(samples.length > samplesAtPause, 'fenced cleanup actually calls original now');
  assert(samples.slice(samplesAtPause).every(sample => sample.paused));
  assert(samples.every((sample,index) => index === 0 || sample.at > samples[index-1]!.at));
  assert.equal(f.speech.acquisitions,1); assert.equal(f.authority.claimCalls,1); assert.equal(f.backend.workers.length,1);
  assert.equal(f.backend.workers[0]!.dispatches.length,1); assert.equal(f.raw.calls.length,2);
});

test('review clock: an actual clock exception is not converted to zero or an old reading', async t => {
  const original = new Error('SYNTHETIC_CLOCK_EXCEPTION'); let broken = false;
  const f = await fixture(t,{customize(s) { Object.assign(s.config,{ports:{...s.config.ports,now:()=>{
    if (broken) throw original; return performance.now();
  }}}); } });
  const captured = await f.capture(); assert(captured.expression); broken = true;
  assert.throws(() => f.facade.submitCommittedSpeech(captured.expression!), error => error === original); noSpeech(f);
  assert.throws(() => f.facade.submitCommittedSpeech(captured.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('frozen config rejects the drifted top-level authority and caller session/window fields', async t => {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), raw = scriptedRaw();
  t.after(() => memory.close());
  const base = configFor({root,keys,memory,raw:raw.raw,port:await freePort(),mode:'create',scopeId:null});
  const s = speechConfig(), {authority,...withoutAuthority} = s.config.ports;
  const {dispatchWithinMs,...withoutWindow} = s.config.fixed;
  for (const invalid of [
    {...s.config,ports:withoutAuthority,authority},
    {...s.config,fixed:{...s.config.fixed,sessionId:'caller-invented-session'}},
    {...s.config,fixed:{...withoutWindow,dispatchWindowMs:dispatchWithinMs}},
  ]) await assert.rejects(launchTextInstance({...base,committedSpeech:invalid as TextInstanceCommittedSpeechConfig}),
    (error:unknown) => error instanceof TextInstanceError && error.code === 'INVALID_CONFIG');
  assert.equal(s.acquisitions,0); assert.equal(s.authority.claimCalls,0); assert.equal(s.backend.workers.length,0);
});

// Targeted native proof test: actual TLS/session/retention, original manual passive service clock.
// It exercises the TTL predicate called by the bridge's separately tested gate/lease callback tails;
// it does not add a launcher clock injection API or create a second SpeechController.
for (const boundary of ['gate','lease'] as const) test(`native retained TTL: synchronous ${boundary} callback cannot cross the original session/stream deadline before timers run`, async t => {
  const time = createManualLiveChoiceClock(100), port = await freePort();
  const service = createChatHttpService({ publicOrigin:`https://localhost:${port}`,
    sender:{id:'synthetic-sender',displayName:'Synthetic sender'},channel:{id:'synthetic-channel',displayName:'Synthetic channel'},
    clock:Object.freeze({wall:()=>Date.now(),monotonic:time.read}) });
  const read: LiveReadCurrent = binding => ({kind:'current',binding});
  const binding = bindLivePortForHost(service,read,()=>service.owner.bindLive({
    run:{id:'synthetic-ttl-run',generation:0,consentRevision:0,runtimeEpoch:0,artifactId:null},routeLease:'synthetic-ttl-route',readCurrent:read }));
  const sockets = new Set<Duplex>(), server = createServer({key:KEY,cert:CERT},service.handler);
  server.on('connection',socket=>{sockets.add(socket);socket.once('close',()=>sockets.delete(socket));});
  t.after(async()=>{service.owner.close();server.closeAllConnections();for(const socket of sockets)socket.destroy();
    await new Promise<void>(resolve=>server.close(()=>resolve()));});
  await new Promise<void>((resolve,reject)=>{server.once('error',reject);server.listen(port,'127.0.0.1',resolve);});
  const client = tlsClient(t,port), session = await login(client,()=>service.owner.issuePairingCode());
  const stream = await client.events(session); await stream.next('READY');
  const operationId = randomUUID(), originalPort = binding.captureCurrent!();
  const deadline = 100 + CHAT_HTTP_LIMITS.authenticatedTtlMs;
  time.advanceTo(deadline - 1);
  assert.equal(binding.timedOffer!({operationId,text:'Synthetic near-expiry expression.'}).kind,'UNKNOWN');
  const original = binding.retainedOutput!(operationId,'Synthetic near-expiry expression.'); assert(original);
  assert.equal(originalPort(),true); assert.equal(original(),true); assert.equal(stream.ended(),false);
  const cross = () => time.advanceTo(deadline);
  if (boundary === 'gate') { const gate = new FakeGate(); gate.hook=cross; assert.equal(gate.check(),true); }
  else {
    const authority = new FakeAuthority(), lease = await authority.output.acquire({resourceKey:'synthetic-ttl',ownerInstanceId:'test'}); assert(lease);
    const current = authority.output.isCurrent;
    authority.output.isCurrent = value => { const valid=current(value); cross(); return valid; };
    assert.equal(authority.output.isCurrent(lease),true);
  }
  assert.equal(stream.ended(),false,'no event-loop expiry handler has run');
  assert.equal(originalPort(),true,'generation/fence alone cannot prove this TTL');
  assert.equal(original(),false,'original native retained proof rejects at the exact passive deadline');
});



test('cleanup reentry: release hook cannot submit a second committed handle after a clean completion', async t => {
  let reenter = () => {}, rejected: unknown;
  const f = await fixture(t,{customize(s) {
    const release = s.authority.output.release;
    s.authority.output.release = (...args) => { const hook=reenter; reenter=()=>{}; hook(); return release(...args); };
  } });
  const first = await f.capture('cleanup-first'); assert(first.expression);
  const operation = f.facade.submitCommittedSpeech(first.expression), worker = await dispatched(f);
  const second = await f.capture('cleanup-second'); assert(second.expression);
  let nested: ReturnType<typeof f.facade.submitCommittedSpeech> | undefined;
  reenter = () => { try { nested=f.facade.submitCommittedSpeech(second.expression!); } catch(error) { rejected=error; } };
  worker.complete(); assert.equal((await operation.result).outcome,'backend_completed_reported');
  await until(() => f.authority.releases > 0);
  if (nested) { // Retain a concrete pre-fix queued/acquire/dispatch witness, then physically settle it.
    await until(() => f.backend.workers.length === 2 && f.backend.workers[1]!.dispatches.length === 1);
    f.backend.workers[1]!.complete(); await nested.result;
    await until(() => f.authority.releases === 2);
  }
  t.diagnostic(JSON.stringify({boundary:'release',rejected:rejected instanceof SpeechError?rejected.code:null,
    acquisitions:f.speech.acquisitions,claims:f.authority.claimCalls,workers:f.backend.workers.length,
    dispatches:f.backend.workers.reduce((n,w)=>n+w.dispatches.length,0),releases:f.authority.releases}));
  assert(code('REENTRANT_SPEECH_BRIDGE')(rejected),'original release hook must not enter the public facade');
  assert.equal(nested,undefined); assert.equal(f.raw.calls.length,3);
  assert.equal(f.speech.acquisitions,1); assert.equal(f.authority.claimCalls,1);
  assert.equal(f.backend.workers.length,1); assert.equal(worker.dispatches.length,1);
  assert.equal(f.authority.releases,1); assert.equal(f.authority.leases.size,0);
  assert.throws(() => f.facade.submitCommittedSpeech(second.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('cleanup reentry: block hook cannot start another native cycle after an UNKNOWN settlement', async t => {
  let reenter = () => {}, blockCalls = 0, rejected: unknown, nested: Promise<void> | undefined;
  const f = await fixture(t,{customize(s) {
    const block = s.authority.output.block;
    s.authority.output.block = token => { blockCalls++; block(token); const hook=reenter; reenter=()=>{}; hook(); };
  } });
  const first = await f.capture('cleanup-block-first'); assert(first.expression);
  const operation = f.facade.submitCommittedSpeech(first.expression), worker = await dispatched(f);
  const request = f.request('cleanup-block-reentry'); f.raw.answer(seven());
  reenter = () => { nested=f.facade.considerSevenWithExpression(request).then(()=>{},error=>{rejected=error;}); };
  worker.exit({protocolFault:true});
  assert.equal((await operation.result).outcome,'unknown_after_dispatch'); await nested;
  t.diagnostic(JSON.stringify({boundary:'block',rejected:rejected instanceof SpeechError?rejected.code:null,
    nativeCalls:f.raw.calls.length,blocks:blockCalls,acquisitions:f.speech.acquisitions,claims:f.authority.claimCalls}));
  assert(code('REENTRANT_SPEECH_BRIDGE')(rejected),'original block hook must not enter the public facade');
  assert.equal(blockCalls,1); assert.equal(f.raw.calls.length,2);
  assert.equal(f.speech.acquisitions,1); assert.equal(f.authority.claimCalls,1);
  assert.equal(f.backend.workers.length,1); assert.equal(worker.dispatches.length,1);
  assert.equal(f.authority.releases,0); assert.equal(f.authority.leases.size,1);
  assert.equal([...f.authority.leases.values()][0]!.blocked,true);
});


for (const completion of ['resolve','reject'] as const) test(`cleanup async ${completion}: release settlement checks the original queued source and preserves exact cleanup`, async t => {
  const receipt = AnchoredVault.prototype.requestReceipt, failure = new Error('SYNTHETIC_ASYNC_RELEASE_FAILURE');
  let stale = false, tailReads = 0, settle!: () => void;
  const barrier = new Promise<void>(resolve => { settle=resolve; });
  let originalResult: Promise<void> | undefined;
  let releasedArgs: Parameters<FakeAuthority['output']['release']> | undefined;
  let blockedLease: Parameters<FakeAuthority['output']['block']>[0] | undefined;
  t.mock.method(AnchoredVault.prototype,'requestReceipt',function(this: AnchoredVault,id: string) {
    const value=receipt.call(this,id);
    if (stale && id === 'cleanup-async-second') { tailReads++; return null; }
    return value;
  });
  const f = await fixture(t,{customize(s) {
    const release=s.authority.output.release, block=s.authority.output.block;
    s.authority.output.release = (...args) => {
      releasedArgs=args;
      originalResult=barrier.then(() => { if(completion === 'reject') throw failure; return release(...args); });
      return originalResult;
    };
    s.authority.output.block = lease => { blockedLease=lease; block(lease); };
  } });
  const first=await f.capture('cleanup-async-first'); assert(first.expression);
  const operation=f.facade.submitCommittedSpeech(first.expression), worker=await dispatched(f);
  const second=await f.capture('cleanup-async-second'); assert(second.expression);
  worker.complete(); assert.equal((await operation.result).outcome,'backend_completed_reported');
  assert(originalResult && releasedArgs);
  assert.equal(releasedArgs[0],worker.token.lease);
  assert.deepEqual(releasedArgs[1],{bodyNeverDispatched:false,engineTerminalReported:true,workerExited:true});
  assert.equal(Object.isFrozen(releasedArgs[1]),true);
  // External submission while cleanup awaits is allowed; only synchronous callback reentry is refused.
  const queued=f.facade.submitCommittedSpeech(second.expression);
  assert.equal(f.speech.acquisitions,1); assert.equal(f.authority.claimCalls,1);
  stale=true; settle();
  if(completion === 'reject') await assert.rejects(originalResult,error=>error===failure);
  else await originalResult;
  // This observer follows the bridge's registered release continuation, before Controller drain.
  assert(tailReads > 0,'original async release completion must recheck native binding before queue drain');
  assert.equal((await queued.result).outcome,'cancelled_before_dispatch');
  await new Promise<void>(resolve=>setImmediate(resolve));
  assert.equal(f.speech.acquisitions,1); assert.equal(f.authority.claimCalls,1);
  assert.equal(f.backend.workers.length,1); assert.equal(worker.dispatches.length,1); assert.equal(f.raw.calls.length,3);
  assert.equal(f.authority.releases,completion === 'resolve' ? 1 : 0);
  assert.equal(f.authority.leases.size,completion === 'resolve' ? 0 : 1);
  if(completion === 'reject') {
    assert.equal(blockedLease,worker.token.lease);
    assert.equal([...f.authority.leases.values()][0]!.blocked,true);
  }
});


test('native signal cancels one speech without pausing text or releasing the next speech early', async t => {
  let finishRelease=()=>{},releaseEntered=false;
  const barrier=new Promise<void>(resolve=>{finishRelease=resolve;});
  const f=await fixture(t,{customize(s) {
    const release=s.authority.output.release;
    s.authority.output.release=async(...args)=>{
      if(args[0].fencingGeneration===1){releaseEntered=true;await barrier;}
      return release(...args);
    };
    s.backend.startHook=w=>{w.stopSettles=false;};
  }});
  const first=await f.capture('cancel-first','Synthetic speech to cancel.');assert(first.expression);
  const abort=new AbortController(),active=f.facade.submitCommittedSpeech(first.expression,abort.signal),old=await dispatched(f);
  const second=await f.capture('cancel-second','Synthetic queued speech.');assert(second.expression);
  const queued=f.facade.submitCommittedSpeech(second.expression);
  abort.abort();abort.abort();
  assert.equal(old.stops,1);assert.equal(active.snapshot().outcome,null);assert.equal(queued.snapshot().outcome,null);
  assert.equal(f.speech.acquisitions,1);assert.equal(f.authority.releases,0);
  old.event('stopped');old.exit();const terminal=await active.result;
  await until(()=>releaseEntered);
  assert.equal(terminal.outcome,'stopped_reported');assert.equal(f.authority.leases.size,1);
  assert.equal(f.backend.workers.length,1);assert.equal(queued.snapshot().phase,'queued');
  const history=await f.facade.observeMemoryCandidate(active);
  assert.equal(history.outcome,'stopped_reported');assert.equal(history.playedPrefix,'UNKNOWN');
  assert.deepEqual(history.technicalEvent,{kind:'technical_event',report:'engine_stopped_worker_clean'});
  assert.throws(()=>f.facade.submitCommittedSpeech(first.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
  finishRelease();await until(()=>f.backend.workers.length===2 && f.backend.workers[1]!.dispatches.length===1);
  assert.deepEqual(f.backend.workers[1]!.dispatches,['Synthetic queued speech.']);
  f.backend.workers[1]!.complete();assert.equal((await queued.result).outcome,'backend_completed_reported');
  await until(()=>f.authority.releases===2);
  // A fresh text decision and expression are possible without pause/resume or reopening the facade.
  const third=await f.capture('cancel-third','Synthetic expression after cancellation.');
  assert.equal(third.nativeResult.kind,'SELECTED');assert(third.expression);assert.equal(f.raw.calls.length,4);
  assert.equal(await active.result,terminal);assert.deepEqual(await f.facade.observeMemoryCandidate(active),history);
  assert.equal(f.speech.acquisitions,2);assert.equal(f.authority.claimCalls,2);assert.equal(f.authority.leases.size,0);
});

test('native source revoke after local abort still fences queued speech and late ready cannot dispatch', async t => {
  const f=await fixture(t,{customize(s) {s.backend.autoReady=false;s.backend.startHook=w=>{w.stopSettles=false;};}});
  const first=await f.capture('abort-revoke-first');assert(first.expression);
  const abort=new AbortController(),active=f.facade.submitCommittedSpeech(first.expression,abort.signal);
  await until(()=>f.backend.workers.length===1);
  const old=f.backend.workers[0]!,second=await f.capture('abort-revoke-second');assert(second.expression);
  const queued=f.facade.submitCommittedSpeech(second.expression);
  abort.abort();assert.equal(queued.snapshot().outcome,null);
  f.revoke();old.makeReady();old.event('stopped');old.exit();
  assert.equal((await active.result).outcome,'cancelled_before_dispatch');
  assert.equal((await queued.result).outcome,'cancelled_before_dispatch');
  await until(()=>f.authority.releases===1);
  assert.equal(old.dispatches.length,0);assert.equal(old.stops,1);assert.equal(f.backend.workers.length,1);
  assert.equal(f.speech.acquisitions,1);assert.equal(f.authority.claimCalls,1);assert.equal(f.authority.leases.size,0);
  const history=await f.facade.observeMemoryCandidate(active);assert.equal(history.outcome,'cancelled_before_dispatch');
  await f.instance.close();assert.deepEqual(await f.facade.observeMemoryCandidate(active),history);
  assert.throws(()=>f.facade.submitCommittedSpeech(first.expression!),code('INVALID_OR_CONSUMED_EXPRESSION'));
});

test('native facade history remains readable after pause and close without restoring effects', async t => {
  let clockReads = 0, gateReads = 0, sinkCalls = 0;
  const f = await fixture(t, { customize(s) {
    s.gate.check = () => { gateReads++; return true; };
    Object.assign(s.config, { ports: { ...s.config.ports,
      now: () => { clockReads++; return performance.now(); },
      sink: { forward() { sinkCalls++; } },
    } });
  } });
  const text = 'Synthetic public text retained for historical metadata.';
  const captured = await f.capture('history-expression', text); assert(captured.expression);
  const frame = await f.stream!.next('PUBLIC_TEXT');
  assert.deepEqual(f.instance.reconcileReceipt('history-expression'), { kind: 'UNCHANGED',
    receipt: { state: 'taken', reserved: true, deliveryId: frame.operationId } });
  const facade = f.facade, operation = facade.submitCommittedSpeech(captured.expression);
  const worker = await dispatched(f);
  assert.deepEqual(worker.dispatches, [text]);
  f.instance.pause();
  const terminal = await operation.result;
  assert.equal(terminal.outcome, 'stopped_reported');
  await until(() => f.authority.releases === 1);
  await f.instance.close();
  assert.equal(operation.snapshot().forwarding, 'stale');
  assert.equal(sinkCalls, 0); assert.equal(worker.stops, 1);
  assert.equal(f.authority.leases.size, 0);
  const counters = () => ({ clockReads, gateReads, sinkCalls, raw: f.raw.calls.length,
    acquisitions: f.speech.acquisitions, claims: f.authority.claimCalls, releases: f.authority.releases,
    workers: f.backend.workers.length, dispatches: worker.dispatches.length, stops: worker.stops });
  const before = counters();
  const history = await facade.observeMemoryCandidate(operation);
  assert.equal(history.kind, 'speech-memory-candidate');
  assert.equal(history.semantics, 'HISTORICAL_ONLY_NOT_PERMISSION');
  assert.equal(history.scope, 'THIS_OPERATION');
  assert.equal(history.effectKey, terminal.effectKey); assert.equal(history.fingerprint, terminal.fingerprint);
  assert.deepEqual(history.expression, { kind: 'host_prepared_expression', sha256: speechHash(text),
    utf8Bytes: Buffer.byteLength(text, 'utf8'), sourceRefs: [f.ref] });
  assert.equal(history.provenance.binding.scopeId, f.instance.descriptor.scopeId);
  assert(history.provenance.ownerInstanceId);
  assert.deepEqual(history.technicalEvent, { kind: 'technical_event', report: 'engine_stopped_worker_clean' });
  assert.equal(history.outcome, 'stopped_reported');
  assert.equal(history.playedPrefix, 'UNKNOWN'); assert.equal(history.historyExposure, 'UNKNOWN');
  assert.equal(history.userAudibility, 'NOT_EVALUATED');
  assert(Object.isFrozen(history) && Object.isFrozen(history.expression) && Object.isFrozen(history.provenance));
  assert.equal(JSON.stringify(history).includes(text), false);
  assert.deepEqual(await facade.observeMemoryCandidate(operation), history);
  assert.deepEqual(counters(), before);
  assert.throws(() => facade.submitCommittedSpeech(captured.expression!), code('INVALID_OR_CONSUMED_EXPRESSION'));
  assert.deepEqual(counters(), before);
});
