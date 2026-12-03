import assert from 'node:assert/strict';
import test from 'node:test';
import type { Evidence, SourceRef } from '../src/contracts.ts';
import { HybridInferenceSession } from '../src/hybrid-inference.ts';
import { HYBRID_PROTOCOL } from '../src/hybrid-profile.ts';
import type { HybridBinding, HybridLease, HybridProfile } from '../src/hybrid-profile.ts';
import { createLinuxMemoryHybridHost } from '../src/linux-memory-hybrid-host.ts';
import { MemoryStore } from '../src/store.ts';

// Native MemoryStore instances only: never a subclass, shim or relaxed brand. Synthetic
// dependencies are the Host's existing seams plus the Store's trusted access guard.
const hash = 'a'.repeat(64);
const namespace = { tenantId:'fixture/tenant', subjectId:'fixture/subject', personaId:'fixture/persona', relationshipId:'fixture/relation' };
function profile():HybridProfile { return { version:1, profileId:'fixture/host',
  model:{ id:'fixture/model', revision:'a'.repeat(40), sha256:hash, precision:'fixture/fp32' },
  tokenizer:{ id:'fixture/tokenizer', revision:hash, sha256:hash }, processor:{ id:'fixture/processor', revision:hash, sha256:hash },
  chatTemplateSha256:hash, adapterSha256:null, routerAuxSha256:null,
  runtime:{ id:'fixture/runtime', buildSha256:hash, kernelSha256:hash, cacheLayoutSha256:hash, topologySha256:hash },
  modelModalities:['text'], stateFamilies:['attention-kv','ssm','convolution','position-prefix'], protocol:HYBRID_PROTOCOL }; }
const proposal = { kind:'claim', statement:'Synthetic supervised memory.', basis:'self_report', validFrom:null, validTo:null };
const evidence = (selectedText:string):Evidence => ({ speakerId:'fixture/subject', speakerRole:'subject', mode:'self_report', selectedText, occurredAt:null });
const work = (requestId:string) => ({ requestId, selectedEvidence:[evidence('Synthetic direct evidence.')] });
const meminfo = (available = 8) => `MemTotal: 16 kB\nMemAvailable: ${available} kB\n`;
function response() { return new Response(JSON.stringify({ choices:[{ index:0, finish_reason:'stop',
  message:{ role:'assistant', content:JSON.stringify(proposal) } }] }), { headers:{ 'content-type':'application/json' } }); }
function deferred<T>() {
  let resolve!:(value:T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve };
}
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }

type Hook = Readonly<{ phase:string; binding:HybridBinding; requestId:string | null; lease:HybridLease | null }>;
type Options = { allow?:(phase:string, binding:HybridBinding) => unknown; fetcher?:typeof fetch; multi?:boolean };
function world(options:Options = {}) {
  const control = { text:meminfo(), now:1, reads:0, fetched:0, accesses:0, hooks:[] as Hook[],
    onAccess:undefined as (() => void) | undefined, onHook:undefined as ((phase:string) => void) | undefined };
  const store = new MemoryStore(':memory:', { aroundAccess:<T>(run:() => T):T => { control.accesses++; control.onAccess?.(); return run(); } });
  const scope = store.ensureScope(namespace);
  const event = (key:string):SourceRef => {
    const accepted = store.acceptEvent(scope, { source:'fixture/channel', eventKey:key, evidence:evidence(`Synthetic evidence ${key}.`) });
    return { id:accepted.id, revision:accepted.revision };
  };
  const a = event('a'), b = event('b');
  const hook = (phase:string, binding:HybridBinding, requestId:string | null, lease:HybridLease | null):unknown => {
    control.hooks.push({ phase, binding, requestId, lease }); control.onHook?.(phase);
    return options.allow === undefined ? true : options.allow(phase, binding);
  };
  const fetcher:typeof fetch = options.fetcher ?? (async () => response());
  const host = createLinuxMemoryHybridHost({
    http:{ endpoint:'http://127.0.0.1:1/chat', model:'fixture/model', protocol:'openai-chat-completions' }, profile:profile(),
    binding:{ namespace, scopeId:scope.id, generation:scope.generation, consentRevision:scope.consentRevision, runtimeEpoch:scope.runtimeEpoch,
      permissionEpoch:0, sessionId:'fixture/session', purpose:'memory-proposal', evaluationGroup:'fixture/eval',
      sourceRefs:options.multi === true ? [a, b] : [a] },
    memory:{ minimumAvailableBytes:1024, maxSampleAgeMs:100 }, pollIntervalMs:60_000,
    validateCurrent:context => hook(context.phase, context.binding, null, null),
    validateBeforeSend:context => hook('send', context.binding, context.requestId, context.lease),
  }, { platform:'linux', clock:() => control.now, readMeminfo:() => { control.reads++; return control.text; },
    fetch:(...args) => { control.fetched++; return fetcher(...args); } });
  return { host, store, scope, a, b, event, control };
}
type World = ReturnType<typeof world>;
const counts = (f:World) => ({ hooks:f.control.hooks.length, reads:f.control.reads, fetched:f.control.fetched, accesses:f.control.accesses });
const sendOf = (f:World):Hook => f.control.hooks.filter(hook => hook.phase === 'send').at(-1)!;
function done(f:World):void { f.host.close(); f.store.close(); }
// The same, another and an unknown ref are all SOURCE_BUSY with zero hooks, samples, Store or HTTP.
function assertBusy(f:World):void {
  const before = counts(f);
  for (const sourceRef of [f.a, f.b, { id:'fixture/other', revision:1 }])
    assert.throws(() => f.host.rebindSource({ sourceRef }), /SOURCE_BUSY/u);
  assert.deepEqual(counts(f), before);
}
async function settle(f:World, requestId:string):Promise<void> {
  for (let i = 0; i < 20 && f.host.status(requestId)?.transportSettled !== true; i++) await tick();
  assert.equal(f.host.status(requestId)?.transportSettled, true);
}
// Observation only: counts the original session.rebind calls and always restores the method.
function spyRebind() {
  const original = HybridInferenceSession.prototype.rebind, calls:Parameters<HybridInferenceSession['rebind']>[0][] = [];
  HybridInferenceSession.prototype.rebind = function(input) { calls.push(input); return original.call(this, input); };
  return { calls, restore() { HybridInferenceSession.prototype.rebind = original; } };
}

test('rebindSource accepts only a closed plain {sourceRef:{id,revision}}; malformed input fails first with zero effects', () => {
  const f = world();
  try {
    let getter = 0;
    const accessor = Object.defineProperty({ revision:1 }, 'id', { enumerable:true, get() { getter++; return f.b.id; } });
    const hidden = Object.defineProperty({ revision:1 }, 'id', { enumerable:false, value:f.b.id });
    const malformed:unknown[] = [undefined, null, f.b.id, [f.b], {}, new Proxy({ sourceRef:f.b }, {}), { sourceRef:f.b, signal:undefined },
      { [Symbol('fixture')]:true, sourceRef:f.b }, Object.assign(Object.create(null) as object, { sourceRef:f.b, extra:1 }),
      { sourceRef:{ ...f.b, currentStatus:'active' } }, { sourceRef:new Proxy({ ...f.b }, {}) }, { sourceRef:accessor }, { sourceRef:hidden },
      { sourceRef:Object.assign(Object.create({ inherited:true }) as object, f.b) }, { sourceRef:[f.b.id, 1] }, { sourceRef:{ id:f.b.id } },
      { sourceRef:{ id:'', revision:1 } }, { sourceRef:{ id:'x'.repeat(129), revision:1 } }, { sourceRef:{ id:'bad\u0000id', revision:1 } },
      { sourceRef:{ id:f.b.id, revision:0 } }, { sourceRef:{ id:f.b.id, revision:1.5 } }, { sourceRef:{ id:f.b.id, revision:'1' } },
      { sourceRef:{ id:f.b.id, revision:Number.MAX_SAFE_INTEGER + 1 } }];
    const before = counts(f);
    for (const input of malformed)
      assert.throws(() => f.host.rebindSource(input as never), /HYBRID_(WIRE_SHAPE|INVALID_ID|INVALID_INTEGER)/u);
    assert.equal(getter, 0); assert.deepEqual(counts(f), before); assert.equal(f.host.snapshot().state, 'ACTIVE');
    f.host.close(); // Shape precedes ACTIVE.
    assert.throws(() => f.host.rebindSource({ sourceRef:{ ...f.b, extra:1 } } as never), /HYBRID_WIRE_SHAPE/u);
    assert.throws(() => f.host.rebindSource({ sourceRef:f.b }), /HYBRID_CLOSED/u);
    assert.deepEqual(counts(f), before);
  } finally { done(f); }
});

test('same ref is UNCHANGED on the same lease; a new ref is REBOUND by one session.rebind with every other field fixed', async () => {
  const spy = spyRebind(), f = world();
  try {
    assert.deepEqual(await f.host.propose(work('fixture/one')), proposal);
    const initial = f.control.hooks[0]!.binding, lease = sendOf(f).lease!;
    let before = counts(f);
    assert.equal(f.host.rebindSource({ sourceRef:{ id:f.a.id, revision:f.a.revision } }), 'UNCHANGED');
    // Exactly the original trusted dispatch hook over the candidate plus one actual memory sample.
    assert.deepEqual(counts(f), { ...before, hooks:before.hooks + 1, reads:before.reads + 1 });
    assert.equal(f.control.hooks.at(-1)!.phase, 'dispatch'); assert.deepEqual(f.control.hooks.at(-1)!.binding, initial);
    assert.equal(spy.calls.length, 0);
    // Still the same lease: the completed ID replays without HTTP and a new ID is sent on it.
    assert.deepEqual(await f.host.propose(work('fixture/one')), proposal);
    assert.deepEqual(await f.host.propose(work('fixture/two')), proposal);
    assert.deepEqual(sendOf(f).lease, lease); assert.equal(f.control.fetched, 2);

    before = counts(f);
    assert.equal(f.host.rebindSource({ sourceRef:f.b }), 'REBOUND');
    assert.deepEqual(counts(f), { ...before, hooks:before.hooks + 1, reads:before.reads + 1 });
    const gate = f.control.hooks.at(-1)!;
    assert.equal(gate.phase, 'dispatch'); assert.deepEqual(gate.binding, { ...initial, sourceRefs:[f.b] });
    assert(Object.isFrozen(gate.binding) && Object.isFrozen(gate.binding.sourceRefs) && Object.isFrozen(gate.binding.sourceRefs[0]));
    assert.equal(spy.calls.length, 1); assert.equal(spy.calls[0]!.binding, gate.binding); assert.deepEqual(spy.calls[0]!.profile, profile());
    // The old lease is fenced; the next dispatch carries a new lease and only the new ref.
    assert.throws(() => f.host.propose(work('fixture/one')), /HYBRID_REQUEST_CONFLICT/u);
    const mark = f.control.hooks.length;
    assert.deepEqual(await f.host.propose(work('fixture/three')), proposal);
    const next = sendOf(f).lease!;
    assert.equal(next.controllerId, lease.controllerId); assert.equal(next.profileDigest, lease.profileDigest);
    assert.equal(next.epoch, lease.epoch + 1); assert.notEqual(next.leaseId, lease.leaseId); assert.notEqual(next.bindingDigest, lease.bindingDigest);
    assert.deepEqual(f.control.hooks.slice(mark).map(hook => hook.phase), ['dispatch','send','deliver']);
    for (const hook of f.control.hooks.slice(mark)) assert.deepEqual(hook.binding, gate.binding);
    assert.equal(f.host.rebindSource({ sourceRef:f.b }), 'UNCHANGED'); assert.equal(spy.calls.length, 1);
  } finally { spy.restore(); done(f); }
});

test('a construction-time multi-source binding always rejects rebindSource and is never converted', async () => {
  const f = world({ multi:true });
  try {
    const before = counts(f);
    for (const sourceRef of [f.a, f.b, { id:'fixture/other', revision:1 }])
      assert.throws(() => f.host.rebindSource({ sourceRef }), /MEMORY_HOST_BINDING_MISMATCH/u);
    await assert.rejects(f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a }), /MEMORY_HOST_BINDING_MISMATCH/u);
    assert.deepEqual(counts(f), before);
    assert.deepEqual(await f.host.propose({ requestId:'fixture/multi', selectedEvidence:[evidence('One.'), evidence('Two.')] }), proposal);
    for (const hook of f.control.hooks) assert.deepEqual(hook.binding.sourceRefs, [f.a, f.b]);
    assert.throws(() => f.host.rebindSource({ sourceRef:f.a }), /MEMORY_HOST_BINDING_MISMATCH/u);
    f.host.close();
    assert.throws(() => f.host.rebindSource({ sourceRef:f.a }), /MEMORY_HOST_BINDING_MISMATCH/u);
  } finally { done(f); }
});

test('ACTIVE precedes BUSY; close and TRIP are permanent and never revived by settlement or a new ref', async () => {
  const spy = spyRebind(), pending = deferred<Response>();
  const closed = world({ fetcher:() => pending.promise }), tripped = world();
  try {
    const result = closed.host.propose(work('fixture/pending'));
    await tick(); assertBusy(closed);
    closed.host.close();
    const before = counts(closed);
    for (const sourceRef of [closed.a, closed.b]) assert.throws(() => closed.host.rebindSource({ sourceRef }), /HYBRID_CLOSED/u);
    await assert.rejects(result, /HYBRID_FENCED/u);
    pending.resolve(response()); await settle(closed, 'fixture/pending');
    assert.throws(() => closed.host.rebindSource({ sourceRef:closed.b }), /HYBRID_CLOSED/u);
    assert.deepEqual(counts(closed), before);

    tripped.control.text = meminfo(0);
    let mark = counts(tripped);
    assert.throws(() => tripped.host.rebindSource({ sourceRef:tripped.b }), /HYBRID_CURRENTNESS_DENIED/u);
    assert.deepEqual(counts(tripped), { ...mark, reads:mark.reads + 1 }); // The sample failed before any hook.
    assert.equal(tripped.host.snapshot().reason, 'LOW_MEMORY');
    tripped.control.text = meminfo(); await tick();
    mark = counts(tripped);
    for (const sourceRef of [tripped.a, tripped.b]) assert.throws(() => tripped.host.rebindSource({ sourceRef }), /HYBRID_CLOSED/u);
    assert.throws(() => tripped.host.propose(work('fixture/after')), /HYBRID_CLOSED/u);
    assert.deepEqual(counts(tripped), mark);
    assert.equal(tripped.host.snapshot().fenceState, 'FENCED'); assert.equal(spy.calls.length, 0);
  } finally { spy.restore(); pending.resolve(response()); done(closed); done(tripped); }
});

test('noReentry precedes shape: a rebind from any hook or synchronous Store callback trips REENTRY and never applies', async () => {
  for (const stage of ['dispatch','send','deliver','replay','rebind','store']) {
    const spy = spyRebind(), inner:string[] = [];
    let armed = stage === 'dispatch' || stage === 'send' || stage === 'deliver';
    const reenter = ():void => { try { f.host.rebindSource(undefined as never); } catch (error) { inner.push((error as Error).message); } };
    const f = world({ allow:(phase, binding):unknown => {
      const hit = stage === 'rebind' ? phase === 'dispatch' && binding.sourceRefs[0]!.id === f.b.id : phase === stage;
      if (armed && hit) { armed = false; reenter(); }
      return true;
    } });
    try {
      if (stage === 'dispatch' || stage === 'replay') {
        if (stage === 'replay') { assert.deepEqual(await f.host.propose(work('fixture/reentry')), proposal); armed = true; }
        assert.throws(() => f.host.propose(work('fixture/reentry')), /HYBRID_CURRENTNESS_DENIED/u);
      } else if (stage === 'send' || stage === 'deliver') {
        await assert.rejects(f.host.propose(work('fixture/reentry')), /HYBRID_(FENCED|CURRENTNESS_DENIED)/u);
      } else if (stage === 'rebind') {
        armed = true;
        assert.throws(() => f.host.rebindSource({ sourceRef:f.b }), /HYBRID_CURRENTNESS_DENIED/u);
      } else {
        // The first Store access inside extractSelected's synchronous operation.
        f.control.onAccess = () => { f.control.onAccess = undefined; reenter(); };
        await assert.rejects(f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a }), /HYBRID_CLOSED/u);
      }
      await tick();
      assert.deepEqual(inner, ['MEMORY_HOST_REENTRY']);
      assert.equal(f.host.snapshot().reason, 'REENTRY'); assert.equal(f.host.snapshot().fenceState, 'FENCED');
      assert.equal(spy.calls.length, 0);
      assert.throws(() => f.host.rebindSource({ sourceRef:f.b }), /HYBRID_CLOSED/u);
    } finally { spy.restore(); done(f); }
  }
});

test('a denied, failed, slow, closed or low-memory rebind gate is terminal, observed and never rebinds', async () => {
  const reasons = { 'false':'CURRENTNESS_DENIED', promise:'CURRENTNESS_DENIED', thenable:'CURRENTNESS_DENIED', 'throw':'CURRENTNESS_FAILED',
    close:'CLOSED', slow:'STALE_SAMPLE', 'low-memory':'LOW_MEMORY' } as const;
  for (const mode of Object.keys(reasons) as (keyof typeof reasons)[]) {
    const spy = spyRebind(); let thens = 0;
    const f = world({ allow:(phase, binding):unknown => {
      if (phase !== 'dispatch' || binding.sourceRefs[0]!.id !== f.b.id) return true;
      if (mode === 'false') return false;
      if (mode === 'promise') return Promise.reject(Error('fixture/private-permission'));
      if (mode === 'thenable') return { then() { thens++; } };
      if (mode === 'throw') throw Error('fixture/private-validator');
      if (mode === 'close') f.host.close();
      if (mode === 'slow') f.control.now += 100;
      return true;
    } });
    try {
      if (mode === 'low-memory') f.control.text = meminfo(0);
      const before = counts(f);
      assert.throws(() => f.host.rebindSource({ sourceRef:f.b }), /HYBRID_CURRENTNESS_DENIED/u);
      await tick(); // node:test also fails on an unobserved rejected permission Promise.
      const snapshot = f.host.snapshot();
      assert.equal(snapshot.state, mode === 'close' ? 'CLOSED' : 'TRIPPED'); assert.equal(snapshot.reason, reasons[mode]);
      assert.equal(snapshot.fenceState, 'FENCED'); assert(!JSON.stringify(snapshot).includes('private'));
      assert.deepEqual(counts(f), { ...before, hooks:before.hooks + (mode === 'low-memory' ? 0 : 1), reads:before.reads + 1 });
      assert.equal(spy.calls.length, 0); assert.equal(thens, 0); // Never a foreign then.
      assert.throws(() => f.host.rebindSource({ sourceRef:f.a }), /HYBRID_CLOSED/u);
    } finally { spy.restore(); done(f); }
  }
});

test('direct A completed, B pending: replay A, invalid IDs and pre-dispatch failures never replace last B', async () => {
  const pending = deferred<Response>(); let sent = 0;
  const f = world({ fetcher:() => ++sent === 2 ? pending.promise : Promise.resolve(response()) });
  try {
    assert.deepEqual(await f.host.propose(work('fixture/a')), proposal);
    const b = f.host.propose(work('fixture/b'));
    await tick();
    assert.deepEqual(f.host.status('fixture/b'), { requestId:'fixture/b', state:'in_flight', transportSettled:false, reason:null });
    assertBusy(f);
    // Replay of the completed A rechecks permission and memory without HTTP; last stays B.
    assert.deepEqual(await f.host.propose(work('fixture/a')), proposal);
    assertBusy(f);
    let getter = 0;
    for (const requestId of ['', 'x'.repeat(129), 'bad\u0000id', 7])
      assert.throws(() => f.host.propose({ ...work('fixture/x'), requestId } as never), /HYBRID_INVALID_ID/u);
    const accessor = Object.defineProperty({ selectedEvidence:work('fixture/c').selectedEvidence }, 'requestId',
      { enumerable:true, get() { getter++; return 'fixture/c'; } });
    for (const input of [new Proxy(work('fixture/c'), {}), { ...work('fixture/c'), extra:true }, accessor])
      assert.throws(() => f.host.propose(input as never), /HYBRID_WIRE_SHAPE/u);
    assert.equal(getter, 0);
    assertBusy(f);
    // Synchronous pre-dispatch failures on both paths: busy lane, aborted signal, B in flight, A conflict.
    const aborted = new AbortController(); aborted.abort();
    assert.throws(() => f.host.propose(work('fixture/c')), /HYBRID_LANE_BUSY/u);
    assert.throws(() => f.host.propose({ ...work('fixture/d'), signal:aborted.signal }), /HYBRID_ABORTED/u);
    assert.throws(() => f.host.propose(work('fixture/b')), /HYBRID_IN_FLIGHT/u);
    assert.throws(() => f.host.propose({ requestId:'fixture/a', selectedEvidence:[evidence('Synthetic conflict.')] }), /HYBRID_REQUEST_CONFLICT/u);
    await assert.rejects(f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a }), /HYBRID_LANE_BUSY/u);
    for (const id of ['fixture/c','fixture/d','fixture/x']) assert.equal(f.host.status(id), null);
    assertBusy(f);
    assert.equal(f.control.fetched, 2); assert.equal(f.host.snapshot().state, 'ACTIVE');
    pending.resolve(response());
    assert.deepEqual(await b, proposal);
    // Only B's real settlement releases rebind; a replaced or missing last would misfire or stay BUSY.
    assert.equal(f.host.rebindSource({ sourceRef:f.b }), 'REBOUND');
  } finally { pending.resolve(response()); done(f); }
});

test('a direct UNKNOWN stays SOURCE_BUSY until real transport settlement and a later rebind never revives it', async () => {
  const pending = deferred<Response>(), abort = new AbortController(); let sent = 0;
  const f = world({ fetcher:() => ++sent === 1 ? pending.promise : Promise.resolve(response()) });
  try {
    const result = f.host.propose({ ...work('fixture/unknown'), signal:abort.signal });
    abort.abort(); await assert.rejects(result, /HYBRID_ABORTED/u);
    assert.equal(f.host.status('fixture/unknown')?.state, 'unknown_after_dispatch');
    assert.equal(f.host.status('fixture/unknown')?.transportSettled, false); assert.equal(f.host.snapshot().state, 'ACTIVE');
    assertBusy(f);
    pending.resolve(response()); await settle(f, 'fixture/unknown');
    assert.throws(() => f.host.propose(work('fixture/unknown')), /HYBRID_UNKNOWN/u);
    assert.equal(f.host.rebindSource({ sourceRef:f.b }), 'REBOUND');
    assert.equal(f.host.status('fixture/unknown')?.state, 'unknown_after_dispatch');
    assert.throws(() => f.host.propose(work('fixture/unknown')), /HYBRID_REQUEST_CONFLICT/u);
    assert.deepEqual(await f.host.propose(work('fixture/new')), proposal); assert.equal(f.control.fetched, 2);
  } finally { pending.resolve(response()); done(f); }
});

test('selected work is SOURCE_BUSY in flight and after transport settlement until its pipeline publishes', async () => {
  const pending = deferred<Response>(), f = world({ fetcher:() => pending.promise });
  const observed:{ status:unknown; results:unknown[]; unchanged:boolean }[] = [];
  try {
    const result = f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a });
    await tick();
    const jobId = sendOf(f).requestId!;
    assert.equal(f.control.fetched, 1); assert.equal(f.host.status(jobId)?.transportSettled, false);
    assertBusy(f);
    // From the session's deliver gate on, the trusted Store callback observes every pipeline
    // access except the Host's own recheck, which is the one access after each literal true.
    let delivered = false, nested = false;
    f.control.onHook = phase => { if (phase === 'deliver') delivered = true; nested = delivered; };
    f.control.onAccess = () => {
      if (!delivered) return;
      if (nested) { nested = false; return; }
      const before = JSON.stringify(counts(f));
      const results = [f.a, f.b].map(sourceRef => { try { return f.host.rebindSource({ sourceRef }); } catch (error) { return (error as Error).message; } });
      observed.push({ status:f.host.status(jobId), results, unchanged:JSON.stringify(counts(f)) === before });
    };
    pending.resolve(response());
    const receipt = await result;
    f.control.onAccess = undefined; f.control.onHook = undefined;
    // Lease recheck, draft write, lease recheck and publish: all settled, all before release.
    assert.equal(observed.length, 4);
    for (const item of observed) assert.deepEqual(item, { status:{ requestId:jobId, state:'completed', transportSettled:true, reason:null },
      results:['SOURCE_BUSY','SOURCE_BUSY'], unchanged:true });
    assert.equal(receipt.currentStatus, 'active');
    assert.equal(f.host.rebindSource({ sourceRef:f.b }), 'REBOUND');
  } finally { pending.resolve(response()); done(f); }
});

test('an aborted selected run releases its pipeline but stays SOURCE_BUSY until its UNKNOWN transport settles', async () => {
  const pending = deferred<Response>(), abort = new AbortController(); let sent = 0;
  const f = world({ fetcher:() => ++sent === 1 ? pending.promise : Promise.resolve(response()) });
  try {
    const result = f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a, signal:abort.signal });
    await tick();
    const jobA = sendOf(f).requestId!;
    abort.abort();
    await assert.rejects(result, { name:'AbortError' });
    // The pipeline is terminal and released; its actual dispatch record is not yet settled.
    assert.equal(f.host.status(jobA)?.state, 'unknown_after_dispatch'); assert.equal(f.host.status(jobA)?.transportSettled, false);
    await assert.rejects(f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a }), /EXTRACTION_TERMINATED/u);
    assertBusy(f);
    pending.resolve(response()); await settle(f, jobA);
    assert.equal(f.host.rebindSource({ sourceRef:f.b }), 'REBOUND');
    const receipt = await f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.b });
    assert.deepEqual(f.store.read(f.scope, { id:receipt.id, revision:1 })?.sourceRefs, [f.b]);
    // Rebinding to the old ref never revives its terminal job or UNKNOWN record.
    assert.equal(f.host.rebindSource({ sourceRef:f.a }), 'REBOUND');
    await assert.rejects(f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a }), /EXTRACTION_TERMINATED/u);
    assert.equal(f.host.status(jobA)?.state, 'unknown_after_dispatch'); assert.equal(f.control.fetched, 2);
  } finally { pending.resolve(response()); done(f); }
});

test('A then B then a later C: every gate sees only the current ref and the native Store proves each source', async () => {
  const f = world();
  try {
    const receiptA = await f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a });
    const jobA = sendOf(f).requestId!;
    assert(f.control.hooks.every(hook => hook.binding.sourceRefs.length === 1 && hook.binding.sourceRefs[0]!.id === f.a.id));
    let before = counts(f);
    await assert.rejects(f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.b }), /MEMORY_HOST_BINDING_MISMATCH/u);
    assert.deepEqual(counts(f), before);
    assert.equal(f.host.rebindSource({ sourceRef:f.b }), 'REBOUND');
    before = counts(f);
    await assert.rejects(f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.a }), /MEMORY_HOST_BINDING_MISMATCH/u);
    await assert.rejects(f.host.extractSelected({ store:new Proxy(f.store, {}), epoch:f.scope, sourceRef:f.b }), /MEMORY_HOST_STORE/u);
    assert.deepEqual(counts(f), before);
    const mark = f.control.hooks.length;
    const receiptB = await f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:f.b });
    const gates = f.control.hooks.slice(mark);
    assert.deepEqual([...new Set(gates.map(hook => hook.phase))], ['dispatch','send','deliver']);
    for (const hook of gates) assert.deepEqual(hook.binding.sourceRefs, [f.b]);
    assert.notEqual(sendOf(f).requestId, jobA); assert.notEqual(receiptB.id, receiptA.id);
    assert.deepEqual(f.store.read(f.scope, { id:receiptA.id, revision:1 })?.sourceRefs, [f.a]);
    assert.deepEqual(f.store.read(f.scope, { id:receiptB.id, revision:1 })?.sourceRefs, [f.b]);
    // An ordinary later acceptEvent does not advance runtime: C runs on the same fixed epochs.
    const c = f.event('c');
    assert.equal(f.store.scope(f.scope.id).runtimeEpoch, f.scope.runtimeEpoch);
    assert.equal(f.host.rebindSource({ sourceRef:c }), 'REBOUND');
    const receiptC = await f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:c });
    assert.deepEqual(f.store.read(f.scope, { id:receiptC.id, revision:1 })?.sourceRefs, [c]);
    // Back to A or B: the Store's original receipt after the replay gate, never another inference.
    for (const [ref, receipt] of [[f.a, receiptA], [f.b, receiptB]] as const) {
      assert.equal(f.host.rebindSource({ sourceRef:ref }), 'REBOUND');
      assert.deepEqual(await f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:ref }), receipt);
      assert.equal(f.control.hooks.at(-1)!.phase, 'replay');
    }
    assert.equal(f.control.fetched, 3); assert.equal(f.host.status(jobA)?.state, 'completed');
  } finally { done(f); }
});

test('REBOUND is not a validity claim and never recovers a real Store authority change', async () => {
  const f = world();
  try {
    const missing = { id:'fixture/missing', revision:1 }, stale = { id:f.b.id, revision:2 };
    for (const [ref, code] of [[missing, /SOURCE_NOT_FOUND/u], [stale, /STALE_SOURCE/u]] as const) {
      const before = counts(f);
      assert.equal(f.host.rebindSource({ sourceRef:ref }), 'REBOUND');
      assert.equal(f.control.accesses, before.accesses);
      await assert.rejects(f.host.extractSelected({ store:f.store, epoch:f.scope, sourceRef:ref }), code);
    }
    // Consent and runtime advance; the fixed epochs never follow and no ref restores this owner.
    const changed = f.store.setLearningConsent(f.scope, !f.scope.learningAllowed);
    assert.notEqual(changed.runtimeEpoch, f.scope.runtimeEpoch);
    for (const ref of [f.b, f.a]) {
      assert.equal(f.host.rebindSource({ sourceRef:ref }), 'REBOUND');
      for (const epoch of [f.scope, changed])
        await assert.rejects(f.host.extractSelected({ store:f.store, epoch, sourceRef:ref }), /MEMORY_HOST_BINDING_MISMATCH/u);
    }
    assert.equal(f.control.fetched, 0); assert.equal(f.host.snapshot().state, 'ACTIVE');
  } finally { done(f); }
});

test('the 64 lifetime request IDs are shared across rebinds and never reset', async () => {
  const f = world();
  try {
    for (let i = 0; i < 64; i++) {
      if (i === 32) assert.equal(f.host.rebindSource({ sourceRef:f.b }), 'REBOUND');
      assert.deepEqual(await f.host.propose(work(`fixture/capacity-${i}`)), proposal);
    }
    assert.throws(() => f.host.propose(work('fixture/capacity-64')), /HYBRID_LEDGER_FULL/u);
    assert.equal(f.host.rebindSource({ sourceRef:f.a }), 'REBOUND');
    assert.throws(() => f.host.propose(work('fixture/capacity-65')), /HYBRID_LEDGER_FULL/u);
    assert.equal(f.control.fetched, 64); assert.equal(f.host.status('fixture/capacity-0')?.state, 'completed');
  } finally { done(f); }
});
