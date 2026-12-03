import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { isDeepStrictEqual } from 'node:util';
import type { Epoch, Evidence, Proposal, Scope, SourceRef } from '../src/contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { createLinuxMemoryHybridHost } from '../src/linux-memory-hybrid-host.ts';
import type { LinuxMemoryHybridHost, LinuxMemoryHybridHostConfig } from '../src/linux-memory-hybrid-host.ts';
import { HYBRID_PROTOCOL, profileDigest } from '../src/hybrid-profile.ts';
import type { HybridBinding, HybridProfile } from '../src/hybrid-profile.ts';
import { CoreError } from '../src/validation.ts';
import { code, identity } from './retrieval-fixtures.ts';

// Independent counterexamples for the frozen rebindSource contract v1, written against that
// API before the Host change is integrated. Every Store given to a Host is a native
// MemoryStore and HTTP is an injected synthetic fetch. Identities, evidence, policies,
// replies, clocks and /proc text are synthetic; a fixture policy is not a permission source.
const who = { ...identity, tenantId: 'synthetic-continuous-extraction' };
const epoch = ({ id, generation, consentRevision }: Epoch): Epoch => ({ id, generation, consentRevision });
const pointer = ({ id, revision }: SourceRef): SourceRef => ({ id, revision });
const proposal: Proposal = { kind: 'claim', statement: 'Synthetic continuous fact.', basis: 'self_report', validFrom: null, validTo: null };
const evidence = (selectedText = 'Synthetic continuous direct input.'): Evidence => ({ speakerId: who.subjectId, speakerRole: 'subject',
  mode: 'self_report', selectedText, occurredAt: null });
const hash = 'a'.repeat(64);
function profile(): HybridProfile {
  return { version: 1, profileId: 'synthetic/continuous',
    model: { id: 'synthetic/model', revision: 'a'.repeat(40), sha256: hash, precision: 'synthetic/fp32' },
    tokenizer: { id: 'synthetic/tokenizer', revision: hash, sha256: hash },
    processor: { id: 'synthetic/processor', revision: hash, sha256: hash }, chatTemplateSha256: hash,
    adapterSha256: null, routerAuxSha256: null,
    runtime: { id: 'synthetic/runtime', buildSha256: hash, kernelSha256: hash, cacheLayoutSha256: hash, topologySha256: hash },
    modelModalities: ['text'], stateFamilies: ['attention-kv', 'ssm', 'convolution', 'position-prefix'], protocol: HYBRID_PROTOCOL };
}
const digest = profileDigest(profile());
function binding(scope: Scope, refs: readonly SourceRef[]): HybridBinding {
  return { namespace: { tenantId: scope.tenantId, subjectId: scope.subjectId, personaId: scope.personaId, relationshipId: scope.relationshipId },
    scopeId: scope.id, generation: scope.generation, consentRevision: scope.consentRevision, runtimeEpoch: scope.runtimeEpoch,
    permissionEpoch: 0, sessionId: 'synthetic/continuous-session', purpose: 'memory-proposal',
    evaluationGroup: 'synthetic/continuous-evaluation', sourceRefs: refs.map(pointer) };
}
// The original trusted dispatch gate over a candidate: only sourceRefs may differ.
const dispatchGate = (scope: Scope, ref: SourceRef) => ({ profileDigest: digest, binding: binding(scope, [ref]), phase: 'dispatch' });
const response = (): Response => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
  message: { role: 'assistant', content: JSON.stringify(proposal), annotations: null } }] }),
{ headers: { 'content-type': 'application/json' } });
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
const tick = async (): Promise<void> => { await new Promise<void>(resolve => setImmediate(resolve)); };
async function until(done: () => boolean): Promise<void> {
  for (let i = 0; i < 100 && !done(); i++) await tick();
  assert(done(), 'bounded wait for actual synthetic transport settlement');
}
const rejects = (action: () => unknown, expected: (error: unknown) => boolean = () => true): Promise<void> =>
  assert.rejects(async () => { await action(); }, expected);
// The frozen contract names this refusal SOURCE_BUSY; only that suffix is matched.
const busy = (error: unknown): boolean => error instanceof CoreError && /SOURCE_BUSY$/u.test(error.code);
const refusal = (error: unknown): boolean => error instanceof CoreError && !busy(error);
const diskPath = (): string => join(mkdtempSync(join(tmpdir(), 'companion-continuous-extraction-')), 'synthetic.sqlite');

type StoreOptions = NonNullable<ConstructorParameters<typeof MemoryStore>[1]>;
type Gate = Parameters<LinuxMemoryHybridHostConfig['validateCurrent']>[0];
type Send = Parameters<LinuxMemoryHybridHostConfig['validateBeforeSend']>[0];
type HostOptions = { binding?: HybridBinding; current?: (context: Gate) => unknown; fetch?: (call: number) => Promise<Response> };
function jobRows(store: MemoryStore, path: string) {
  const copy = new DatabaseSync(path, path === ':memory:' ? {} : { readOnly: true });
  try {
    if (path === ':memory:') copy.deserialize(store.snapshot());
    return copy.prepare('SELECT id,status,result_id FROM jobs ORDER BY id').all();
  } finally { copy.close(); }
}
function fixture(t: TestContext, path = ':memory:') {
  let accesses = 0, writes = 0, closed = false;
  let accessHook: (() => void) | undefined, writeHook: (() => void) | undefined;
  const writeHookErrors: unknown[] = [];
  const storeOptions: StoreOptions = { ...(path === ':memory:' ? {} : { schemaVersion: 2 as const }),
    clock: { wall: () => 100_000, monotonic: () => 0 },
    aroundAccess: operation => { accesses++; const hook = accessHook; accessHook = undefined; hook?.(); return operation(); },
    // Trusted observation after the Store's own committed write. It never throws into the
    // Store, which would correctly poison itself; that is not the scene under test.
    ...(path === ':memory:' ? { persist: () => { writes++; try { writeHook?.(); } catch (error) { writeHookErrors.push(error); } } } : {}) };
  const store = new MemoryStore(path, storeOptions);
  const scope = store.ensureScope(who), hosts: LinuxMemoryHybridHost[] = [];
  const event = (key: string, selectedText = `Synthetic continuous input ${key}.`): SourceRef => pointer(store.acceptEvent(scope, {
    source: 'synthetic-continuous-extraction', eventKey: key, evidence: evidence(selectedText) }));
  const ref = event('first');
  const closeStore = (): void => { if (!closed) { closed = true; store.close(); } };
  t.after(async () => { accessHook = undefined; writeHook = undefined; for (const host of hosts) host.close(); await tick(); closeStore(); });
  return {
    store, scope, ref, event, closeStore, writeHookErrors, rows: () => jobRows(store, path), counts: () => ({ accesses, writes }),
    interruptAccess: (action: () => void) => { accessHook = action; },
    onCommittedWrite: (action: (() => void) | undefined) => { writeHook = action; },
    input: (sourceRef: SourceRef = ref) => ({ store, epoch: epoch(scope), sourceRef: pointer(sourceRef) }),
    host: (options: HostOptions = {}) => {
      const posts: RequestInit[] = [], sends: Send[] = [], contexts: Gate[] = [], memory = { available: 8, reads: 0 };
      const host = createLinuxMemoryHybridHost({
        http: { endpoint: 'http://127.0.0.1:1/synthetic', model: 'synthetic/model', protocol: 'openai-chat-completions', responseProfile: 'vllm-0.31-final-v1' },
        profile: profile(), binding: options.binding ?? binding(scope, [ref]), memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 100 },
        pollIntervalMs: 60_000, timeoutMs: 1000,
        validateCurrent: context => { contexts.push(context); return options.current ? options.current(context) : true; },
        validateBeforeSend: context => { sends.push(context); return true; },
      }, { platform: 'linux', clock: () => 1,
        readMeminfo: () => { memory.reads++; return `MemTotal: 16 kB\nMemAvailable: ${memory.available} kB\n`; },
        fetch: (_url, init) => { posts.push(init!); return options.fetch ? options.fetch(posts.length) : Promise.resolve(response()); } });
      hosts.push(host);
      return { host, posts, sends, contexts, memory };
    },
  };
}
type Fixture = ReturnType<typeof fixture>;
type HostHandle = ReturnType<Fixture['host']>;
const mark = (f: Fixture, h: HostHandle) => ({ gates: h.contexts.length, reads: h.memory.reads, posts: h.posts.length, ...f.counts() });
function assertBusy(f: Fixture, h: HostHandle, ref: SourceRef): void {
  const before = mark(f, h);
  assert.throws(() => h.host.rebindSource({ sourceRef: pointer(ref) }), busy);
  assert.deepEqual(mark(f, h), before, 'SOURCE_BUSY precedes every hook, memory sample, Store access and HTTP request');
  assert.equal(h.host.snapshot().state, 'ACTIVE');
}
const state = (h: HostHandle, requestId: string) => {
  const status = h.host.status(requestId);
  return status === null ? null : { state: status.state, transportSettled: status.transportSettled };
};
type RebindInput = Parameters<LinuxMemoryHybridHost['rebindSource']>[0];
// Only for deliberately malformed values; the cast does not relax any Host runtime check.
const rebindRaw = (h: HostHandle, value: unknown) => h.host.rebindSource(value as RebindInput);

test('A→B→A on one owner: B gets a fresh lease and A replays its durable Store receipt without HTTP', async t => {
  const path = diskPath(), f = fixture(t, path), a = f.ref, h = f.host(), b = f.event('second');
  assert.equal(f.store.scope(f.scope.id).runtimeEpoch, f.scope.runtimeEpoch, 'an ordinary event does not inherently advance runtime');
  const receiptA = await h.host.extractSelected(f.input(a)), sendA = h.sends[0]!;
  assert.equal(h.posts.length, 1);

  let before = mark(f, h);
  assert.equal(h.host.rebindSource({ sourceRef: pointer(b) }), 'REBOUND');
  assert.deepEqual(h.contexts.slice(before.gates), [dispatchGate(f.scope, b)], 'four epochs, profile and session stay fixed');
  assert.deepEqual(mark(f, h), { ...before, gates: before.gates + 1, reads: before.reads + 1 }, 'one gate and one actual sample; no Store or HTTP');
  before = mark(f, h);
  await rejects(() => h.host.extractSelected(f.input(a)));
  assert.deepEqual(mark(f, h), before, 'the previous source is refused before hooks or Store access');
  await rejects(() => h.host.propose({ requestId: sendA.requestId, selectedEvidence: [evidence('Synthetic continuous input first.')] }),
    code('HYBRID_REQUEST_CONFLICT'));
  assert.deepEqual(state(h, sendA.requestId), { state: 'completed', transportSettled: true });

  const startB = h.contexts.length, receiptB = await h.host.extractSelected(f.input(b)), sendB = h.sends[1]!;
  assert.equal(h.posts.length, 2); assert.notEqual(receiptB.id, receiptA.id);
  for (const context of h.contexts.slice(startB)) assert.deepEqual(context.binding, binding(f.scope, [b]));
  assert.deepEqual(sendB.binding, binding(f.scope, [b]));
  assert.equal(sendB.lease.epoch, sendA.lease.epoch + 1); assert.notEqual(sendB.lease.leaseId, sendA.lease.leaseId);
  assert.deepEqual(f.store.read(f.scope, { id: receiptB.id, revision: 1 })?.sourceRefs, [b]);

  assert.equal(h.host.rebindSource({ sourceRef: pointer(a) }), 'REBOUND');
  const startReplay = h.contexts.length;
  assert.deepEqual(await h.host.extractSelected(f.input(a)), receiptA);
  assert.equal(h.posts.length, 2, 'A is served from its durable Store receipt');
  assert.deepEqual(h.contexts.slice(startReplay).map(context => [context.phase, context.binding.sourceRefs]), [['dispatch', [a]], ['replay', [a]]]);
  const rows = f.rows();
  assert.deepEqual(rows.map(row => row.id).sort(), [sendA.requestId, sendB.requestId].sort());
  assert(rows.every(row => row.result_id !== null));
  h.host.close(); await tick();
  assert.equal(h.host.snapshot().fenceReceipt?.epoch, 3, 'exactly two session rebinds preceded the close fence');

  f.closeStore();
  const reopened = fixture(t, path), fresh = reopened.host({ fetch: async () => { assert.fail('durable receipts must not send'); } });
  assert.deepEqual(await fresh.host.extractSelected(reopened.input(a)), receiptA);
  assert.equal(fresh.host.rebindSource({ sourceRef: pointer(b) }), 'REBOUND');
  assert.deepEqual(await fresh.host.extractSelected(reopened.input(b)), receiptB);
  assert.equal(fresh.posts.length, 0);
});

test('same-source rebind is UNCHANGED only after the original gate and keeps the session lease', async t => {
  const f = fixture(t), h = f.host(), direct = () => h.host.propose({ requestId: 'synthetic/direct-x', selectedEvidence: [evidence()] });
  await direct();
  const before = mark(f, h);
  assert.equal(h.host.rebindSource({ sourceRef: pointer(f.ref) }), 'UNCHANGED');
  assert.deepEqual(h.contexts.slice(before.gates), [dispatchGate(f.scope, f.ref)]);
  assert.deepEqual(mark(f, h), { ...before, gates: before.gates + 1, reads: before.reads + 1 });
  assert.equal((await direct()).statement, proposal.statement);
  assert.equal(h.posts.length, 1, 'the unchanged lease still replays its original request');
  await h.host.extractSelected(f.input());
  assert.equal(h.posts.length, 2); assert.deepEqual(h.sends[1]!.lease, h.sends[0]!.lease);
  h.host.close(); await tick();
  assert.equal(h.host.snapshot().fenceReceipt?.epoch, 1, 'UNCHANGED never rebinds the session');
});

test('REBOUND keeps original records: completed and UNKNOWN IDs stay refused and the 64-ID lifetime is not reset', async t => {
  const f = fixture(t), b = f.event('second'), pending = deferred<Response>(), abort = new AbortController();
  const h = f.host({ fetch: call => call === 2 ? pending.promise : Promise.resolve(response()) });
  const direct = (requestId: string, signal?: AbortSignal) =>
    h.host.propose({ requestId, selectedEvidence: [evidence()], ...(signal === undefined ? {} : { signal }) });
  await direct('synthetic/direct-x');
  const unknown = direct('synthetic/direct-u', abort.signal), unknownRejected = rejects(() => unknown);
  try {
    await tick(); assert.equal(h.posts.length, 2);
    abort.abort(); await unknownRejected;
    assert.deepEqual(state(h, 'synthetic/direct-u'), { state: 'unknown_after_dispatch', transportSettled: false });
    assertBusy(f, h, b);
    pending.resolve(response());
    await until(() => h.host.status('synthetic/direct-u')?.transportSettled === true);
  } finally { pending.resolve(response()); await unknownRejected; }
  const x = h.host.status('synthetic/direct-x'), u = h.host.status('synthetic/direct-u');
  assert.equal(x?.state, 'completed'); assert.equal(u?.state, 'unknown_after_dispatch');
  assert.equal(h.host.rebindSource({ sourceRef: pointer(b) }), 'REBOUND');
  assert.deepEqual(h.host.status('synthetic/direct-x'), x); assert.deepEqual(h.host.status('synthetic/direct-u'), u);
  for (const id of ['synthetic/direct-x', 'synthetic/direct-u']) await rejects(() => direct(id), code('HYBRID_REQUEST_CONFLICT'));
  assert.deepEqual(h.host.status('synthetic/direct-u'), u, 'UNKNOWN is neither revived nor replaced');
  assert.equal(h.posts.length, 2);
  for (let i = 2; i < 64; i++) await direct(`synthetic/fill-${i}`);
  assert.equal(h.posts.length, 64);
  await rejects(() => direct('synthetic/over-lifetime'), code('HYBRID_LEDGER_FULL'));
  assert.equal(h.host.rebindSource({ sourceRef: pointer(f.ref) }), 'REBOUND');
  await rejects(() => direct('synthetic/over-lifetime'), code('HYBRID_LEDGER_FULL'));
  assert.equal(h.posts.length, 64); assert.equal(h.host.status('synthetic/over-lifetime'), null);
});

test('an ignored selected abort stays SOURCE_BUSY until actual settlement; settlement permits B without reviving UNKNOWN', async t => {
  const f = fixture(t), b = f.event('second'), pending = deferred<Response>(), abort = new AbortController();
  // The synthetic fetch ignores the abort signal: only resolving it settles the transport.
  const h = f.host({ fetch: call => call === 1 ? pending.promise : Promise.resolve(response()) });
  const first = h.host.extractSelected({ ...f.input(), signal: abort.signal }), firstRejected = rejects(() => first);
  let jobId = '';
  try {
    await tick(); assert.equal(h.posts.length, 1); jobId = h.sends[0]!.requestId;
    assertBusy(f, h, b);
    abort.abort(); await firstRejected;
    assert.deepEqual(state(h, jobId), { state: 'unknown_after_dispatch', transportSettled: false });
    for (const target of [b, f.ref]) assertBusy(f, h, target);
    pending.resolve(response());
    await until(() => h.host.status(jobId)?.transportSettled === true);
  } finally { pending.resolve(response()); await firstRejected; }
  assert.equal(h.host.status(jobId)?.state, 'unknown_after_dispatch');
  assert.equal(h.host.rebindSource({ sourceRef: pointer(b) }), 'REBOUND');
  const receiptB = await h.host.extractSelected(f.input(b));
  assert.equal(h.posts.length, 2); assert.equal(f.store.read(f.scope, { id: receiptB.id, revision: 1 })?.statement, proposal.statement);
  assert.equal(h.host.rebindSource({ sourceRef: pointer(f.ref) }), 'REBOUND');
  await rejects(() => h.host.extractSelected(f.input()));
  assert.equal(h.posts.length, 2);
  assert.deepEqual(state(h, jobId), { state: 'unknown_after_dispatch', transportSettled: true });
  const rows = f.rows();
  assert.equal(rows.find(row => row.id === jobId)?.result_id, null);
  assert.equal(rows.filter(row => row.result_id !== null).length, 1);
});

test('the last actual dispatch stays authoritative: replay, invalid IDs and pre-dispatch failures cannot clear a pending direct B', async t => {
  const f = fixture(t), b = f.event('second'), pending = deferred<Response>();
  const h = f.host({ fetch: call => call === 2 ? pending.promise : Promise.resolve(response()) });
  const direct = (requestId: string, signal?: AbortSignal) =>
    h.host.propose({ requestId, selectedEvidence: [evidence()], ...(signal === undefined ? {} : { signal }) });
  await direct('synthetic/direct-a');
  const pendingB = direct('synthetic/direct-b'), settledB = pendingB.then(() => 'completed', () => 'failed');
  try {
    await tick(); assert.equal(h.posts.length, 2);
    assert.deepEqual(state(h, 'synthetic/direct-b'), { state: 'in_flight', transportSettled: false });
    for (const target of [b, f.ref]) assertBusy(f, h, target);
    assert.throws(() => rebindRaw(h, { sourceRef: pointer(b), extra: true }), refusal, 'the closed shape is checked before SOURCE_BUSY');
    assert.equal((await direct('synthetic/direct-a')).statement, proposal.statement, 'a settled record replays');
    assertBusy(f, h, b);
    await rejects(() => direct('')); assertBusy(f, h, b);
    await rejects(() => direct('synthetic/direct-c'), code('HYBRID_LANE_BUSY'));
    await rejects(() => direct('synthetic/direct-d', AbortSignal.abort()), code('HYBRID_ABORTED'));
    assert.equal(h.host.status('synthetic/direct-c'), null); assert.equal(h.host.status('synthetic/direct-d'), null);
    assertBusy(f, h, b);
    // The private adapter meets the same physical lane before dispatch and must not overwrite B either.
    await rejects(() => h.host.extractSelected(f.input()));
    assertBusy(f, h, b);
    assert.equal(h.posts.length, 2);
    pending.resolve(response());
    assert.equal(await settledB, 'completed');
  } finally { pending.resolve(response()); await settledB; }
  assert.deepEqual(state(h, 'synthetic/direct-b'), { state: 'completed', transportSettled: true });
  assert.equal(h.host.rebindSource({ sourceRef: pointer(b) }), 'REBOUND');
});

test('selected transport settlement before pipeline publish is still SOURCE_BUSY at trusted Store write callbacks', async t => {
  const f = fixture(t), b = f.event('second');
  let armed = false;
  // The session's first deliver gate runs only after actual transport settlement.
  const h = f.host({ current: context => { if (context.phase === 'deliver') armed = true; return true; } });
  const seen: unknown[] = [];
  f.onCommittedWrite(() => {
    if (!armed) return;
    const before = mark(f, h);
    let outcome = 'RETURNED';
    try { h.host.rebindSource({ sourceRef: pointer(b) }); } catch (error) { outcome = busy(error) ? 'SOURCE_BUSY' : 'OTHER_REFUSAL'; }
    seen.push({ outcome, settled: h.host.status(h.sends[0]!.requestId)?.transportSettled,
      effects: !isDeepStrictEqual(mark(f, h), before), state: h.host.snapshot().state });
  });
  const receipt = await h.host.extractSelected(f.input());
  f.onCommittedWrite(undefined);
  assert(seen.length >= 2, 'the draft and publish commits both follow transport settlement');
  for (const item of seen) assert.deepEqual(item, { outcome: 'SOURCE_BUSY', settled: true, effects: false, state: 'ACTIVE' });
  assert.deepEqual(f.writeHookErrors, []);
  assert.equal(f.store.read(f.scope, { id: receipt.id, revision: 1 })?.statement, proposal.statement);
  assert.equal(h.host.rebindSource({ sourceRef: pointer(b) }), 'REBOUND', 'released only after the pipeline published');
});

const gateScenes = ['permission', 'same-source-permission', 'low-memory', 'close',
  'reenter-rebind', 'reenter-status', 'reenter-extract', 'closed-before'] as const;
for (const scene of gateScenes)
test(`rebind ${scene} refuses before any session rebind and the owner cannot be recovered`, async t => {
  const f = fixture(t), b = f.event('second'), target = scene === 'same-source-permission' ? f.ref : b;
  const denies = scene === 'permission' || scene === 'same-source-permission';
  let live = 0;
  let host!: LinuxMemoryHybridHost;
  const h = f.host({ current: context => {
    if (denies) return context.binding.permissionEpoch === live;
    if (scene === 'close') host.close();
    else if (scene === 'reenter-rebind') { try { host.rebindSource({ sourceRef: pointer(b) }); } catch { /* swallowed on purpose */ } }
    else if (scene === 'reenter-status') { try { host.status('synthetic/none'); } catch { /* swallowed on purpose */ } }
    else if (scene === 'reenter-extract') { try { void host.extractSelected(f.input()).catch(() => undefined); } catch { /* swallowed on purpose */ } }
    return true;
  } });
  host = h.host;
  const before = mark(f, h);
  if (denies) live = 1;
  else if (scene === 'low-memory') h.memory.available = 0;
  else if (scene === 'closed-before') h.host.close();
  assert.throws(() => h.host.rebindSource({ sourceRef: pointer(target) }), refusal);
  const gated = scene !== 'low-memory' && scene !== 'closed-before', sampled = scene !== 'closed-before';
  assert.deepEqual(h.contexts.slice(before.gates), gated ? [dispatchGate(f.scope, target)] : []);
  assert.deepEqual(mark(f, h), { ...before, gates: before.gates + Number(gated), reads: before.reads + Number(sampled) });
  const stopped = denies ? ['TRIPPED', 'CURRENTNESS_DENIED'] : scene === 'low-memory' ? ['TRIPPED', 'LOW_MEMORY']
    : scene.startsWith('reenter') ? ['TRIPPED', 'REENTRY'] : ['CLOSED', 'CLOSED'];
  assert.deepEqual([h.host.snapshot().state, h.host.snapshot().reason], stopped);
  await tick();
  assert.equal(h.host.snapshot().fenceState, 'FENCED');
  assert.equal(h.host.snapshot().fenceReceipt?.epoch, 1, 'the stop fence is the only session epoch change');
  live = 0; h.memory.available = 8;
  const after = mark(f, h);
  for (const ref of [b, f.ref]) assert.throws(() => h.host.rebindSource({ sourceRef: pointer(ref) }), refusal);
  await rejects(() => h.host.extractSelected(f.input()));
  assert.deepEqual(mark(f, h), after, 'close/TRIP is final: no hook, sample, Store access or HTTP afterwards');
  assert.deepEqual([h.host.snapshot().state, h.host.snapshot().reason], stopped);
});

test('rebindSource from a synchronous Store access callback inside extractSelected is reentry', async t => {
  const f = fixture(t), b = f.event('second'), h = f.host(), nested: string[] = [];
  f.interruptAccess(() => {
    try { nested.push(h.host.rebindSource({ sourceRef: pointer(b) })); } catch (error) { nested.push(refusal(error) ? 'REFUSED' : 'OTHER'); }
  });
  await rejects(() => h.host.extractSelected(f.input()));
  assert.deepEqual(nested, ['REFUSED']);
  assert.deepEqual([h.host.snapshot().state, h.host.snapshot().reason], ['TRIPPED', 'REENTRY']);
  assert.equal(h.posts.length, 0); assert.equal(f.rows().length, 0);
  await tick(); assert.equal(h.host.snapshot().fenceReceipt?.epoch, 1);
  assert.throws(() => h.host.rebindSource({ sourceRef: pointer(b) }), refusal);
});

test('closed malformed shapes and epoch injection are refused before hooks, memory samples, Store access or HTTP', async t => {
  const f = fixture(t), b = f.event('second'), good = pointer(b), h = f.host(), runtimeEpoch = f.scope.runtimeEpoch + 1;
  let touched = 0;
  const trap = { get() { touched++; throw Error('synthetic trap'); }, ownKeys() { touched++; throw Error('synthetic trap'); },
    getOwnPropertyDescriptor() { touched++; throw Error('synthetic trap'); }, getPrototypeOf() { touched++; throw Error('synthetic trap'); } };
  const inputs: unknown[] = [
    undefined, null, 'synthetic', 1, [], [{ sourceRef: good }], {}, { sourceRef: null }, { sourceRef: [good] }, { sourceRefs: [good] },
    { sourceRef: good, extra: true }, { sourceRef: good, runtimeEpoch }, { sourceRef: good, permissionEpoch: 1 },
    { sourceRef: good, generation: f.scope.generation + 1, consentRevision: f.scope.consentRevision + 1 },
    { sourceRef: good, binding: { ...binding(f.scope, [b]), runtimeEpoch } }, { sourceRef: good, [Symbol('synthetic')]: true },
    { sourceRef: { ...good, runtimeEpoch } }, { sourceRef: { ...good, scopeId: f.scope.id } },
    { sourceRef: { id: good.id } }, { sourceRef: { revision: good.revision } },
    ...[0, -1, 1.5, '1', Number.MAX_SAFE_INTEGER + 1].map(revision => ({ sourceRef: { id: good.id, revision } })),
    ...['', 'x'.repeat(129), 'synthetic\u0000id'].map(id => ({ sourceRef: { id, revision: 1 } })),
    { get sourceRef() { touched++; return good; } }, { sourceRef: { get id() { touched++; return good.id; }, revision: good.revision } },
    Object.create({ sourceRef: good }), Object.defineProperty({}, 'sourceRef', { value: good, enumerable: false }),
    new (class SyntheticInput { sourceRef = good; })(), new Proxy({ sourceRef: good }, trap), { sourceRef: new Proxy({ ...good }, trap) },
  ];
  const before = mark(f, h);
  for (const input of inputs) assert.throws(() => rebindRaw(h, input), refusal);
  assert.equal(touched, 0); assert.deepEqual(mark(f, h), before); assert.equal(h.host.snapshot().state, 'ACTIVE');
  await h.host.extractSelected(f.input());
  assert.equal(h.posts.length, 1, 'the original binding survived every refused shape');
  assert.equal(h.host.rebindSource({ sourceRef: good }), 'REBOUND');
});

test('a constructor-time multi-ref binding is never converted into a single source', async t => {
  const f = fixture(t), b = f.event('second'), h = f.host({ binding: binding(f.scope, [f.ref, b]) }), before = mark(f, h);
  for (const target of [f.ref, b]) assert.throws(() => h.host.rebindSource({ sourceRef: pointer(target) }), refusal);
  const after = mark(f, h);
  assert.deepEqual([after.accesses, after.writes, after.posts], [before.accesses, before.writes, before.posts]);
  for (const target of [f.ref, b]) await rejects(() => h.host.extractSelected(f.input(target)));
  assert.equal(h.posts.length, 0); assert.equal(f.rows().length, 0);
});

for (const candidate of ['absent', 'foreign-scope', 'revoked'] as const)
test(`REBOUND to a ${candidate} candidate does not claim validity; the Store still refuses it before HTTP`, async t => {
  const f = fixture(t);
  const target = candidate === 'absent' ? { id: 'synthetic/absent-event', revision: 1 }
    : candidate === 'foreign-scope' ? pointer(f.store.acceptEvent(f.store.ensureScope({ ...who, relationshipId: 'synthetic-foreign' }),
      { source: 'synthetic-continuous-extraction', eventKey: 'foreign', evidence: evidence('Synthetic foreign input.') }))
    : f.event('revoked');
  if (candidate === 'revoked') f.store.revoke(f.scope, target);
  const h = f.host(), before = mark(f, h);
  assert.equal(h.host.rebindSource({ sourceRef: target }), 'REBOUND');
  assert.deepEqual(mark(f, h), { ...before, gates: before.gates + 1, reads: before.reads + 1 }, 'rebindSource itself never touches the Store');
  await rejects(() => h.host.extractSelected(f.input(target)));
  assert.equal(h.posts.length, 0); assert(!f.rows().some(row => row.result_id !== null));
});

test('an actual runtime authority change still fences the old owner; rebindSource carries no epoch', async t => {
  const path = diskPath(), first = fixture(t, path), h = first.host(), b = first.event('second');
  first.closeStore();
  const reopened = fixture(t, path);
  assert(reopened.scope.runtimeEpoch > first.scope.runtimeEpoch, 'schema-2 reopen supplies a new runtime authority');
  const stale = (ref: SourceRef) => ({ store: reopened.store, epoch: epoch(reopened.scope), sourceRef: pointer(ref) });
  await rejects(() => h.host.extractSelected(stale(first.ref)));
  assert.throws(() => rebindRaw(h, { sourceRef: pointer(b), runtimeEpoch: reopened.scope.runtimeEpoch }), refusal);
  assert.equal(h.host.rebindSource({ sourceRef: pointer(b) }), 'REBOUND');
  await rejects(() => h.host.extractSelected(stale(b)));
  assert(h.contexts.every(context => context.binding.runtimeEpoch === first.scope.runtimeEpoch));
  assert.equal(h.posts.length, 0); assert.equal(reopened.rows().length, 0);
  const fresh = reopened.host();
  await fresh.host.extractSelected(reopened.input());
  assert.equal(fresh.posts.length, 1, 'only a new owner bound to the new authority proceeds');
});
