import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import type { Epoch, Evidence, InferenceAdapter, Proposal, Scope, SourceRef } from '../src/contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { extractMemory, extractMemoryJob } from '../src/pipeline.ts';
import type { MemoryJobCurrentnessContext } from '../src/pipeline.ts';
import { createLinuxMemoryHybridHost } from '../src/linux-memory-hybrid-host.ts';
import type { LinuxMemoryHybridHost, LinuxMemoryHybridHostConfig } from '../src/linux-memory-hybrid-host.ts';
import { HYBRID_PROTOCOL } from '../src/hybrid-profile.ts';
import type { HybridBinding, HybridProfile } from '../src/hybrid-profile.ts';
import { identity, publish } from './retrieval-fixtures.ts';

// Independent contract counterexamples. All identities, evidence, policies, model replies,
// clocks and /proc text are synthetic. A fixture policy is not a production permission source.
const who = { ...identity, tenantId: 'synthetic-selected-extraction' };
const epoch = ({ id, generation, consentRevision }: Epoch): Epoch => ({ id, generation, consentRevision });
const pointer = ({ id, revision }: SourceRef): SourceRef => ({ id, revision });
const proposal: Proposal = { kind: 'claim', statement: 'Synthetic selected fact.', basis: 'self_report', validFrom: null, validTo: null };
const evidence = (): Evidence => ({ speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report',
  selectedText: 'Synthetic selected input.', occurredAt: null });
const hash = 'a'.repeat(64);
function profile(): HybridProfile {
  return { version: 1, profileId: 'synthetic/selected',
    model: { id: 'synthetic/model', revision: 'a'.repeat(40), sha256: hash, precision: 'synthetic/fp32' },
    tokenizer: { id: 'synthetic/tokenizer', revision: hash, sha256: hash },
    processor: { id: 'synthetic/processor', revision: hash, sha256: hash }, chatTemplateSha256: hash,
    adapterSha256: null, routerAuxSha256: null,
    runtime: { id: 'synthetic/runtime', buildSha256: hash, kernelSha256: hash, cacheLayoutSha256: hash, topologySha256: hash },
    modelModalities: ['text'], stateFamilies: ['attention-kv', 'ssm', 'convolution', 'position-prefix'], protocol: HYBRID_PROTOCOL };
}
function binding(scope: Scope, ref: SourceRef): HybridBinding {
  return { namespace: { tenantId: scope.tenantId, subjectId: scope.subjectId, personaId: scope.personaId, relationshipId: scope.relationshipId },
    scopeId: scope.id, generation: scope.generation, consentRevision: scope.consentRevision, runtimeEpoch: scope.runtimeEpoch,
    permissionEpoch: 0, sessionId: 'synthetic/session', purpose: 'memory-proposal', evaluationGroup: 'synthetic/evaluation', sourceRefs: [pointer(ref)] };
}
const response = (): Response => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
  message: { role: 'assistant', content: JSON.stringify(proposal), annotations: null, reasoning: 'SYNTHETIC_HIDDEN_REASONING_MUST_NOT_PERSIST' } }] }),
{ headers: { 'content-type': 'application/json' } });
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
const tick = async (): Promise<void> => { await new Promise<void>(resolve => setImmediate(resolve)); };
const rejects = (action: () => unknown): Promise<void> => assert.rejects(async () => { await action(); });
const diskPath = (): string => join(mkdtempSync(join(tmpdir(), 'companion-selected-extraction-')), 'synthetic.sqlite');

// These observation-only overrides call the actual Store implementation. They record
// public operation ordering; they do not simulate authorization, leases, rows or transactions.
class ObservedStore extends MemoryStore {
  readonly trace: string[] = [];
  override jobEvidence(e: Epoch, id: string, token: string): Evidence[] {
    this.trace.push('evidence'); return super.jobEvidence(e, id, token);
  }
  override propose(e: Epoch, id: string, token: string, value: Proposal): void {
    this.trace.push('propose'); super.propose(e, id, token, value);
  }
  override publish(e: Epoch, id: string, token: string) {
    this.trace.push('publish'); return super.publish(e, id, token);
  }
}
function jobRows(store: MemoryStore, path = ':memory:') {
  const copy = new DatabaseSync(path, path === ':memory:' ? {} : { readOnly: true });
  try {
    if (path === ':memory:') copy.deserialize(store.snapshot());
    return copy.prepare('SELECT id,kind,status,draft,result_id FROM jobs ORDER BY id').all();
  } finally { copy.close(); }
}
type HostOptions = { config?: Partial<LinuxMemoryHybridHostConfig>;
  current?: LinuxMemoryHybridHostConfig['validateCurrent']; send?: LinuxMemoryHybridHostConfig['validateBeforeSend']; fetch?: typeof fetch };
function fixture(t: TestContext, path = ':memory:', storeOptions: NonNullable<ConstructorParameters<typeof MemoryStore>[1]> = {}, observe = true) {
  let wall = 100_000, mono = 0, accesses = 0, writes = 0, closed = false;
  let accessHook: (() => void) | undefined;
  const options: NonNullable<ConstructorParameters<typeof MemoryStore>[1]> = { ...(path === ':memory:' ? {} : { schemaVersion: 2 as const }), ...storeOptions,
    clock: { wall: () => wall, monotonic: () => mono },
    aroundAccess: operation => { accesses++; const hook = accessHook; accessHook = undefined; hook?.(); return operation(); },
    ...(path === ':memory:' ? { persist: () => { writes++; } } : {}) };
  const store = observe ? new ObservedStore(path, options) : new MemoryStore(path, options);
  const trace = store instanceof ObservedStore ? store.trace : [];
  const scope = store.ensureScope(who), hosts: LinuxMemoryHybridHost[] = [];
  const event = (key: string, patch: Partial<Evidence> = {}): SourceRef => pointer(store.acceptEvent(scope, {
    source: 'synthetic-selected-extraction', eventKey: key, evidence: { ...evidence(), ...patch } }));
  const ref = event('selected');
  const closeStore = (): void => { if (!closed) { closed = true; store.close(); } };
  t.after(async () => { accessHook = undefined; for (const host of hosts) host.close(); await tick(); closeStore(); });
  return {
    store, scope, ref, event, closeStore, trace, rows: () => jobRows(store, path),
    counts: () => ({ accesses, writes }),
    wall: (next: number) => { wall = next; }, mono: (next: number) => { mono = next; },
    interruptAccess: (action: () => void) => { accessHook = action; },
    input: (sourceRef: SourceRef = ref, selectedEpoch: Epoch = scope) => ({ store, epoch: epoch(selectedEpoch), sourceRef: pointer(sourceRef) }),
    host: (options: HostOptions = {}) => {
      const posts: RequestInit[] = [], sends: string[] = [], phases: string[] = [];
      const memory = { available: 8, now: 1 };
      const host = createLinuxMemoryHybridHost({
        http: { endpoint: 'http://127.0.0.1:1/synthetic', model: 'synthetic/model', protocol: 'openai-chat-completions', responseProfile: 'vllm-0.31-final-v1' },
        profile: profile(), binding: binding(scope, ref), memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 100 },
        pollIntervalMs: 60_000, timeoutMs: 1000, ...options.config,
        validateCurrent: context => { phases.push(context.phase); return options.current ? options.current(context) : true; },
        validateBeforeSend: context => { sends.push(context.requestId); return options.send ? options.send(context) : true; },
      }, { platform: 'linux', clock: () => memory.now,
        readMeminfo: () => `MemTotal: 16 kB\nMemAvailable: ${memory.available} kB\n`,
        fetch: (url, init) => { posts.push(init!); return options.fetch ? options.fetch(url, init) : Promise.resolve(response()); } });
      hosts.push(host);
      return { host, posts, sends, phases, memory };
    },
  };
}
function nativeFixture(t: TestContext, path = ':memory:', options: NonNullable<ConstructorParameters<typeof MemoryStore>[1]> = {}) {
  return fixture(t, path, options, false);
}
function adapter(run: InferenceAdapter['proposeMemory']): InferenceAdapter {
  return { capabilities: { providerId: 'synthetic', modelVersion: 'synthetic', input: ['text'],
    structuredOutput: 'validated', cancellation: 'local_drop_only' }, proposeMemory: run };
}

test('the memory-job lease guard is read-only even with a live endogenous control cell', t => {
  let mutationCalls = 0, persistCalls = 0, writer: ((expected: string | null, next: string) => void) | undefined;
  const store = new MemoryStore(':memory:', { schemaVersion: 2, clock: { wall: () => 100_000, monotonic: () => 0 },
    persist: () => { persistCalls++; }, bindEndogenousWriter: value => { writer = value; },
    endogenousMutation: encoded => { mutationCalls++; return encoded + '.changed'; } });
  t.after(() => store.close());
  const scope = store.ensureScope(who), ref = pointer(store.acceptEvent(scope, { source: 'synthetic', eventKey: 'read-only', evidence: evidence() }));
  const job = store.beginJob(scope, [ref]), lease = store.claimLease(scope, job.id);
  assert(writer); writer(null, 'synthetic-control');
  const image = store.snapshot(), control = store.endogenousControl(), counts = { mutationCalls, persistCalls };
  for (let i = 0; i < 3; i++) {
    const current = store.validateMemoryJobLease(job, lease.token);
    assert.deepEqual(current, scope); assert(Object.isFrozen(current)); assert.notEqual(current, scope);
  }
  assert.throws(() => store.validateMemoryJobLease(job, 'wrong-token'));
  assert.deepEqual({ mutationCalls, persistCalls }, counts);
  assert.equal(store.endogenousControl(), control); assert.deepEqual(store.snapshot(), image);
});

test('the guard authenticates stored kind, epoch and refs rather than caller job declarations', t => {
  const f = fixture(t), other = f.event('other'), job = f.store.beginJob(f.scope, [f.ref]), lease = f.store.claimLease(f.scope, job.id);
  assert.throws(() => f.store.validateMemoryJobLease({ ...job, sourceRefs: [other] }, lease.token));
  assert.throws(() => f.store.validateMemoryJobLease({ ...job, epoch: { ...job.epoch, generation: job.epoch.generation + 1 } }, lease.token));
  assert.throws(() => f.store.validateMemoryJobLease({ ...job, id: 'absent-job' }, lease.token));
  const trainingScope = f.store.setLearningConsent(f.scope, true), training = f.store.beginJob(trainingScope, [f.ref], 'training');
  const trainingLease = f.store.claimLease(trainingScope, training.id);
  assert.throws(() => f.store.validateMemoryJobLease(training, trainingLease.token));
});

test('a fresh replacement lease does not authorize the old token or restore an expired owner', t => {
  const f = fixture(t), job = f.store.beginJob(f.scope, [f.ref]), first = f.store.claimLease(f.scope, job.id, 10);
  f.mono(10); assert.throws(() => f.store.validateMemoryJobLease(job, first.token));
  const second = f.store.claimLease(f.scope, job.id, 10);
  assert.notEqual(second.token, first.token);
  assert.throws(() => f.store.validateMemoryJobLease(job, first.token));
  assert.equal(f.store.validateMemoryJobLease(job, second.token).id, f.scope.id);
  assert.equal(f.store.abandonJob(job, first.token), false, 'old cleanup cannot abandon the replacement lease');
  assert.equal(f.store.abandonJob(job, second.token), true);
  assert.throws(() => f.store.validateMemoryJobLease(job, second.token));
});

test('the guard checks the complete source closure and exclusive ancestor expiry', t => {
  const f = fixture(t);
  const parent = publish(f.store, f.scope, [f.ref], { ...proposal, validTo: 100_010 });
  const child = publish(f.store, f.scope, [parent]);
  const job = f.store.beginJob(f.scope, [child]), lease = f.store.claimLease(f.scope, job.id);
  f.wall(100_009); assert.equal(f.store.validateMemoryJobLease(job, lease.token).id, f.scope.id);
  f.wall(100_010); assert.throws(() => f.store.validateMemoryJobLease(job, lease.token));
  f.wall(100_000); f.store.revoke(f.scope, f.ref);
  assert.throws(() => f.store.validateMemoryJobLease(job, lease.token));
});

test('pipeline gives one frozen real-job context before evidence, before propose and before publish', async t => {
  const f = fixture(t), job = f.store.beginJob(f.scope, [f.ref]);
  let first: MemoryJobCurrentnessContext | undefined, calls = 0;
  f.trace.length = 0;
  const result = await extractMemoryJob(f.store, job, adapter(async input => {
    f.trace.push('provider'); assert.deepEqual(input.selectedEvidence, [evidence()]); return proposal;
  }), new AbortController().signal, { validateCurrent: context => {
    assert(Object.isFrozen(context)); assert.equal(context.jobId, job.id);
    assert.deepEqual(Object.keys(context).sort(), ['assertCurrent', 'jobId']);
    if (first) assert.equal(context, first); else first = context;
    assert.deepEqual(context.assertCurrent(), f.scope);
    f.trace.push(`validate:${++calls}`); return true;
  } });
  assert.deepEqual(f.trace, ['validate:1', 'evidence', 'provider', 'validate:2', 'propose', 'validate:3', 'publish']);
  assert.equal(f.store.read(f.scope, { id: result.id, revision: 1 })?.statement, proposal.statement);
  assert.throws(() => first!.assertCurrent(), 'a completed operation is no longer a pending job capability');
});

test('the legacy pipeline without the new hook still accepts Scope-as-Epoch and receipt refs', async t => {
  const f = fixture(t), receipt = f.store.acceptEvent(f.scope, { source: 'synthetic', eventKey: 'legacy', evidence: evidence() });
  const result = await extractMemory(f.store, f.scope, [receipt], adapter(async () => proposal));
  assert.equal(result.currentStatus, 'active');
});

for (const deniedAt of [1, 2, 3])
test(`pipeline currentness denial at boundary ${deniedAt} prevents the next effect and abandons the original job`, async t => {
  const f = fixture(t), job = f.store.beginJob(f.scope, [f.ref]); let calls = 0, generated = 0;
  await rejects(() => extractMemoryJob(f.store, job, adapter(async () => { generated++; return proposal; }),
    new AbortController().signal, { validateCurrent: () => ++calls !== deniedAt }));
  assert.equal(calls, deniedAt); assert.equal(generated, deniedAt === 1 ? 0 : 1);
  assert.equal(f.trace.includes('propose'), deniedAt === 3); assert(!f.trace.includes('publish'));
  const row = jobRows(f.store).find(value => value.id === job.id)!;
  assert.equal(row.status, 'revoked'); assert.equal(row.result_id, null); assert.equal(row.draft, null);
});

test('a hook cannot authorize after replacing the pipeline lease with a currently valid different token', async t => {
  const f = fixture(t), job = f.store.beginJob(f.scope, [f.ref]); let generated = 0, replacement = '';
  await rejects(() => extractMemoryJob(f.store, job, adapter(async () => { generated++; return proposal; }),
    new AbortController().signal, { timeoutMs: 100, validateCurrent: context => {
      assert.equal(context.jobId, job.id); context.assertCurrent();
      f.mono(1100); replacement = f.store.claimLease(f.scope, job.id, 1000).token; return true;
    } }));
  assert.equal(generated, 0, 'post-hook validation must use the original token, not any current pending lease');
  assert.equal(f.store.validateMemoryJobLease(job, replacement).id, f.scope.id);
  f.store.abandonJob(job, replacement);
});

for (const invalid of ['truthy', 'throw', 'promise'] as const)
test(`pipeline rejects ${invalid} policy results before reading evidence`, async t => {
  const f = fixture(t), job = f.store.beginJob(f.scope, [f.ref]);
  await rejects(() => extractMemoryJob(f.store, job, adapter(async () => { assert.fail('must not generate'); }),
    new AbortController().signal, { validateCurrent: () => {
      if (invalid === 'throw') throw Error('synthetic policy failure');
      return invalid === 'truthy' ? 'true' : Promise.reject(Error('synthetic denied promise'));
    } }));
  assert(!f.trace.includes('evidence'));
  await tick(); // A native rejected policy Promise must have a rejection observer.
});

test('the post-hook guard rejects revocation even when the hook first checked and then returned true', async t => {
  const f = fixture(t), job = f.store.beginJob(f.scope, [f.ref]); let calls = 0;
  await rejects(() => extractMemoryJob(f.store, job, adapter(async () => proposal), new AbortController().signal,
    { validateCurrent: context => { context.assertCurrent(); if (++calls === 2) f.store.revoke(f.scope, f.ref); return true; } }));
  assert.equal(calls, 2); assert(!f.trace.includes('propose')); assert(!f.trace.includes('publish'));
});

test('a runtime-only artifact activation after inference invalidates the old pipeline context', async t => {
  const f = fixture(t), enabled = f.store.setLearningConsent(f.scope, true);
  const training = f.store.beginJob(enabled, [f.ref], 'training'), lease = f.store.claimLease(enabled, training.id);
  const artifact = f.store.registerArtifact(enabled, training.id, lease.token, { sha256: hash, implementation: 'synthetic metadata only' });
  const job = f.store.beginJob(enabled, [f.ref]); let saved: MemoryJobCurrentnessContext | undefined;
  await rejects(() => extractMemoryJob(f.store, job, adapter(async () => {
    f.store.activateArtifact(enabled, artifact.id); return proposal;
  }), new AbortController().signal, { validateCurrent: context => { saved = context; return true; } }));
  assert(!f.trace.includes('propose')); assert.throws(() => saved!.assertCurrent());
});

test('a real jobEvidence write invalidating live permission is caught before Host dispatch', async t => {
  let permissionEpoch = 0, writer: ((expected: string | null, next: string) => void) | undefined;
  let evidenceEntered = false;
  let f!: ReturnType<typeof fixture>;
  f = nativeFixture(t, ':memory:', { schemaVersion: 2, bindEndogenousWriter: value => { writer = value; },
    endogenousMutation: encoded => evidenceEntered ? encoded + '.changed' : encoded,
    onEndogenousInvalidated: () => { permissionEpoch++; } });
  assert(writer); writer(null, 'synthetic-control');
  const original = MemoryStore.prototype.jobEvidence;
  // One observation-only prototype hook, filtered to this real instance and restored
  // by TestContext. No instance properties/subclass or Store decision is replaced.
  t.mock.method(MemoryStore.prototype, 'jobEvidence', function(this: MemoryStore, ...args: Parameters<typeof original>) {
    if (this === f.store) evidenceEntered = true;
    return original.apply(this, args);
  });
  const h = f.host({ current: context => context.binding.permissionEpoch === permissionEpoch });
  await rejects(() => h.host.extractSelected(f.input()));
  assert(evidenceEntered); assert(permissionEpoch > 0);
  assert.equal(h.posts.length, 0); assert(!f.rows().some(row => row.result_id !== null));
});

test('selected extraction reaches a real Store receipt through the original vLLM final-only Host', async t => {
  const f = nativeFixture(t); f.event('unselected', { selectedText: 'UNSELECTED_SYNTHETIC_BODY' });
  const h = f.host(), result = await h.host.extractSelected(f.input());
  assert.equal(f.scope.learningAllowed, false, 'ordinary memory extraction does not borrow training consent');
  const rows = f.rows(), jobId = h.sends[0]!;
  assert.equal(h.posts.length, 1); assert.equal(rows.length, 1); assert.equal(rows[0]?.id, jobId);
  assert.deepEqual(h.sends, [jobId]); assert.equal(h.host.status(jobId)?.state, 'completed');
  assert.equal(h.host.status(jobId)?.transportSettled, true);
  const raw = JSON.parse(h.posts[0]!.body as string) as { messages: Array<{ role: string; content: string }> };
  const selected = JSON.parse(raw.messages.find(message => message.role === 'user')!.content);
  assert.deepEqual(selected, { selectedEvidence: [evidence()] });
  assert.doesNotMatch(JSON.stringify(raw), /UNSELECTED_SYNTHETIC_BODY|lease_token|permissionEpoch/);
  const record = f.store.read(f.scope, { id: result.id, revision: 1 });
  assert.equal(record?.statement, proposal.statement); assert.deepEqual(record?.sourceRefs, [f.ref]);
  assert.doesNotMatch(JSON.stringify(record), /SYNTHETIC_HIDDEN_REASONING_MUST_NOT_PERSIST/);
  const duplicate = await h.host.extractSelected(f.input());
  assert.deepEqual(duplicate, result); assert.equal(h.posts.length, 1); assert.equal(f.rows().length, 1);
});

test('a settled receipt survives actual disk Store reopen without a second HTTP request', async t => {
  const path = diskPath(), first = nativeFixture(t, path), h = first.host();
  const receipt = await h.host.extractSelected(first.input()), jobId = h.sends[0]!;
  assert.equal(first.rows()[0]?.id, jobId);
  assert.equal(h.host.status(jobId)?.transportSettled, true);
  h.host.close(); await tick(); first.closeStore();
  const reopened = nativeFixture(t, path), fresh = reopened.host({ fetch: async () => { assert.fail('persisted duplicate must not send'); } });
  assert.deepEqual(reopened.ref, first.ref);
  assert(reopened.scope.runtimeEpoch > first.scope.runtimeEpoch, 'schema-2 reopen supplies a new runtime authority');
  assert.deepEqual(await fresh.host.extractSelected(reopened.input()), receipt);
  assert.equal(fresh.posts.length, 0); assert.equal(reopened.rows().length, 1); assert.equal(reopened.rows()[0]?.id, jobId);
});

for (const afterSuccess of [false, true])
test(`the original permission hook precedes every Store access on ${afterSuccess ? 'receipt replay' : 'first extraction'}`, async t => {
  const f = nativeFixture(t); let allowed = true;
  const h = f.host({ current: () => allowed });
  if (afterSuccess) await h.host.extractSelected(f.input());
  allowed = false; const before = f.counts(), posts = h.posts.length;
  await rejects(() => h.host.extractSelected(f.input()));
  assert.deepEqual(f.counts(), before); assert.equal(h.posts.length, posts);
  allowed = true; await rejects(() => h.host.extractSelected(f.input()));
  assert.equal(h.posts.length, posts, 'an observed permission refusal cannot resurrect the stopped owner');
});

test('low-memory admission stops selected extraction before Store access and healthy readings cannot revive that owner', async t => {
  const f = nativeFixture(t), h = f.host();
  assert.equal(h.host.snapshot().state, 'ACTIVE');
  const before = f.counts();
  h.memory.available = 0;
  await rejects(() => h.host.extractSelected(f.input()));
  assert.deepEqual(f.counts(), before, 'low-memory rejection must precede all Store reads and writes');
  assert.equal(h.posts.length, 0);
  assert.equal(h.host.snapshot().state, 'TRIPPED'); assert.equal(h.host.snapshot().reason, 'LOW_MEMORY');
  assert.equal(h.host.snapshot().timerArmed, false);
  h.memory.available = 8;
  await rejects(() => h.host.extractSelected(f.input()));
  await tick();
  assert.deepEqual(f.counts(), before); assert.equal(h.posts.length, 0);
  assert.equal(h.host.snapshot().state, 'TRIPPED'); assert.equal(h.host.snapshot().reason, 'LOW_MEMORY');
  assert.equal(h.host.snapshot().fenceState, 'FENCED');
});

test('namespace and runtime declarations cannot borrow another live scope even when the external hook approves', async t => {
  const f = nativeFixture(t), base = binding(f.scope, f.ref);
  const cases: HybridBinding[] = [
    ...(['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const).map(key => ({ ...base, namespace: { ...base.namespace, [key]: 'different' } })),
    { ...base, runtimeEpoch: base.runtimeEpoch + 1 }, { ...base, generation: base.generation + 1 },
    { ...base, consentRevision: base.consentRevision + 1 },
  ];
  for (const bad of cases) {
    const h = f.host({ config: { binding: bad } }), image = f.store.snapshot();
    await rejects(() => h.host.extractSelected(f.input()));
    assert.equal(h.posts.length, 0); assert.deepEqual(f.store.snapshot(), image);
  }
});

test('the bound source is exactly one stored event, never a caller replacement, memory or multi-ref batch', async t => {
  const f = nativeFixture(t), other = f.event('other'), memory = publish(f.store, f.scope, [f.ref]);
  const one = f.host(); await rejects(() => one.host.extractSelected(f.input(other)));
  assert.equal(one.posts.length, 0);
  for (const refs of [[memory], [f.ref, other]]) {
    const h = f.host({ config: { binding: { ...binding(f.scope, f.ref), sourceRefs: refs } } });
    const image = f.store.snapshot();
    await rejects(() => h.host.extractSelected(f.input(refs[0]!)));
    assert.equal(h.posts.length, 0); assert.deepEqual(f.store.snapshot(), image);
  }
});

test('Host input getters and proxies are refused before policy, Store or HTTP effects', async t => {
  const f = nativeFixture(t); let touched = 0, policies = 0;
  const h = f.host({ current: () => { policies++; return true; } }), original = f.input();
  const inputs = [
    { ...original, get sourceRef() { touched++; return f.ref; } },
    new Proxy(original, { ownKeys() { touched++; throw Error('synthetic trap'); }, get() { touched++; throw Error('synthetic trap'); } }),
    { ...original, sourceRef: new Proxy<SourceRef>({ ...f.ref }, { ownKeys() { touched++; throw Error('synthetic trap'); } }) },
  ];
  const before = f.counts();
  for (const input of inputs) await rejects(() => h.host.extractSelected(input));
  assert.equal(touched, 0); assert.equal(policies, 0); assert.deepEqual(f.counts(), before); assert.equal(h.posts.length, 0);
});

for (const boundary of ['send', 'deliver'] as const)
test(`source revocation inside the ${boundary} hook cannot be hidden by returning true`, async t => {
  const f = nativeFixture(t); let changed = false;
  const revoke = () => { if (!changed) { changed = true; f.store.revoke(f.scope, f.ref); } return true; };
  const h = f.host({ send: () => boundary === 'send' ? revoke() : true,
    current: context => boundary === 'deliver' && context.phase === 'deliver' ? revoke() : true });
  await rejects(() => h.host.extractSelected(f.input()));
  assert(changed); assert.equal(h.posts.length, boundary === 'send' ? 0 : 1);
  assert(!f.rows().some(row => row.result_id !== null));
});

test('a duplicate extraction or raw propose cannot overwrite or clear the active extraction guard', async t => {
  const f = nativeFixture(t), pending = deferred<Response>(), h = f.host({ fetch: () => pending.promise });
  const first = h.host.extractSelected(f.input()), firstRejected = rejects(() => first);
  try {
    await tick(); assert.equal(h.posts.length, 1); const jobId = h.sends[0]!;
    assert.equal(f.rows()[0]?.id, jobId);
    await rejects(() => h.host.extractSelected(f.input()));
    await rejects(() => h.host.propose({ requestId: 'synthetic/foreign-request', selectedEvidence: [evidence()] }));
    assert.equal(h.host.status(jobId)?.state, 'in_flight', 'a separate rejected duplicate cannot cancel the original owner');
    f.store.revoke(f.scope, f.ref); pending.resolve(response()); await firstRejected;
    assert.equal(h.posts.length, 1); assert(!f.rows().some(row => row.result_id !== null));
    assert.equal(h.host.status(jobId)?.state, 'unknown_after_dispatch');
  } finally { pending.resolve(response()); await firstRejected; }
});

test('UNKNOWN retains the same physical slot through body cleanup and remains non-replayable after disk reopen', async t => {
  const path = diskPath(), f = nativeFixture(t, path), pending = deferred<Response>(), cleanup = deferred<void>();
  const abort = new AbortController(), h = f.host({ fetch: () => pending.promise });
  const first = h.host.extractSelected({ ...f.input(), signal: abort.signal }), firstRejected = rejects(() => first);
  try {
    await tick(); assert.equal(h.posts.length, 1); const jobId = h.sends[0]!;
    assert.equal(f.rows()[0]?.id, jobId);
    abort.abort(); await firstRejected;
    assert.equal(h.host.snapshot().state, 'ACTIVE', 'caller cancellation must not stop the Host lifetime');
    assert.equal(h.host.status(jobId)?.state, 'unknown_after_dispatch'); assert.equal(h.host.status(jobId)?.transportSettled, false);
    await rejects(() => h.host.extractSelected(f.input()));
    await rejects(() => h.host.propose({ requestId: 'synthetic/new-id', selectedEvidence: [evidence()] }));
    pending.resolve(new Response(new ReadableStream<Uint8Array>({ cancel: () => cleanup.promise }), { headers: { 'content-type': 'application/json' } }));
    await tick(); assert.equal(h.host.status(jobId)?.transportSettled, false); assert.equal(h.posts.length, 1);
    cleanup.resolve(); await tick(); await tick();
    assert.equal(h.host.status(jobId)?.transportSettled, true); assert.equal(h.host.status(jobId)?.state, 'unknown_after_dispatch');
    assert.equal(h.host.snapshot().state, 'ACTIVE');
    h.host.close(); await tick(); f.closeStore();
    const reopened = nativeFixture(t, path), next = reopened.host();
    await rejects(() => next.host.extractSelected(reopened.input()));
    assert.equal(next.posts.length, 0); assert(!reopened.rows().some(row => row.result_id !== null));
  } finally { pending.resolve(response()); cleanup.resolve(); await firstRejected; }
});

test('a durable pending selected job is not silently restarted by a fresh owner', async t => {
  const path = diskPath(), f = nativeFixture(t, path), pending = f.store.beginSelectedExtraction(f.scope, f.ref);
  assert('job' in pending); f.closeStore();
  const reopened = nativeFixture(t, path), h = reopened.host();
  await rejects(() => h.host.extractSelected(reopened.input()));
  assert.equal(h.posts.length, 0); assert.equal(reopened.rows()[0]?.status, 'pending');
});

for (const interruption of ['close', 'reenter'] as const)
test(`a ${interruption} swallowed by the send hook still fences the outer extraction`, async t => {
  const f = nativeFixture(t); let host!: LinuxMemoryHybridHost;
  const h = f.host({ send: () => {
    if (interruption === 'close') host.close();
    else { try { void host.extractSelected(f.input()).catch(() => undefined); } catch { /* swallowed on purpose */ } }
    return true;
  } }); host = h.host;
  await rejects(() => host.extractSelected(f.input()));
  assert.equal(h.posts.length, 0); assert(!f.rows().some(row => row.result_id !== null));
  await rejects(() => host.extractSelected(f.input()));
});

test('Store access callback close wins even when the Store operation itself returns successfully', async t => {
  const f = nativeFixture(t), h = f.host(), before = f.counts();
  f.interruptAccess(() => { h.host.close(); });
  await rejects(() => h.host.extractSelected(f.input()));
  assert.equal(h.posts.length, 0); assert.equal(f.counts().writes, before.writes, 'close after scope must prevent creating and abandoning a new job');
  assert.equal(f.rows().length, 0);
});

test('closing during the final receipt scope check prevents returning a previously published receipt', async t => {
  const f = nativeFixture(t); let closeAtReplay = false;
  const h = f.host({ current: context => {
    if (closeAtReplay && context.phase === 'replay') f.interruptAccess(() => h.host.close());
    return true;
  } });
  await h.host.extractSelected(f.input()); closeAtReplay = true;
  let rejected = false;
  try { await h.host.extractSelected(f.input()); } catch { rejected = true; }
  t.diagnostic(JSON.stringify({ receiptReturnedAfterClose: !rejected, hostState: h.host.snapshot().state }));
  assert(rejected, 'a receipt was delivered after its final Store callback closed the Host');
  assert.equal(h.host.snapshot().state, 'CLOSED'); assert.equal(h.posts.length, 1);
});

test('cancellation inside the initial Host permit cannot consume the selected event job', async t => {
  const f = nativeFixture(t), abort = new AbortController();
  const h = f.host({ current: () => { abort.abort(); return true; } }), before = f.counts();
  await rejects(() => h.host.extractSelected({ ...f.input(), signal: abort.signal }));
  assert.deepEqual(f.counts(), before); assert.equal(h.posts.length, 0); assert.equal(f.rows().length, 0);
});

for (const cancelAt of [2, 3])
test(`cancellation inside pipeline currentness boundary ${cancelAt} wins even if the hook returns true`, async t => {
  const f = fixture(t), job = f.store.beginJob(f.scope, [f.ref]), abort = new AbortController(); let calls = 0;
  let rejected = false;
  try { await extractMemoryJob(f.store, job, adapter(async () => proposal), abort.signal, {
    validateCurrent: () => { if (++calls === cancelAt) abort.abort(); return true; },
  }); } catch { rejected = true; }
  t.diagnostic(JSON.stringify({ cancelAt, rejected, published: f.rows()[0]?.result_id !== null }));
  assert(rejected, 'the currentness hook cancelled but the pipeline published anyway');
  assert.equal(calls, cancelAt); assert.equal(f.trace.includes('propose'), cancelAt === 3);
  assert(!f.trace.includes('publish')); assert.equal(f.rows()[0]?.result_id, null);
});

for (const boundary of [1, 2, 3])
test(`Host close inside post-hook Store assertion ${boundary} stops the next pipeline effect`, async t => {
  const f = nativeFixture(t); let dispatches = 0, deliveries = 0, hits = 0, writesAtStop = 0, accessesAtStop = 0;
  const h = f.host({ current: context => {
    const count = context.phase === 'dispatch' ? ++dispatches : context.phase === 'deliver' ? ++deliveries : 0;
    // Entry permit precedes guard 1; session delivery precedes guards 2 and 3.
    if ((boundary === 1 && context.phase === 'dispatch' && count === 2) ||
        (boundary > 1 && context.phase === 'deliver' && count === boundary)) {
      f.interruptAccess(() => f.interruptAccess(() => {
        // The first read is inside the Host guard. The next is the pipeline's
        // final authoritative Store assertion after that guard returned true.
        hits++; writesAtStop = f.counts().writes; accessesAtStop = f.counts().accesses; h.host.close();
      }));
    }
    return true;
  } });
  let rejected = false;
  try { await h.host.extractSelected(f.input()); } catch { rejected = true; }
  const postStopAccesses = f.counts().accesses - accessesAtStop;
  const rows = f.rows(), postStopWrites = f.counts().writes - writesAtStop;
  t.diagnostic(JSON.stringify({ boundary, hits, rejected, hostState: h.host.snapshot().state,
    published: rows.some(row => row.result_id !== null), postStopWrites, postStopAccesses, posts: h.posts.length }));
  assert.equal(hits, 1); assert.equal(h.host.snapshot().state, 'CLOSED');
  assert(rejected, 'a closed Host returned a newly published receipt');
  assert.equal(postStopAccesses, 1, 'only abandonment may access Store after close; no selected evidence read');
  assert.equal(postStopWrites, 1, 'only abandonment may commit after close; no evidence or draft transaction');
  assert.equal(rows.length, 1); assert.equal(rows[0]?.status, 'revoked');
  assert.equal(rows[0]?.draft, null); assert.equal(rows[0]?.result_id, null);
  assert.equal(h.posts.length, boundary === 1 ? 0 : 1);
});

for (const interruption of ['pressure', 'reentry'] as const)
test(`Host ${interruption} inside the final post-hook Store assertion prevents publication`, async t => {
  const f = nativeFixture(t); let deliveries = 0, interrupting = false, hits = 0;
  const h = f.host({ current: context => {
    if (interrupting && interruption === 'reentry') {
      try { h.host.status('synthetic/reentrant-observation'); } catch { /* intentionally swallowed */ }
    } else if (context.phase === 'deliver' && ++deliveries === 3) {
      f.interruptAccess(() => f.interruptAccess(() => {
        hits++; interrupting = true;
        if (interruption === 'pressure') h.memory.available = 0;
        try { void h.host.propose({ requestId: 'synthetic/interruption', selectedEvidence: [evidence()] }).catch(() => undefined); }
        catch { /* a refused nested operation must still fence the original pipeline */ }
        finally { interrupting = false; }
      }));
    }
    return true;
  } });
  let rejected = false;
  try { await h.host.extractSelected(f.input()); } catch { rejected = true; }
  const snapshot = h.host.snapshot(), rows = f.rows();
  t.diagnostic(JSON.stringify({ interruption, hits, rejected, hostState: snapshot.state,
    reason: snapshot.reason, published: rows.some(row => row.result_id !== null), posts: h.posts.length }));
  assert.equal(hits, 1); assert.equal(snapshot.state, 'TRIPPED');
  assert.equal(snapshot.reason, interruption === 'pressure' ? 'LOW_MEMORY' : 'REENTRY');
  assert(rejected, 'a permanently tripped Host returned a newly published receipt');
  assert.equal(rows[0]?.status, 'revoked'); assert.equal(rows[0]?.result_id, null); assert.equal(h.posts.length, 1);
});

test('Host close during selected job creation prevents a later lease claim', async t => {
  const f = nativeFixture(t), h = f.host(); let hits = 0, writesAtStop = 0;
  f.interruptAccess(() => f.interruptAccess(() => {
    hits++; writesAtStop = f.counts().writes; h.host.close();
  }));
  await rejects(() => h.host.extractSelected(f.input()));
  const rows = f.rows(), postStopWrites = f.counts().writes - writesAtStop;
  t.diagnostic(JSON.stringify({ hits, postStopWrites, hostState: h.host.snapshot().state, posts: h.posts.length }));
  assert.equal(hits, 1);
  // The Store operation already entered at the callback may commit. It is followed
  // only by abandonment, never a fresh lease claim after the Host has closed.
  assert.equal(postStopWrites, 2); assert.equal(rows.length, 1); assert.equal(rows[0]?.status, 'revoked');
  assert.equal(rows[0]?.result_id, null); assert.equal(h.posts.length, 0);
});

test('Host close cancellation retains UNKNOWN until ignored-abort body cleanup actually settles', async t => {
  const f = nativeFixture(t), pending = deferred<Response>(), cleanup = deferred<void>();
  const caller = new AbortController(), h = f.host({ fetch: () => pending.promise });
  const first = h.host.extractSelected({ ...f.input(), signal: caller.signal }), firstRejected = rejects(() => first);
  try {
    await tick(); assert.equal(h.posts.length, 1); const jobId = h.sends[0]!;
    h.host.close(); await firstRejected;
    assert.equal(caller.signal.aborted, false, 'Host cancellation must not mutate the caller controller');
    assert.equal(h.host.snapshot().state, 'CLOSED');
    assert.equal(h.host.status(jobId)?.state, 'unknown_after_dispatch');
    assert.equal(h.host.status(jobId)?.transportSettled, false);
    await rejects(() => h.host.extractSelected(f.input()));
    await rejects(() => h.host.propose({ requestId: 'synthetic/after-close', selectedEvidence: [evidence()] }));
    pending.resolve(new Response(new ReadableStream<Uint8Array>({ cancel: () => cleanup.promise }),
      { headers: { 'content-type': 'application/json' } }));
    await tick(); assert.equal(h.host.status(jobId)?.transportSettled, false);
    cleanup.resolve(); await tick(); await tick();
    assert.equal(h.host.status(jobId)?.transportSettled, true);
    assert.equal(h.host.status(jobId)?.state, 'unknown_after_dispatch');
    assert.equal(h.posts.length, 1); assert(!f.rows().some(row => row.result_id !== null));
  } finally { pending.resolve(response()); cleanup.resolve(); await firstRejected; }
});

test('Host close during publication denies delivery without pretending to roll back its committed receipt', async t => {
  const f = nativeFixture(t); let deliveries = 0, hits = 0;
  const h = f.host({ current: context => {
    if (context.phase === 'deliver' && ++deliveries === 3) {
      f.interruptAccess(() => f.interruptAccess(() => f.interruptAccess(() => {
        // Both final assertions have returned; this callback belongs to publish itself.
        hits++; h.host.close();
      })));
    }
    return true;
  } });
  let rejected = false;
  try { await h.host.extractSelected(f.input()); } catch { rejected = true; }
  const rows = f.rows();
  t.diagnostic(JSON.stringify({ hits, rejected, hostState: h.host.snapshot().state,
    committed: rows[0]?.result_id !== null, posts: h.posts.length }));
  assert.equal(hits, 1); assert.equal(h.host.snapshot().state, 'CLOSED');
  assert.equal(rows[0]?.status, 'published'); assert.equal(typeof rows[0]?.result_id, 'string');
  assert(rejected, 'a committed receipt was delivered after its publication callback closed the Host');
  await tick(); assert.equal(h.host.status(h.sends[0]!)?.transportSettled, true);
  const fresh = f.host(), receipt = await fresh.host.extractSelected(f.input());
  assert.equal(receipt.id, rows[0]?.result_id); assert.equal(fresh.posts.length, 0); assert.equal(h.posts.length, 1);
});
