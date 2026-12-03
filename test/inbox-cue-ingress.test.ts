import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createInboxCueIngress, decodeInboxCue } from '../src/inbox-cue-ingress.ts';
import type { InboxCue, InboxCueBinding, InboxCueLimits, InboxCuePolicySelection } from '../src/inbox-cue-ingress.ts';
import type { CuePolicy } from '../src/self-model-contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { CoreError } from '../src/validation.ts';

const code = (expected: string) => (error: unknown) => error instanceof CoreError && error.code === expected;
const cue = (messageId = 'm1', sender: string | null = 'synthetic-contact', at = 0): InboxCue =>
  ({ kind: 'inbox_cue', channelId: 'synthetic-inbox', sender, messageId, at });
const policy = (mode: CuePolicy['mode'] = 'cue_only', contact: string | null = null): CuePolicy =>
  ({ channelId: 'synthetic-inbox', contact, mode, setBy: 'self', ref: { id: 'synthetic-policy-source', revision: 1 }, setAt: 0 });
const limits: InboxCueLimits = { maxQueued: 4, maxSeen: 8, maxQueueBytes: 4096, maxSeenBytes: 8192 };
function fixture(t: TestContext, selectedLimits: InboxCueLimits = limits) {
  const store = new MemoryStore(':memory:'); t.after(() => store.close());
  const scope = store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic-self', personaId: 'synthetic', relationshipId: 'synthetic' });
  const original: InboxCueBinding = { run: store.beginRun(scope), channelId: 'synthetic-inbox', routeLease: 'synthetic-route-lease' };
  let current: InboxCuePolicySelection = { policy: [policy()], policyRevision: 1 }, routeLive = true, policySourceLive = true;
  let override: ((binding: InboxCueBinding) => unknown) | undefined, reads = 0;
  function authority(binding: InboxCueBinding): unknown {
    reads++;
    if (override) return override(binding);
    try { store.validateRun(binding.run); }
    catch { return { kind: 'denied', reason: 'SCOPE_REVOKED' }; }
    if (!routeLive) return { kind: 'denied', reason: 'ROUTE_REVOKED' };
    // This synthetic Host registry is the policy authority; setBy/ref fields alone grant nothing.
    if (!policySourceLive) return { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' };
    return { kind: 'current', binding: original, policy: current.policy, policyRevision: current.policyRevision };
  }
  const pair = createInboxCueIngress({ binding: original, limits: selectedLimits, readCurrentCueAuthority: authority });
  return { ...pair, store, scope, original,
    resume: () => pair.owner.resume(current),
    current: () => current,
    setPolicy: (value: readonly CuePolicy[], revision: number) => { current = { policy: value, policyRevision: revision }; },
    override: (fn?: (binding: InboxCueBinding) => unknown) => { override = fn; },
    route: (live: boolean) => { routeLive = live; }, source: (live: boolean) => { policySourceLive = live; }, reads: () => reads,
  };
}

test('closed decoder -> current self policy -> bounded queue -> one local consumer, metadata only', t => {
  const f = fixture(t), pub = f.resume(), input = cue();
  assert.equal(pub.receive(input), 'QUEUED');
  assert.equal(f.reads(), 2);
  const delivered = f.consumer.take();
  assert.deepEqual(delivered, input); assert.notEqual(delivered, input); assert.ok(Object.isFrozen(delivered));
  assert.deepEqual(Object.keys(delivered!), ['kind', 'channelId', 'sender', 'messageId', 'at']);
  assert.equal(f.consumer.take(), null); assert.equal(f.reads(), 4);
  assert.equal(f.owner.snapshot().seen, 1); assert.equal(f.owner.snapshot().queueBytes, 0);
  assert.ok(Object.isFrozen(f.owner)); assert.ok(Object.isFrozen(f.consumer)); assert.ok(Object.isFrozen(pub));
  // No body resolver, E3/DSH, model, learning or Workspace dependency is supplied to this ingress.
  // This is a local handoff, not a platform ACK/read receipt or a completed platform integration.
});

test('consumer validateCurrent rechecks authority without consuming and preserves permanent closure', t => {
  const f = fixture(t);
  assert.throws(() => f.consumer.validateCurrent(), code('INBOX_CUE_PAUSED'));
  const pub = f.resume(); pub.receive(cue('m1')); pub.receive(cue('m2'));
  const before = f.owner.snapshot(), reads = f.reads();
  assert.equal(f.consumer.validateCurrent(), undefined); f.consumer.validateCurrent();
  assert.equal(f.reads(), reads + 2); assert.deepEqual(f.owner.snapshot(), before);
  assert.deepEqual(f.consumer.take(), cue('m1'));
  f.consumer.validateCurrent(); assert.deepEqual(f.consumer.take(), cue('m2'));
  f.route(false);
  assert.throws(() => f.consumer.validateCurrent(), code('INBOX_CUE_AUTHORITY_DENIED'));
  assert.equal(f.owner.snapshot().state, 'CLOSED'); f.route(true);
  assert.throws(() => f.consumer.validateCurrent(), code('INBOX_CUE_CLOSED'));
  assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
});

test('extra content, symbols, accessors, proxies, nonplain values and bad UTF8/time never enter or leak', t => {
  const f = fixture(t), pub = f.resume(), sentinel = 'SYNTHETIC_UNPULLED_BODY_SENTINEL';
  let getterCalls = 0, proxyCalls = 0;
  const accessor = { ...cue() };
  Object.defineProperty(accessor, 'sender', { enumerable: true, get: () => { getterCalls++; return sentinel; } });
  const proxy = new Proxy(cue(), { get: () => { proxyCalls++; throw new Error(sentinel); }, ownKeys: () => { proxyCalls++; return []; } });
  const revoked = Proxy.revocable(cue(), {}); revoked.revoke();
  const invalid: unknown[] = [null, [], true, new Date(), Object.create(cue()), proxy, revoked.proxy, accessor,
    ...['text', 'preview', 'attachment', 'authClaims', 'toJSON'].map(key => ({ ...cue(), [key]: sentinel })),
    { ...cue(), [Symbol('extra')]: sentinel }, { ...cue(), kind: 'pulled_message' },
    ...['', ' ', '\0', '\ud800', '界'.repeat(43)].map(messageId => ({ ...cue(), messageId })),
    ...[-1, 0.1, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1, '1'].map(at => ({ ...cue(), at })),
    { ...cue(), sender: {} }, { ...cue(), channelId: 'x'.repeat(129) }];
  for (const value of invalid) {
    assert.throws(() => pub.receive(value), error => {
      assert.ok(error instanceof CoreError); assert.equal(error.code, 'INBOX_CUE_INVALID');
      assert.ok(!String(error).includes(sentinel)); return true;
    });
  }
  assert.equal(getterCalls, 0); assert.equal(proxyCalls, 0);
  assert.equal(f.owner.snapshot().queued, 0); assert.equal(f.owner.snapshot().seen, 0);
  assert.ok(!JSON.stringify(f.owner.snapshot()).includes(sentinel));
  assert.equal(decodeInboxCue({ ...cue('界'.repeat(42), null, Number.MAX_SAFE_INTEGER) }).at, Number.MAX_SAFE_INTEGER);
  const nullProto = Object.assign(Object.create(null), cue('x'.repeat(128)));
  assert.equal(decodeInboxCue(nullProto).messageId.length, 128);
});

test('channel missing/off and contact off suppress; contact on never overrides channel off', t => {
  const cases: { settings: CuePolicy[]; sender?: string | null; status: string }[] = [
    { settings: [], status: 'SUPPRESSED' },
    { settings: [policy('cue_only', 'synthetic-contact')], status: 'SUPPRESSED' },
    { settings: [policy('off')], status: 'SUPPRESSED' },
    { settings: [policy('off'), policy('cue_only', 'synthetic-contact')], status: 'SUPPRESSED' },
    { settings: [policy(), policy('off', 'synthetic-contact')], status: 'SUPPRESSED' },
    { settings: [policy(), policy('off', 'someone-else')], status: 'QUEUED' },
    { settings: [policy()], sender: null, status: 'QUEUED' },
  ];
  for (const c of cases) {
    const f = fixture(t); f.setPolicy(c.settings, 1); const pub = f.resume();
    assert.equal(pub.receive(cue('m1', c.sender === undefined ? 'synthetic-contact' : c.sender)), c.status);
    assert.equal(f.owner.snapshot().seen, 1);
    assert.equal(f.consumer.take() === null, c.status === 'SUPPRESSED');
  }
});

test('policies, bindings and limits are closed parsed and frozen snapshots, not declarations-as-permission', t => {
  const f = fixture(t), p = policy(), settings = [p]; f.setPolicy(settings, 1);
  const pub = f.resume(); p.mode = 'off';
  assert.throws(() => pub.receive(cue()), code('INBOX_CUE_POLICY_REVISION'));
  assert.equal(f.owner.snapshot().state, 'PAUSED');
  const revoked = Proxy.revocable([policy()], {}); revoked.revoke();
  const invalid: unknown[] = [revoked.proxy,
    [policy(), policy()], [{ ...policy(), text: 'SYNTHETIC_BODY' }], [{ ...policy(), setBy: 'caregiver' }],
    [{ ...policy(), channelId: 'another' }], [{ ...policy(), mode: 'content' }],
    [{ ...policy(), ref: { id: 'x', revision: 0 } }], [{ ...policy(), setAt: -1 }],
    new Proxy([policy()], {}), Array(1), Array.from({ length: 65 }, (_, i) => policy('off', `c${i}`)),
  ];
  for (const value of invalid) {
    assert.throws(() => f.owner.resume({ policy: value as CuePolicy[], policyRevision: 2 }), code('INBOX_CUE_INVALID'));
    assert.equal(f.owner.snapshot().state, 'PAUSED');
  }
  let invoked = 0; const accessorPolicy = { ...policy() };
  Object.defineProperty(accessorPolicy, 'ref', { enumerable: true, get: () => { invoked++; throw Error('SYNTHETIC'); } });
  assert.throws(() => f.owner.resume({ policy: [accessorPolicy], policyRevision: 2 }), code('INBOX_CUE_INVALID'));
  assert.equal(invoked, 0);
  for (const revision of [0, -1, 0.5, Infinity, Number.MAX_SAFE_INTEGER + 1])
    assert.throws(() => f.owner.resume({ policy: [], policyRevision: revision }), code('INBOX_CUE_INVALID'));
  for (const key of Object.keys(limits)) {
    assert.throws(() => createInboxCueIngress({ binding: f.original, limits: { ...limits, [key]: 0 }, readCurrentCueAuthority: () => true }), code('INBOX_CUE_INVALID'));
  }
  assert.throws(() => createInboxCueIngress({ binding: { ...f.original, extra: 'body' } as InboxCueBinding,
    limits, readCurrentCueAuthority: () => true }), code('INBOX_CUE_INVALID'));
});

test('constructor and resume copy configuration; later caller mutation cannot change binding, limits, callback or selected policy', t => {
  const f = fixture(t), original = { channelId: f.original.channelId, routeLease: f.original.routeLease, run: { ...f.original.run } };
  const authoritative = structuredClone(original);
  const settings = [policy()], authoritativePolicy = structuredClone(settings), configured = { ...limits, maxQueued: 1 };
  const options = { binding: original, limits: configured, readCurrentCueAuthority: (b: InboxCueBinding): unknown => {
    assert.deepEqual(b, authoritative); assert.ok(Object.isFrozen(b)); assert.ok(Object.isFrozen(b.run));
    return { kind: 'current', binding: authoritative, policy: authoritativePolicy, policyRevision: 1 };
  } };
  const pair = createInboxCueIngress(options);
  original.channelId = 'mutated'; original.run.id = 'mutated-scope'; original.routeLease = 'mutated-lease';
  configured.maxQueued = 99; options.readCurrentCueAuthority = () => true;
  const pub = pair.owner.resume({ policy: settings, policyRevision: 1 });
  settings[0]!.mode = 'off'; settings[0]!.ref.id = 'mutated'; settings.push(policy('off', 'synthetic-contact'));
  assert.equal(pub.receive(cue()), 'QUEUED');
  assert.throws(() => pub.receive(cue('m2')), code('INBOX_CUE_CAPACITY'));
  assert.deepEqual(pair.consumer.take(), cue());
});

test('malformed authority records never authenticate or expose attached content', t => {
  const f = fixture(t), sentinel = 'SYNTHETIC_AUTHORITY_BODY'; let getterCalls = 0;
  const good = { kind: 'current', binding: f.original, ...f.current() };
  const accessor = { ...good }; Object.defineProperty(accessor, 'policy', { enumerable: true, get: () => { getterCalls++; throw Error(sentinel); } });
  const revoked = Proxy.revocable(good, {}); revoked.revoke();
  for (const value of [
    { ...good, preview: sentinel }, { ...good, policy: [{ ...policy(), text: sentinel }] },
    { ...good, binding: { ...f.original, grant: sentinel } },
    { ...good, policyRevision: Infinity }, { kind: 'denied', reason: sentinel }, accessor,
    new Proxy(good, {}), revoked.proxy,
  ]) {
    f.override(); const pub = f.resume(); f.override(() => value);
    assert.throws(() => pub.receive(cue()), error => {
      assert.ok(error instanceof CoreError); assert.equal(error.code, 'INBOX_CUE_AUTHORITY_UNAVAILABLE');
      assert.ok(!String(error).includes(sentinel)); return true;
    });
    assert.equal(f.owner.snapshot().state, 'PAUSED'); assert.equal(f.owner.snapshot().seen, 0);
  }
  assert.equal(getterCalls, 0);
});

test('duplicate key excludes sender, conflicts cannot overwrite, consume/pause/resume/off-on retain seen', t => {
  const f = fixture(t); let pub = f.resume(); const first = cue();
  assert.equal(pub.receive(first), 'QUEUED'); const full = f.owner.snapshot();
  assert.equal(pub.receive(first), 'DUPLICATE'); assert.deepEqual(f.owner.snapshot(), full);
  for (const changed of [cue('m1', 'other'), cue('m1', null), cue('m1', first.sender, 1)])
    assert.throws(() => pub.receive(changed), code('INBOX_CUE_CONFLICT'));
  assert.deepEqual(f.consumer.take(), first); assert.equal(pub.receive(first), 'DUPLICATE');
  assert.equal(pub.receive(cue('m2')), 'QUEUED'); const old = pub; f.owner.pause();
  assert.equal(f.owner.snapshot().queued, 0); assert.equal(f.owner.snapshot().seen, 2);
  pub = f.resume(); assert.throws(() => old.receive(cue('new-nonce')), code('INBOX_CUE_STALE_PUBLISHER'));
  assert.equal(pub.receive(cue('m2')), 'DUPLICATE');
  const old2 = pub; f.setPolicy([policy('off')], 2); pub = f.resume();
  assert.throws(() => old2.receive(cue('newer-nonce')), code('INBOX_CUE_STALE_PUBLISHER'));
  assert.equal(pub.receive(cue('m3')), 'SUPPRESSED');
  f.setPolicy([policy()], 3); pub = f.resume(); assert.equal(pub.receive(cue('m3')), 'DUPLICATE');
  assert.equal(f.consumer.take(), null); assert.equal(f.owner.snapshot().seen, 3);
  f.setPolicy([policy()], 1); assert.throws(() => f.resume(), code('INBOX_CUE_POLICY_REVISION'));
  assert.equal(f.owner.snapshot().state, 'PAUSED');
});

test('authority policy change pauses and advances revision high water; same revision cannot mutate', t => {
  const f = fixture(t), pub = f.resume(); pub.receive(cue());
  f.setPolicy([policy('off')], 2);
  assert.throws(() => f.consumer.take(), code('INBOX_CUE_POLICY_CHANGED'));
  assert.equal(f.owner.snapshot().policyRevision, 2); assert.equal(f.owner.snapshot().queued, 0);
  f.setPolicy([policy()], 1); assert.throws(() => f.resume(), code('INBOX_CUE_POLICY_REVISION'));
  f.setPolicy([policy()], 2); assert.throws(() => f.resume(), code('INBOX_CUE_POLICY_REVISION'));
  f.setPolicy([policy('off')], 2); assert.equal(f.resume().receive(cue()), 'DUPLICATE');
  f.setPolicy([policy(), policy('off', 'other')], 3); f.resume();
  f.setPolicy([policy('off', 'other'), policy()], 3); assert.equal(f.resume().receive(cue('m2')), 'QUEUED');
});

test('queue/seen item and canonical UTF8 byte capacities reject atomically without eviction', t => {
  const encoded = JSON.stringify(cue()), bytes = Buffer.byteLength(encoded);
  const sized = fixture(t), key = JSON.stringify([sized.original.run.id, sized.original.channelId, 'm1']);
  const seenCost = Buffer.byteLength(key) + bytes;
  for (const selected of [
    { ...limits, maxQueued: 1 }, { ...limits, maxSeen: 1 },
    { ...limits, maxQueueBytes: bytes }, { ...limits, maxSeenBytes: seenCost },
  ]) {
    const f = fixture(t, selected), pub = f.resume(); assert.equal(pub.receive(cue()), 'QUEUED');
    const before = f.owner.snapshot(); assert.throws(() => pub.receive(cue('m2')), code('INBOX_CUE_CAPACITY'));
    assert.deepEqual(f.owner.snapshot(), before); assert.equal(pub.receive(cue()), 'DUPLICATE');
    assert.deepEqual(f.owner.snapshot(), before); assert.deepEqual(f.consumer.take(), cue());
    if (selected.maxSeen === 1 || selected.maxSeenBytes === seenCost)
      assert.throws(() => pub.receive(cue('m2')), code('INBOX_CUE_CAPACITY'));
    else assert.equal(pub.receive(cue('m2')), 'QUEUED');
  }
  for (const selected of [{ ...limits, maxQueueBytes: bytes - 1 }, { ...limits, maxSeenBytes: seenCost - 1 }]) {
    const f = fixture(t, selected), pub = f.resume(), before = f.owner.snapshot();
    assert.throws(() => pub.receive(cue()), code('INBOX_CUE_CAPACITY')); assert.deepEqual(f.owner.snapshot(), before);
  }
  const muted = fixture(t, { ...limits, maxSeen: 1, maxQueueBytes: 1 }); muted.setPolicy([], 1);
  const mutedPub = muted.resume(); assert.equal(mutedPub.receive(cue()), 'SUPPRESSED');
  assert.throws(() => mutedPub.receive(cue('m2')), code('INBOX_CUE_CAPACITY'));
  assert.equal(muted.owner.snapshot().queued, 0); assert.equal(muted.owner.snapshot().seen, 1);
});

test('truthy/async/throwing authority is refused and ordinary rejected promises/thenables are observed', async t => {
  for (const operation of ['resume', 'receive', 'take'] as const) {
    for (const bad of [() => true, () => ({ kind: 'current' }), () => Promise.resolve(true),
      () => Promise.reject(Error('SYNTHETIC_AUTHORITY_SENTINEL')),
      () => ({ then(_resolve: unknown, reject: (reason: unknown) => void) { reject(Error('SYNTHETIC'));
        return Promise.reject(Error('SYNTHETIC_RETURNED')); } }),
      () => { throw Error('SYNTHETIC_AUTHORITY_SENTINEL'); }]) {
      const f = fixture(t), pub = f.resume(); pub.receive(cue()); f.override(bad);
      assert.throws(() => operation === 'resume' ? f.resume() : operation === 'receive' ? pub.receive(cue('m2')) : f.consumer.take(),
        code('INBOX_CUE_AUTHORITY_UNAVAILABLE'));
      assert.equal(f.owner.snapshot().state, 'PAUSED'); assert.equal(f.owner.snapshot().queued, 0);
      assert.equal(f.owner.snapshot().seen, 1);
      f.override(); const resumed = f.resume(); assert.equal(resumed.receive(cue()), 'DUPLICATE');
    }
  }
  await new Promise<void>(resolve => setImmediate(resolve));
});

test('Host route revocation and actual MemoryStore purge/consent/runtime invalidation permanently close original owner', t => {
  for (const revoke of ['route', 'purge', 'consent', 'runtime'] as const) {
    const f = fixture(t), source = f.store.acceptEvent(f.scope, { source: 'synthetic', eventKey: 'synthetic-source', evidence: {
      speakerId: f.scope.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC FIXTURE SOURCE', occurredAt: null,
    } });
    const pub = f.resume(); pub.receive(cue());
    if (revoke === 'route') f.route(false);
    else if (revoke === 'purge') f.store.purge(f.scope);
    else if (revoke === 'consent') f.store.setLearningConsent(f.scope, true);
    else f.store.revoke(f.scope, source);
    assert.throws(() => f.consumer.take(), code('INBOX_CUE_AUTHORITY_DENIED'));
    assert.equal(f.owner.snapshot().state, 'CLOSED'); assert.equal(f.owner.snapshot().queued, 0);
    f.route(true); f.override(() => ({ kind: 'current', binding: f.original, ...f.current() }));
    assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
    assert.throws(() => pub.receive(cue('nonce')), code('INBOX_CUE_CLOSED'));
    f.owner.pause(); assert.equal(f.owner.snapshot().state, 'CLOSED');
  }
});

test('new binding cannot silently replace scope, run or route; unavailable policy only pauses', t => {
  for (const change of [
    (b: InboxCueBinding) => ({ ...b, routeLease: 'new-route' }),
    (b: InboxCueBinding) => ({ ...b, channelId: 'new-channel' }),
    (b: InboxCueBinding) => ({ ...b, run: { ...b.run, id: 'new-scope' } }),
    (b: InboxCueBinding) => ({ ...b, run: { ...b.run, runtimeEpoch: b.run.runtimeEpoch + 1 } }),
  ]) {
    const f = fixture(t), pub = f.resume(); pub.receive(cue());
    f.override(b => ({ kind: 'current', binding: change(b), ...f.current() }));
    assert.throws(() => f.consumer.take(), code('INBOX_CUE_BINDING_REVOKED'));
    assert.equal(f.owner.snapshot().state, 'CLOSED');
  }
  const f = fixture(t), pub = f.resume(); pub.receive(cue()); f.source(false);
  assert.throws(() => f.consumer.take(), code('INBOX_CUE_AUTHORITY_DENIED'));
  assert.equal(f.owner.snapshot().state, 'PAUSED'); f.source(true);
  assert.equal(f.resume().receive(cue()), 'DUPLICATE');
});

test('Host callback reentry/pause/close cannot partly enqueue, consume or resurrect a publisher', t => {
  for (const operation of ['resume', 'receive', 'take'] as const) {
    for (const intrusion of ['resume', 'receive', 'take', 'pause', 'close'] as const) {
      const f = fixture(t), pub = f.resume(); pub.receive(cue());
      f.override(b => {
        try {
          if (intrusion === 'resume') f.resume();
          else if (intrusion === 'receive') pub.receive(cue('nested'));
          else if (intrusion === 'take') f.consumer.take();
          else if (intrusion === 'pause') f.owner.pause();
          else f.owner.close();
        } catch { /* Even a Host swallowing the nested refusal cannot restore the epoch. */ }
        return { kind: 'current', binding: b, ...f.current() };
      });
      assert.throws(() => operation === 'resume' ? f.resume() : operation === 'receive' ? pub.receive(cue('m2')) : f.consumer.take(),
        code('INBOX_CUE_AUTHORITY_CHANGED'));
      assert.equal(f.owner.snapshot().state, intrusion === 'close' ? 'CLOSED' : 'PAUSED');
      assert.equal(f.owner.snapshot().queued, 0); assert.equal(f.owner.snapshot().seen, 1);
      f.override();
      if (intrusion === 'close') assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
      else {
        const resumed = f.resume(); assert.equal(resumed.receive(cue()), 'DUPLICATE');
        assert.equal(resumed.receive(cue('m2')), 'QUEUED'); assert.equal(resumed.receive(cue('nested')), 'QUEUED');
        assert.throws(() => pub.receive(cue('nonce')), code('INBOX_CUE_STALE_PUBLISHER'));
      }
    }
  }
});

test('closing Host callback followed by rejected Promise still installs rejection observer', async t => {
  const f = fixture(t), pub = f.resume(); pub.receive(cue());
  f.override(() => { f.owner.close(); return Promise.reject(Error('SYNTHETIC_CLOSED_REJECTION')); });
  assert.throws(() => f.consumer.take(), code('INBOX_CUE_AUTHORITY_UNAVAILABLE'));
  assert.equal(f.owner.snapshot().state, 'CLOSED'); assert.equal(f.owner.snapshot().queued, 0);
  await new Promise<void>(resolve => setImmediate(resolve));
});

for (const reason of ['SCOPE_REVOKED', 'ROUTE_REVOKED'] as const) {
  test(`review P2: permanent authority ${reason} survives swallowed callback reentry`, t => {
    const f = fixture(t), pub = f.resume(); pub.receive(cue());
    f.override(() => {
      try { f.owner.pause(); } catch { /* The Host swallows the nested refusal. */ }
      return { kind: 'denied', reason };
    });
    assert.throws(() => f.consumer.take());
    assert.equal(f.owner.snapshot().state, 'CLOSED');
    assert.equal(f.owner.snapshot().queued, 0); assert.equal(f.owner.snapshot().seen, 1);
    f.override();
    assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
    assert.throws(() => pub.receive(cue('new-id')), code('INBOX_CUE_CLOSED'));
  });
}

test('review P2: binding substitution survives swallowed callback reentry', t => {
  const f = fixture(t), pub = f.resume(); pub.receive(cue());
  f.override(b => {
    try { f.owner.pause(); } catch { /* The permanent binding fact must not be lost. */ }
    return { kind: 'current', binding: { ...b, routeLease: 'new-route-lease' }, ...f.current() };
  });
  assert.throws(() => f.consumer.take());
  assert.equal(f.owner.snapshot().state, 'CLOSED');
  assert.equal(f.owner.snapshot().queued, 0); assert.equal(f.owner.snapshot().seen, 1);
  f.override(); assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
  assert.throws(() => pub.receive(cue('new-id')), code('INBOX_CUE_CLOSED'));
});

test('review P2: complete new-channel authority closes before parsing policy against the original channel', t => {
  const f = fixture(t), pub = f.resume(); pub.receive(cue());
  f.override(b => ({ kind: 'current', binding: { ...b, channelId: 'new-channel' },
    policy: [{ ...policy(), channelId: 'new-channel' }], policyRevision: 2 }));
  assert.throws(() => f.consumer.take());
  assert.equal(f.owner.snapshot().state, 'CLOSED');
  assert.equal(f.owner.snapshot().queued, 0); assert.equal(f.owner.snapshot().seen, 1);
  f.override(); assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
  assert.throws(() => pub.receive(cue('new-id')), code('INBOX_CUE_CLOSED'));
});
