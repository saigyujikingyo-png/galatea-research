import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createInboxCueWorkspace } from '../src/inbox-cue-workspace.ts';
import type { InboxCue, InboxCueBinding, InboxCuePolicySelection } from '../src/inbox-cue-ingress.ts';
import type { CuePolicy } from '../src/self-model-contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { CoreError } from '../src/validation.ts';

const code = (expected: string) => (error: unknown) => error instanceof CoreError && error.code === expected;
const cue = (messageId: string): InboxCue =>
  ({ kind: 'inbox_cue', channelId: 'synthetic-inbox', messageId, sender: 'synthetic-contact', at: 0 });
const policy = (mode: CuePolicy['mode'] = 'cue_only'): CuePolicy =>
  ({ channelId: 'synthetic-inbox', contact: null, mode, setBy: 'self', ref: { id: 'synthetic-policy', revision: 1 }, setAt: 0 });
function fixture(t: TestContext) {
  const store = new MemoryStore(':memory:'); t.after(() => store.close());
  const scope = store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic-self', personaId: 'synthetic', relationshipId: 'synthetic' });
  const binding: InboxCueBinding = { run: store.beginRun(scope), channelId: 'synthetic-inbox', routeLease: 'synthetic-route' };
  let selected: InboxCuePolicySelection = { policy: [policy()], policyRevision: 1 };
  let routeLive = true, policySourceLive = true, reads = 0;
  let override: ((binding: InboxCueBinding) => unknown) | undefined;
  const workspace = createInboxCueWorkspace({ binding,
    limits: { maxQueued: 4, maxSeen: 16, maxQueueBytes: 4096, maxSeenBytes: 8192 },
    readCurrentCueAuthority: bound => {
      reads++;
      if (override) return override(bound);
      try { store.validateRun(bound.run); }
      catch { return { kind: 'denied', reason: 'SCOPE_REVOKED' }; }
      if (!routeLive) return { kind: 'denied', reason: 'ROUTE_REVOKED' };
      if (!policySourceLive) return { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' };
      return { kind: 'current', binding, ...selected };
    },
  });
  return { workspace, store, scope, binding,
    resume: () => workspace.resume(selected), current: () => selected, reads: () => reads,
    override: (fn?: (binding: InboxCueBinding) => unknown) => { override = fn; },
    setPolicy: (mode: CuePolicy['mode'], revision: number) => { selected = { policy: [policy(mode)], policyRevision: revision }; },
    route: (live: boolean) => { routeLive = live; }, source: (live: boolean) => { policySourceLive = live; },
  };
}

test('metadata ingress projects one cue per cycle; repeated current reads do not steal the next cue', t => {
  const f = fixture(t), w = f.workspace;
  assert.throws(() => w.readCurrent(), code('INBOX_CUE_PAUSED'));
  assert.throws(() => w.advanceCycle(), code('INBOX_CUE_PAUSED'));
  const pub = f.resume(); assert.deepEqual(w.readCurrent(), { cycle: 0, cue: null });
  pub.receive(cue('m1')); pub.receive(cue('m2'));
  const before = f.reads(), first = w.advanceCycle();
  assert.equal(f.reads(), before + 1); assert.deepEqual(first, { cycle: 1, cue: cue('m1') });
  assert.ok(Object.isFrozen(first)); assert.ok(Object.isFrozen(first.cue));
  assert.deepEqual(w.readCurrent(), first); assert.deepEqual(w.readCurrent(), first);
  assert.equal(f.reads(), before + 3);
  assert.deepEqual(w.advanceCycle(), { cycle: 2, cue: cue('m2') });
  assert.deepEqual(w.readCurrent(), { cycle: 2, cue: cue('m2') });
  assert.deepEqual(w.advanceCycle(), { cycle: 3, cue: null });
  assert.deepEqual(w.readCurrent(), { cycle: 3, cue: null });
  assert.equal(pub.receive(cue('m1')), 'DUPLICATE'); assert.equal(pub.receive(cue('m2')), 'DUPLICATE');
  assert.deepEqual(w.advanceCycle(), { cycle: 4, cue: null });
  assert.deepEqual(first, { cycle: 1, cue: cue('m1') }); // Earlier copies remain historical data, not current permission.
  assert.ok(Object.isFrozen(w));
  assert.deepEqual(Object.keys(w).sort(), ['advanceCycle', 'close', 'pause', 'readCurrent', 'resume']);
});

test('failed read/advance/resume clears the slot without advancing cycle or refunding consumed/discarded IDs', t => {
  for (const operation of ['read', 'advance', 'resume'] as const) {
    const f = fixture(t), w = f.workspace, pub = f.resume();
    pub.receive(cue('consumed')); pub.receive(cue('queued'));
    assert.equal(w.advanceCycle().cycle, 1);
    f.source(false);
    assert.throws(() => operation === 'read' ? w.readCurrent() : operation === 'advance' ? w.advanceCycle() : f.resume(),
      code('INBOX_CUE_AUTHORITY_DENIED'));
    assert.throws(() => w.readCurrent(), code('INBOX_CUE_PAUSED'));
    f.source(true); const next = f.resume();
    assert.deepEqual(w.readCurrent(), { cycle: 1, cue: null });
    assert.equal(next.receive(cue('consumed')), 'DUPLICATE'); assert.equal(next.receive(cue('queued')), 'DUPLICATE');
    assert.throws(() => pub.receive(cue('new-id')), code('INBOX_CUE_STALE_PUBLISHER'));
    assert.deepEqual(w.advanceCycle(), { cycle: 2, cue: null });
  }
});

test('pause/resume and off-on clear the slot but retain cycle and the original C1 seen set', t => {
  const f = fixture(t), w = f.workspace; let pub = f.resume();
  pub.receive(cue('consumed')); pub.receive(cue('discarded'));
  assert.deepEqual(w.advanceCycle(), { cycle: 1, cue: cue('consumed') });
  w.pause(); assert.throws(() => w.readCurrent(), code('INBOX_CUE_PAUSED'));
  pub = f.resume(); assert.deepEqual(w.readCurrent(), { cycle: 1, cue: null });
  assert.equal(pub.receive(cue('discarded')), 'DUPLICATE');
  f.setPolicy('off', 2); pub = f.resume(); assert.equal(pub.receive(cue('muted')), 'SUPPRESSED');
  f.setPolicy('cue_only', 3); pub = f.resume();
  for (const id of ['consumed', 'discarded', 'muted']) assert.equal(pub.receive(cue(id)), 'DUPLICATE');
  assert.deepEqual(w.advanceCycle(), { cycle: 2, cue: null });
  pub.receive(cue('fresh')); assert.deepEqual(w.advanceCycle(), { cycle: 3, cue: cue('fresh') });
  w.close(); w.close(); w.pause();
  assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
  assert.throws(() => w.readCurrent(), code('INBOX_CUE_CLOSED'));
  assert.throws(() => pub.receive(cue('new-id')), code('INBOX_CUE_CLOSED'));
});

test('a changed policy after take invalidates current view and old publisher; an empty slot also checks authority', t => {
  const f = fixture(t), w = f.workspace, pub = f.resume(); pub.receive(cue('m1')); w.advanceCycle();
  f.setPolicy('off', 2);
  assert.throws(() => w.readCurrent(), code('INBOX_CUE_POLICY_CHANGED'));
  assert.throws(() => pub.receive(cue('m2')), code('INBOX_CUE_STALE_PUBLISHER'));
  const next = f.resume(); assert.deepEqual(w.readCurrent(), { cycle: 1, cue: null });
  assert.equal(next.receive(cue('m1')), 'DUPLICATE');
  const before = f.reads(); f.source(false);
  assert.throws(() => w.readCurrent(), code('INBOX_CUE_AUTHORITY_DENIED'));
  assert.equal(f.reads(), before + 1);
  f.source(true); f.resume(); assert.deepEqual(w.readCurrent(), { cycle: 1, cue: null });
});

test('real Store purge/consent/runtime invalidation and Host route revocation reject already-taken metadata', t => {
  for (const revoke of ['purge', 'consent', 'runtime', 'route'] as const) {
    const f = fixture(t), w = f.workspace, pub = f.resume();
    const source = f.store.acceptEvent(f.scope, { source: 'synthetic', eventKey: 'fixture-source', evidence: {
      speakerId: f.scope.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC FIXTURE', occurredAt: null,
    } });
    pub.receive(cue('m1')); const old = w.advanceCycle(); pub.receive(cue('m2'));
    if (revoke === 'purge') f.store.purge(f.scope);
    else if (revoke === 'consent') f.store.setLearningConsent(f.scope, true);
    else if (revoke === 'runtime') f.store.revoke(f.scope, source);
    else f.route(false);
    assert.throws(() => w.readCurrent(), code('INBOX_CUE_AUTHORITY_DENIED'));
    f.override(b => ({ kind: 'current', binding: b, ...f.current() }));
    assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
    assert.throws(() => w.advanceCycle(), code('INBOX_CUE_CLOSED'));
    assert.throws(() => pub.receive(cue('new-id')), code('INBOX_CUE_CLOSED'));
    assert.deepEqual(old, { cycle: 1, cue: cue('m1') }); // A returned copy cannot be physically recalled.
  }
});

test('direct publisher denial cannot leave a usable cached slot; the next read revalidates and clears it', t => {
  const f = fixture(t), w = f.workspace, pub = f.resume(); pub.receive(cue('consumed')); w.advanceCycle();
  f.override(() => true);
  assert.throws(() => pub.receive(cue('not-admitted')), code('INBOX_CUE_AUTHORITY_UNAVAILABLE'));
  f.override(); assert.throws(() => w.readCurrent(), code('INBOX_CUE_PAUSED'));
  const next = f.resume(); assert.deepEqual(w.readCurrent(), { cycle: 1, cue: null });
  assert.equal(next.receive(cue('consumed')), 'DUPLICATE');
  assert.equal(next.receive(cue('not-admitted')), 'QUEUED');
  assert.deepEqual(w.advanceCycle(), { cycle: 2, cue: cue('not-admitted') });
});

test('all Host callback wrapper/publisher reentries fence outer delivery even when the Host swallows errors', t => {
  for (const outer of ['read', 'advance', 'resume', 'receive'] as const) {
    for (const intrusion of ['read', 'advance', 'resume', 'pause', 'close', 'receive'] as const) {
      const f = fixture(t), w = f.workspace, pub = f.resume();
      pub.receive(cue('consumed')); pub.receive(cue('queued')); w.advanceCycle();
      f.override(b => {
        try {
          if (intrusion === 'read') w.readCurrent();
          else if (intrusion === 'advance') w.advanceCycle();
          else if (intrusion === 'resume') f.resume();
          else if (intrusion === 'pause') w.pause();
          else if (intrusion === 'close') w.close();
          else pub.receive(cue('nested'));
        } catch { /* Host swallow must not preserve the original operation's permission. */ }
        return { kind: 'current', binding: b, ...f.current() };
      });
      assert.throws(() => outer === 'read' ? w.readCurrent() : outer === 'advance' ? w.advanceCycle()
        : outer === 'resume' ? f.resume() : pub.receive(cue('outer')));
      f.override(); assert.throws(() => w.readCurrent());
      if (intrusion === 'close') {
        assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
        assert.throws(() => pub.receive(cue('fresh')), code('INBOX_CUE_CLOSED'));
      } else {
        const next = f.resume(); // Success proves the wrapper's busy flag was released in finally.
        assert.deepEqual(w.readCurrent(), { cycle: 1, cue: null });
        assert.equal(next.receive(cue('consumed')), 'DUPLICATE'); assert.equal(next.receive(cue('queued')), 'DUPLICATE');
        assert.throws(() => pub.receive(cue('fresh')), code('INBOX_CUE_STALE_PUBLISHER'));
        assert.equal(next.receive(cue('nested')), 'QUEUED'); assert.equal(next.receive(cue('outer')), 'QUEUED');
        assert.deepEqual(w.advanceCycle(), { cycle: 2, cue: cue('nested') });
      }
    }
  }
});

test('wrapper reentry cannot downgrade permanent C1 denials or a changed binding', t => {
  for (const denial of ['SCOPE_REVOKED', 'ROUTE_REVOKED', 'binding'] as const) {
    const f = fixture(t), w = f.workspace, pub = f.resume(); pub.receive(cue('m1')); w.advanceCycle();
    f.override(b => {
      try { w.readCurrent(); } catch { /* C1 must still latch the permanent authority fact below. */ }
      return denial === 'binding'
        ? { kind: 'current', binding: { ...b, channelId: 'new-channel' }, policy: [{ ...policy(), channelId: 'new-channel' }], policyRevision: 2 }
        : { kind: 'denied', reason: denial };
    });
    assert.throws(() => w.readCurrent(), code(denial === 'binding' ? 'INBOX_CUE_BINDING_REVOKED' : 'INBOX_CUE_AUTHORITY_DENIED'));
    f.override(); assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
    assert.throws(() => w.readCurrent(), code('INBOX_CUE_CLOSED'));
  }
});

test('async/rejecting/throwing Host values never deliver a cached cue and release wrapper busy', async t => {
  for (const operation of ['read', 'advance'] as const) {
    for (const bad of [() => Promise.resolve(true), () => Promise.reject(Error('SYNTHETIC_HOST_SENTINEL')),
      () => ({ then(_resolve: unknown, reject: (error: unknown) => void) {
        reject(Error('SYNTHETIC_REJECTION')); return Promise.reject(Error('SYNTHETIC_RETURNED')); } }),
      () => { throw Error('SYNTHETIC_HOST_SENTINEL'); }]) {
      const f = fixture(t), w = f.workspace, pub = f.resume();
      pub.receive(cue('consumed')); pub.receive(cue('queued')); w.advanceCycle(); f.override(bad);
      assert.throws(() => operation === 'read' ? w.readCurrent() : w.advanceCycle(), code('INBOX_CUE_AUTHORITY_UNAVAILABLE'));
      f.override(); const next = f.resume(); assert.deepEqual(w.readCurrent(), { cycle: 1, cue: null });
      assert.equal(next.receive(cue('consumed')), 'DUPLICATE'); assert.equal(next.receive(cue('queued')), 'DUPLICATE');
      assert.deepEqual(w.advanceCycle(), { cycle: 2, cue: null });
    }
  }
  const f = fixture(t), pub = f.resume(); pub.receive(cue('m1')); f.workspace.advanceCycle();
  f.override(() => { f.workspace.close(); return Promise.reject(Error('SYNTHETIC_CLOSE_REJECTION')); });
  assert.throws(() => f.workspace.readCurrent(), code('INBOX_CUE_AUTHORITY_UNAVAILABLE'));
  assert.throws(() => f.resume(), code('INBOX_CUE_CLOSED'));
  await new Promise<void>(resolve => setImmediate(resolve));
});

test('extra body never reaches a metadata cycle and no body/E3/model capability is supplied', t => {
  const f = fixture(t), pub = f.resume(), sentinel = 'SYNTHETIC_UNPULLED_BODY';
  assert.throws(() => pub.receive({ ...cue('m1'), text: sentinel }), error => {
    assert.ok(error instanceof CoreError); assert.equal(error.code, 'INBOX_CUE_INVALID');
    assert.ok(!String(error).includes(sentinel)); return true;
  });
  assert.deepEqual(f.workspace.advanceCycle(), { cycle: 1, cue: null });
  assert.equal(pub.receive(cue('m1')), 'QUEUED');
  const view = f.workspace.advanceCycle();
  assert.deepEqual(Object.keys(view), ['cycle', 'cue']);
  assert.deepEqual(Object.keys(view.cue!), ['kind', 'channelId', 'sender', 'messageId', 'at']);
  assert.ok(!JSON.stringify(view).includes(sentinel));
  // Only metadata ingress authority and limits were supplied: this is not E3,
  // WorkspaceState integration, body pull, a platform ACK, model or learning acceptance.
});
