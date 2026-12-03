import assert from 'node:assert/strict';
import test, { type TestContext } from 'node:test';
import { BodyStateOwner } from '../src/body-state.ts';
import { COGNITIVE_MODULATION_VERSION } from '../src/cognitive-modulation.ts';
import { readCognitiveModulationShadow } from '../src/cognitive-modulation-shadow.ts';
import { CoupledSession } from '../src/coupled-runtime.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { MemoryStore } from '../src/store.ts';
import { CoreError } from '../src/validation.ts';

const channel = { id: 'load', unit: 'fixture', calibrationVersion: 'v1', low: 0, high: 100,
  fastTauMs: 10, slowTauMs: 20, maxAgeMs: 100 };
const policy = {
  binding: { role: 'rest-pressure', normalizedUsage: 'mean-fast-slow', channel },
  bodyClock: { kind: 'monotonic', domain: 'fixture-body', nowMs: 21 }, bodyValidUntilMs: 50,
  backgroundClockDomain: 'fixture-session', backgroundValidUntilMs: 450,
} as const;
const budgetMissing = { version: COGNITIVE_MODULATION_VERSION, status: 'unavailable', source: 'budget', reason: 'missing' };
const backgroundUnknown = { ...budgetMissing, source: 'background', reason: 'unknown' };

function fixture(context: TestContext, bodyClock = () => 20, clock = () => 400) {
  const owner = new BodyStateOwner({ deviceId: 'fixture', clockDomain: 'fixture-body', clock: bodyClock, channels: [channel] });
  const source = { sourceId: 'fixture-source', bootId: 'fixture-boot' };
  owner.bindSource(source).ingest({ ...source, sequence: 1, observedAtMs: 20,
    readings: [{ channelId: channel.id, kind: 'value', value: 30 }] });
  const store = new MemoryStore(':memory:', { clock: { monotonic: clock, wall: () => 1000 } });
  const scope = store.ensureScope({ tenantId: 'test', subjectId: 'test', personaId: 'test', relationshipId: 'test' });
  const resources = new InteractionResources(new RequestBudget({ total: 1, hourly: 1, daily: 1 }, clock));
  let providerCalls = 0;
  const session = new CoupledSession(store, scope, { clock, resources, provider: {
    interact() { providerCalls++; throw new Error('unexpected provider request'); },
  } });
  context.after(() => {
    try {
      const status = session.status;
      assert.deepEqual([providerCalls, status.entries, status.deliveries, resources.budget.usage.total], [0, 0, 0, 0]);
      assert.equal(status.companionWindowEnabled, false);
      assert.equal(resources.lastRequestAudit, null);
    } finally { owner.close(); store.close(); }
  });
  session.setHostContext({ quiet: false, available: true, ttlMs: 1000 });
  session.resume();
  return { owner, session, store, scope, read: () => readCognitiveModulationShadow(owner, session, policy) };
}

test('same tick and generation: a new host context is visible despite identical missing-budget results', context => {
  const { owner, session, read } = fixture(context);
  const before = read();
  assert.ok(before.body?.status === 'available' && before.background.status === 'available');
  assert.deepEqual(before.body.snapshot, owner.snapshot());
  assert.equal(before.body.snapshot.asOfMonotonicMs, 20);
  const old = before.background.snapshot;
  assert.deepEqual([old.context.quiet, old.context.available], [false, true]);
  assert.deepEqual(before.evaluation, budgetMissing);

  session.setHostContext({ quiet: true, available: false, ttlMs: 1000 });
  Object.defineProperty(session, 'background', { value: () => old });
  const after = read();
  assert.ok(after.background.status === 'available');
  const current = after.background.snapshot;
  assert.equal(current.bindingId, old.bindingId);
  assert.equal(current.generation, old.generation);
  assert.equal(current.atMonotonicMs, old.atMonotonicMs);
  assert.equal(current.atMonotonicMs, 400);
  assert.deepEqual([current.context.quiet, current.context.available], [true, false]);
  assert.deepEqual([old.context.quiet, old.context.available], [false, true]);
  assert.deepEqual(after.evaluation, budgetMissing);

  owner.bindSource({ sourceId: 'fixture-source', bootId: 'fixture-boot' });
  const rebound = read();
  assert.ok(rebound.body.status === 'available' && rebound.background.status === 'available');
  assert.notEqual(rebound.body.snapshot.source?.epoch, before.body.snapshot.source?.epoch);
  assert.equal(rebound.body.snapshot.sequence, null);
  assert.equal(rebound.background.snapshot.context.quiet, true);
  assert.deepEqual(rebound.evaluation, { ...budgetMissing, source: 'body', reason: 'no-sample' });
});

test('paused and externally revoked sessions report their distinct native refusals instead of the previous view', context => {
  const { session, store, scope, read } = fixture(context);
  assert.deepEqual(read().evaluation, budgetMissing);
  session.pause();
  const paused = read();
  assert.deepEqual(paused.background, { status: 'unavailable', reason: 'unknown', reportedCode: 'SESSION_PAUSED' });
  assert.deepEqual(paused.evaluation, backgroundUnknown);
  session.setHostContext({ quiet: false, available: true, ttlMs: 1000 });
  session.resume();
  assert.deepEqual(read().evaluation, budgetMissing);

  const event = store.acceptEvent(scope, { source: 'fixture', eventKey: 'fence', evidence: {
    speakerId: scope.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'Test marker.', occurredAt: null,
  } });
  store.revoke(scope, { id: event.id, revision: event.revision });
  const revoked = read();
  assert.deepEqual(revoked.background, { status: 'unavailable', reason: 'unknown', reportedCode: 'STALE_RUN' });
  assert.deepEqual(revoked.evaluation, backgroundUnknown);
  assert.equal(session.status.invalidated, true);
});

test('both source outcomes remain visible when B0 is busy or either receiver is missing or not native', context => {
  let onClock: (() => void) | undefined;
  const { owner, session, read } = fixture(context, () => { onClock?.(); return 20; });
  const during: ReturnType<typeof read>[] = [];
  onClock = () => { during.push(read()); };
  owner.advance();
  onClock = undefined;
  assert.equal(during.length, 1);
  assert.deepEqual(during[0]?.body, { status: 'unavailable', reason: 'unknown', reportedCode: 'BODY_ACCESS_BUSY' });
  assert.equal(during[0]?.background.status, 'available');
  assert.deepEqual(during[0]?.evaluation, { ...backgroundUnknown, source: 'body' });

  const missing = readCognitiveModulationShadow(owner, null, policy);
  assert.equal(missing.body?.status, 'available');
  assert.deepEqual(missing.background, { status: 'unavailable', reason: 'missing' });
  const foreign = readCognitiveModulationShadow(null, new Proxy(session, {}), policy);
  assert.deepEqual(foreign.body, { status: 'unavailable', reason: 'missing' });
  assert.deepEqual(foreign.background, { status: 'unavailable', reason: 'unknown' });
});

test('a presence lease expiring between guard and snapshot is refused, not published as available', context => {
  let clockReads = 0, crossing = false;
  const { session, read } = fixture(context, undefined, () => crossing && ++clockReads > 1 ? 401 : 400);
  session.setHostContext({ quiet: false, available: true, ttlMs: 1 });
  assert.deepEqual(read().evaluation, budgetMissing);
  crossing = true;
  const transition = read();
  assert.deepEqual(transition.background, { status: 'unavailable', reason: 'unknown', reportedCode: 'SESSION_BACKGROUND_CONTEXT_CHANGED' });
  const next = read();
  assert.ok(next.background.status === 'available');
  assert.equal(next.background.snapshot.atMonotonicMs, 401);
  assert.equal(next.background.snapshot.context.available, false);
});

test('a throwing host clock cannot masquerade as a stale run; invalid policy cannot mask either native observation', context => {
  let throwClock = false;
  const { owner, session, read } = fixture(context, undefined, () => {
    if (throwClock) { throwClock = false; throw new CoreError('STALE_RUN'); }
    return 400;
  });
  throwClock = true;
  const badClock = read();
  assert.deepEqual(badClock.background, { status: 'unavailable', reason: 'unknown', reportedCode: 'SESSION_CLOCK_READ_FAILED' });
  assert.equal(session.status.invalidated, false);

  let getterCalls = 0;
  const invalid = readCognitiveModulationShadow(owner, session, { ...policy,
    get backgroundValidUntilMs(): number { getterCalls++; throw new Error('untrusted declaration'); },
  });
  assert.equal(getterCalls, 0);
  assert.equal(invalid.body.status, 'available');
  assert.equal(invalid.background.status, 'available');
  assert.deepEqual(invalid.evaluation, { ...budgetMissing, source: 'input', reason: 'invalid-input' });
  const atDeadline = readCognitiveModulationShadow(owner, session, { ...policy, backgroundValidUntilMs: 400 });
  assert.equal(atDeadline.background.status, 'available');
  assert.deepEqual(atDeadline.evaluation, { ...budgetMissing, source: 'background', reason: 'invalid-input' });
});

test('a snapshot before its own session guard cannot revive an already-past view deadline', context => {
  let nextGuard: number | undefined, backgroundNow = 400;
  const { read } = fixture(context, undefined, () => {
    const now = nextGuard ?? backgroundNow;
    nextGuard = undefined;
    return now;
  });
  nextGuard = 400; backgroundNow = 401;
  assert.deepEqual(read().evaluation, budgetMissing);
  nextGuard = 500;
  const regressed = read();
  backgroundNow = 500;
  assert.deepEqual(regressed.background, { status: 'unavailable', reason: 'unknown', reportedCode: 'SESSION_BACKGROUND_CLOCK_REGRESSION' });
  assert.deepEqual(regressed.evaluation, backgroundUnknown);
});
