import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { BackgroundState, BACKGROUND_DEFAULTS } from '../src/background-state.ts';
import { MemoryStore } from '../src/store.ts';

/** Fresh synthetic sources, not a replay of a historical natural-trigger run. */
function fixture(t: TestContext) {
  let now = 0, sequence = 0;
  const store = new MemoryStore(':memory:', { clock: { wall: () => 1_000_000 + Math.floor(now), monotonic: () => now } });
  t.after(() => store.close());
  const scope = store.ensureScope({ tenantId: 'affect-baseline-test', subjectId: 'synthetic-subject',
    personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' });
  const state = new BackgroundState(store, scope, { clock: () => now, maxEvents: 256, maxSources: 128 });
  function source() {
    const event = store.acceptEvent(scope, { source: 'synthetic', eventKey: String(++sequence), evidence: {
      speakerId: scope.subjectId, speakerRole: 'subject', mode: 'self_report',
      selectedText: `synthetic baseline observation ${sequence}`, occurredAt: null,
    } });
    const job = store.beginJob(scope, [event]), lease = store.claimLease(scope, job.id);
    store.propose(scope, job.id, lease.token, { kind: 'episode', basis: 'self_report',
      statement: `synthetic baseline memory ${sequence}`, validFrom: null, validTo: null });
    return { id: store.publish(scope, job.id, lease.token).id, revision: 1 };
  }
  return { state, source, time: (value: number) => { now = value; } };
}

for (const interval of [7600, 30_000]) {
  test(`original BackgroundState fatigue matches the frozen demand recurrence at ${interval}ms`, t => {
    const f = fixture(t);
    let expected = 0.1;
    for (let i = 0; i < 96; i++) {
      f.time(i * interval);
      const elapsed = i === 0 ? 0 : interval;
      expected = Math.min(1, 0.1 + (expected - 0.1) * Math.exp(-elapsed / BACKGROUND_DEFAULTS.slowTauMs) + 0.15 * 0.3);
      const observed = f.state.observe({ id: `observation-${i}`, refs: [f.source()],
        novelty: 0, socialRelevance: 0, demand: 0.3 });
      assert.ok(Math.abs(observed.view.latent.fatigue - expected) <= 1e-12);
    }
    const result = f.state.read().latent.fatigue;
    if (interval === 7600) assert.equal(result, 1);
    else {
      const steadyAfterObservation = 0.1 + 0.045 / (1 - Math.exp(-interval / BACKGROUND_DEFAULTS.slowTauMs));
      assert.ok(Math.abs(result - steadyAfterObservation) < 0.001);
      assert.ok(result > 0.57 && result < 0.58);
    }
  });
}

test('source-bound synthetic appraisals can exceed a 0.59 target ceiling without feedback rewards', async t => {
  const f = fixture(t);
  // This intentionally constructed counterexample concerns the source formulas,
  // not the frequency or desirability of proactive speech in real conversation.
  for (let i = 0; i < 12; i++) {
    f.time(i * 7600);
    f.state.observe({ id: `dense-${i}`, refs: [f.source()], novelty: 0, socialRelevance: 0, demand: 1 });
  }
  for (let i = 0; i < 4; i++) {
    f.state.observe({ id: `arousal-${i}`, refs: [f.source()], novelty: 1, socialRelevance: 0, demand: 1 });
  }
  f.state.setContext({ quiet: false, available: true });
  for (let i = 0; i < 10; i++) await f.state.appraise({ id: `appraisal-${i}`, refs: [f.source()] }, async () => ({
    kind: 'appraisal-hypothesis', confidence: 1, valence: 1, arousal: 0, uncertainty: -1, fatigue: 0,
  }));
  f.state.setContext({ quiet: true, available: false });
  const view = f.state.read();
  assert.equal(view.latent.fatigue, 1);
  assert.equal(view.latent.uncertainty, 0);
  assert.equal(view.latent.affiliativeTone, 1);
  assert.equal(view.latent.activation, 1);
  assert.ok(Math.abs(view.targets.affiliation - 0.65) < 1e-12);
  assert.ok(view.targets.affiliation > 0.59);
  // No communication window is opened and no model, intent consumption or delivery is invoked.
  assert.equal(view.context.available, false);
});
