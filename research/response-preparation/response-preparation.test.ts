import test from 'node:test';
import assert from 'node:assert/strict';
import {
  IntentForecast, createSelfProjection, createPreparationTurn, chooseBranches,
  type Branch, type PrepareDraft, type DraftResult, type TargetVerifier, type Proposal,
} from './response-preparation.ts';
import { targetKey, branches, trainSyntheticForecast, syntheticPreparer, syntheticVerifier,
  runSyntheticComparison } from './synthetic-driver.ts';

const note = { choice: 'PRIVATE_NOTE', option: 'THINK', text: 'Synthetic unexecuted intention.' } as const;
const partial = { text: 'What are you...', features: ['ask', 'activity'], observedAtMs: 0 };
const final = { text: 'What are you doing?', features: ['ask', 'activity'], dependencies: ['activity'] };
function fixture(preparer: PrepareDraft = syntheticPreparer, ttlMs = 1000) {
  const state = createSelfProjection(); let at = 0;
  state.startAction('action-1', 'checking the synthetic sensor'); state.setIntention('cycle-1', note);
  state.setExternal('camera-frame', 1, { sequence: 1 });
  const turn = createPreparationTurn({ requestId: 'request-1', targetKey, forecast: trainSyntheticForecast(),
    readState: state.read, prepareDraft: preparer, budgetMs: 16, computePrice: 0.2, ttlMs, now: () => at });
  return { state, turn, time: (value: number) => { at = value; } };
}
function deferred<T>() { let resolve!: (value: T) => void, reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject }; }

test('working roles, current activity, THINK intention and terminal facts stay separate', () => {
  const { state } = fixture();
  assert.equal(state.read().lastOutcome, null);
  assert.equal(state.read().activity?.state, 'running');
  state.observeOutcome({ receiptId: 'r1', intentId: 'action-1', state: 'unknown', at: 10 });
  assert.equal(state.read().activity?.state, 'unknown');
  assert.equal(state.read().lastOutcome?.state, 'unknown');
  state.startAction('action-2', 'checking another synthetic sensor');
  state.observeOutcome({ receiptId: 'r2', intentId: 'action-1', state: 'completed', at: 11 });
  assert.equal(state.read().activity?.intentId, 'action-2');
  state.observeOutcome({ receiptId: 'r3', intentId: 'action-2', state: 'completed', at: 12 });
  assert.equal(state.read().activity, null);
  assert.equal(state.read().lastOutcome?.state, 'completed');
  assert.equal(state.read().intention?.text, note.text);
  const slots = { goal: null, adoptedConclusion: null, openQuestion: null, nextStep: { id: 'step', revision: 2 } };
  state.selectWorking(slots); slots.nextStep.revision = 3;
  assert.equal(state.read().working.nextStep?.revision, 2);
  const v = state.read().versions;
  state.observeOutcome({ receiptId: 'r3', intentId: 'action-2', state: 'completed', at: 12 });
  assert.deepEqual(state.read().versions, v);
});

test('learned evidence changes normalized posterior; old evidence decays to learned prior', () => {
  const model = new IntentForecast(['action', 'plan']);
  for (let n = 0; n < 8; n++) { model.learn('action', ['action-cue']); model.learn('plan', ['plan-cue']); }
  const fresh = model.probabilities(['action-cue']), old = model.probabilities(['action-cue'], 100000);
  assert.ok(fresh.action! > 0.98); assert.ok(fresh.plan! < 0.02);
  assert.ok(Math.abs(Object.values(fresh).reduce((a, b) => a + b) - 1) < 1e-12);
  assert.ok(Math.abs(old.action! - 0.5) < 1e-12);
});

test('planner optimizes value under total budget and two-slot limit, not probability alone', () => {
  const b = (intent: string, saved: number, cost: number): Branch =>
    ({ intent, anticipatedInput: intent, dependencies: [], estimatedSavedMs: saved, estimatedPreparationMs: cost });
  const chosen = chooseBranches([b('a', 100, 10), b('b', 75, 5), b('c', 75, 5)], { a: 0.4, b: 0.3, c: 0.3 }, 10, 0.2);
  assert.deepEqual(new Set(chosen.map(x => x.branch.intent)), new Set(['b', 'c']));
  assert.equal(chooseBranches([b('a', 1, 10)], { a: 1 }, 10, 1).length, 0);
  assert.equal(chooseBranches([b('a', 100, 1)], { a: 1 }, 10, 1, 0).length, 0);
});

test('final exact input and current projection reach target; wrong draft cannot answer directly', async () => {
  const { turn } = fixture(); let calls = 0, proposalSeen = false;
  await turn.prepare(partial, branches);
  assert.equal(calls, 0);
  const corrected = 'Not the current action. Tell me the next step.';
  const result = await turn.finalize({ text: corrected, features: partial.features, dependencies: ['activity', 'intention'] },
    async (request, proposal) => {
      calls++; proposalSeen = proposal !== null; assert.equal(request.input, corrected);
      assert.ok(request.context.intention);
      return syntheticVerifier(request, proposal);
    });
  assert.equal(calls, 1); assert.equal(proposalSeen, true);
  assert.deepEqual(result, { status: 'validated', output: 'An intention is recorded; it is not a completed action.' });
  assert.equal(turn.statistics().acceptedDraftTokens, 0);
  assert.ok(turn.statistics().netWorkUnitsSaved! < 0); // failed prediction really costs more than direct target
});

test('updated final evidence chooses the other prepared alternative', async () => {
  const { turn } = fixture(); let selected = '';
  await turn.prepare({ ...partial, features: ['ask'] }, branches);
  const result = await turn.finalize({ text: 'What is your next step?', features: ['ask', 'plan'], dependencies: ['intention'] },
    async (request, proposal) => { selected = proposal?.intent ?? ''; return syntheticVerifier(request, proposal); });
  assert.equal(selected, 'intention'); assert.equal(result.status, 'validated');
  assert.equal(turn.statistics().attempts, 2); const accepted = turn.statistics().acceptedDraftTokens; assert.ok(accepted !== null && accepted > 0);
});

test('unrelated frames preserve activity draft; changed activity retires only related draft', async () => {
  const { turn, state } = fixture(); let selected: Proposal | null = null;
  await turn.prepare({ ...partial, features: ['ask'] }, branches);
  state.setExternal('camera-frame', 2, { sequence: 2 }); turn.refresh();
  assert.equal(turn.statistics().invalidatedProposals, 0);
  state.startAction('action-2', 'checking the synthetic display'); turn.refresh();
  assert.equal(turn.statistics().invalidatedProposals, 1);
  await turn.finalize({ text: 'What is your next step?', features: ['ask', 'plan'], dependencies: ['intention'] },
    async (request, proposal) => { selected = proposal; return syntheticVerifier(request, proposal); });
  assert.ok(selected); assert.equal((selected as Proposal).intent, 'intention');
});

test('foreground final request cancels preparation and cannot use a late return', async () => {
  const pending = deferred<DraftResult>(); let signal: AbortSignal | null = null;
  const { turn } = fixture(async (_request, inputSignal) => { signal = inputSignal; return pending.promise; });
  const preparing = turn.prepare(partial, branches);
  const result = await turn.finalize(final, async (request, proposal) => {
    assert.equal(proposal, null); assert.equal((signal as unknown as AbortSignal).aborted, true);
    return syntheticVerifier(request, proposal);
  });
  assert.equal(result.status, 'validated');
  pending.resolve({ targetKey, tokens: [1, 2, 3], workUnits: 2 }); await preparing;
  assert.equal(turn.statistics().attempts, 1); assert.equal(turn.statistics().cancelledPreparations, 1);
  assert.equal(turn.statistics().acceptedDraftTokens, 0); assert.equal(turn.statistics().wastedPreparedTokens, 3);
  assert.equal(turn.statistics().preparationInFlight, false);
  await assert.rejects(turn.prepare(partial, branches), /TURN_CLOSED/);
});

test('failed preparation is not retried by later partials in the same turn', async () => {
  let calls = 0;
  const { turn } = fixture(async () => { calls++; throw new Error('synthetic failure'); });
  await turn.prepare(partial, [branches[0]!]); await turn.prepare(partial, [branches[0]!]);
  assert.equal(calls, 1); assert.equal(turn.statistics().failedPreparations, 1);
  assert.equal((await turn.finalize(final, syntheticVerifier)).status, 'validated');
  assert.equal(turn.statistics().preparationWorkUnits, null); // unknown spent work is not manufactured as zero
  assert.equal(turn.statistics().netWorkUnitsSaved, null);
});

test('target failure consumes the final attempt; no verifier means no response', async () => {
  const { turn } = fixture(); let calls = 0;
  assert.deepEqual(await turn.finalize(final, async () => { calls++; throw new Error('target unavailable'); }),
    { status: 'unavailable', reason: 'target-failed' });
  assert.deepEqual(await turn.finalize(final, syntheticVerifier), { status: 'unavailable', reason: 'already-finalized' });
  assert.equal(calls, 1);
  assert.deepEqual(await fixture().turn.finalize(final, undefined as unknown as TargetVerifier<string>),
    { status: 'unavailable', reason: 'no-verifier' });
});

test('expiry is original preparation time, never renewed by another partial', async () => {
  const { turn, time } = fixture(syntheticPreparer, 10);
  await turn.prepare(partial, [branches[0]!]);
  time(8); await turn.prepare({ ...partial, observedAtMs: 8 }, [branches[0]!]);
  time(10); let selected: Proposal | null | undefined;
  await turn.finalize(final, async (request, proposal) => { selected = proposal; return syntheticVerifier(request, proposal); });
  assert.equal(selected, null); assert.equal(turn.statistics().attempts, 1);
  assert.equal(turn.statistics().invalidatedProposals, 1);
});

test('relevant change during target verification suppresses return, unrelated change does not', async () => {
  const first = fixture();
  const result = await first.turn.finalize(final, async (request, proposal) => {
    first.state.startAction('changed', 'changed action'); return syntheticVerifier(request, proposal);
  });
  assert.deepEqual(result, { status: 'unavailable', reason: 'state-changed' });
  const second = fixture();
  const result2 = await second.turn.finalize(final, async (request, proposal) => {
    second.state.setExternal('camera-frame', 2, { sequence: 2 }); return syntheticVerifier(request, proposal);
  });
  assert.equal(result2.status, 'validated');
});

test('relevant change cancels active work; snapshot does not follow mutable caller objects', async () => {
  const pending = deferred<DraftResult>(); let signal: AbortSignal | undefined;
  const { turn, state } = fixture(async (request, s) => {
    signal = s; assert.ok(Object.isFrozen(request.context)); return pending.promise;
  });
  const p = turn.prepare(partial, [branches[0]!]);
  state.startAction('changed', 'new action'); turn.refresh(); assert.equal(signal!.aborted, true);
  pending.resolve({ targetKey, tokens: [67], workUnits: 1 }); await p;
  await turn.finalize(final, async (request, proposal) => { assert.equal(proposal, null); return syntheticVerifier(request, proposal); });
  assert.equal(turn.statistics().acceptedDraftTokens, 0);
  assert.throws(() => state.setExternal('camera-frame', 1, { sequence: 3 }), /VERSION_REUSED/);
});

test('token-space mismatch cannot become a prepared proposal; false accounting does not validate', async () => {
  const { turn } = fixture(async () => ({ targetKey: 'other-tokenizer', tokens: [1], workUnits: 1 }));
  await turn.prepare(partial, branches); assert.equal(turn.statistics().failedPreparations, 1);
  assert.deepEqual(await turn.finalize(final, async () => ({ output: 'untrusted result', acceptedDraftTokens: 1 })),
    { status: 'unavailable', reason: 'target-failed' });
});

test('synthetic comparison preserves direct target output and reports miss overhead separately', async () => {
  const report = await runSyntheticComparison();
  assert.equal(report.correct, report.cases);
  assert.ok(report.effectiveHits !== null && report.effectiveHits > 0); assert.ok(report.wastedPreparedTokens !== null && report.wastedPreparedTokens > 0);
  const miss = report.rows.find(row => row.scenario === 'misleading-final-features')!;
  assert.equal(miss.effectiveHits, 0); assert.ok(miss.netWorkUnitsSaved! < 0);
  assert.equal(report.scope, 'SYNTHETIC_CPU_REFERENCE_NOT_NEURAL_SPEEDUP');
});
test('a corrected final forecast with no prepared winner bypasses the wrong draft entirely', async () => {
  const { turn } = fixture();
  await turn.prepare(partial, [branches[0]!]);
  await turn.finalize({ text: 'What is your next step?', features: ['ask', 'plan'], dependencies: ['intention'] },
    async (request, proposal) => { assert.equal(proposal, null); return syntheticVerifier(request, proposal); });
  const statistics = turn.statistics();
  assert.equal(statistics.targetWorkUnits, statistics.baselineTargetWorkUnits);
  assert.ok(statistics.netWorkUnitsSaved! < 0); // preparation remains wasted; do not erase it
});

test('abandoned turn can release RAM proposals without invoking a target or scheduling work', async () => {
  const { turn } = fixture(); let calls = 0;
  await turn.prepare(partial, [branches[0]!]); turn.discard();
  assert.deepEqual(await turn.finalize(final, async (request, proposal) => {
    calls++; return syntheticVerifier(request, proposal);
  }), { status: 'unavailable', reason: 'already-finalized' });
  assert.equal(calls, 0); await assert.rejects(turn.prepare(partial, branches), /TURN_CLOSED/);
});
test('discard during target verification cannot return a late validated output', async () => {
  const { turn } = fixture(); const pending = deferred<{ output: string; acceptedDraftTokens: number }>();
  const finalizing = turn.finalize(final, async () => pending.promise);
  turn.discard(); pending.resolve({ output: 'late target result', acceptedDraftTokens: 0 });
  assert.deepEqual(await finalizing, { status: 'unavailable', reason: 'discarded' });
  assert.equal(turn.statistics().effectiveHits, 0);
});

test('the second alternative cannot extend the original captured context lifetime', async () => {
  const pending = deferred<DraftResult>(); let calls = 0;
  const { turn, time } = fixture(async () => { calls++; return pending.promise; }, 10);
  const preparing = turn.prepare({ ...partial, features: ['ask'] }, branches);
  time(11); pending.resolve({ targetKey, tokens: [67], workUnits: 1 }); await preparing;
  assert.equal(calls, 1);
  await turn.finalize(final, async (request, proposal) => {
    assert.equal(proposal, null); return syntheticVerifier(request, proposal);
  });
});
for (const ending of ['late-cost', 'rejected'] as const) {
  test('net work remains unknown until the second preparation settles: ' + ending, async () => {
    const pending = deferred<DraftResult>(), secondStarted = deferred<void>(); let calls = 0;
    const { turn } = fixture(async () => {
      calls++;
      if (calls === 1) return { targetKey, tokens: [1], workUnits: 1 };
      secondStarted.resolve(); return pending.promise;
    });
    const preparing = turn.prepare({ ...partial, features: ['ask'] }, [{ ...branches[0]!, estimatedSavedMs: 100 }, branches[1]!]);
    await secondStarted.promise;
    const result = await turn.finalize(final, async (_request, proposal) => {
      assert.equal(proposal?.intent, 'activity');
      return { output: 'synthetic validated output', acceptedDraftTokens: 1, work: { baselineTarget: 10, target: 1 } };
    });
    const before = turn.statistics();
    if (ending === 'late-cost') pending.resolve({ targetKey, tokens: [2], workUnits: 10 });
    else pending.reject(new Error('synthetic cancelled preparation failed without a cost receipt'));
    await preparing; // Always settle the synthetic callback, including on the original failing source.
    const after = turn.statistics();
    assert.equal(result.status, 'validated');
    assert.equal(before.preparationInFlight, true);
    assert.equal(before.preparationWorkUnits, 1); // Keep the partial measured total visible.
    assert.equal(before.netWorkUnitsSaved, null); // The old source prematurely reported +8 here.
    assert.equal(after.preparationInFlight, false);
    assert.equal(after.preparationWorkUnits, ending === 'late-cost' ? 11 : null);
    assert.equal(after.netWorkUnitsSaved, ending === 'late-cost' ? -2 : null);
    assert.equal(after.acceptedDraftTokens, 1);
  });
}
test('unknown branch acceptance preserves the valid target result and unknown derived counts', async () => {
  const { turn } = fixture();
  await turn.prepare(partial, branches);
  const result = await turn.finalize(final, async (_request, proposal) => {
    assert.notEqual(proposal, null);
    return { output: 'actual target output without per-source metrics', acceptedDraftTokens: null };
  });
  assert.equal(result.status, 'validated');
  assert.equal(turn.statistics().acceptedDraftTokens, null);
  assert.equal(turn.statistics().wastedPreparedTokens, null);
  assert.equal(turn.statistics().effectiveHits, null);
});

test('nullable native accounting does not accept invalid numerical accounting', async () => {
  for (const count of [-1, 0.5, NaN, Infinity, 99999]) {
    const { turn } = fixture(); await turn.prepare(partial, branches);
    const result = await turn.finalize(final, async () => ({ output: 'ignored', acceptedDraftTokens: count }));
    assert.deepEqual(result, { status: 'unavailable', reason: 'target-failed' });
  }
});

test('take transfers the final winning completed branch once without a target call', async () => {
  const { turn } = fixture(); let targetCalls = 0;
  await turn.prepare({ ...partial, features: ['ask'] }, branches);
  const selected = turn.take({ text: 'What is your next step?', features: ['ask', 'plan'], dependencies: ['intention'] });
  assert.equal(selected?.intent, 'intention');
  assert.equal(selected?.expiresAtMs, 1000); assert.equal(selected?.createdAtMs, 0);
  assert.ok(Object.isFrozen(selected)); assert.ok(Object.isFrozen(selected!.draftTokens));
  assert.equal(turn.take(final), null);
  assert.deepEqual(await turn.finalize(final, async () => { targetCalls++; throw new Error('must not run'); }),
    { status: 'unavailable', reason: 'already-finalized' });
  assert.equal(targetCalls, 0);
  assert.equal(turn.statistics().acceptedDraftTokens, null);
  assert.equal(turn.statistics().effectiveHits, null); assert.equal(turn.statistics().wastedPreparedTokens, null);
  assert.equal(turn.statistics().verificationWallMs, 0);
  await assert.rejects(turn.prepare(partial, branches), /TURN_CLOSED/);
});

test('take obeys original expiry and related versions but preserves unrelated changes', async () => {
  for (const scenario of ['expired', 'changed', 'unrelated'] as const) {
    const { turn, state, time } = fixture();
    await turn.prepare(partial, [branches[0]!]);
    if (scenario === 'expired') time(1000);
    else if (scenario === 'changed') state.startAction('action-2', 'different approved action');
    else state.setExternal('camera-frame', 2, { sequence: 2 });
    assert.equal(turn.take(final) !== null, scenario === 'unrelated');
  }
});

test('take cancels unfinished background work and suppresses its late completion', async () => {
  const pending = deferred<DraftResult>(); let signal: AbortSignal | undefined;
  const { turn } = fixture(async (_request, inputSignal) => { signal = inputSignal; return pending.promise; });
  const preparation = turn.prepare(partial, branches);
  assert.equal(turn.take(final), null); assert.equal(signal?.aborted, true);
  assert.equal(turn.statistics().preparationInFlight, true);
  pending.resolve({ targetKey, tokens: [1, 2], workUnits: 3 }); await preparation;
  assert.equal(turn.take(final), null); assert.equal(turn.statistics().preparationInFlight, false);
  assert.equal(turn.statistics().attempts, 1); assert.equal(turn.statistics().acceptedDraftTokens, null);
});

test('take rejects a wrong unprepared final intent and a missing final dependency', async () => {
  for (const input of [
    { text: 'What next?', features: ['ask', 'plan'], dependencies: ['intention'] },
    { ...final, dependencies: ['missing-dependency'] },
  ]) {
    const { turn } = fixture(); await turn.prepare(partial, [branches[0]!]);
    assert.equal(turn.take(input), null);
  }
});

test('take cannot race or duplicate an already started finalize', async () => {
  const wait = deferred<{ output: string; acceptedDraftTokens: number }>();
  const { turn } = fixture(); let targetCalls = 0;
  await turn.prepare(partial, branches);
  const finishing = turn.finalize(final, async () => { targetCalls++; return wait.promise; });
  assert.equal(turn.take(final), null);
  wait.resolve({ output: 'target output', acceptedDraftTokens: 0 });
  assert.deepEqual(await finishing, { status: 'validated', output: 'target output' });
  assert.equal(targetCalls, 1); assert.equal(turn.take(final), null);
  assert.equal(turn.statistics().acceptedDraftTokens, 0);
});
