import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { BodyStateOwner } from '../../src/body-state.ts';
import { BackgroundState } from '../../src/background-state.ts';
import { evaluateCognitiveModulation } from '../../src/cognitive-modulation.ts';
import { createSyntheticFixture } from '../retrieval-baseline/fixture.ts';
import { compareArms, digest, PARAMETERS, projectDiagnosticPriors, runArm, runTrial } from './compare.ts';
import { PROTOCOL, TRAJECTORIES, validateTrajectory } from './fixtures.ts';
import type { Arm, Frame } from './fixtures.ts';

const noState = runArm('no-state'), explicit = runArm('explicit-state');
const find = (result: typeof explicit, id: string) => result.trials.find(trial => trial.trajectory === id)!;

test('frozen cohort, input digests, common head and structural budgets are equal across arms', () => {
  assert.ok(Object.isFrozen(TRAJECTORIES[0]!.frames[0]!.context));
  assert.equal(noState.cohortDigest, explicit.cohortDigest);
  for (const [index, left] of noState.trials.entries()) {
    const right = explicit.trials[index]!;
    assert.equal(left.inputDigest, right.inputDigest); assert.equal(left.factsDigest, right.factsDigest);
    assert.deepEqual(left.rows.map(row => row.frameDigest), right.rows.map(row => row.frameDigest));
    assert.deepEqual(left.usage, right.usage);
    for (const trial of [left, right]) {
      assert.ok(trial.usage.backendCalls <= trial.usage.frames);
      assert.ok(trial.usage.maxLedgerEntries <= PROTOCOL.maxNativeEvents);
      assert.ok(trial.usage.maxRetainedSources <= PROTOCOL.maxSources);
      for (const row of trial.rows) {
        assert.equal(row.factsUnchanged, true); assert.equal(row.authorityUnchanged, true);
        assert.equal(row.contextUnchanged, row.latent === null ? null : true);
        if (row.priors) {
          assert.deepEqual(Object.keys(row.priors), [...PARAMETERS]);
          assert.ok(Object.values(row.priors).every(value => value >= 0 && value <= 1));
        }
      }
    }
  }
});

test('same present input distinguishes past state, while explicit reset removes that influence without a quality claim', () => {
  const report = compareArms([noState, explicit]);
  assert.equal(report.status, 'SYNTHETIC_OBSERVATIONS_NOT_QUALITY_ACCEPTANCE');
  assert.equal(report.compared[0]!.restBiasHistoryDifference, 0);
  assert.ok(report.compared[1]!.restBiasHistoryDifference > 0);
  assert.ok(report.compared.every(row => row.sameCurrentInput && row.postResetReadoutEqual));
  assert.equal(explicit.notEvaluated.includes('empathy'), true); assert.equal(explicit.notEvaluated.includes('real-long-term-utility'), true);
});

test('unavailable context, pause and missing body/budget withhold readouts in both arms', () => {
  for (const result of [noState, explicit]) {
    const rows = find(result, 'context-and-pause').rows;
    assert.deepEqual(rows.map(row => row.status), ['diagnostic-prior', 'synthetic-route-withheld', 'paused', 'paused', 'diagnostic-prior', 'budget-missing', 'body-missing']);
    assert.deepEqual(rows.filter(row => row.priors !== null).map(row => row.frameId), ['feedback', 'resume']);
    assert.equal(find(result, 'context-and-pause').observations.adjacentPairs, 0);
  }
});

test('native revocation and expiry exclude former state, without rebind, cached fallback or retry', () => {
  for (const result of [noState, explicit]) {
    for (const id of ['source-revocation', 'source-expiry']) {
      const trial = find(result, id);
      assert.equal(trial.rows[2]!.priors, null); assert.equal(trial.rows[2]!.latent, null);
      assert.notEqual(trial.rows[2]!.status, 'diagnostic-prior');
      assert.equal(trial.rows[3]!.status, 'withheld-after-native-refusal');
      assert.equal(trial.usage.backendCalls, 3); assert.equal(trial.observations.excludedRows, 2);
    }
    assert.equal(find(result, 'source-revocation').rows[2]!.status, 'STALE_RUN');
  }
});

test('revocation with a changed context leaves refusal and later rows unobserved', () => {
  const original = TRAJECTORIES.find(trajectory => trajectory.id === 'source-revocation')!;
  const changed = { ...original, id: 'revocation-with-context-change', frames: original.frames.map((input, index) =>
    index < 2 ? input : { ...input, context: { quiet: true, available: false, proactiveAllowed: false } }) };
  assert.notDeepEqual(changed.frames[1]!.context, changed.frames[2]!.context);
  for (const arm of PROTOCOL.arms) {
    const trial = runTrial(changed, arm);
    assert.deepEqual(trial.rows.map(row => row.contextUnchanged), [true, true, null, null]);
    assert.equal(trial.rows[2]!.status, 'STALE_RUN');
    assert.equal(trial.rows[2]!.frameDigest, digest(changed.frames[2]));
    assert.equal(trial.rows[3]!.status, 'withheld-after-native-refusal');
    assert.equal(trial.usage.backendCalls, 3);
    for (const row of trial.rows.slice(2)) {
      assert.equal(row.latent, null); assert.equal(row.priors, null);
      assert.equal(row.factsUnchanged, true); assert.equal(row.authorityUnchanged, true);
    }
  }
});

test('reset does not refund consumed outcome provenance', () => {
  for (const result of [noState, explicit]) {
    const trial = find(result, 'reset-does-not-refund-source');
    assert.equal(trial.rows[2]!.status, 'BACKGROUND_OUTCOME_SOURCE_REPLAY');
    assert.equal(trial.rows[2]!.priors, null);
  }
});

test('deterministic observations do not include native random identities or execution timings', () => {
  assert.deepEqual(runArm('explicit-state'), explicit);
  assert.ok(!JSON.stringify(explicit).includes('bindingId'));
  assert.throws(() => runArm('GRU' as Arm), /UNIMPLEMENTED_STATE_BACKEND/);
  const changed = { ...explicit, protocol: { ...explicit.protocol, maxFrames: explicit.protocol.maxFrames + 1 } };
  assert.throws(() => compareArms([noState, changed]), /INCOMPARABLE_INPUT_OR_BUDGET/);
  assert.throws(() => compareArms([explicit, noState]), /INCOMPARABLE_TRIAL/);
});

test('invalid, oversized and backward trajectories refuse before evaluation', () => {
  const original = TRAJECTORIES[0]!;
  for (const patch of [
    { atMs: -1 }, { atMs: Number.NaN }, { bodyPressure: 1.01 }, { budgetPressure: -0.01 },
    { operation: 'outcome', sourceOrdinal: 2, outcome: 'tiring' }, { operation: 'invoke-host' },
    { id: 'x'.repeat(1025) },
    { permissions: { mayDispatch: true } },
  ]) {
    const invalid = { ...original, frames: [{ ...original.frames[0]!, ...patch } as Frame] };
    assert.throws(() => runTrial(invalid, 'explicit-state'), /INVALID_SYNTHETIC_TRAJECTORY/);
  }
  assert.throws(() => validateTrajectory({ ...original, frames: [...original.frames, original.frames[0]!] }), /INVALID_SYNTHETIC_TRAJECTORY/);
  assert.throws(() => validateTrajectory({ ...original, frames: Array(17).fill(original.frames[0]) as Frame[] }), /INVALID_SYNTHETIC_TRAJECTORY/);
  assert.throws(() => projectDiagnosticPriors(Number.NaN, 0, 0), /INVALID_OFFLINE_PRIOR_INPUT/);
});

test('common algebra matches the native evaluator on declared valid input but does not relabel no-state as admitted', () => {
  const fixture = createSyntheticFixture([]), channel = { id: 'synthetic-load', unit: 'fixture', calibrationVersion: 'v1',
    low: 0, high: 1, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 100 };
  const owner = new BodyStateOwner({ deviceId: 'offline', clockDomain: 'offline', clock: () => 0, channels: [channel] });
  try {
    const source = { sourceId: 'offline', bootId: 'synthetic' };
    owner.bindSource(source).ingest({ ...source, sequence: 1, observedAtMs: 0, readings: [{ channelId: channel.id, kind: 'value', value: 0.4 }] });
    const freshness = { snapshotClock: { kind: 'monotonic' as const, domain: 'offline', nowMs: 0 }, observedAtMs: 0, validUntilMs: 50 };
    for (const ablation of ['none', 'no-state'] as const) {
      const state = new BackgroundState(fixture.store, fixture.scope, { clock: () => 0, ablation });
      const view = state.read();
      const result = evaluateCognitiveModulation({
        body: { status: 'available', snapshot: owner.snapshot(), freshness,
          binding: { role: 'rest-pressure', normalizedUsage: 'mean-fast-slow', channel } },
        background: { status: 'available', snapshot: view, freshness },
        budget: { status: 'available', freshness, capacity: { calls: 4, tokens: 100 },
          snapshot: { callsRemainingWindow: 3, tokensRemainingWindow: 75, windowResetsAt: 100, lifetimeCalls: 0 } },
      });
      if (ablation === 'no-state') assert.deepEqual(result, { version: explicit.coefficientVersion, status: 'unavailable', source: 'background', reason: 'no-state' });
      else {
        assert.equal(result.status, 'available');
        const projected = projectDiagnosticPriors(view.latent.withdrawal, 0.4, 0.25);
        for (const parameter of PARAMETERS) assert.equal(result.modulation[parameter], projected[parameter]);
      }
    }
  } finally { owner.close(); fixture.close(); }
});

test('normal CLI runs both isolated arms with identical limits and marks future models unimplemented', { timeout: 40_000 }, () => {
  const child = spawnSync(process.execPath, [fileURLToPath(new URL('./run.ts', import.meta.url))],
    { timeout: 35_000, maxBuffer: 2 * PROTOCOL.workerOutputBytes, encoding: 'utf8', windowsHide: true,
      env: { ...process.env, NODE_OPTIONS: '--max-old-space-size-percentage=80' } });
  assert.equal(child.error, undefined); assert.equal(child.status, 0, child.stderr);
  const report = JSON.parse(child.stdout) as ReturnType<typeof compareArms> & { processLimits: { oldSpaceMiBPerArm: number };
    measurements: { execArgv: string[]; inheritedNodeOptionsCleared: boolean }[] };
  assert.deepEqual(report.compared, compareArms([noState, explicit]).compared);
  for (const result of report.results) {
    const rows = result.trials.flatMap(trial => trial.rows);
    assert.equal(rows.filter(row => row.contextUnchanged === null).length, 5);
    assert.equal(rows.filter(row => row.contextUnchanged === true).length, 25);
  }
  assert.equal(report.processLimits.oldSpaceMiBPerArm, PROTOCOL.workerOldSpaceMiB);
  assert.equal(report.measurements.length, 2);
  for (const measurement of report.measurements) {
    assert.deepEqual(measurement.execArgv, [`--max-old-space-size=${PROTOCOL.workerOldSpaceMiB}`]);
    assert.equal(measurement.inheritedNodeOptionsCleared, true);
  }
  assert.equal(digest(report.results[0]!.protocol.futureBackends), digest(PROTOCOL.futureBackends));
});
