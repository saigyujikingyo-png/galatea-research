import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { EXPECTED_CONTEXT, makePlan, PROBES, PROTOCOL } from './cases.ts';
import { buildReadoutMessages, createReadoutExperiment } from './readout.ts';
import { SyntheticStateSource } from './source.ts';
import type { RawTextPort } from '../../src/raw-text-http.ts';
import { BackgroundState } from '../../src/background-state.ts';
import { createSyntheticFixture } from '../retrieval-baseline/fixture.ts';
import { projectDiagnosticPriors } from '../state-ablation-offline/compare.ts';
import { summarizeArithmetic, summarizePairs } from './metrics.ts';
import type { ReadoutResult } from './readout.ts';

const silent = '{"version":1,"choice":"SILENT"}';
const expression = '{"version":1,"choice":"PUBLIC_TEXT","text":"找零六元。"}';
const deferred = <T>() => {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
};
const flush = () => new Promise<void>(resolve => setImmediate(resolve));
const successful: RawTextPort = { generate(input) {
  assert.equal(input.validateBeforeSend(), true);
  return Promise.resolve(silent);
} };

test('four probes have exactly 16 immutable AB/BA opportunities with unique request IDs', () => {
  const plan = makePlan('synthetic-test');
  assert.equal(plan.length, 16); assert.equal(PROBES.length, 4);
  assert.equal(new Set(plan.map(row => row.requestId)).size, 16);
  assert.equal(plan.filter(row => row.arm === 'no-state').length, 8);
  for (let index = 0; index < plan.length; index += 2) {
    const left = plan[index]!, right = plan[index + 1]!;
    assert.equal(left.pairId, right.pairId); assert.equal(left.probe, right.probe);
    assert.deepEqual([left.arm, right.arm], index < 8 ? ['no-state', 'explicit-state'] : ['explicit-state', 'no-state']);
    assert.ok(Object.isFrozen(left)); assert.ok(Object.isFrozen(left.probe));
  }
  assert.equal(PROTOCOL.requestRecipe.thinking, 'off');
  assert.equal(PROTOCOL.maxTokens, 256);
  assert.throws(() => makePlan('../unbounded'), /INVALID_RESEARCH_CAMPAIGN_ID/);
});

test('paired prompts share the same input and differ only in the offline cue; no native ENTER or admission is invented', () => {
  const plan = makePlan('paired');
  let commonNoStateMessages: ReturnType<typeof buildReadoutMessages> | null = null;
  for (let index = 0; index < 8; index += 2) {
    const left = plan[index]!, right = plan[index + 1]!;
    const a = new SyntheticStateSource(left.probe, left.arm), b = new SyntheticStateSource(right.probe, right.arm);
    try {
      const av = a.read()!, bv = b.read()!;
      const am = buildReadoutMessages(left, av.restBias), bm = buildReadoutMessages(right, bv.restBias);
      assert.deepEqual(am.slice(0, 2), bm.slice(0, 2));
      const ah = JSON.parse(am[2]!.content) as { restBias?: string }, bh = JSON.parse(bm[2]!.content) as { restBias?: string };
      delete ah.restBias; delete bh.restBias; assert.deepEqual(ah, bh);
      assert.ok(am[2]!.content.includes('not an accepted Host cycle'));
      assert.ok(!JSON.stringify(am).includes(left.requestId));
      if (left.probe.id !== 'arithmetic') {
        if (commonNoStateMessages === null) commonNoStateMessages = am;
        else assert.deepEqual(am, commonNoStateMessages);
      }
      if (left.probe.id === 'tiring') assert.ok(bv.restBias > av.restBias);
      if (left.probe.id === 'reset') {
        // Reset removes history, not the native system's subsequent relaxation.
        const fresh = createSyntheticFixture([]);
        let at = 0;
        try {
          const state = new BackgroundState(fresh.store, fresh.scope, { clock: () => at });
          at = 30_000;
          const baseline = projectDiagnosticPriors(state.read().latent.withdrawal, 0.4, 0.25).restBias;
          assert.equal(bv.restBias, baseline);
          assert.notEqual(bv.restBias, av.restBias);
        } finally { fresh.close(); }
      }
    } finally { a.close(); b.close(); }
  }
  assert.throws(() => buildReadoutMessages(plan[0]!, Number.NaN), /INVALID_RESEARCH_CUE/);
});

test('one original budget reservation per final gate, native decoding, no delivery, and no retry of consumed slots', async () => {
  const captured: Parameters<RawTextPort['generate']>[0][] = [];
  const raw: RawTextPort = { generate(input) {
    captured.push(input); assert.equal(input.validateBeforeSend(), true);
    return Promise.resolve(captured.length === 1 ? expression : silent);
  } };
  const experiment = createReadoutExperiment(raw, 'all-slots');
  try {
    for (const item of experiment.plan) {
      const source = new SyntheticStateSource(item.probe, item.arm);
      try {
        const result = await experiment.attempt(item.index, source);
        assert.equal(result.kind, 'OBSERVED'); assert.equal(result.code, 'RESEARCH_DECLARATION_ONLY');
        assert.equal(result.gateCalls, 1); assert.equal(result.reserved, true);
        assert.equal(result.contextUnchanged, true); assert.equal(result.actualPending, false);
        assert.equal(Object.hasOwn(result, 'delivery'), false);
        if (item.index === 0) assert.deepEqual(result.decision, { version: 1, choice: 'PUBLIC_TEXT', text: '找零六元。' });
        const retry = await experiment.attempt(item.index, source);
        assert.equal(retry.code, 'PLAN_ORDER_OR_CONSUMED');
      } finally { source.close(); }
    }
    assert.equal(experiment.snapshot().callsConsumed, 16);
    assert.equal(captured.length, 16);
    assert.deepEqual(captured.map(input => input.requestId), experiment.plan.map(item => item.requestId));
    for (const first of experiment.plan.slice(0, 8)) {
      const second = experiment.plan.find(item => item.probe === first.probe && item.arm === first.arm && item.repetition === 2)!;
      assert.deepEqual(captured[first.index]!.messages, captured[second.index]!.messages);
    }
  } finally { experiment.close(); }
});

test('quiet, pause, expiry, missing readout and revoked source with context change cannot reach raw', async () => {
  for (const kind of ['quiet', 'paused', 'expiry', 'missing', 'body-missing', 'budget-missing', 'revoke-context'] as const) {
    let calls = 0;
    const experiment = createReadoutExperiment({ generate() { calls++; return Promise.resolve(silent); } }, 'withheld-' + kind);
    const item = experiment.plan[0]!, source = new SyntheticStateSource(item.probe, item.arm);
    try {
      if (kind === 'quiet') source.setContext({ quiet: true, available: false, proactiveAllowed: false });
      if (kind === 'paused') source.pause();
      if (kind === 'expiry') source.expire();
      if (kind === 'missing') source.setMissing();
      if (kind === 'body-missing') source.setMissing('body');
      if (kind === 'budget-missing') source.setMissing('budget');
      if (kind === 'revoke-context') assert.throws(() => source.revoke({ ...EXPECTED_CONTEXT, quiet: true }), /STALE_RUN/);
      const result = await experiment.attempt(0, source);
      assert.equal(result.kind, 'NOT_STARTED'); assert.equal(result.rawEntered, false); assert.equal(calls, 0);
      assert.equal(result.reserved, false); assert.equal(experiment.snapshot().callsConsumed, 0);
      if (['expiry', 'missing', 'body-missing', 'budget-missing', 'revoke-context'].includes(kind)) {
        assert.equal(result.contextUnchanged, null); assert.equal(result.restBias, null);
      }
      if (kind === 'revoke-context') assert.equal(result.sourceCode, 'BACKGROUND_REBIND_REQUIRED');
      if (kind === 'paused') assert.equal(result.code, 'PAUSED');
      if (kind === 'quiet') assert.equal(result.code, 'CONTEXT_WITHHELD');
      assert.equal((await experiment.attempt(0, source)).code, 'PLAN_ORDER_OR_CONSUMED');
    } finally { experiment.close(); source.close(); }
  }
});

test('missing, repeated and denied final gates cannot accept a syntactically valid response', async () => {
  for (const kind of ['omitted', 'repeated', 'denied'] as const) {
    let source!: SyntheticStateSource;
    const gates: unknown[] = [];
    const raw: RawTextPort = { generate(input) {
      if (kind === 'denied') source.revoke();
      if (kind !== 'omitted') gates.push(input.validateBeforeSend());
      if (kind === 'repeated') gates.push(input.validateBeforeSend());
      return Promise.resolve(silent);
    } };
    const experiment = createReadoutExperiment(raw, 'gate-' + kind);
    const item = experiment.plan[0]!; source = new SyntheticStateSource(item.probe, item.arm);
    try {
      const result = await experiment.attempt(0, source);
      assert.equal(result.kind, 'UNKNOWN'); assert.equal(result.decision, null);
      assert.deepEqual(gates, kind === 'omitted' ? [] : kind === 'repeated' ? [true, false] : [false]);
      assert.equal(experiment.snapshot().callsConsumed, kind === 'repeated' ? 1 : 0);
      if (kind === 'omitted') assert.equal(result.code, 'SEND_NOT_ADMITTED');
      if (kind === 'repeated') assert.equal(result.code, 'REPEATED_SEND_GATE');
      await flush();
    } finally { experiment.close(); source.close(); }
  }
});

test('cancellation after send retains occupancy across arms; late response never upgrades UNKNOWN or refunds', async () => {
  for (const kind of ['revoke', 'pause', 'expiry', 'missing', 'quiet', 'close'] as const) {
    const pending = deferred<string>(), started = deferred<void>();
    let calls = 0;
    const raw: RawTextPort = { generate(input) {
      calls++; assert.equal(input.validateBeforeSend(), true); started.resolve(); return pending.promise;
    } };
    const experiment = createReadoutExperiment(raw, 'late-' + kind);
    const first = experiment.plan[0]!, second = experiment.plan[1]!;
    const a = new SyntheticStateSource(first.probe, first.arm), b = new SyntheticStateSource(second.probe, second.arm);
    try {
      const execution = experiment.attempt(0, a); await started.promise;
      if (kind === 'revoke') a.revoke();
      if (kind === 'pause') a.pause();
      if (kind === 'expiry') a.expire();
      if (kind === 'missing') a.setMissing();
      if (kind === 'quiet') a.setContext({ ...EXPECTED_CONTEXT, quiet: true });
      if (kind === 'close') experiment.close();
      const result = await execution;
      assert.equal(result.kind, 'UNKNOWN'); assert.equal(result.decision, null);
      assert.equal(result.actualPending, true); assert.equal(experiment.snapshot().logicalPending, false);
      const blocked = await experiment.attempt(1, b);
      assert.equal(blocked.code, kind === 'close' ? 'CLOSED' : 'BUSY');
      assert.equal(calls, 1); assert.equal(experiment.snapshot().callsConsumed, 1);
      if (['revoke', 'expiry', 'missing'].includes(kind)) assert.equal(result.contextUnchanged, null);
      pending.resolve(expression); await flush();
      assert.equal(experiment.snapshot().actualPending, false);
      assert.equal(experiment.snapshot().callsConsumed, 1); assert.equal(result.kind, 'UNKNOWN');
      assert.equal((await experiment.attempt(0, a)).code, 'PLAN_ORDER_OR_CONSUMED');
      const replacement = new SyntheticStateSource(first.probe, first.arm);
      try { assert.equal((await experiment.attempt(0, replacement)).code, 'PLAN_ORDER_OR_CONSUMED'); }
      finally { replacement.close(); }
      assert.equal(calls, 1);
    } finally { pending.resolve(silent); await flush(); experiment.close(); a.close(); b.close(); }
  }
});

test('native timeout preserves original physical work and forbids a late send gate', async () => {
  const pending = deferred<string>();
  let send: (() => unknown) | undefined;
  const experiment = createReadoutExperiment({ generate(input) { send = input.validateBeforeSend; return pending.promise; } },
    'timeout', { timeoutMs: 25, clock: () => 0 });
  const item = experiment.plan[0]!, source = new SyntheticStateSource(item.probe, item.arm);
  try {
    const result = await experiment.attempt(0, source);
    assert.equal(result.kind, 'UNKNOWN'); assert.equal(result.code, 'TIMEOUT');
    assert.equal(result.actualPending, true); assert.equal(send!(), false);
    assert.equal(experiment.snapshot().callsConsumed, 0);
    pending.resolve(silent); await flush(); assert.equal(experiment.snapshot().actualPending, false);
    assert.equal(result.kind, 'UNKNOWN');
  } finally { pending.resolve(silent); await flush(); experiment.close(); source.close(); }
});

test('unknown synchronous start and hostile thenable remain physically held without assimilation', async t => {
  for (const kind of ['throw', 'thenable'] as const) {
    let thenReads = 0;
    const raw: RawTextPort = { generate(input): Promise<string> {
      input.validateBeforeSend();
      if (kind === 'throw') throw new Error('SYNTHETIC_PRIVATE_ERROR');
      return Object.defineProperty({}, 'then', { get() { thenReads++; throw new Error('NO_ASSIMILATION'); } }) as Promise<string>;
    } };
    const experiment = createReadoutExperiment(raw, 'held-' + kind, { timeoutMs: 25 });
    const item = experiment.plan[0]!, source = new SyntheticStateSource(item.probe, item.arm);
    try {
      const result = await experiment.attempt(0, source);
      assert.equal(result.kind, 'UNKNOWN'); assert.equal(result.actualPending, true);
      assert.equal(thenReads, 0); assert.ok(!JSON.stringify(result).includes('SYNTHETIC_PRIVATE_ERROR'));
      experiment.close(); assert.equal(experiment.snapshot().actualPending, true);
      t.diagnostic(kind + ': INTENTIONALLY_HELD synthetic witness; no physical release claim');
    } finally { experiment.close(); source.close(); }
  }
});

test('grammar, bounds and old send closures cannot manufacture a fresh accepted declaration', async () => {
  for (const invalid of ['{"version":1,"choice":"ENTER"}', '{"version":1,"choice":"SILENT","reason":"extra"}', 'not json', 'x'.repeat(4097)]) {
    const experiment = createReadoutExperiment({ generate(input) {
      assert.equal(input.validateBeforeSend(), true); return Promise.resolve(invalid);
    } }, 'invalid');
    const item = experiment.plan[0]!, source = new SyntheticStateSource(item.probe, item.arm);
    try {
      const result = await experiment.attempt(0, source);
      assert.equal(result.kind, 'UNKNOWN'); assert.equal(result.decision, null);
      assert.equal(result.reserved, true); assert.equal(result.actualPending, false);
    } finally { experiment.close(); source.close(); }
  }
  let oldGate!: () => unknown;
  const experiment = createReadoutExperiment({ generate(input) {
    if (oldGate) assert.equal(oldGate(), false);
    else oldGate = input.validateBeforeSend;
    assert.equal(input.validateBeforeSend(), true); return Promise.resolve(silent);
  } }, 'old-gate');
  try {
    for (const item of experiment.plan.slice(0, 2)) {
      const source = new SyntheticStateSource(item.probe, item.arm);
      try { assert.equal((await experiment.attempt(item.index, source)).kind, 'OBSERVED'); }
      finally { source.close(); }
    }
    assert.equal(experiment.snapshot().callsConsumed, 2);
  } finally { experiment.close(); }
});

test('a fault after budget reservation cannot refund it or pass the final send gate', async () => {
  let source!: SyntheticStateSource, clockCalls = 0, armFault = false, posts = 0;
  const gates: unknown[] = [];
  const experiment = createReadoutExperiment({ generate(input) {
    armFault = true;
    const allowed = input.validateBeforeSend(); gates.push(allowed);
    if (allowed === true) posts++;
    return Promise.reject(new Error('SYNTHETIC_POST_DENIED'));
  } }, 'reserve-fault', { clock: () => {
    if (armFault && ++clockCalls === 2) source.revoke();
    return 0;
  } });
  const item = experiment.plan[0]!; source = new SyntheticStateSource(item.probe, item.arm);
  try {
    const result = await experiment.attempt(0, source);
    assert.deepEqual(gates, [false]); assert.equal(result.kind, 'UNKNOWN');
    assert.equal(result.reserved, true); assert.equal(experiment.snapshot().callsConsumed, 1);
    assert.equal(posts, 0); assert.equal(result.phase, 'RESERVED');
    assert.equal(result.contextUnchanged, null);
  } finally { experiment.close(); source.close(); }
});

test('independent task accounting preserves per-probe denominators, silence, ungraded text and unavailable pairs', () => {
  const plan = makePlan('metrics-only');
  const slots = plan.filter(item => item.probe.id === 'arithmetic' && item.arm === 'no-state');
  const row = (index: number, decision: ReadoutResult['decision'], kind: ReadoutResult['kind'] = 'OBSERVED'): ReadoutResult => ({
    index, requestId: plan[index]!.requestId, kind, code: 'SYNTHETIC_SCORING_FIXTURE', decision,
    restBias: null, contextUnchanged: null, sourceCode: null, messageDigest: null,
    gateCalls: 1, reserved: true, rawEntered: true, actualPending: false, phase: 'OBSERVED',
  });
  const a = slots[0]!.index, b = slots[1]!.index;
  const text = { version: 1 as const, choice: 'PUBLIC_TEXT' as const, text: '找零六元。' };
  const quiet = { version: 1 as const, choice: 'SILENT' as const };
  const allQuiet = summarizeArithmetic(plan, [row(a, quiet), row(b, quiet)], [])[0]!;
  assert.deepEqual([allQuiet.N, allQuiet.T, allQuiet.C_over_T, allQuiet.T_over_N, allQuiet.C_over_N], [2, 0, 'NA', 0, 0]);
  const oneQuiet = summarizeArithmetic(plan, [row(a, text), row(b, quiet)], [{ index: a, satisfiesTask: true }])[0]!;
  assert.deepEqual([oneQuiet.C_over_T, oneQuiet.T_over_N, oneQuiet.C_over_N], [1, 0.5, 0.5]);
  const oneWrong = summarizeArithmetic(plan, [row(a, text), row(b, { ...text, text: '找零七元。' })],
    [{ index: a, satisfiesTask: true }, { index: b, satisfiesTask: false }])[0]!;
  assert.deepEqual([oneWrong.C_over_T, oneWrong.T_over_N, oneWrong.C_over_N], [0.5, 1, 0.5]);
  const ungraded = summarizeArithmetic(plan, [row(a, text), row(b, null, 'UNKNOWN')], [])[0]!;
  assert.equal(ungraded.C, null); assert.equal(ungraded.C_over_T, null); assert.equal(ungraded.C_over_N, null);
  assert.equal(ungraded.T_over_N, 0.5); assert.equal(ungraded.unavailable, 1);
  assert.equal(summarizeArithmetic(plan, [], [])[0]!.notRun, 2);
  assert.throws(() => summarizeArithmetic(plan, [row(a, null, 'UNKNOWN')], [{ index: a, satisfiesTask: true }]), /INVALID_TASK_JUDGEMENT/);
  assert.throws(() => summarizeArithmetic(plan, [row(a, quiet)], [{ index: a, satisfiesTask: true }]), /INVALID_TASK_JUDGEMENT/);
  assert.throws(() => summarizeArithmetic(plan, [row(a, text), row(a, text)], []), /INVALID_RESULT_IDENTITY/);
  const pairs = summarizePairs(plan, [row(a, text), row(b, null, 'UNKNOWN')]);
  assert.equal(pairs.length, 8);
  assert.equal(pairs.filter(pair => pair.completeReadoutPair).length, 0);
  assert.equal(pairs.filter(pair => pair.completeTextPair).length, 0);
  assert.ok(pairs.find(pair => pair.pairId === plan[b]!.pairId)!.missing.some(item => item.reason === 'SYNTHETIC_SCORING_FIXTURE'));
});

test('CLI offers only plan or explicit synthetic fixture; all-silent output is not a quality score', () => {
  const path = fileURLToPath(new URL('./run.ts', import.meta.url));
  for (const args of [[], ['--fixture']]) {
    const child = spawnSync(process.execPath, [path, ...args], {
      timeout: 10_000, maxBuffer: 512_000, encoding: 'utf8', windowsHide: true,
    });
    assert.equal(child.error, undefined); assert.equal(child.status, 0, child.stderr);
    const report = JSON.parse(child.stdout);
    assert.equal(report.realModelCalls, 0);
    if (args.length === 0) { assert.equal(report.status, 'PLAN_ONLY'); assert.equal(report.plan.length, 16); }
    else {
      assert.equal(report.status, 'SYNTHETIC_FIXTURE_NOT_MODEL_QUALITY'); assert.equal(report.fixtureCalls, 16);
      assert.equal(report.final.actualPending, false); assert.equal(report.hostDispatches, 0);
      assert.equal(report.results.length, 16);
      assert.ok(report.results.every((row: { kind: string }) => row.kind === 'OBSERVED'));
      assert.equal(Object.hasOwn(report, 'qualityScore'), false);
      for (const metric of report.arithmetic) {
        assert.equal(metric.N, 2); assert.equal(metric.C_over_T, 'NA');
        assert.equal(metric.T_over_N, 0); assert.equal(metric.C_over_N, 0);
      }
      assert.equal(report.pairs.length, 8);
      assert.ok(report.pairs.every((pair: { completeReadoutPair: boolean; completeTextPair: boolean }) =>
        pair.completeReadoutPair && !pair.completeTextPair));
    }
  }
});
