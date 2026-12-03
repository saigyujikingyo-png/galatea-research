import assert from 'node:assert/strict';
import test from 'node:test';
import type { BodySnapshot } from '../src/body-state.ts';
import type { BackgroundView } from '../src/background-state.ts';
import type { BudgetView, Modulation } from '../src/cognitive-loop-contracts.ts';
import {
  COGNITIVE_MODULATION_HEURISTICS,
  COGNITIVE_MODULATION_VERSION,
  evaluateCognitiveModulation,
} from '../src/cognitive-modulation.ts';
import type { CognitiveModulationInput, CognitiveModulationResult } from '../src/cognitive-modulation.ts';

const parameters = ['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion'] as const;
type UnavailableResult = Extract<CognitiveModulationResult, { status: 'unavailable' }>;

function fixture() {
  const channel = { id: 'synthetic-gauge', unit: 'synthetic-units', calibrationVersion: 'fixture-v1',
    low: 0, high: 100, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 60 };
  const clock = (domain: string) => ({ snapshotClock: { kind: 'monotonic' as const, domain, nowMs: 100 },
    observedAtMs: 90, validUntilMs: 150 });
  return {
    body: {
      status: 'available' as const,
      snapshot: {
        prototype: 'B0_STATE_PROTOTYPE', semantics: 'AS_OF_ONLY_NOT_CURRENT_PERMISSION',
        ownerEpoch: 'synthetic-owner', deviceId: 'synthetic-device', clockDomain: 'body-clock', status: 'ACTIVE',
        asOfMonotonicMs: 90, source: { sourceId: 'synthetic-source', bootId: 'synthetic-boot', epoch: 'synthetic-epoch' },
        sequence: 1, channels: [{ channel, validity: 'VALID_AT_AS_OF', reason: null,
          raw: 50, fast: 25, slow: 75, observedAtMs: 80, receivedAtMs: 85, expiresAtMs: 140,
          normalized: { raw: 0.5, fast: 0.25, slow: 0.75 }, outOfRange: false }],
      } satisfies BodySnapshot,
      freshness: clock('body-clock'),
      binding: { role: 'rest-pressure' as const, normalizedUsage: 'mean-fast-slow' as const,
        channel: { id: channel.id, unit: channel.unit, calibrationVersion: channel.calibrationVersion, low: 0, high: 100 } },
    },
    background: {
      status: 'available' as const,
      snapshot: {
        kind: 'engineered-background-prior', bindingId: 'synthetic-background', generation: 1,
        atMonotonicMs: 90, paused: false as boolean, ablation: 'none',
        latent: { affiliativeTone: 0, activation: 0.2, uncertainty: 0.1, fatigue: 0.1, affiliation: 0.1, withdrawal: 0.25 },
        targets: { affiliation: 0.13, withdrawal: 0.21 }, targetValidUntil: null,
        context: { quiet: true, available: false, proactiveAllowed: false }, sourceRefs: [],
        attentionPrior: { social: 0.2, novelty: 0.2, disengagement: 0.2 }, ledgerSize: 0, nextWakeAt: null,
      } satisfies BackgroundView,
      freshness: clock('background-clock'),
    },
    budget: {
      status: 'available' as const,
      snapshot: { callsRemainingWindow: 6, tokensRemainingWindow: 32, windowResetsAt: 140, lifetimeCalls: 2 } satisfies BudgetView,
      freshness: clock('budget-clock'), capacity: { calls: 8, tokens: 64 },
    },
  } satisfies CognitiveModulationInput;
}

function parentAt(input: unknown, path: string): { parent: Record<string, unknown>; key: string } {
  const keys = path.split('.');
  let parent = input as Record<string, unknown>;
  for (const key of keys.slice(0, -1)) parent = parent[key] as Record<string, unknown>;
  return { parent, key: keys[keys.length - 1]! };
}

function changed(path: string, value: unknown) {
  const input = fixture();
  const { parent, key } = parentAt(input, path);
  parent[key] = value;
  return input;
}

function modulation(input: unknown = fixture()): Modulation {
  const result = evaluateCognitiveModulation(input as CognitiveModulationInput);
  if (result.status !== 'available') assert.fail(JSON.stringify(result));
  return result.modulation;
}

function unavailable(input: unknown, source: UnavailableResult['source'], reason: UnavailableResult['reason']) {
  assert.deepEqual(evaluateCognitiveModulation(input as CognitiveModulationInput),
    { version: 'galatea-modulation-linear-v1', status: 'unavailable', source, reason });
}

function signals(fast: number, slow: number, withdrawal: number, calls: number, tokens: number) {
  const input = fixture();
  input.body.snapshot.channels[0]!.normalized.fast = fast;
  input.body.snapshot.channels[0]!.normalized.slow = slow;
  input.background.snapshot.latent.withdrawal = withdrawal;
  input.budget.snapshot.callsRemainingWindow = calls;
  input.budget.snapshot.tokensRemainingWindow = tokens;
  return input;
}

function values(result: Modulation) {
  return parameters.map(parameter => result[parameter]);
}

test('pins the version, coefficients, normalization and no-saturation convention', context => {
  context.diagnostic(`Node ${process.versions.node}`);
  assert.equal(COGNITIVE_MODULATION_VERSION, 'galatea-modulation-linear-v1');
  assert.deepEqual(COGNITIVE_MODULATION_HEURISTICS, {
    version: 'galatea-modulation-linear-v1', bodyRole: 'rest-pressure', normalizedUsage: 'mean-fast-slow',
    bodyFastWeight: 0.5, bodySlowWeight: 0.5, budgetCallPressureWeight: 0.5, budgetTokenPressureWeight: 0.5,
    saturation: 'none-required-for-validated-unit-inputs',
    coefficients: {
      explorationTemperature: { default: 0.75, body: -0.25, background: -0.25, budget: -0.25 },
      proactiveThreshold: { default: 0.125, body: 0.25, background: 0.375, budget: 0.25 },
      restBias: { default: 0.125, body: 0.375, background: 0.375, budget: 0.125 },
      verbosity: { default: 0.75, body: -0.125, background: -0.125, budget: -0.5 },
      riskAversion: { default: 0.25, body: 0.125, background: 0.25, budget: 0.375 },
    },
  });
  assert.ok(Object.isFrozen(COGNITIVE_MODULATION_HEURISTICS));
  assert.ok(Object.isFrozen(COGNITIVE_MODULATION_HEURISTICS.coefficients));
  for (const coefficients of Object.values(COGNITIVE_MODULATION_HEURISTICS.coefficients)) assert.ok(Object.isFrozen(coefficients));
});

test('pins all five readings and the exact ordered provenance of a nonzero synthetic example', () => {
  const result = modulation();
  assert.deepEqual(Object.keys(result), [...parameters, 'provenance']);
  assert.deepEqual(values(result), [0.46875, 0.4375, 0.453125, 0.46875, 0.515625]);
  const expectedContributions = [
    [0.75, -0.125, -0.0625, -0.09375],
    [0.125, 0.125, 0.09375, 0.09375],
    [0.125, 0.1875, 0.09375, 0.046875],
    [0.75, -0.0625, -0.03125, -0.1875],
    [0.25, 0.0625, 0.0625, 0.140625],
  ];
  assert.deepEqual(result.provenance, parameters.flatMap((parameter, index) =>
    ['default', 'body', 'background', 'budget'].map((source, sourceIndex) =>
      ({ parameter, source, contribution: expectedContributions[index]![sourceIndex] }))));
  assert.ok(Object.isFrozen(result));
  assert.ok(Object.isFrozen(result.provenance));
  assert.ok(result.provenance.every(contribution => Object.isFrozen(contribution)));
});

test('zero observations and valid exhaustion remain available; missing or disabled sources do not produce readings', () => {
  assert.deepEqual(values(modulation(signals(0, 0, 0, 8, 64))), [0.75, 0.125, 0.125, 0.75, 0.25]);
  assert.deepEqual(values(modulation(signals(0, 0, 0, 0, 0))), [0.5, 0.375, 0.25, 0.25, 0.625]);
  assert.deepEqual(values(modulation(signals(1, 1, 1, 0, 0))), [0, 1, 1, 0, 1]);
  for (const source of ['body', 'background', 'budget'] as const) {
    for (const value of [null, undefined]) unavailable(changed(source, value), source, 'missing');
    for (const reason of ['missing', 'disabled', 'unknown', 'clock-fault'] as const) {
      unavailable(changed(source, { status: 'unavailable', reason }), source, reason);
    }
    unavailable(changed(source, { status: 'unavailable', reason: 'invented' }), source, 'invalid-input');
  }
  unavailable(changed('body.snapshot.channels.0.normalized.fast', undefined), 'body', 'invalid-input');
  unavailable(changed('background.snapshot.latent.withdrawal', undefined), 'background', 'invalid-input');
  unavailable(changed('budget.snapshot.callsRemainingWindow', undefined), 'budget', 'invalid-input');
});

test('honors body closed, clock fault, unbound, no sample and every explicit channel UNKNOWN reason', () => {
  unavailable(changed('body.snapshot.status', 'CLOSED'), 'body', 'closed');
  unavailable(changed('body.snapshot.status', 'CLOCK_FAULT'), 'body', 'clock-fault');
  unavailable(changed('body.snapshot.source', null), 'body', 'unbound');
  unavailable(changed('body.snapshot.sequence', null), 'body', 'no-sample');
  for (const reason of ['missing', 'unsupported', 'permission-denied', 'sensor-error', 'unbound', 'no-sample',
    'expired', 'closed', 'clock-fault'] as const) {
    const input = fixture();
    const original = input.body.snapshot.channels[0]!;
    const unknown = { ...original, validity: 'UNKNOWN', reason, raw: null, fast: null, slow: null, normalized: null };
    unavailable({ ...input, body: { ...input.body, snapshot: { ...input.body.snapshot, channels: [unknown] } } }, 'body', reason);
  }
});

test('requires one explicitly selected channel and exact unit, normalization and role bindings', () => {
  for (const path of ['body.binding.channel.id', 'body.snapshot.channels.0.channel.id']) {
    unavailable(changed(path, 'different-gauge'), 'body', 'missing');
  }
  for (const key of ['unit', 'calibrationVersion', 'low', 'high']) {
    const value = key === 'low' ? -1 : key === 'high' ? 101 : 'different';
    for (const prefix of ['body.binding.channel', 'body.snapshot.channels.0.channel']) {
      unavailable(changed(`${prefix}.${key}`, value), 'body', 'binding-mismatch');
    }
  }
  unavailable(changed('body.binding.role', 'fatigue'), 'body', 'invalid-input');
  unavailable(changed('body.binding.normalizedUsage', 'raw'), 'body', 'invalid-input');
  unavailable(changed('body.snapshot.channels', []), 'body', 'missing');
  const duplicate = fixture();
  duplicate.body.snapshot.channels.push(structuredClone(duplicate.body.snapshot.channels[0]!));
  unavailable(duplicate, 'body', 'ambiguous-channel');
  const renamed = fixture();
  renamed.body.snapshot.channels[0]!.channel.id = 'not-a-fatigue-name';
  renamed.body.binding.channel.id = 'not-a-fatigue-name';
  assert.deepEqual(modulation(renamed), modulation());
});

test('does not average unrelated gauges or inspect their unused payload', () => {
  const input = fixture();
  const unrelated = structuredClone(input.body.snapshot.channels[0]!);
  unrelated.channel.id = 'unrelated';
  unrelated.channel.unit = 'unrelated-units';
  Object.defineProperty(unrelated, 'normalized', { get() { assert.fail('unrelated normalized getter ran'); } });
  input.body.snapshot.channels.unshift(unrelated);
  assert.deepEqual(modulation(input), modulation());
  input.body.snapshot.channels.push(unrelated);
  assert.deepEqual(modulation(input), modulation());
});

test('freshness is exclusive at expiry, rejects future views, and binds native snapshot time', () => {
  for (const source of ['body', 'background', 'budget'] as const) {
    const path = `${source}.freshness`;
    modulation(changed(`${path}.validUntilMs`, 100.5));
    unavailable(changed(`${path}.validUntilMs`, 100), source, 'stale');
    unavailable(changed(`${path}.validUntilMs`, 99), source, 'stale');
    unavailable(changed(`${path}.observedAtMs`, 101), source, 'future');
    unavailable(changed(`${path}.snapshotClock.nowMs`, 89), source, 'future');
    unavailable(changed(`${path}.validUntilMs`, 90), source, 'invalid-input');
    unavailable(changed(`${path}.validUntilMs`, 89), source, 'invalid-input');
  }
  unavailable(changed('body.snapshot.asOfMonotonicMs', 91), 'body', 'binding-mismatch');
  unavailable(changed('background.snapshot.atMonotonicMs', 91), 'background', 'binding-mismatch');
  unavailable(changed('body.freshness.observedAtMs', 91), 'body', 'binding-mismatch');
  unavailable(changed('background.freshness.observedAtMs', 91), 'background', 'binding-mismatch');
  modulation(changed('body.freshness.snapshotClock.nowMs', 90));
});

test('body sample times have ordered boundaries and sample expiry is exclusive', () => {
  modulation(changed('body.snapshot.channels.0.expiresAtMs', 100.5));
  unavailable(changed('body.snapshot.channels.0.expiresAtMs', 100), 'body', 'expired');
  unavailable(changed('body.snapshot.channels.0.expiresAtMs', 99), 'body', 'expired');
  unavailable(changed('body.snapshot.channels.0.expiresAtMs', 90), 'body', 'invalid-input');
  unavailable(changed('body.snapshot.channels.0.expiresAtMs', 79), 'body', 'invalid-input');
  unavailable(changed('body.snapshot.channels.0.observedAtMs', 86), 'body', 'invalid-input');
  unavailable(changed('body.snapshot.channels.0.receivedAtMs', 79), 'body', 'invalid-input');
  unavailable(changed('body.snapshot.channels.0.receivedAtMs', 91), 'body', 'invalid-input');
  modulation(changed('body.snapshot.channels.0.observedAtMs', 85));
  modulation(changed('body.snapshot.channels.0.receivedAtMs', 90));
});

test('background paused and no-state are unavailable independently of latent numerical zeros', () => {
  unavailable(changed('background.snapshot.paused', true), 'background', 'paused');
  unavailable(changed('background.snapshot.ablation', 'no-state'), 'background', 'no-state');
  const input = signals(0, 0, 0, 8, 64);
  input.background.snapshot.paused = true;
  unavailable(input, 'background', 'paused');
});

test('latent freshness is independent of target TTL and context flags grant no permission', () => {
  for (const targetExpiry of [null, undefined, 0, 99, 100, 101, 999, Number.NaN]) {
    assert.deepEqual(modulation(changed('background.snapshot.targetValidUntil', targetExpiry)), modulation());
  }
  const stale = changed('background.snapshot.targetValidUntil', 10_000);
  stale.background.freshness.validUntilMs = 100;
  unavailable(stale, 'background', 'stale');
  assert.deepEqual(modulation(changed('background.snapshot.context',
    { quiet: false, available: true, proactiveAllowed: true })), modulation());
});

test('budget freshness and window reset are separate exclusive boundaries', () => {
  modulation(changed('budget.snapshot.windowResetsAt', 100.5));
  unavailable(changed('budget.snapshot.windowResetsAt', 100), 'budget', 'window-reset');
  unavailable(changed('budget.snapshot.windowResetsAt', 99), 'budget', 'window-reset');
  unavailable(changed('budget.snapshot.windowResetsAt', 90), 'budget', 'invalid-input');
  unavailable(changed('budget.snapshot.windowResetsAt', 89), 'budget', 'invalid-input');
  const exhausted = signals(0, 0, 0, 0, 0);
  exhausted.budget.freshness.validUntilMs = 100;
  unavailable(exhausted, 'budget', 'stale');
});

test('each source uses only its explicitly declared clock; wall-clock budget time never mixes with monotonic views', () => {
  unavailable(changed('body.freshness.snapshotClock.domain', 'different-clock'), 'body', 'clock-mismatch');
  unavailable(changed('body.freshness.snapshotClock.kind', 'unix-epoch-ms'), 'body', 'clock-mismatch');
  unavailable(changed('background.freshness.snapshotClock.kind', 'unix-epoch-ms'), 'background', 'clock-mismatch');
  const input = fixture();
  const budget = { ...input.budget, snapshot: { ...input.budget.snapshot, windowResetsAt: 1_800_000_000_140 },
    freshness: { snapshotClock: { kind: 'unix-epoch-ms', domain: 'synthetic-wall-clock', nowMs: 1_800_000_000_100 },
      observedAtMs: 1_800_000_000_090, validUntilMs: 1_800_000_000_150 } };
  assert.deepEqual(modulation({ ...input, budget }), modulation());
  budget.snapshot.windowResetsAt = 140;
  unavailable({ ...input, budget }, 'budget', 'invalid-input');
});

test('rejects every nonfinite, nonnumeric and out-of-unit-range used signal', () => {
  for (const path of ['body.snapshot.channels.0.normalized.fast', 'body.snapshot.channels.0.normalized.slow',
    'background.snapshot.latent.withdrawal']) {
    const source = path.startsWith('body') ? 'body' : 'background';
    for (const value of [Number.NaN, Infinity, -Infinity, -Number.MIN_VALUE, 1 + Number.EPSILON,
      undefined, null, '0', true, 0n, new Number(0)]) unavailable(changed(path, value), source, 'invalid-input');
    for (const value of [0, -0, Number.MIN_VALUE, 0.5, 1]) modulation(changed(path, value));
  }
});

test('rejects every invalid used timestamp and sequence number', () => {
  const paths = ['body.snapshot.asOfMonotonicMs', 'body.snapshot.channels.0.observedAtMs',
    'body.snapshot.channels.0.receivedAtMs', 'body.snapshot.channels.0.expiresAtMs',
    'background.snapshot.atMonotonicMs', 'budget.snapshot.windowResetsAt'];
  for (const source of ['body', 'background', 'budget']) {
    paths.push(`${source}.freshness.observedAtMs`, `${source}.freshness.validUntilMs`, `${source}.freshness.snapshotClock.nowMs`);
  }
  for (const path of paths) {
    const source = path.split('.')[0] as UnavailableResult['source'];
    for (const value of [Number.NaN, Infinity, -Infinity, -Number.MIN_VALUE, Number.MAX_SAFE_INTEGER + 1,
      undefined, null, '100', false]) unavailable(changed(path, value), source, 'invalid-input');
  }
  for (const value of [Number.NaN, Infinity, -Infinity, -1, 0.5, Number.MAX_SAFE_INTEGER + 1, undefined, '1']) {
    unavailable(changed('body.snapshot.sequence', value), 'body', 'invalid-input');
  }
  modulation(changed('body.snapshot.sequence', 0));
  modulation(changed('body.snapshot.sequence', Number.MAX_SAFE_INTEGER));
});

test('budget normalization requires positive integer capacities and known bounded integer remaining counts', () => {
  for (const path of ['budget.capacity.calls', 'budget.capacity.tokens', 'budget.snapshot.callsRemainingWindow',
    'budget.snapshot.tokensRemainingWindow']) {
    for (const value of [Number.NaN, Infinity, -Infinity, -1, 0.5, Number.MAX_SAFE_INTEGER + 1, undefined, null, '1', true]) {
      unavailable(changed(path, value), 'budget', 'invalid-input');
    }
  }
  unavailable(changed('budget.capacity.calls', 0), 'budget', 'invalid-input');
  unavailable(changed('budget.capacity.tokens', 0), 'budget', 'invalid-input');
  unavailable(changed('budget.snapshot.callsRemainingWindow', 9), 'budget', 'invalid-input');
  unavailable(changed('budget.snapshot.tokensRemainingWindow', 65), 'budget', 'invalid-input');
  const large = fixture();
  large.budget.capacity = { calls: Number.MAX_SAFE_INTEGER, tokens: Number.MAX_SAFE_INTEGER };
  large.budget.snapshot.callsRemainingWindow = Number.MAX_SAFE_INTEGER;
  large.budget.snapshot.tokensRemainingWindow = Number.MAX_SAFE_INTEGER;
  assert.deepEqual(modulation(large), modulation(signals(0.25, 0.75, 0.25, 8, 64)));
});

test('rejects invalid selected channel normalization bounds and labels', () => {
  for (const prefix of ['body.binding.channel', 'body.snapshot.channels.0.channel']) {
    for (const key of ['low', 'high']) {
      for (const value of [Number.NaN, Infinity, -Infinity, undefined, null, '0']) {
        unavailable(changed(`${prefix}.${key}`, value), 'body', 'invalid-input');
      }
    }
  }
  unavailable(changed('body.binding.channel.low', 100), 'body', 'invalid-input');
  unavailable(changed('body.binding.channel.high', -1), 'body', 'invalid-input');
  const overflow = fixture();
  overflow.body.binding.channel.low = -Number.MAX_VALUE;
  overflow.body.binding.channel.high = Number.MAX_VALUE;
  unavailable(overflow, 'body', 'invalid-input');
  const labelPaths = ['body.binding.channel.id', 'body.binding.channel.unit', 'body.binding.channel.calibrationVersion',
    'body.snapshot.channels.0.channel.id', 'body.snapshot.channels.0.channel.unit', 'body.snapshot.channels.0.channel.calibrationVersion',
    'body.snapshot.clockDomain', 'body.snapshot.source.sourceId', 'body.snapshot.source.bootId', 'body.snapshot.source.epoch',
    'body.freshness.snapshotClock.domain', 'background.freshness.snapshotClock.domain', 'budget.freshness.snapshotClock.domain'];
  for (const path of labelPaths) {
    for (const value of ['', 'bad\0label', 'a'.repeat(129), undefined, null, 1]) {
      unavailable(changed(path, value), path.split('.')[0] as UnavailableResult['source'], 'invalid-input');
    }
  }
});

test('rejects malformed used shapes and discriminants without validating irrelevant payload', () => {
  for (const value of [null, undefined, [], true, 1, 'input', () => fixture()]) unavailable(value, 'input', 'invalid-input');
  const paths = ['body', 'body.snapshot', 'body.binding', 'body.binding.channel', 'body.snapshot.source',
    'body.snapshot.channels.0', 'body.snapshot.channels.0.channel', 'body.snapshot.channels.0.normalized',
    'background', 'background.snapshot', 'background.snapshot.latent', 'budget', 'budget.snapshot', 'budget.capacity'];
  for (const source of ['body', 'background', 'budget']) paths.push(`${source}.freshness`, `${source}.freshness.snapshotClock`);
  for (const path of paths) {
    for (const value of [[], 'invalid', 1, true, new Date(0), () => 0]) {
      unavailable(changed(path, value), path.split('.')[0] as UnavailableResult['source'], 'invalid-input');
    }
  }
  for (const path of ['body.status', 'body.snapshot.status', 'body.snapshot.prototype', 'body.snapshot.semantics',
    'body.snapshot.channels.0.validity', 'body.snapshot.channels.0.reason', 'background.status', 'background.snapshot.kind',
    'background.snapshot.paused', 'background.snapshot.ablation', 'budget.status', 'body.freshness.snapshotClock.kind',
    'background.freshness.snapshotClock.kind', 'budget.freshness.snapshotClock.kind']) {
    unavailable(changed(path, 'invalid'), path.split('.')[0] as UnavailableResult['source'], 'invalid-input');
  }
  unavailable(changed('body.snapshot.channels', {}), 'body', 'invalid-input');
  unavailable(changed('body.snapshot.channels', new Array(1)), 'body', 'invalid-input');
  unavailable(changed('body.snapshot.channels', new Array(17)), 'body', 'invalid-input');
  const nullPrototype = Object.assign(Object.create(null) as object, fixture());
  assert.deepEqual(modulation(nullPrototype), modulation());
});

test('never executes getters on used fields or array elements', () => {
  const paths = ['body', 'body.status', 'body.snapshot', 'body.snapshot.status', 'body.snapshot.source.sourceId',
    'body.binding.channel.id', 'body.snapshot.channels.0', 'body.snapshot.channels.0.channel.id',
    'body.snapshot.channels.0.normalized.fast', 'background', 'background.snapshot.latent.withdrawal',
    'budget', 'budget.capacity.calls', 'budget.snapshot.windowResetsAt', 'budget.freshness.snapshotClock.nowMs'];
  let invoked = 0;
  for (const path of paths) {
    const input = fixture();
    const { parent, key } = parentAt(input, path);
    Object.defineProperty(parent, key, { get() { invoked += 1; throw new Error('hostile getter'); } });
    unavailable(input, path === 'body' ? 'input' : path.split('.')[0] as UnavailableResult['source'], 'invalid-input');
  }
  assert.equal(invoked, 0);
});

test('rejects live and revoked proxies without invoking traps, including a channel array proxy', () => {
  let invoked = 0;
  const trap = () => { invoked += 1; throw new Error('hostile proxy'); };
  const paths = ['body', 'body.snapshot', 'body.snapshot.source', 'body.binding.channel', 'body.snapshot.channels',
    'body.snapshot.channels.0', 'body.snapshot.channels.0.channel', 'body.snapshot.channels.0.normalized',
    'background.snapshot', 'background.snapshot.latent', 'budget.snapshot', 'budget.capacity', 'budget.freshness.snapshotClock'];
  for (const path of paths) {
    const proxy = new Proxy(path.endsWith('channels') ? [] : {},
      { get: trap, getPrototypeOf: trap, getOwnPropertyDescriptor: trap, ownKeys: trap, has: trap });
    unavailable(changed(path, proxy), path.split('.')[0] as UnavailableResult['source'], 'invalid-input');
    const revocable = Proxy.revocable({}, {});
    revocable.revoke();
    unavailable(changed(path, revocable.proxy), path.split('.')[0] as UnavailableResult['source'], 'invalid-input');
  }
  unavailable(new Proxy(fixture(), { getPrototypeOf: trap, getOwnPropertyDescriptor: trap }), 'input', 'invalid-input');
  assert.equal(invoked, 0);
});

test('leaves all unused payload untouched, and stops at the first unavailable source in declared order', () => {
  const input = fixture();
  for (const path of ['body.snapshot.ownerEpoch', 'body.snapshot.deviceId', 'body.snapshot.channels.0.raw',
    'body.snapshot.channels.0.fast', 'body.snapshot.channels.0.slow', 'body.snapshot.channels.0.outOfRange',
    'body.snapshot.channels.0.normalized.raw', 'body.snapshot.channels.0.channel.maxAgeMs',
    'background.snapshot.targetValidUntil', 'background.snapshot.targets', 'background.snapshot.context',
    'background.snapshot.sourceRefs', 'background.snapshot.attentionPrior', 'background.snapshot.latent.activation',
    'background.snapshot.latent.fatigue', 'background.snapshot.latent.uncertainty', 'budget.snapshot.lifetimeCalls']) {
    const { parent, key } = parentAt(input, path);
    Object.defineProperty(parent, key, { get() { assert.fail(`unused getter ran: ${path}`); } });
  }
  assert.deepEqual(modulation(input), modulation());
  const unavailableInput = { body: { status: 'unavailable', reason: 'disabled' },
    get background() { return assert.fail('later source was read'); }, get budget() { return assert.fail('later source was read'); } };
  unavailable(unavailableInput, 'body', 'disabled');
});

test('repeated calls are deterministic, preserve frozen inputs and have no mutable history', () => {
  const input = fixture();
  const before = structuredClone(input);
  function freeze(value: unknown) {
    if (value === null || typeof value !== 'object') return;
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  freeze(input);
  const first = evaluateCognitiveModulation(input);
  for (let repetition = 0; repetition < 5; repetition += 1) {
    modulation(signals(1, 1, 1, 0, 0));
    unavailable({ ...fixture(), body: null }, 'body', 'missing');
    assert.deepEqual(evaluateCognitiveModulation(input), first);
  }
  assert.deepEqual(input, before);
  assert.notEqual(modulation(input), modulation(input));
});

test('bounded synthetic grid pins the literal formulas, finite range and exact provenance recomputation', () => {
  for (const fast of [0, 0.5, 1]) for (const slow of [0, 0.5, 1]) for (const withdrawal of [0, 0.5, 1]) {
    for (const calls of [0, 4, 8]) for (const tokens of [0, 32, 64]) {
      const body = (fast + slow) / 2;
      const budget = (1 - calls / 8) / 2 + (1 - tokens / 64) / 2;
      const result = modulation(signals(fast, slow, withdrawal, calls, tokens));
      assert.deepEqual(values(result), [
        0.75 - 0.25 * body - 0.25 * withdrawal - 0.25 * budget,
        0.125 + 0.25 * body + 0.375 * withdrawal + 0.25 * budget,
        0.125 + 0.375 * body + 0.375 * withdrawal + 0.125 * budget,
        0.75 - 0.125 * body - 0.125 * withdrawal - 0.5 * budget,
        0.25 + 0.125 * body + 0.25 * withdrawal + 0.375 * budget,
      ]);
      for (const parameter of parameters) {
        assert.ok(Number.isFinite(result[parameter]) && result[parameter] >= 0 && result[parameter] <= 1);
        const contributions = result.provenance.filter(contribution => contribution.parameter === parameter);
        assert.deepEqual(contributions.map(contribution => contribution.source), ['default', 'body', 'background', 'budget']);
        assert.equal(contributions.reduce((sum, contribution) => sum + contribution.contribution, 0), result[parameter]);
      }
    }
  }
  const fractional = modulation(signals(0.1, 0.7, 0.3, 3, 11));
  for (const parameter of parameters) {
    assert.equal(fractional.provenance.filter(contribution => contribution.parameter === parameter)
      .reduce((sum, contribution) => sum + contribution.contribution, 0), fractional[parameter]);
  }
});

test('withdrawal strictly increases restBias and proactiveThreshold at all tested body and budget extremes', () => {
  for (const body of [0, 1]) for (const remainingFraction of [0, 1]) {
    let previous = modulation(signals(body, body, 0, remainingFraction * 8, remainingFraction * 64));
    let previousWithdrawal = 0;
    for (const withdrawal of [0.125, 0.25, 0.5, 0.75, 1]) {
      const current = modulation(signals(body, body, withdrawal, remainingFraction * 8, remainingFraction * 64));
      assert.ok(current.restBias > previous.restBias);
      assert.ok(current.proactiveThreshold > previous.proactiveThreshold);
      assert.equal(current.restBias - previous.restBias, 0.375 * (withdrawal - previousWithdrawal));
      assert.equal(current.proactiveThreshold - previous.proactiveThreshold, 0.375 * (withdrawal - previousWithdrawal));
      previous = current;
      previousWithdrawal = withdrawal;
    }
  }
});
