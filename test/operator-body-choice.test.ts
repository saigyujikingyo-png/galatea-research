import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { Server } from 'node:net';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel } from '../src/body-state.ts';
import type { BodyChoiceContextConfig } from '../src/body-choice-context.ts';
import { createManualLiveChoiceClock, systemWall } from '../src/passive-time.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { createOwnedTextInstanceOperator, createTextInstanceOperator, createTextInstanceOperatorWithDiagnostics,
  TEXT_INSTANCE_MODEL_BASELINE, TextInstanceOperatorError } from '../src/text-instance-operator.ts';
import type { TextInstanceOperator, TextInstanceOperatorConfig, TextInstanceOperatorLaunchConfig } from '../src/text-instance-operator.ts';
import { admission, configFor, freePort, provision, rejectsWith, tempRoot } from './fixtures/text-instance-launcher-child.ts';

// Depends on the Body choice helper and native consumer being integrated together.
// No standalone acceptance: these synthetic tests/typechecks have not been run.
// After integration, user only: node --test --test-concurrency=1 test/operator-body-choice.test.ts
// Separately, user only: npm run typecheck. Use an isolated TEMP/TMP/TMPDIR outside synced source.
const kinds = ['default', 'diagnostic', 'owned'] as const;
type FactoryKind = typeof kinds[number];
const configuration = (): TextInstanceOperatorConfig => ({
  model: { repository: TEXT_INSTANCE_MODEL_BASELINE, revision: 'unknown', adapter: { kind: 'unknown' } },
  backend: { kind: 'vllm', version: 'unknown', precision: {
    weightStorage: 'nvfp4', compute: 'unknown', kvCache: 'unknown', ssmState: 'unknown',
  } },
  http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', model: 'synthetic-operator-body',
    protocol: 'openai-chat-completions', maxTokens: 256 },
});
function operatorFor(kind: FactoryKind, forbidden: () => never): TextInstanceOperator {
  if (kind === 'owned') return createOwnedTextInstanceOperator(configuration(), {
    generation: new AbortController().signal, prepare: async () => forbidden(),
  });
  return (kind === 'diagnostic' ? createTextInstanceOperatorWithDiagnostics : createTextInstanceOperator)(configuration(), { fetch: forbidden });
}
function bodyFixture(t: TestContext) {
  let ownerClockCalls = 0, sampleCallbacks = 0;
  const clock = createManualLiveChoiceClock(10, () => { sampleCallbacks++; });
  const channel: BodyChannel = { id: 'synthetic-temperature', unit: 'degC', calibrationVersion: 'fixture-v1',
    low: 0, high: 100, fastTauMs: 10, slowTauMs: 20, maxAgeMs: 100 };
  const owner = new BodyStateOwner({ deviceId: 'synthetic-body-device', clockDomain: 'synthetic-monotonic',
    clock: () => { ownerClockCalls++; return clock.read(); }, channels: [channel] });
  t.after(() => owner.close());
  const identity = { sourceId: 'synthetic-body-source', bootId: 'synthetic-body-boot' };
  const publisher = owner.bindSource(identity);
  publisher.ingest({ ...identity, sequence: 1, observedAtMs: 10,
    readings: [{ channelId: channel.id, kind: 'value', value: 80 }] });
  const snapshot = owner.snapshot(); assert(snapshot.source);
  const config: BodyChoiceContextConfig = { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner,
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, sourceId: snapshot.source.sourceId,
      bootId: snapshot.source.bootId, sourceEpoch: snapshot.source.epoch, clockDomain: snapshot.clockDomain },
    channel: { ...channel }, clock: clock.sample };
  return { owner, config, clock, counts: () => ({ ownerClockCalls, sampleCallbacks }) };
}
function fixture(t: TestContext) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), instances: TextInstance[] = [];
  t.diagnostic('RETAINED_SYNTHETIC_ROOT=' + root);
  t.after(async () => { try { for (const instance of instances) await instance.close(); } finally { memory.close(); } });
  return { root, memory,
    async config(mode: 'create' | 'open' = 'create', scopeId: string | null = null): Promise<TextInstanceOperatorLaunchConfig> {
      const { raw: _unused, ...config } = configFor({ root, keys, memory, mode, scopeId, port: await freePort(),
        raw: { generate() { throw new Error('UNUSED_FIXTURE_RAW'); } } });
      return config;
    },
    async launch(operator: TextInstanceOperator, config: TextInstanceOperatorLaunchConfig) {
      const instance = await operator.launch(config); instances.push(instance); return instance;
    },
  };
}

for (const kind of kinds) test(`${kind}: omitted and explicit Body config preserve state without clock callbacks or raw effects`, async t => {
  let rawEffects = 0;
  const forbidden = (): never => { rawEffects++; throw new Error('UNPLANNED_RAW'); };
  const f = fixture(t), body = bodyFixture(t), before = body.owner.snapshot(), counts = body.counts();
  const operator = operatorFor(kind, forbidden), binding = operator.binding;
  assert.deepEqual(body.counts(), counts);
  provision(f.root);
  const plainConfig = await f.config(); assert.equal(Object.hasOwn(plainConfig, 'bodyChoice'), false);
  const plain = await f.launch(operator, plainConfig);
  assert.equal(plain.snapshot().live.state, 'AWAY'); assert.equal(plain.snapshot().live.callsConsumed, 0);
  const scopeId = plain.descriptor.scopeId;
  await plain.close();
  const config: TextInstanceOperatorLaunchConfig = { ...await f.config('open', scopeId), bodyChoice: body.config };
  const instance = await f.launch(operator, Object.assign(Object.create(null), config));
  assert(Object.isFrozen(instance)); assert.equal(typeof instance.considerSevenWithBody, 'function');
  assert.equal(instance.descriptor.scopeId, scopeId);
  assert.equal(instance.snapshot().live.state, 'AWAY'); assert.equal(instance.snapshot().live.callsConsumed, 0);
  assert.strictEqual(operator.binding, binding); assert.equal(binding.backendEvidence, 'NOT_VERIFIED');
  assert.equal(rawEffects, 0); assert.deepEqual(body.counts(), counts); assert.deepEqual(body.owner.snapshot(), before);
  await instance.close();
  assert.equal(rawEffects, 0); assert.deepEqual(body.counts(), counts); assert.deepEqual(body.owner.snapshot(), before);
});

test('Body config retains operator/launcher rejection layers with zero traps, clock callbacks or side effects', async t => {
  const f = fixture(t), base = await f.config(), body = bodyFixture(t), declared = body.config;
  const before = body.owner.snapshot(), counts = body.counts();
  let effects = 0, traps = 0, arbitraryClockCalls = 0;
  const forbidden = (): never => { effects++; throw new Error('UNPLANNED_EFFECT'); };
  const trap = (): never => { traps++; throw new Error('UNPLANNED_TRAP'); };
  const arbitraryClock = (): number => { arbitraryClockCalls++; return 10; };
  const proxy = <T extends object>(value: T): T => new Proxy(value, {
    get: trap, getPrototypeOf: trap, getOwnPropertyDescriptor: trap, ownKeys: trap, apply: trap,
  });
  t.mock.method(globalThis, 'fetch', forbidden); t.mock.method(Server.prototype, 'listen', forbidden);
  t.mock.method(LocalSqliteAuthority, 'create', forbidden); t.mock.method(LocalSqliteAuthority, 'open', forbidden);
  t.mock.method(AnchoredVault, 'create', forbidden); t.mock.method(AnchoredVault, 'open', forbidden);
  const valid = { ...base, memory: { ...f.memory, check: forbidden }, bodyChoice: declared };
  const roots: readonly [string, unknown][] = [
    ['root proxy', proxy(valid)],
    ['Body getter', Object.defineProperty({ ...valid }, 'bodyChoice', { enumerable: true, get: trap })],
    ['hidden Body', Object.defineProperty({ ...valid }, 'bodyChoice', { enumerable: false, value: declared })],
    ['unknown root key', { ...valid, automaticBody: true }],
    ['symbol root key', { ...valid, [Symbol('Body')]: declared }],
    ['raw injection', { ...valid, raw: { generate: forbidden } }],
  ];
  const { clock: _clock, ...missingClock } = declared;
  const { unit: _unit, ...missingUnit } = declared.channel;
  const nested: readonly [string, unknown][] = [
    ['own undefined', undefined], ['null', null], ['Body proxy', proxy(declared)],
    ['wrong purpose', { ...declared, purpose: 'AUTOMATIC_BODY_CHOICE' }],
    ['extra key', { ...declared, automatic: true }], ['missing clock', missingClock],
    ['system wall', { ...declared, clock: systemWall }],
    ['unregistered clock', { ...declared, clock: arbitraryClock }],
    ['clock proxy', { ...declared, clock: proxy(declared.clock) }],
    ['clock getter', Object.defineProperty({ ...declared }, 'clock', { enumerable: true, get: trap })],
    ['owner proxy', { ...declared, owner: proxy(body.owner) }],
    ['non-native owner', { ...declared, owner: {} }],
    ['missing channel unit', { ...declared, channel: missingUnit }],
    ['invalid channel range', { ...declared, channel: { ...declared.channel, high: declared.channel.low } }],
    ['extra binding key', { ...declared, expected: { ...declared.expected, permission: true } }],
    ['binding getter', { ...declared, expected: Object.defineProperty({ ...declared.expected }, 'sourceEpoch',
      { enumerable: true, get: trap }) }],
  ];
  for (const kind of kinds) {
    const operator = operatorFor(kind, forbidden);
    for (const [label, config] of roots)
      await assert.rejects(f.launch(operator, config as TextInstanceOperatorLaunchConfig), TextInstanceOperatorError, `${kind}: ${label}`);
    for (const [label, bodyChoice] of nested)
      await assert.rejects(f.launch(operator, { ...valid, bodyChoice } as TextInstanceOperatorLaunchConfig),
        rejectsWith('INVALID_CONFIG'), `${kind}: ${label}`);
    assert.equal(effects, 0, kind); assert.equal(traps, 0, kind); assert.equal(arbitraryClockCalls, 0, kind);
    assert.deepEqual(body.counts(), counts); assert.deepEqual(body.owner.snapshot(), before);
    assert(!existsSync(base.authority.directory)); assert(!existsSync(base.vault.directory));
  }
});
