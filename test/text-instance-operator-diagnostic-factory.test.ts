import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { Server } from 'node:net';
import { join } from 'node:path';
import { test } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import type { NativeSevenOpportunityObservation, SevenObservationIntent } from '../src/native-seven-observation-types.ts';
import { readNativeSevenOpportunityObservation } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { createTextInstanceOperator, createTextInstanceOperatorWithDiagnostics,
  TEXT_INSTANCE_MODEL_BASELINE } from '../src/text-instance-operator.ts';
import type { TextInstanceOperatorConfig } from '../src/text-instance-operator.ts';
import type { CapDatasetBinding } from '../research/synthetic-cap-feasibility/contracts.ts';
import { projectStaticCapOpportunity } from '../research/synthetic-cap-feasibility/observe.ts';
import { createSyntheticCapPlan } from '../research/synthetic-cap-feasibility/plan.ts';
import { admission, decision, emptySlots, freePort, provision, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';
import { launchConfig, login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

const sha = (value: string): string => createHash('sha256').update(value, 'utf8').digest('hex');
const PROMPT = 'Original synthetic operator diagnostic wiring fixture; no real conversation.';
const configuration = (maxTokens: 256 | 512 | 1024 = 256): TextInstanceOperatorConfig => ({
  model: { repository: TEXT_INSTANCE_MODEL_BASELINE, revision: 'unknown', adapter: { kind: 'unknown' } },
  backend: { kind: 'vllm', version: 'unknown', precision: {
    weightStorage: 'nvfp4', compute: 'unknown', kvCache: 'unknown', ssmState: 'unknown',
  } },
  http: { endpoint: 'http://127.0.0.1:9/v1/chat/completions', model: 'synthetic-operator-diagnostic',
    protocol: 'openai-chat-completions', responseProfile: 'vllm-0.31-final-v1', maxTokens,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 } },
});

// Only one cap and one observed opportunity execute per fresh instance. These 18 new metadata
// declarations satisfy the existing projection contract; they do not dispatch a 54-trial study.
function study(nativeRequestId: string) {
  const prefix = 'odf-' + randomUUID();
  const dataset: CapDatasetBinding = { datasetSha256: sha(prefix + PROMPT),
    prompts: Array.from({ length: 6 }, (_, index) => (['zh', 'en', 'ja'] as const).map(languageId => ({
      promptId: `${prefix}-f${index + 1}-${languageId}`, languageId, split: 'dev' as const,
      templateFamilyId: `${prefix}-f${index + 1}`, promptSha256: sha(PROMPT),
    }))).flat() };
  const plan = createSyntheticCapPlan(dataset);
  const slot = plan.planned.find(item => item.capId === 'cap256' && item.promptId === `${prefix}-f1-en`)!;
  const intent: SevenObservationIntent = Object.freeze({ ...slot, nativeRequestId, maxTokens: 256,
    planId: plan.planId, protocolSha256: plan.protocolSha256, datasetSha256: plan.datasetSha256, promptSha256: sha(PROMPT) });
  return { dataset, plan, intent };
}

for (const cap of [256, 512, 1024] as const) test(`cap ${cap}: explicit diagnostics retain the same closed parameter binding`, () => {
  let calls = 0;
  const inertFetch = (() => { calls++; throw new Error('UNPLANNED_FETCH'); }) as typeof fetch;
  const config = configuration(cap), plain = createTextInstanceOperator(config, { fetch: inertFetch });
  const diagnostic = createTextInstanceOperatorWithDiagnostics(config, { fetch: inertFetch });
  assert.deepEqual(diagnostic.binding, plain.binding);
  assert.deepEqual(createTextInstanceOperatorWithDiagnostics(config).binding, plain.binding);
  assert.equal(diagnostic.binding.request.maxTokens, cap);
  assert.equal(diagnostic.binding.backendEvidence, 'NOT_VERIFIED');
  assert.deepEqual(Object.keys(diagnostic).sort(), ['binding', 'launch']);
  assert(Object.isFrozen(diagnostic)); assert(Object.isFrozen(diagnostic.binding));
  assert.equal(calls, 0);
});

test('diagnostic construction reuses closed validation with zero traps, fetch, storage or listener effects', t => {
  let effects = 0, traps = 0;
  const forbidden = (): never => { effects++; throw new Error('UNPLANNED_EFFECT'); };
  const trap = (): never => { traps++; throw new Error('UNPLANNED_TRAP'); };
  const proxy = <T extends object>(value: T): T => new Proxy(value, {
    get: trap, getPrototypeOf: trap, getOwnPropertyDescriptor: trap, ownKeys: trap,
  });
  t.mock.method(globalThis, 'fetch', forbidden);
  t.mock.method(Server.prototype, 'listen', forbidden);
  t.mock.method(LocalSqliteAuthority, 'create', forbidden); t.mock.method(LocalSqliteAuthority, 'open', forbidden);
  t.mock.method(AnchoredVault, 'create', forbidden); t.mock.method(AnchoredVault, 'open', forbidden);
  const config = configuration(), dependencies = { fetch: forbidden as typeof fetch };
  const cases: readonly [string, unknown, unknown][] = [
    ['unknown root key', { ...config, diagnostics: true }, dependencies],
    ['model substitution', { ...config, model: { ...config.model, repository: 'synthetic-other-model' } }, dependencies],
    ['missing backend precision', { ...config, backend: { ...config.backend,
      precision: { weightStorage: 'nvfp4', compute: 'unknown', kvCache: 'unknown' } } }, dependencies],
    ['http getter', { ...config, http: Object.defineProperty({ ...config.http }, 'maxTokens', { get: trap }) }, dependencies],
    ['config proxy', proxy(config), dependencies],
    ['invalid token limit', { ...config, http: { ...config.http, maxTokens: 8193 } }, dependencies],
    ['invalid byte limit', { ...config, http: { ...config.http, maxRequestBytes: 0 } }, dependencies],
    ['dependency unknown key', config, { ...dependencies, diagnostics: true }],
    ['dependency getter', config, Object.defineProperty({}, 'fetch', { enumerable: true, get: trap })],
    ['dependency proxy', config, proxy(dependencies)],
    ['invalid fetch', config, { fetch: 42 }],
    ['fetch proxy', config, { fetch: proxy(forbidden) }],
  ];
  for (const [label, input, deps] of cases) {
    assert.throws(() => createTextInstanceOperatorWithDiagnostics(input as TextInstanceOperatorConfig,
      deps as Parameters<typeof createTextInstanceOperatorWithDiagnostics>[1]),
    (error: unknown) => error instanceof Error && /^(TEXT_INSTANCE_OPERATOR_CONFIG|RAW_TEXT_[A-Z_]+)$/u.test(error.message), label);
    assert.equal(effects, 0, label); assert.equal(traps, 0, label);
  }
  // The existing structured-output port accepts explicit limits through 8192.
  for (const maxTokens of [4097, 8192]) {
    assert.doesNotThrow(() => createTextInstanceOperatorWithDiagnostics(
      { ...config, http: { ...config.http, maxTokens } }, dependencies));
    assert.equal(effects, 0); assert.equal(traps, 0);
  }
  t.diagnostic(`REJECTION_VARIANTS=${cases.length}; effects=0; traps=0`);
});

for (const diagnostic of [false, true]) test(`${diagnostic ? 'diagnostic' : 'default'} operator launch reaches native seven observation`, async t => {
  // Declare both once IDs and the intent before any launch or model delegation; never reuse an old run.
  const ids = Object.freeze(['odf-enter-' + randomUUID(), 'odf-seven-' + randomUUID()]);
  const s = study(ids[1]!), config = configuration(256), bodies: string[] = [];
  const contents = [decision('ENTER'), JSON.stringify({ version: 1, option: 'SILENT' })];
  const responses = contents.map((content, index) => JSON.stringify({ choices: [
    { index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' },
  ], usage: { prompt_tokens: index === 0 ? 11 : 17, completion_tokens: 3, total_tokens: index === 0 ? 14 : 20 } }));
  const syntheticFetch = (async (url, init) => {
    assert.equal(String(url), config.http.endpoint); assert.equal(init?.method, 'POST');
    assert.equal(typeof init?.body, 'string'); assert(bodies.length < ids.length, 'UNPLANNED_FETCH');
    const body = init!.body as string, envelope = JSON.parse(body), index = bodies.length;
    assert.equal(envelope.max_tokens, 256);
    assert.equal(JSON.parse(envelope.messages[1].content).cycleId, ids[index]);
    bodies.push(body);
    return new Response(responses[index], { status: 200, headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  const operator = (diagnostic ? createTextInstanceOperatorWithDiagnostics : createTextInstanceOperator)(config, { fetch: syntheticFetch });
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), port = await freePort();
  let instance: TextInstance | undefined;
  t.after(async () => { try { await instance?.close(); } finally { memory.close(); } });
  t.diagnostic(`SYNTHETIC_ROOT=${root}; PREDECLARED_IDS=${JSON.stringify(ids)}; cap=256; maxCalls=hourly=daily=2`);
  provision(root); mkdirSync(join(root, 'inbox'), { mode: 0o700 });
  const base = launchConfig(root, keys, port, memory);
  const runtime = { ...base, vault: { ...base.vault, maxCalls: 2 }, choice: { ...base.choice, hourly: 2, daily: 2 } };
  instance = await operator.launch(runtime);
  assert.equal(bodies.length, 0); assert.equal(instance.snapshot().live.state, 'AWAY');
  const active = instance, runId = active.descriptor.scopeId;
  const client = tlsClient(t, port), session = await login(client, () => active.issuePairingCode());
  await receive(client, session, PROMPT);
  const selected = active.inbox!.save(active.inbox!.received()[0]!.reference).receipt.identity;
  const request = (requestId: string) => ({ requestId, selection: active.select(emptySlots()) });
  assert.deepEqual(await active.consider(request(ids[0]!)),
    { kind: 'DECIDED', cycleId: ids[0], choice: 'ENTER', delivery: null });
  await until(() => !active.snapshot().live.actualPending);
  assert.equal(active.snapshot().live.state, 'PARTICIPATING'); assert.equal(active.descriptor.scopeId, runId);
  const observation = await active.considerSevenObserved(request(ids[1]!), s.intent, selected);
  // Project the actual native object in this module registry BEFORE any JSON serialization.
  const snapshot = readNativeSevenOpportunityObservation(observation); assert(snapshot);
  const projection = projectStaticCapOpportunity(s.plan, s.dataset, observation);
  assert.equal(projection.sourceSnapshot, snapshot); assert.equal(projection.observation, observation);
  assert.equal(snapshot.association, 'BOUND'); assert.equal(snapshot.associationFailure, null);
  assert.deepEqual({ ...snapshot.intent }, s.intent); assert.equal(snapshot.source.run.id, runId);
  assert.deepEqual(snapshot.source.selectedInbox, selected);
  assert.equal(snapshot.collectionStatus, 'RECORDED'); assert.equal(snapshot.asOf, 'HOST_RETURN');
  assert.equal(snapshot.designConditions, 'NOT_EVALUATED'); assert.equal(projection.designConditions, 'NOT_EVALUATED');
  assert.deepEqual(snapshot.nativeResult, { kind: 'SELECTED', cycleId: ids[1], option: 'SILENT', delivery: null });
  assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 2);
  assert.equal(snapshot.durableReservedForRequest, 'UNKNOWN'); assert.equal(snapshot.publicText, null);
  assert.equal(operator.binding.backendEvidence, 'NOT_VERIFIED');
  if (diagnostic) {
    assert.equal(snapshot.rawBinding, 'BOUND'); assert(snapshot.raw);
    const raw = snapshot.raw;
    assert.equal(raw.requestId, ids[1]); assert.equal(raw.actualMaxTokens, 256);
    assert.equal(raw.actualBodyUtf8, bodies[1]); assert.notEqual(raw.actualBodyUtf8, bodies[0]);
    assert.equal(raw.actualBodyUtf8Sha256, sha(bodies[1]!));
    assert.equal(raw.actualBodyUtf8Bytes, Buffer.byteLength(bodies[1]!, 'utf8'));
    assert.equal(raw.responseBodySha256, sha(responses[1]!));
    assert.equal(raw.returnedContentUtf8Sha256, sha(contents[1]!));
    assert.equal(raw.sendGate, 'PASSED'); assert.equal(raw.postInvocationCount, 1);
    assert.equal(raw.settlement, 'OBSERVED'); assert.equal(raw.diagnostic?.promptTokens, 17);
    assert.equal(raw.diagnostic?.completionTokens, 3); assert.equal(raw.diagnostic?.eofObserved, true);
    const carrier = JSON.parse(JSON.parse(raw.actualBodyUtf8!).messages[1].content);
    assert.equal(carrier.purpose, 'cognitive-seven-choice'); assert.equal(carrier.mode, 'PARTICIPATING');
    assert.equal(carrier.cycleId, ids[1]); assert.equal(carrier.input.input.text, PROMPT);
    assert.equal(projection.association, 'BOUND'); assert(projection.row);
    assert.equal(projection.row.nativeResult, snapshot.nativeResult);
    assert.equal(projection.row.diagnostic, raw.diagnostic);
    assert.equal(projection.row.opportunityId, s.intent.opportunityId);
    assert.equal(projection.row.captureKind, 'NATIVE_CAPTURE_UNVERIFIED');
  } else {
    assert.equal(snapshot.rawBinding, 'UNBOUND'); assert.equal(snapshot.raw, null);
    assert.equal(projection.association, 'UNBOUND'); assert.equal(projection.reason, 'RAW_SOURCE_UNBOUND');
    assert.equal(projection.row, null);
  }
  const serialized = JSON.stringify(projection);
  assert.equal(JSON.parse(serialized).designConditions, 'NOT_EVALUATED');
  const clone = JSON.parse(JSON.stringify(observation)) as NativeSevenOpportunityObservation;
  assert.equal(projectStaticCapOpportunity(s.plan, s.dataset, clone).reason, 'NO_NATIVE_SOURCE');
  await until(() => !active.snapshot().live.actualPending);
  assert.equal(active.descriptor.scopeId, runId); assert.equal(bodies.length, 2);
  assert.equal(s.plan.status, 'NOT_RUN');
  t.diagnostic('COMPLETED: one ENTER + one seven observation; synthetic fetch=2; no real model/API');
});
