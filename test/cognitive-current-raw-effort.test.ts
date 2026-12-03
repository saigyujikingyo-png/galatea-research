import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import type { ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import type { SourceRef } from '../src/contracts.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionV4 } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { bindCognitiveCycleHttpBudget, cognitiveMessageByteLimit } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleSetupConfig, CognitiveSelfFactoryInput } from '../src/cognitive-cycle-runtime.ts';
import { chooseCurrentRawEffort, fitCurrentRawEffort, fitCognitiveEffort } from '../src/cognitive-effort-core.ts';
import type { CurrentRawEffortArm, CurrentRawEffortBaseline, CurrentRawEffortPair } from '../src/cognitive-effort-core.ts';
import { fitMemoryConfidence } from '../src/memory-confidence-core.ts';
import type { MemoryConfidenceExample, MemoryConfidenceObservation } from '../src/memory-confidence-core.ts';
import { buildMemoryHybridIndex, fitMemoryHybridPolicy } from '../src/memory-hybrid-retrieval.ts';
import { createNativeCognitiveSelf } from '../src/native-cognitive-self.ts';
import { createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort } from '../src/raw-text-http.ts';
import { createTextInstanceOperator, createTextInstanceOperatorWithDiagnostics } from '../src/text-instance-operator.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { publish } from './retrieval-fixtures.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until, WHO } from './fixtures/text-instance-launcher-child.ts';
import { operatorConfig } from './fixtures/text-instance-inbox-wiring.ts';

// Frozen BEFORE execution. Synthetic losses/usage are declarations, not formal-model evidence.
// Confidence, fit and dev families are disjoint; dev never enters fitting or parameter selection.
function frozenData() {
  const none: MemoryConfidenceObservation = { scope: 'native-4', supportScore: null, margin: null,
    disagreement: null, coverage: null, sourceFreshness: null, hasEligibleHit: false };
  const hit: MemoryConfidenceObservation = { scope: 'native-4', supportScore: .9, margin: null,
    disagreement: null, coverage: null, sourceFreshness: null, hasEligibleHit: true };
  const baseline: CurrentRawEffortBaseline = { model: 'synthetic-current-raw-model', maxTokens: 1024,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'high', temperature: 0, topP: 1 } };
  const arms: CurrentRawEffortArm[] = [{ id: 'lean-off-256', maxTokens: 256, thinking: 'off' },
    { id: 'balanced-medium-512', maxTokens: 512, thinking: 'medium' }];
  const confidence: MemoryConfidenceExample[] = (['zh', 'en', 'ja'] as const).flatMap(language => [
    { familyId: 'confidence-none', language, observation: none, relevant: 0 as const },
    { familyId: 'confidence-hit', language, observation: hit, relevant: 1 as const },
  ]);
  const rows = (partition: string): CurrentRawEffortPair[] => (['zh', 'en', 'ja'] as const).flatMap((language, i) =>
    [false, true].flatMap(hasHit => arms.map((arm, j) => {
      const familyId = `current-${partition}-${hasHit ? 'hit' : 'none'}-${i}`, snapshotId = `${familyId}-snapshot`;
      return { pairId: `${familyId}-${language}`, familyId, language, armId: arm.id,
        baselineSnapshotId: snapshotId, actionStartSnapshotId: snapshotId,
        observation: hasHit ? { ...hit, supportScore: [.6, .8, 1][i]! } : none,
        baseline: { loss: hasHit ? 0 : .5, actual: { calls: 1, tokens: 96, latencyMs: 200 } },
        candidate: { loss: hasHit ? 0 : j === 0 ? 1 : .1, actual: { calls: 1, tokens: j === 0 ? 24 : 48, latencyMs: j === 0 ? 80 : 130 } } };
    })));
  return { version: 'SYNTHETIC_CURRENT_RAW_FIXTURE_V1', baseline, arms, none, hit, confidence,
    fit: rows('fit'), dev: rows('dev'),
    confidenceOptions: { scope: 'native-4' as const, iterations: 400, learningRate: .1, l2: .001 },
    fitOptions: { loss: { unsupported: 1, abstain: .25 }, iterations: 800, learningRate: .02, l2: .001 },
    costWeights: { calls: .1, tokens: .001, latencyMs: .00001 } };
}
const data = frozenData(), confidence = fitMemoryConfidence(data.confidence, data.confidenceOptions);
const fitted = fitCurrentRawEffort(confidence, data.baseline, data.arms, data.fit, data.fitOptions);
const choose = (model = fitted, observation = data.none, available: boolean | null = true) =>
  chooseCurrentRawEffort(model, observation, { currentCallAvailable: available, perCallTokenCap: data.baseline.maxTokens }, data.costWeights);
const fit = (pairs: readonly CurrentRawEffortPair[]) => fitCurrentRawEffort(confidence, data.baseline, data.arms, pairs, data.fitOptions);

test('frozen synthetic data and numerical parameters match pre-execution hash; dev families are held out', () => {
  assert.equal(createHash('sha256').update(JSON.stringify(data)).digest('hex'),
    '944d85c93190999b30b0425f778f50704581066aecd7bb371f7bb80909efda70');
  assert.equal(data.fit.length, 12); assert.equal(data.dev.length, 12);
  const sets = [data.confidence, data.fit, data.dev].map(rows => new Set(rows.map(row => row.familyId)));
  for (let i = 0; i < sets.length; i++) for (let j = i + 1; j < sets.length; j++)
    assert([...sets[i]!].every(id => !sets[j]!.has(id)));
  assert.deepEqual(fitted.trainingFamilies, [...sets[1]!].sort());
  assert.equal(fitted.version, 'cognitive-current-raw-paired-v1');
});

test('held-out state changes current recipe; signed savings use output usage, not cap or fabricated quality', () => {
  for (const row of data.dev) {
    const proposal = choose(fitted, row.observation), hasHit = row.observation.hasEligibleHit;
    assert.equal(proposal.selectedArmId, hasHit ? 'lean-off-256' : 'balanced-medium-512');
    assert(proposal.netValue! > 0); assert(proposal.estimatedCostDifference!.tokens! < 0);
    assert(proposal.estimatedCostDifference!.latencyMs! < 0);
    assert.equal(proposal.estimatedCostDifference!.calls, 0);
  }
  const zeroQualityChange = data.fit.map(row => ({ ...row, candidate: { ...row.candidate, loss: row.baseline.loss } }));
  const savingsOnly = choose(fit(zeroQualityChange));
  assert.equal(savingsOnly.estimatedGain, 0); assert.equal(savingsOnly.selectedArmId, 'lean-off-256');
  assert.equal(savingsOnly.estimatedCostDifference!.tokens, -72);
  assert.notEqual(savingsOnly.estimatedCostDifference!.tokens, 256 - 1024);
});

test('unknown quality and weighted unknown costs remain unknown; ties, unavailable and unidentified keep baseline', () => {
  const unidentified = choose(fit(data.fit.map(row => ({ ...row, candidate: { ...row.candidate, loss: null } }))));
  assert.equal(unidentified.request, null); assert(unidentified.alternatives.every(row => row.status === 'NOT_IDENTIFIED'));
  const missing = choose(fit(data.fit.map(row => ({ ...row, candidate: { ...row.candidate,
    actual: { ...row.candidate.actual, tokens: null } } }))));
  assert.equal(missing.request, null); assert(missing.alternatives.every(row => row.status === 'COST_UNKNOWN'
    && row.estimatedCostDifference.tokens === null && row.netValue === null));
  const equal = choose(fit(data.fit.map(row => ({ ...row, candidate: row.baseline }))));
  assert.equal(equal.request, null); assert(equal.alternatives.every(row => row.netValue === 0));
  assert.equal(choose(fit([])).request, null);
  for (const available of [false, null]) {
    const p = choose(fitted, data.none, available);
    assert.equal(p.request, null); assert(p.alternatives.every(row => row.status === 'CURRENT_CALL_UNAVAILABLE'));
  }
});

test('paired provenance, family separation and exact trained arm ceilings are enforced', () => {
  const first = data.fit[0]!;
  assert.throws(() => fit([{ ...first, actionStartSnapshotId: 'another-snapshot' }]), /PAIR/);
  assert.throws(() => fit([first, first]), /DUPLICATE_PAIR_ARM/);
  assert.throws(() => fit([{ ...first, familyId: 'confidence-none' }]), /FAMILY_LEAKAGE/);
  assert.throws(() => fit([first, { ...data.fit[1]!, baseline: { ...first.baseline, loss: .25 } }]), /PAIR_STATE_MISMATCH/);
  assert.throws(() => chooseCurrentRawEffort(fitted, data.none,
    { currentCallAvailable: true, perCallTokenCap: 300 }, data.costWeights), /BASELINE_CAP_MISMATCH/);
  assert.throws(() => fitCurrentRawEffort(confidence, data.baseline,
    [{ id: 'enlarged', maxTokens: 1025 }], [], data.fitOptions), /CURRENT_ARM/);
  assert.throws(() => fitCurrentRawEffort(confidence, { ...data.baseline, requestRecipe: null },
    data.arms, [], data.fitOptions), /CURRENT_ARM_RECIPE/);
});

const wire = (option: DecisionOption, payloads: DecisionV4['payloads'] = {}) => JSON.stringify({ version: 4,
  z: Object.fromEntries(DECISION_OPTIONS.map(item => [item, item === option ? 4 : -4])), payloads });
function setup(input?: (value: CognitiveSelfFactoryInput) => void): CognitiveCycleSetupConfig {
  return { selfFactory(value) { input?.(value); const self = createNativeCognitiveSelf({ ...value, choices: [] });
    return { self: self.self, dependencyRefs: self.self().sourceRefs }; },
  context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
    tokenizerId: 'synthetic-message-counter-only', countMessages: messages => messages.length },
  decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 7, read: () => ({ initiative: false,
    modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } }) },
  diagnostics: { maxBytes: 131072 },
  metacognition: { model: fitted, perCallTokenCap: data.baseline.maxTokens, costWeights: data.costWeights } };
}
const httpConfig = (endpoint = 'http://127.0.0.1:1/synthetic'): RawTextHttpConfig => ({
  ...operatorConfig(endpoint).http, model: data.baseline.model, maxTokens: data.baseline.maxTokens,
  requestRecipe: data.baseline.requestRecipe!, maxRequestBytes: 32768,
});

test('same input allowance includes worst exact wrapper: high-to-off +1, medium-to-off +2; baseline mismatch refuses', () => {
  for (const [thinking, extra] of [['high', 1], ['medium', 2]] as const) {
    const baseline = { ...data.baseline, requestRecipe: { ...data.baseline.requestRecipe!, thinking } };
    const model = fitCurrentRawEffort(confidence, baseline,
      [{ id: 'same-cap-off', maxTokens: 1024, thinking: 'off' }], [], data.fitOptions);
    const http = { ...httpConfig(), requestRecipe: baseline.requestRecipe };
    const config = { ...setup(), metacognition: { model, perCallTokenCap: 1024, costWeights: data.costWeights } };
    const bound = bindCognitiveCycleHttpBudget(config, http);
    assert.equal(bound.context.maxMessageBytes, cognitiveMessageByteLimit(http) - extra);
    assert.equal(bound.metacognition!.model.arms[0]!.arm.maxTokens, 1024);
    assert.throws(() => bindCognitiveCycleHttpBudget(config, { ...http, maxTokens: 1000 }));
    assert.throws(() => bindCognitiveCycleHttpBudget(config, { ...http, model: 'another-model' }));
    assert.throws(() => bindCognitiveCycleHttpBudget(config, { ...http,
      requestRecipe: { ...baseline.requestRecipe, temperature: .7 } }));
  }
  const baseline = { ...data.baseline, requestRecipe: null };
  const model = fitCurrentRawEffort(confidence, baseline, [{ id: 'cap-only', maxTokens: 256 }], [], data.fitOptions);
  const { requestRecipe: _recipe, ...http } = httpConfig();
  const bound = bindCognitiveCycleHttpBudget({ ...setup(), metacognition: { model, perCallTokenCap: 1024,
    costWeights: data.costWeights } }, http);
  assert.equal(bound.context.maxMessageBytes, cognitiveMessageByteLimit(http));
});

const vector = (index: number) => Array.from({ length: 384 }, (_, i) => i === index ? 1 : 0);
function retrievalPolicy(refs: SourceRef[]) {
  const index = buildMemoryHybridIndex(refs.map((ref, i) => ({ ref, text: i === 0 ? 'red key' : 'blue key', language: 'en' as const,
    embedding: vector(i), metadata: { recordedAtMs: null, importance: null, sourceReliability: null } })));
  const examples = (['fit', 'calibration'] as const).flatMap(partition => [0, 1, 2].map(i => ({
    familyId: partition + i, partition, query: { text: i === 0 ? 'blue finder' : i === 1 ? 'red finder' : 'unrecorded object',
      embedding: vector(i), limit: 2, asOfMs: 100_000 }, relevantRefs: i === 2 ? [] : [refs[i]!] })));
  return fitMemoryHybridPolicy(index, examples, { epochs: 200, learningRate: .1, l2: .001, maxNegativesPerQuery: 4,
    minimumAnswerableCoverage: 1, minimumNoAnswerRejection: 1, maximumWrongTopRate: 0 }).policy;
}
type Options = { diagnostics?: boolean; maxCalls?: number; hold?: boolean;
  edit?: (config: CognitiveCycleSetupConfig) => CognitiveCycleSetupConfig; gatePause?: boolean };
async function loopback(t: TestContext, options: Options = {}) {
  const root = tempRoot(), memory = admission(); provision(root); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const bodies: string[] = [], answers = [decision('ENTER')]; let held: ServerResponse | null = null;
  const finish = (response: ServerResponse, body: string) => {
    const cap = (JSON.parse(body) as { max_tokens: number }).max_tokens, tokens = cap === 256 ? 24 : cap === 512 ? 48 : 96;
    const answer = answers.shift(); response.writeHead(answer === undefined ? 503 : 200, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: answer } }],
      usage: { prompt_tokens: 20, completion_tokens: tokens, total_tokens: 20 + tokens } }));
  };
  const server = createServer((request, response) => {
    let body = ''; request.setEncoding('utf8'); request.on('data', part => { body += part; });
    request.once('end', () => { bodies.push(body);
      if (options.hold && bodies.length === 2) held = response; else finish(response, body); });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  const release = () => { if (held !== null) { finish(held, bodies[1]!); held = null; } };
  let instance: TextInstance;
  t.after(async () => { release(); if (instance) { await until(() => !instance.snapshot().live.actualPending); await instance.close(); }
    memory.close(); await new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); }); });
  const endpoint = 'http://127.0.0.1:' + (server.address() as AddressInfo).port + '/v1/chat/completions';
  const http = httpConfig(endpoint), fetcher: typeof fetch = (url, init) => {
    assert.equal(String(url), endpoint);
    if (options.hold) { const { signal: _signal, ...rest } = init ?? {}; return fetch(url, rest); }
    return fetch(url, init);
  };
  let source!: CognitiveSelfFactoryInput;
  const cognitive = options.edit?.(setup(value => { source = value; })) ?? setup(value => { source = value; });
  const { raw: _raw, ...config } = configFor({ root, keys: generateKeySet(), memory, raw: scriptedRaw().raw,
    port: await freePort(), scopeId: null, mode: 'create', ...(options.maxCalls === undefined ? {} : { maxCalls: options.maxCalls }) });
  const launch = { ...config, choice: { ...config.choice, timeoutMs: options.hold ? 800 : 2000 }, cognitiveCycle: cognitive };
  let originalPort: RawTextPort | null = null, originalPromise: Promise<string> | null = null;
  if (options.gatePause) {
    originalPort = createRawTextHttpPortWithDiagnostics(http, { fetch: fetcher }).port;
    const raw: RawTextPort = { generate(input) {
      const p = originalPort!.generate({ ...input, validateBeforeSend: () => {
        const allowed = input.validateBeforeSend(); if (input.effort !== undefined) instance.pause(); return allowed;
      } }); originalPromise = p; return p;
    } };
    instance = await launchTextInstance({ ...launch, raw, cognitiveCycle: bindCognitiveCycleHttpBudget(cognitive, http) });
  } else {
    const factory = options.diagnostics === false ? createTextInstanceOperator : createTextInstanceOperatorWithDiagnostics;
    instance = await factory({ ...operatorConfig(endpoint), http }, { fetch: fetcher }).launch(launch);
  }
  const selection = instance.select(emptySlots());
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  await until(() => !instance.snapshot().live.actualPending);
  const seed = (key: string) => {
    const store = source.vault.store, scope = store.scope(source.run.id);
    const parent = store.acceptEvent(scope, { source: 'synthetic-current-raw', eventKey: key,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: key, occurredAt: 100_000 } });
    return publish(store, scope, [parent], { kind: 'claim', basis: 'self_report', statement: key, validFrom: null, validTo: null });
  };
  return { instance, selection, bodies, answers, release, seed,
    reserved: () => source.vault.reserved,
    originalObservation: () => originalPort && originalPromise ? readRawTextRequestObservation(originalPort, originalPromise) : null };
}

test('native loopback RECALL changes the next original POST recipe with one reservation and actual usage', async t => {
  let refs: SourceRef[] = [];
  const f = await loopback(t, { edit: config => ({ ...config, recall: { scope: 'native-4', modelId: 'synthetic-vector-contract', limit: 2,
    // The fixed retrieval policy is attached before launch using stable synthetic IDs below.
    policy: retrievalPolicy([{ id: 'policy-red', revision: 1 }, { id: 'policy-blue', revision: 1 }]),
    encode(request) { assert(request.validateBeforeSend()); assert.deepEqual(request.candidates.map(c => c.ref), refs);
      return Promise.resolve({ query: vector(0), candidates: request.candidates.map((c, i) => ({ ref: c.ref, embedding: vector(i) })) }); } } }) });
  refs = [f.seed('red key'), f.seed('blue key')];
  f.instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true, disclosure: 'NONE' });
  const selection = f.instance.select(emptySlots());
  f.answers.push(wire('RECALL', { RECALL: { query: 'blue finder' } }));
  const first = await f.instance.considerCognitive({ requestId: 'recall', selection });
  assert.equal(first.kind, 'SELECTED'); assert.equal(first.option, 'RECALL');
  assert.equal(first.observation!.currentRawEffort!.executedArmId, 'balanced-medium-512');
  if (first.kind !== 'SELECTED' || first.option !== 'RECALL') assert.fail();
  assert.equal(f.instance.readRecallCandidates(first.candidates)[0]?.id, refs[0]!.id);
  await until(() => !f.instance.snapshot().live.actualPending);
  f.answers.push(wire('SILENT'));
  const second = await f.instance.considerCognitive({ requestId: 'after-recall', selection });
  assert.equal(second.kind, 'SELECTED');
  assert.equal(second.observation!.currentRawEffort!.executedArmId, 'lean-off-256');
  assert.equal(f.bodies.length, 3); assert.equal(f.reserved(), 3);
  assert.deepEqual(f.bodies.map(body => JSON.parse(body).max_tokens), [1024, 512, 256]);
  assert.deepEqual(f.bodies.map(body => JSON.parse(body).chat_template_kwargs), [
    { enable_thinking: true, medium_effort: false }, { enable_thinking: true, medium_effort: true },
    { enable_thinking: false, medium_effort: false }]);
  for (const [result, tokens] of [[first, 48], [second, 24]] as const) {
    const observation = result.observation!, raw = observation.currentRawEffort!;
    assert.equal(observation.rawEffortApplication, 'OBSERVED_CURRENT_RAW_POST');
    assert.equal(observation.effortProposal, null); assert.equal(observation.executedEffortArmId, null);
    assert.equal(raw.rawBinding, 'BOUND'); assert.equal(raw.postInvocationCount, 1); assert.equal(raw.settlement, 'OBSERVED');
    assert.equal(raw.outputTokens, tokens); assert.equal(raw.totalTokens, tokens + 20); assert.equal(raw.usageUnverified, true);
    assert.equal(observation.outputTokens, tokens); assert.notEqual(raw.actualMaxTokens, raw.outputTokens);
    assert(raw.latencyMs !== null && raw.latencyMs >= 0);
    assert.equal(observation.callsAfter! - observation.callsBefore!, 1);
  }
});

test('one remaining original call still selects current effort; no diagnostic producer cannot attest execution', async t => {
  const f = await loopback(t, { maxCalls: 2, diagnostics: false }); f.answers.push(wire('SILENT'));
  const result = await f.instance.considerCognitive({ requestId: 'last-call', selection: f.selection });
  assert.equal(result.kind, 'SELECTED'); assert.equal(JSON.parse(f.bodies[1]!).max_tokens, 512);
  const raw = result.observation!.currentRawEffort!;
  assert.equal(raw.proposal.selectedArmId, 'balanced-medium-512'); assert.equal(raw.application, 'UNOBSERVED');
  assert.equal(raw.executedArmId, null); assert.equal(raw.outputTokens, null); assert.equal(raw.latencyMs, null);
  assert.equal(f.reserved(), 2);
});

test('exhausted original call budget admits no candidate, POST or additional reservation', async t => {
  const f = await loopback(t, { maxCalls: 1 });
  const result = await f.instance.considerCognitive({ requestId: 'no-call-left', selection: f.selection });
  assert.notEqual(result.kind, 'SELECTED'); assert.equal(f.bodies.length, 1); assert.equal(f.reserved(), 1);
  assert.notEqual(result.observation?.rawEffortApplication, 'OBSERVED_CURRENT_RAW_POST');
  assert.equal(result.observation?.currentRawEffort?.executedArmId ?? null, null);
});

test('unidentified current model sends literal baseline and old incremental mode never applies its cap', async t => {
  const old = fitCognitiveEffort(confidence, [{ id: 'extra-recall', action: 'recall', effort: 'low', maxTokens: 0, maxCalls: 0 }],
    [{ pairId: 'old-pair', familyId: 'old-family', language: 'en', armId: 'extra-recall', baselineSnapshotId: 'old-snapshot',
      actionStartSnapshotId: 'old-snapshot', observation: data.none, afterObservation: data.hit,
      before: { decision: 'unknown', relevant: 0 }, after: { decision: 'answer', relevant: 1 },
      actualIncremental: { calls: 0, tokens: 0, latencyMs: 0 } }], data.fitOptions);
  for (const model of [fit([]), old]) {
    const f = await loopback(t, { edit: config => ({ ...config, metacognition: { ...config.metacognition!, model } }) });
    f.answers.push(wire('SILENT')); const result = await f.instance.considerCognitive({ requestId: 'baseline', selection: f.selection });
    assert.equal(result.kind, 'SELECTED'); assert.equal(JSON.parse(f.bodies[1]!).max_tokens, 1024);
    assert.deepEqual(JSON.parse(f.bodies[1]!).chat_template_kwargs, { enable_thinking: true, medium_effort: false });
    assert.equal(result.observation!.executedEffortArmId, null); assert.equal(result.observation!.rawEffortApplication, 'NOT_APPLIED_TO_RAW');
    if (model.version === 'cognitive-effort-paired-v1') {
      assert.equal(result.observation!.selectedEffortArmId, 'extra-recall'); assert.equal(result.observation!.currentRawEffort, undefined);
    } else assert.equal(result.observation!.currentRawEffort!.proposal.request, null);
  }
});

test('source callback pause after proposal blocks dispatch; post-gate pause is zero POST and never execution', async t => {
  let pause: (() => void) | undefined;
  const f = await loopback(t, { edit: config => ({ ...config, context: { ...config.context,
    countMessages(messages) { pause?.(); return messages.length; } } }) });
  pause = () => f.instance.pause();
  const rejected = await f.instance.considerCognitive({ requestId: 'compile-pause', selection: f.selection });
  assert.equal(rejected.kind, 'UNKNOWN'); assert.equal(f.bodies.length, 1); assert.equal(f.reserved(), 1);
  assert.notEqual(rejected.observation?.rawEffortApplication, 'OBSERVED_CURRENT_RAW_POST');
  const g = await loopback(t, { gatePause: true });
  const afterGate = await g.instance.considerCognitive({ requestId: 'after-gate', selection: g.selection });
  assert.equal(afterGate.kind, 'UNKNOWN'); assert.equal(g.bodies.length, 1); assert.equal(g.reserved(), 2);
  await until(() => !g.instance.snapshot().live.actualPending);
  const actual = g.originalObservation()!;
  assert.equal(actual.sendGate, 'PASSED'); assert.equal(actual.postInvocationCount, 0); assert.equal(actual.settlement, 'OBSERVED');
  assert.equal(afterGate.observation!.currentRawEffort!.executedArmId, null);
});

test('held original POST remains physically busy after UNKNOWN; no baseline retry or replay', async t => {
  const f = await loopback(t, { hold: true }); f.answers.push(wire('SILENT'));
  const result = await f.instance.considerCognitive({ requestId: 'held-current', selection: f.selection });
  assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.bodies.length, 2); assert.equal(f.reserved(), 2);
  assert.equal(f.instance.snapshot().live.actualPending, true);
  const raw = result.observation!.currentRawEffort!;
  assert.equal(raw.application, 'OBSERVED_POST'); assert.equal(raw.executedArmId, 'balanced-medium-512');
  assert.equal(raw.settlement, 'NOT_OBSERVED'); assert.equal(raw.outputTokens, null); assert.equal(raw.latencyMs, null);
  const busy = await f.instance.considerCognitive({ requestId: 'busy-current', selection: f.selection });
  assert.equal(busy.kind, 'NOT_STARTED'); assert.equal(busy.code, 'BUSY');
  assert.equal(busy.observation!.diagnostic!.physicalPendingAtHostReturn, true);
  f.release(); await until(() => !f.instance.snapshot().live.actualPending);
  const replay = await f.instance.considerCognitive({ requestId: 'held-current', selection: f.selection });
  assert.equal(replay.kind, 'NOT_STARTED'); assert.equal(replay.code, 'INTERACTION_TERMINATED');
  assert.equal(f.bodies.length, 2); assert.equal(raw.settlement, 'NOT_OBSERVED', 'return-time observation must not be rewritten later');
});
