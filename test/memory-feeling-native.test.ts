import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { createServer as createHttpsServer } from 'node:https';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { SourceRef } from '../src/contracts.ts';
import { DECISION_OPTIONS, DECISION_PROTOCOL } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionV4 } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { composeCycleContext } from '../src/cognitive-cycle-context.ts';
import { buildLiveChoiceMessages } from '../src/live-choice-codec.ts';
import { captureCognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveEmbeddingRequest, CognitiveEmbeddingResult, CognitiveMemoryFeelingContext } from '../src/cognitive-cycle-runtime.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import type { CognitiveCycleRequest, CognitiveCycleResult } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { buildMemoryHybridIndex, fitMemoryHybridPolicy } from '../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridPolicy } from '../src/memory-hybrid-retrieval.ts';
import { fitMemoryConfidence } from '../src/memory-confidence-core.ts';
import type { MemoryConfidenceObservation } from '../src/memory-confidence-core.ts';
import { fitCognitiveEffort, fitCurrentRawEffort } from '../src/cognitive-effort-core.ts';
import { publish } from './retrieval-fixtures.ts';
import { decision, emptySlots, freePort, scriptedRaw, until, WHO, CERT, KEY } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

// Real native Host/Store/receipts, synthetic data, local scripted raw and orthonormal vectors.
// These cases establish integration mechanics, never retrieval/model quality or target-device acceptance.
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const all = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
const wire = (option: DecisionOption, payloads: DecisionV4['payloads'] = {}): string => JSON.stringify({ version: 4,
  z: Object.fromEntries(DECISION_OPTIONS.map(item => [item, item === option ? 4 : item === 'SILENT' ? -3 : -4])), payloads });
const vector = (index: number): number[] => Array.from({ length: 384 }, (_, i) => i === index ? 1 : 0);
const hash = (value: unknown): string => createHash('sha256').update(JSON.stringify(value), 'utf8').digest('hex');
const feeling = (mode: 'categorical' | 'heuristic' = 'heuristic') => ({ mode, demand: .8 });
function config(): CognitiveCycleConfig {
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-memory-feeling-self', scopeIdentity: WHO,
    primaryLanguage: 'en', facts: [] } });
  return { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536,
    tokenizerId: 'synthetic-message-counter-only', countMessages: messages => messages.length },
    self: () => self.context({ kind: 'identity' }),
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, read: () => ({ modulation, initiative: false }) },
    diagnostics: { maxBytes: 65536 } };
}
function policy(): MemoryHybridPolicy {
  const refs = [{ id: 'synthetic-policy-red', revision: 1 }, { id: 'synthetic-policy-blue', revision: 1 }];
  const index = buildMemoryHybridIndex(refs.map((ref, i) => ({ ref, text: i === 0 ? 'red key' : 'blue key',
    language: 'en' as const, embedding: vector(i), metadata: { recordedAtMs: null, importance: null, sourceReliability: null } })));
  const examples = (['fit', 'calibration'] as const).flatMap(partition => [0, 1, 2].map(i => ({
    familyId: partition + i, partition, query: { text: i === 0 ? 'blue finder' : i === 1 ? 'red finder' : 'unrecorded object',
      embedding: vector(i), limit: 2, asOfMs: 100_000 }, relevantRefs: i === 2 ? [] : [refs[i]!] })));
  return fitMemoryHybridPolicy(index, examples, { epochs: 200, learningRate: .1, l2: .001, maxNegativesPerQuery: 4,
    minimumAnswerableCoverage: 1, minimumNoAnswerRejection: 1, maximumWrongTopRate: 0 }).policy;
}
const encoded = (request: CognitiveEmbeddingRequest): CognitiveEmbeddingResult => ({ query: vector(0),
  candidates: request.candidates.map((item, i) => ({ ref: item.ref, embedding: vector(i) })) });
const recall = (encode: NonNullable<CognitiveCycleConfig['recall']>['encode'] = request => {
  assert.equal(request.validateBeforeSend(), true); return Promise.resolve(encoded(request));
}, selectedPolicy = policy()): NonNullable<CognitiveCycleConfig['recall']> => ({
  scope: 'native-4', modelId: 'synthetic-memory-feeling-vectors', limit: 2, policy: selectedPolicy, encode });
type NativeHost = ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>;
async function native(t: TestContext, withInput = false, maxCalls = 32) {
  const root = mkdtempSync(join(tmpdir(), 'memory-feeling-native-'));
  assert(!root.toLowerCase().includes('onedrive')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'feeling-authority', custodyDomain: 'feeling-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'feeling-vault', identity: 'feeling-instance',
    storageDomain: 'feeling-payload', authority, keys: generateKeySet() }, maxCalls, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(store.scope(scope.id));
  const admission = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const script = scriptedRaw(), worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory: admission,
    limits: { total: maxCalls, hourly: maxCalls, daily: maxCalls }, clock: mono.read });
  const port = withInput ? await freePort() : 0;
  const service = createChatHttpService({ publicOrigin: withInput ? 'https://localhost:' + port : 'https://feeling.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: mono.read } });
  let host: NativeHost | null = null;
  const grant = (refs: readonly SourceRef[]) => ({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const,
    refs: [...refs], read: true as const, choiceUse: true as const, disclosure: 'BOUND_ROUTE' as const });
  const mount = (cognitiveCycle: CognitiveCycleConfig, refs: SourceRef[] = []) => host = createAnchoredPublishedMemoryLiveDeliveryHost({
    worker, run, identity: WHO, service, route: { lease: 'feeling-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
      decide: true, takeInput: true, express: true }, contextGrant: grant(refs), timeoutMs: 2000, clock: mono.read, cognitiveCycle });
  const seed = (key: string, text: string, validTo: number | null = null) => {
    const source = store.acceptEvent(store.scope(scope.id), { source: 'synthetic-feeling', eventKey: key,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report',
        selectedText: 'RAW_EVENT_BODY_NEVER_RECALLED_' + key, occurredAt: null } });
    return { source, ref: publish(store, store.scope(scope.id), [source], {
      kind: 'claim', basis: 'self_report', statement: text, validFrom: null, validTo }) };
  };
  const enter = async () => {
    const selection = host!.select(emptySlots()); script.answer(decision('ENTER'));
    assert.equal((await host!.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
    await until(() => !host!.snapshot().actualPending); return selection;
  };
  const requestId = (label: string, option: DecisionOption, payloads: DecisionV4['payloads'] = {}) => {
    for (let i = 0; i < 256; i++) {
      const id = label + '-' + i, seed = createHash('sha256').update(JSON.stringify([11, run, id])).digest().readUInt32BE(0);
      const selected = selectDecision({ decision: JSON.parse(wire(option, payloads)) as DecisionV4, mask: all,
        modulation, initiative: false, seed, parameters: MODEL_ONLY_DECISION_POLICY });
      if (selected.status === 'SELECTED' && selected.selected.option === option && selected.draw !== null && selected.draw > .25 && selected.draw < .75) return id;
    }
    assert.fail('synthetic deterministic middle draw unavailable');
  };
  const cycle = async (selection: CognitiveCycleRequest['selection'], label: string, option: DecisionOption = 'SILENT',
    payloads: DecisionV4['payloads'] = {}, extra: Pick<CognitiveCycleRequest, 'deferInput'> = {}) => {
    const id = requestId(label, option, payloads); script.answer(wire(option, payloads));
    const result = await host!.considerCognitive({ requestId: id, selection, ...extra });
    await until(() => !host!.snapshot().actualPending); return { result, requestId: id };
  };
  const connect = async () => {
    assert(withInput);
    const server = createHttpsServer({ key: KEY, cert: CERT }, service.handler);
    await new Promise<void>(resolve => server.listen(port, '127.0.0.1', resolve));
    t.after(() => new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); }));
    const client = tlsClient(t, port), session = await login(client, () => service.owner.issuePairingCode());
    const stream = await client.events(session), ready = await stream.next('READY');
    return { send: (text: string) => receive(client, session, text, 'live', ready), stream };
  };
  t.after(() => { host?.close(); service.owner.close(); admission.close(); vault.close(); authority.close(); });
  return { root, wall, mono, store, scope, run, vault, script, mount, grant, seed, enter, requestId, cycle, connect };
}
function action(messages: string): { purpose: string; memoryFeeling?: CognitiveMemoryFeelingContext;
  memoryConfidence: { pTopRelevant: number | null } | null } {
  const parsed = (JSON.parse(messages) as Array<{ content: string }>).map(message => {
    try { return JSON.parse(message.content); } catch { return null; }
  }).find(value => value?.purpose === 'native-cognitive-action-context');
  assert(parsed); return parsed;
}
function feelingOf(result: CognitiveCycleResult) {
  const value = result.observation?.diagnostic?.context?.memoryFeeling;
  assert(value, 'original native observation must expose the enabled, bounded metadata'); return value;
}
function selected(result: CognitiveCycleResult, option: DecisionOption = 'SILENT') {
  assert.equal(result.kind, 'SELECTED'); assert.equal('option' in result && result.option, option);
}
function terminatedWithoutDispatch(result: CognitiveCycleResult, consumed: number) {
  assert.equal(result.kind, 'NOT_STARTED');
  if (result.kind !== 'NOT_STARTED') assert.fail();
  assert.equal(result.code, 'INTERACTION_TERMINATED');
  assert.equal(result.observation?.callsBefore, consumed); assert.equal(result.observation?.callsAfter, consumed);
  assert.equal(result.observation?.diagnostic?.rawBinding, 'NOT_ENTERED');
  assert.equal(result.observation?.embedding.attempted, false); assert.equal(result.observation?.embedding.admitted, false);
  assert.equal(result.observation?.execution.status, 'NOT_SELECTED');
}
const noSignals: MemoryConfidenceObservation = { scope: 'native-4', supportScore: null, margin: null,
  disagreement: null, coverage: null, sourceFreshness: null, hasEligibleHit: false };
function pairedEffort() {
  const good: MemoryConfidenceObservation = { scope: 'native-4', supportScore: .85, margin: .5,
    disagreement: .05, coverage: .9, sourceFreshness: .9, hasEligibleHit: true };
  const weak: MemoryConfidenceObservation = { scope: 'native-4', supportScore: .8, margin: .02,
    disagreement: .9, coverage: .2, sourceFreshness: .1, hasEligibleHit: true };
  const confidence = fitMemoryConfidence([good, weak].flatMap((observation, i) => (['zh', 'en', 'ja'] as const).map(language => ({
    familyId: 'feeling-confidence-' + i, language, observation, relevant: (i === 0 ? 1 : 0) as 0 | 1 }))),
  { scope: 'native-4', iterations: 600, learningRate: .2, l2: .001 });
  const model = fitCognitiveEffort(confidence, [{ id: 'native-selected-recall', action: 'recall', effort: 'low', maxTokens: 64, maxCalls: 1 }],
    [{ pairId: 'feeling-pair', familyId: 'feeling-paired-family', language: 'en', armId: 'native-selected-recall',
      baselineSnapshotId: 'same-synthetic-snapshot', actionStartSnapshotId: 'same-synthetic-snapshot', observation: noSignals,
      afterObservation: good, before: { decision: 'unknown', relevant: null }, after: { decision: 'answer', relevant: 1 },
      actualIncremental: { calls: 1, tokens: 4, latencyMs: 10 } }],
    { loss: { unsupported: 1, abstain: .25 }, iterations: 500, learningRate: .02, l2: .001 });
  return { model, perCallTokenCap: 64, costWeights: { calls: .01, tokens: .001, latencyMs: .00001 } };
}

test('memory feeling is a closed explicit opt-in; absent preserves original counted bytes and behavior', async t => {
  const f = await native(t), original = config(), host = f.mount(original), selection = await f.enter();
  const { result, requestId } = await f.cycle(selection, 'disabled'); selected(result);
  const self = original.self();
  const expected = composeCycleContext({ identity: { english: self.factCard + '\nUnknowns: ' + JSON.stringify(self.unknowns)
    + '\nContinuity: ' + JSON.stringify(self.continuity), citations: [] }, currentInput: null, history: [], think: null,
    memory: [], openItems: [], body: null }, { ...original.context,
    protocolMessages: [...buildLiveChoiceMessages({ cycleId: requestId, mode: 'PARTICIPATING', input: null }, DECISION_PROTOCOL),
      { role: 'user', content: JSON.stringify({ purpose: 'native-cognitive-action-context', readMailId: null,
        pending: [], memoryConfidence: null, effort: null }) }] });
  assert.equal(expected.status, 'available');
  if (expected.status !== 'available') assert.fail();
  assert.equal(f.script.calls.at(-1)!.messages, JSON.stringify(expected.messages));
  assert.equal(action(f.script.calls.at(-1)!.messages).memoryFeeling, undefined);
  assert.equal(result.observation?.diagnostic?.context?.memoryFeeling, undefined);
  assert.equal(f.script.calls.length, 2); assert.equal(f.vault.reserved, 2);
  for (const value of [{ mode: 'other', demand: .5 }, { mode: 'heuristic', demand: -1 }, { mode: 'categorical', demand: 1.1 },
    { mode: 'heuristic', demand: NaN }, { mode: 'heuristic', demand: .5, permission: true },
    { mode: 'categorical', demand: .5, sourceMonitoring: false }]) {
    assert.throws(() => captureCognitiveCycleConfig({ ...original, memoryFeeling: value } as CognitiveCycleConfig));
  }
});

test('completed native RECALL keeps exact query, receipt, selected statement and captured provenance', async t => {
  const f = await native(t), ancestor = f.seed('red', 'intermediate red statement');
  const red = { source: ancestor.source, parent: ancestor.ref, ref: publish(f.store, f.store.scope(f.scope.id), [ancestor.ref], {
    kind: 'claim', basis: 'self_report', statement: 'red key', validFrom: null, validTo: null }) };
  const blue = f.seed('blue', 'blue key'), refs = [red.ref, blue.ref];
  const seen: CognitiveEmbeddingRequest[] = [];
  const host = f.mount({ ...config(), memoryFeeling: feeling(), recall: recall(request => {
    seen.push(request); assert.equal(request.validateBeforeSend(), true); return Promise.resolve(encoded(request));
  }) }, refs), selection = await f.enter();
  const before = await f.cycle(selection, 'not-looked-up'); selected(before.result);
  const unattempted = feelingOf(before.result); assert.equal(unattempted.assessment.lookupStatus, 'not-attempted');
  assert.equal(unattempted.assessment.state, 'unknown'); assert.equal(unattempted.assessment.hintScope, 'readable-pool-only');
  const looked = await f.cycle(selection, 'lookup', 'RECALL', { RECALL: { query: 'blue finder' } }); selected(looked.result, 'RECALL');
  assert.equal(f.vault.requestReceipt(looked.requestId)?.state, 'completed_no_output');
  assert.equal(seen.length, 1); assert.deepEqual(seen[0]!.candidates.map(item => item.ref), refs);
  assert(seen[0]!.candidates.every(item => !item.text.includes('RAW_EVENT_BODY')));
  const next = await f.cycle(selection, 'after-lookup'); selected(next.result);
  const meta = feelingOf(next.result), prompted = action(f.script.calls.at(-1)!.messages).memoryFeeling!;
  assert.equal(meta.scope, 'last_completed_lookup'); assert.equal(meta.assessment.state, 'have_notes');
  assert.equal(meta.assessment.queryId, 'recall-' + hash([looked.requestId, 'blue finder']));
  assert.equal(meta.lookup?.requestId, looked.requestId); assert.equal(meta.lookup?.query, 'blue finder');
  assert.equal(meta.lookup?.reason, 'accepted'); assert.deepEqual(meta.availableRecords.map(item => item.ref), refs);
  assert.equal(red.source.currentStatus, 'active', 'the original event receipt remains a separate fact');
  assert.deepEqual(meta.availableRecords[0]!.sourceRefs, [{ id: red.parent.id, revision: red.parent.revision }]);
  assert.deepEqual(meta.availableRecords[0]!.rootEventRefs, [{ id: red.source.id, revision: red.source.revision }]);
  assert.deepEqual(meta.presentedRefs, meta.lookup?.matchedRefs);
  assert.equal(Object.hasOwn(prompted, 'presentedRefs'), false, 'never append uncounted post-compilation fields');
  assert.equal(prompted.semantics, 'QUERY_AVAILABILITY_NOT_READ_NOT_TRUTH_NOT_PERMISSION');
  assert.equal(meta.assessment.impression, 'unknown'); assert.equal(meta.assessment.components.conflict, null);
  assert.equal(meta.assessment.consultValue, null); assert(!f.script.calls.at(-1)!.messages.includes('RAW_EVENT_BODY'));
  assert(!f.script.calls.at(-1)!.messages.includes('readingMemory'), 'legacy recall keeps its original message shape');
  assert.equal(f.script.calls.length, 4); assert.equal(f.vault.reserved, 4);
  terminatedWithoutDispatch(await host.considerCognitive({ requestId: looked.requestId, selection }), 4);
  assert.equal(f.script.calls.length, 4); assert.equal(seen.length, 1);
});

test('native RECALL presents the published basis only on selected rows when source monitoring is enabled', async t => {
  const f = await native(t), refs = [f.seed('monitored-red', 'red key').ref, f.seed('monitored-blue', 'blue key').ref];
  f.mount({ ...config(), memoryFeeling: { ...feeling(), sourceMonitoring: true }, recall: recall() }, refs);
  const selection = await f.enter();
  const first = await f.cycle(selection, 'source-monitor-recall', 'RECALL', { RECALL: { query: 'blue finder' } });
  selected(first.result, 'RECALL');
  const next = await f.cycle(selection, 'source-monitor-answer');
  selected(next.result);
  const messages = JSON.parse(f.script.calls.at(-1)!.messages) as { content: string }[];
  const data = messages.map(({ content }) => {
    try { return JSON.parse(content); } catch { return null; }
  }).find(value => value?.purpose === 'bounded-cognitive-cycle-context');
  assert(data);
  assert(data.memory.length > 0);
  assert.deepEqual(data.memory.map((item: { id: string }) => item.id), next.result.observation!.diagnostic!.context!.selectedIds.memory);
  for (const item of data.memory) assert.deepEqual(item.evidence, { form: 'stored_statement', basis: 'self_report' });
  assert(data.readingMemory.includes('Exact wording'));
  assert(!JSON.stringify(data).includes('RAW_EVENT_BODY'));
  assert.equal(f.script.calls.length, 3);
});

test('unconfigured lookup, completed empty pool and policy rejection retain different native facts', async t => {
  const unavailable = await native(t), unavailableHost = unavailable.mount({ ...config(), memoryFeeling: feeling() });
  const unavailableSelection = await unavailable.enter(), unavailableCycle = await unavailable.cycle(unavailableSelection, 'no-recall-port');
  selected(unavailableCycle.result); assert.equal(feelingOf(unavailableCycle.result).assessment.lookupStatus, 'unavailable');
  assert.equal(feelingOf(unavailableCycle.result).assessment.state, 'unavailable'); assert.equal(unavailableHost.snapshot().actualPending, false);
  for (const reason of ['empty-index', 'below-threshold', 'policy-not-qualified'] as const) {
    const f = await native(t), p = policy(), refs = reason === 'empty-index' ? [] : [f.seed(reason, 'red key').ref];
    const calibration = reason === 'policy-not-qualified'
      ? { ...p.calibration.hybrid, status: 'NO_QUALIFIED_POLICY' as const, minimumTopScore: null, minimumGap: null }
      : reason === 'below-threshold' ? { ...p.calibration.hybrid, status: 'QUALIFIED' as const, minimumTopScore: 1, minimumGap: 0 }
        : p.calibration.hybrid;
    f.mount({ ...config(), memoryFeeling: feeling(), recall: recall(undefined, { ...p, calibration: { ...p.calibration, hybrid: calibration } }) }, refs);
    const selection = await f.enter(), completed = await f.cycle(selection, reason, 'RECALL', { RECALL: { query: 'blue finder' } });
    selected(completed.result, 'RECALL'); assert.equal(f.vault.requestReceipt(completed.requestId)?.state, 'completed_no_output');
    const next = await f.cycle(selection, reason + '-observe'), meta = feelingOf(next.result);
    assert.equal(meta.assessment.lookupStatus, 'completed'); assert.equal(meta.lookup?.reason, reason);
    assert.deepEqual(meta.lookup?.matchedRefs, []); assert.deepEqual(meta.presentedRefs, []);
    assert.notEqual(meta.assessment.state, 'have_notes'); assert.notEqual(meta.assessment.lookupStatus, 'not-attempted');
    if (reason === 'empty-index') assert.equal(meta.assessment.state, 'not_found');
  }
});

test('an admitted UNKNOWN recall replaces the previous success without retaining its body, refs or query text', async t => {
  const f = await native(t), refs = [f.seed('unknown-red', 'red key').ref, f.seed('unknown-blue', 'blue key').ref];
  let calls = 0;
  const host = f.mount({ ...config(), memoryFeeling: feeling(), recall: recall(request => {
    assert.equal(request.validateBeforeSend(), true); calls++;
    return Promise.resolve(calls === 1 ? encoded(request) : { ...encoded(request), query: Array<number>(384).fill(0) });
  }) }, refs), selection = await f.enter();
  const first = await f.cycle(selection, 'first-success', 'RECALL', { RECALL: { query: 'blue finder' } }); selected(first.result, 'RECALL');
  const failed = await f.cycle(selection, 'failed-attempt', 'RECALL', { RECALL: { query: 'different exact query' } });
  assert.equal(failed.result.kind, 'UNKNOWN'); assert.equal(f.vault.requestReceipt(failed.requestId)?.state, 'unknown');
  const next = await f.cycle(selection, 'unknown-observation'), meta = feelingOf(next.result);
  assert.equal(meta.scope, 'last_lookup_attempt'); assert.equal(meta.assessment.state, 'unknown');
  assert.equal(meta.assessment.lookupStatus, 'unknown'); assert.equal(meta.lookup?.requestId, failed.requestId);
  assert.equal(meta.lookup?.queryId, 'recall-' + hash([failed.requestId, 'different exact query']));
  assert.equal(meta.lookup?.query, null); assert.equal(meta.lookup?.reason, null);
  assert.deepEqual(meta.lookup?.matchedRefs, []); assert.deepEqual(meta.presentedRefs, []);
  assert.equal(meta.assessment.hintScope, 'readable-pool-only'); assert.equal(meta.availableRecords.length, 2);
  assert(!f.script.calls.at(-1)!.messages.includes('red key')); assert(!f.script.calls.at(-1)!.messages.includes('different exact query'));
  terminatedWithoutDispatch(await host.considerCognitive({ requestId: failed.requestId, selection }), 4);
  assert.equal(f.script.calls.length, 4); assert.equal(calls, 2);
});

test('an encoder that never passes the original gate cannot overwrite a completed lookup', async t => {
  for (const failure of ['gate-not-called', 'gate-denied'] as const) {
    const f = await native(t), refs = [f.seed(failure, 'red key').ref, f.seed(failure + '-blue', 'blue key').ref];
    let calls = 0;
    f.mount({ ...config(), memoryFeeling: feeling(), recall: recall(request => {
      calls++;
      if (calls === 1) assert.equal(request.validateBeforeSend(), true);
      else if (failure === 'gate-denied') {
        f.mono.advanceTo(f.mono.sample() + 2001); assert.equal(request.validateBeforeSend(), false);
      }
      return Promise.resolve(encoded(request));
    }) }, refs);
    const selection = await f.enter(), first = await f.cycle(selection, 'gate-first', 'RECALL', { RECALL: { query: 'blue finder' } });
    selected(first.result, 'RECALL');
    const denied = await f.cycle(selection, failure, 'RECALL', { RECALL: { query: 'not an admitted lookup' } });
    assert.equal(denied.result.kind, 'UNKNOWN'); assert.equal(denied.result.observation?.embedding.admitted, false);
    const next = await f.cycle(selection, 'gate-after'), meta = feelingOf(next.result);
    assert.equal(meta.scope, 'last_completed_lookup'); assert.equal(meta.lookup?.requestId, first.requestId);
    assert.equal(meta.assessment.state, 'have_notes'); assert.equal(calls, 2);
  }
});

test('readable query notes remain separate from compiler budget omissions and exact counted messages', async t => {
  const f = await native(t), refs = [f.seed('omitted-red', 'red key').ref, f.seed('omitted-blue', 'blue key').ref];
  const base = config(), counted: string[] = [];
  const host = f.mount({ ...base, memoryFeeling: feeling(), recall: recall(), context: { ...base.context, maxInputTokens: 10,
    countMessages: messages => { const bytes = JSON.stringify(messages); counted.push(bytes); return bytes.includes('red key') ? 100 : 1; } } }, refs);
  const selection = await f.enter(); selected((await f.cycle(selection, 'budget-recall', 'RECALL', { RECALL: { query: 'blue finder' } })).result, 'RECALL');
  const next = await f.cycle(selection, 'budget-context'), meta = feelingOf(next.result), context = next.result.observation!.diagnostic!.context!;
  selected(next.result); assert.equal(meta.assessment.state, 'have_notes'); assert(meta.availableRecords.length > 0);
  assert.deepEqual(meta.presentedRefs, []); assert.deepEqual(context.selectedIds.memory, []);
  assert(context.omissions.some(item => item.section === 'memory' && item.reason === 'BUDGET'));
  const bytes = f.script.calls.at(-1)!.messages; assert(counted.includes(bytes)); assert(!bytes.includes('red key'));
  assert.equal(Object.hasOwn(action(bytes).memoryFeeling!, 'presentedRefs'), false);
  assert.equal(host.snapshot().callsConsumed, 3);
});

test('real source changes fence raw; a BUSY grant replacement leaves the original authority intact', async t => {
  for (const mutation of ['expired', 'revoked'] as const) {
    const f = await native(t), red = f.seed(mutation, 'red key', mutation === 'expired' ? 100_100 : null), refs = [red.ref];
    const base = config(); let armed = false, changed = false, host!: NativeHost;
    host = f.mount({ ...base, memoryFeeling: feeling(), recall: recall(undefined, { ...policy(), calibration: {
      ...policy().calibration, hybrid: { status: 'QUALIFIED', minimumTopScore: 0, minimumGap: 0, counts: null } } }),
      context: { ...base.context, countMessages: messages => {
        if (armed && !changed) {
          changed = true;
          if (mutation === 'expired') f.wall.advanceTo(100_100);
          else f.store.revoke(f.store.scope(f.scope.id), red.source);
        }
        return messages.length;
      } } }, refs);
    const selection = await f.enter(); selected((await f.cycle(selection, 'source-first', 'RECALL', { RECALL: { query: 'red key' } })).result, 'RECALL');
    const before = f.script.calls.length; armed = true;
    const failed = await f.cycle(selection, 'source-' + mutation);
    assert(changed); assert.equal(failed.result.kind, 'UNKNOWN'); assert.equal(f.script.calls.length, before);
    assert.equal(failed.result.observation?.diagnostic?.rawBinding, 'NOT_ENTERED');
    assert.equal(f.vault.requestReceipt(failed.requestId)?.state, 'unknown');
    // A failed source fence is not serialized as a guessed per-source revocation.
    assert(!f.script.calls.at(-1)!.messages.includes('"reason":"revoked"'));
  }
  // replaceContextGrant refuses at idle()/BUSY before any grant/stamp mutation. A caught
  // refusal need not invalidate an otherwise valid cycle, and it cannot widen its candidates.
  const f = await native(t), granted = f.seed('kept-grant', 'red key'), withheld = f.seed('withheld-grant', 'WITHHELD_MEMORY_STATEMENT');
  const refs = [granted.ref], base = config(), p = policy(), seen: CognitiveEmbeddingRequest[] = [];
  let armed = false, attempted = false, host!: NativeHost;
  host = f.mount({ ...base, memoryFeeling: feeling(), recall: recall(request => {
    seen.push(request); assert.equal(request.validateBeforeSend(), true); return Promise.resolve(encoded(request));
  }, { ...p, calibration: { ...p.calibration, hybrid: { status: 'QUALIFIED', minimumTopScore: 0, minimumGap: 0, counts: null } } }),
  context: { ...base.context, countMessages: messages => {
    if (armed && !attempted) {
      attempted = true;
      assert.throws(() => host.replaceContextGrant(f.grant([...refs, withheld.ref])), { code: 'BUSY' });
    }
    return messages.length;
  } } }, refs);
  const selection = await f.enter(), first = await f.cycle(selection, 'kept-first', 'RECALL', { RECALL: { query: 'red key' } });
  selected(first.result, 'RECALL'); armed = true;
  const legal = await f.cycle(selection, 'refused-replacement'), meta = feelingOf(legal.result);
  assert(attempted); selected(legal.result); assert.equal(meta.lookup?.requestId, first.requestId);
  assert.deepEqual(meta.availableRecords.map(item => item.ref), refs);
  assert(!f.script.calls.at(-1)!.messages.includes('WITHHELD_MEMORY_STATEMENT'));
  const later = await f.cycle(selection, 'kept-after-refusal', 'RECALL', { RECALL: { query: 'red key' } }); selected(later.result, 'RECALL');
  assert.equal(seen.length, 2); assert.deepEqual(seen[1]!.candidates.map(item => item.ref), refs);
});

test('same refs under a new grant generation clear both the query focus and the old completed lookup', async t => {
  const f = await native(t), refs = [f.seed('same-red', 'red key').ref, f.seed('same-blue', 'blue key').ref];
  const host = f.mount({ ...config(), memoryFeeling: feeling(), recall: recall() }, refs), selection = await f.enter();
  const first = await f.cycle(selection, 'grant-first', 'RECALL', { RECALL: { query: 'blue finder' } }); selected(first.result, 'RECALL');
  host.replaceContextGrant(f.grant(refs)); const fresh = host.select(emptySlots());
  const observed = await f.cycle(fresh, 'grant-fresh'), meta = feelingOf(observed.result);
  assert.equal(meta.scope, 'current_cycle'); assert.equal(meta.lookup, null);
  assert.equal(meta.assessment.lookupStatus, 'not-attempted'); assert.deepEqual(meta.presentedRefs, []);
  const repeated = await f.cycle(fresh, 'grant-repeat', 'RECALL', { RECALL: { query: 'blue finder' } }); selected(repeated.result, 'RECALL');
  const after = feelingOf((await f.cycle(fresh, 'grant-after')).result);
  assert.notEqual(after.assessment.queryId, 'recall-' + hash([first.requestId, 'blue finder']));
  assert.equal(after.assessment.queryId, 'recall-' + hash([repeated.requestId, 'blue finder']));
});

test('a new real input keeps its distinct query identity through the following empty cycle', async t => {
  const f = await native(t, true), refs = [f.seed('input-red', 'red key').ref, f.seed('input-blue', 'blue key').ref];
  const host = f.mount({ ...config(), memoryFeeling: feeling(), metacognition: pairedEffort(), recall: recall() }, refs);
  const transport = await f.connect(), selection = await f.enter();
  const looked = await f.cycle(selection, 'input-prior', 'RECALL', { RECALL: { query: 'blue finder' } }); selected(looked.result, 'RECALL');
  await transport.send('SYNTHETIC_NEW_QUESTION_EXACT_BYTES');
  const withInput = await f.cycle(selection, 'new-native-input'), current = feelingOf(withInput.result);
  selected(withInput.result); assert.equal(host.snapshot().lastCycle?.inputTaken, true);
  assert.equal(current.scope, 'current_input'); assert.equal(current.assessment.state, 'unknown');
  assert.equal(current.lookup?.requestId, looked.requestId);
  assert.notEqual(current.assessment.queryId, current.lookup?.queryId); assert(current.assessment.queryMismatches.length > 0);
  assert.equal(current.assessment.hintScope, 'readable-pool-only'); assert.equal(current.availableRecords.length, 2);
  assert.equal(action(f.script.calls.at(-1)!.messages).memoryConfidence?.pTopRelevant, null);
  const after = await f.cycle(selection, 'no-new-input'), later = feelingOf(after.result);
  selected(after.result); assert.equal(host.snapshot().lastCycle?.inputTaken, false);
  assert.equal(later.scope, 'current_input'); assert.equal(later.assessment.queryId, current.assessment.queryId);
  assert.equal(later.assessment.state, 'unknown'); assert.notEqual(later.assessment.queryId, later.lookup?.queryId);
  assert.equal(transport.stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
});

test('READ_MAIL after prepare advances query focus only after its native applied episode', async t => {
  const f = await native(t, true), refs = [f.seed('mail-red', 'red key').ref, f.seed('mail-blue', 'blue key').ref];
  const host = f.mount({ ...config(), memoryFeeling: feeling(), recall: recall() }, refs), transport = await f.connect(), selection = await f.enter();
  const looked = await f.cycle(selection, 'mail-prior', 'RECALL', { RECALL: { query: 'blue finder' } }); selected(looked.result, 'RECALL');
  await transport.send('SYNTHETIC_DEFERRED_MAIL');
  const read = await f.cycle(selection, 'read-mail', 'ACT', { ACT: { action: 'READ_MAIL', selectedId: 'current-inbox' } }, { deferInput: true });
  selected(read.result, 'ACT'); assert.equal(host.snapshot().lastCycle?.inputTaken, true);
  assert.equal(feelingOf(read.result).scope, 'last_completed_lookup');
  assert(!f.script.calls.at(-1)!.messages.includes('SYNTHETIC_DEFERRED_MAIL'));
  const next = await f.cycle(selection, 'mail-observation'), meta = feelingOf(next.result);
  assert.equal(meta.scope, 'current_input'); assert.equal(meta.assessment.state, 'unknown');
  assert.notEqual(meta.assessment.queryId, meta.lookup?.queryId); assert.match(f.script.calls.at(-1)!.messages, /SYNTHETIC_DEFERRED_MAIL/);
  terminatedWithoutDispatch(await host.considerCognitive({ requestId: read.requestId, selection, deferInput: true }), 4);
  assert.equal(f.script.calls.length, 4);
  const afterDuplicate = feelingOf((await f.cycle(selection, 'mail-after-duplicate')).result);
  assert.equal(afterDuplicate.assessment.queryId, meta.assessment.queryId);
});

test('same-cycle native input followed by admitted RECALL retains the newer lookup focus in finally', async t => {
  const f = await native(t, true), refs = [f.seed('same-cycle-red', 'red key').ref, f.seed('same-cycle-blue', 'blue key').ref];
  const host = f.mount({ ...config(), memoryFeeling: feeling(), recall: recall() }, refs), transport = await f.connect(), selection = await f.enter();
  await transport.send('SYNTHETIC_INPUT_THEN_RECALL');
  const recalled = await f.cycle(selection, 'input-and-recall', 'RECALL', { RECALL: { query: 'blue finder' } });
  selected(recalled.result, 'RECALL'); assert.equal(host.snapshot().lastCycle?.inputTaken, true);
  const next = feelingOf((await f.cycle(selection, 'after-input-and-recall')).result);
  assert.equal(next.scope, 'last_completed_lookup'); assert.equal(next.assessment.state, 'have_notes');
  assert.equal(next.assessment.queryId, 'recall-' + hash([recalled.requestId, 'blue finder']));
  assert.deepEqual(next.assessment.queryMismatches, []);
});

test('only the already selected paired RECALL value replaces the original bonus; categorical is zero', async t => {
  const paired = pairedEffort();
  for (const mode of ['disabled', 'categorical', 'heuristic'] as const) {
    const f = await native(t), refs = [f.seed('effort-' + mode, 'red key').ref];
    f.mount({ ...config(), metacognition: paired, recall: recall(), ...(mode === 'disabled' ? {} : { memoryFeeling: feeling(mode) }) }, refs);
    const selection = await f.enter(), result = (await f.cycle(selection, 'effort-' + mode)).result; selected(result);
    const proposal = result.observation!.effortProposal!, observed = result.observation!.diagnostic!;
    assert.equal(proposal.action, 'recall'); assert.equal(proposal.selectedArmId, 'native-selected-recall');
    const utility = observed.decision!.opportunityUtilities!.RECALL;
    if (mode === 'disabled') { assert.equal(utility, 1); assert.equal(observed.context!.memoryFeeling, undefined); }
    else {
      const meta = feelingOf(result);
      const expected = mode === 'categorical' ? 0 : Math.max(-1, Math.min(1, proposal.netValue! / paired.model.loss.unsupported));
      assert.equal(meta.assessment.consultValue, expected); assert.equal(utility, expected);
      assert(expected < 1); assert.equal(result.observation!.executedEffortArmId, null);
    }
    assert.equal(f.script.calls.length, 2, 'a numerical proposal never starts another call');
  }
});

test('exhausted incremental budget and current-raw effort never manufacture consultation value', async t => {
  const paired = pairedEffort(), f = await native(t, false, 2), refs = [f.seed('cap', 'red key').ref];
  const host = f.mount({ ...config(), memoryFeeling: feeling(), metacognition: paired, recall: recall() }, refs), selection = await f.enter();
  const last = (await f.cycle(selection, 'last-budgeted-call')).result; selected(last);
  assert.equal(last.observation!.effortProposal!.selectedArmId, null);
  assert(last.observation!.effortProposal!.alternatives.every(row => row.status === 'CAP_EXCEEDED'));
  assert.equal(feelingOf(last).assessment.consultValue, null);
  const entriesBefore = f.script.calls.length, gatesBefore = f.script.gates.length;
  const admittedBefore = f.script.gates.filter(Boolean).length, reservedBefore = f.vault.reserved, consumedBefore = host.snapshot().callsConsumed;
  // The adapter is entered before the final physical gate. Queue a real gate-checking
  // script so this tests budget refusal, not the fixture's unconfigured-step failure.
  f.script.answer(wire('SILENT'));
  const denied = await host.considerCognitive({ requestId: 'over-budget', selection });
  await until(() => !host.snapshot().actualPending);
  assert.equal(denied.kind, 'UNKNOWN'); assert.equal(f.script.calls.length, entriesBefore + 1);
  assert.deepEqual(f.script.gates.slice(gatesBefore), [false]); assert.equal(f.script.gates.filter(Boolean).length, admittedBefore);
  assert.equal(admittedBefore, 2); assert.equal(f.vault.reserved, reservedBefore); assert.equal(reservedBefore, 2);
  assert.equal(f.vault.requestReceipt('over-budget')?.reserved, false);
  assert.equal(host.snapshot().callsConsumed, consumedBefore);
  assert.equal(denied.observation?.callsBefore, consumedBefore); assert.equal(denied.observation?.callsAfter, consumedBefore);
  assert.equal(denied.observation?.execution.status, 'UNKNOWN'); assert.equal(denied.observation?.execution.delivery, null);
  assert.equal(denied.observation?.embedding.admitted, false);

  const currentRaw = fitCurrentRawEffort(paired.model.confidence, { model: 'synthetic-current-raw', maxTokens: 64, requestRecipe: null },
    [{ id: 'smaller-current-call', maxTokens: 32 }], [{ pairId: 'current-pair', familyId: 'current-family', language: 'en',
      armId: 'smaller-current-call', baselineSnapshotId: 'same-current', actionStartSnapshotId: 'same-current', observation: noSignals,
      baseline: { loss: .5, actual: { calls: 1, tokens: 50, latencyMs: 100 } },
      candidate: { loss: .1, actual: { calls: 1, tokens: 20, latencyMs: 60 } } }],
    { loss: paired.model.loss, iterations: 300, learningRate: .02, l2: .001 });
  const g = await native(t), currentRefs = [g.seed('current-raw', 'red key').ref];
  g.mount({ ...config(), memoryFeeling: feeling(), recall: recall(), metacognition: { ...paired, model: currentRaw } }, currentRefs);
  const currentSelection = await g.enter(), currentResult = (await g.cycle(currentSelection, 'current-raw-only')).result;
  selected(currentResult); assert.equal(currentResult.observation!.effortProposal, null);
  assert.equal(currentResult.observation!.currentRawEffort?.proposal.selectedArmId, 'smaller-current-call');
  assert.equal(feelingOf(currentResult).assessment.consultValue, null);
  assert.equal(currentResult.observation!.diagnostic!.decision!.opportunityUtilities, null);
});

test('private THINK and supplied evaluation prose cannot create impression/conflict or unlock the native mask', async t => {
  const f = await native(t), refs = [f.seed('private', 'red key').ref]; let embedded = 0;
  const supplied = { kind: 'SUPPLIED_EVALUATION_CONTEXT_V1' as const, setting: null,
    privateContext: [], turns: [], recent: [], state: null };
  const host = f.mount({ ...config(), memoryFeeling: feeling(), metacognition: pairedEffort(),
    evaluationContext: { ...supplied, turns: [{ role: 'user', text: 'I remember this; the statements conflict. SYNTHETIC_SUPPLIED_ONLY' }] },
    recall: recall(request => { embedded++; assert.equal(request.validateBeforeSend(), true); return Promise.resolve(encoded(request)); }) }, refs);
  const selection = await f.enter(), thought = await f.cycle(selection, 'private-note', 'THINK', { THINK: { note: 'SYNTHETIC_THINK_IMPRESSION' } });
  selected(thought.result, 'THINK');
  const next = await f.cycle(host.select(emptySlots()), 'private-masked-recall', 'RECALL', { RECALL: { query: 'must remain masked' } });
  assert.equal(next.result.kind, 'SELECTED'); assert.notEqual('option' in next.result && next.result.option, 'RECALL');
  const meta = feelingOf(next.result), diagnostic = next.result.observation!.diagnostic!;
  assert.equal(meta.assessment.impression, 'unknown'); assert.equal(meta.assessment.components.conflict, null);
  assert.equal(meta.assessment.lookupStatus, 'not-attempted'); assert.equal(meta.lookup, null);
  assert.equal(diagnostic.context!.requiresPrivateOutput, true);
  for (const option of ['RECALL', 'SPEAK', 'ASK', 'ACT'] as const) assert.equal(diagnostic.decision!.mask[option], false);
  assert.equal(embedded, 0); assert.match(f.script.calls.at(-1)!.messages, /SYNTHETIC_SUPPLIED_ONLY/);
  assert.match(f.script.calls.at(-1)!.messages, /SUPPLIED_NOT_NATIVE_HISTORY_NOT_PERMISSION/);
  assert.match(f.script.calls.at(-1)!.messages, /SYNTHETIC_THINK_IMPRESSION/);
  assert.equal(next.result.observation!.execution.delivery, null);
});
