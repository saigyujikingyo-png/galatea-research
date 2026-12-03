import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createWakingMemoryPorts } from '../examples/cp1-waking-memory-ports.ts';
import type { WakingMemoryOptions } from '../examples/cp1-waking-memory-ports.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindings, Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import type { AnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';

const sha = (v: string | Uint8Array) => createHash('sha256').update(v).digest('hex');
const permissions = Object.freeze({ transientRawText: true, publish: true, invalidate: true, recall: true });
const concept = { namespace: 'memory-self-task-policy-v1', calibration: null,
  forgetHalfLifeMs: 86_400_000, steps: 3, damping: .6, associationWeight: .5 };
function root(t: TestContext) {
  const path = mkdtempSync(join(tmpdir(), 'waking-memory-'));
  writeFileSync(join(path, 'INDEX.json'), JSON.stringify({ synthetic: true, retained: true }));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + path); return path;
}
function save(path: string, value: unknown) {
  const bytes = Buffer.from(JSON.stringify(value)); writeFileSync(path, bytes);
  return { path, sha256: sha(bytes) };
}
/** Shape-only software artifact, never a learned/qualified product or an encoder output. */
function softwareOptions(path: string): WakingMemoryOptions {
  const modelDir = join(path, 'model'), evidenceRoot = join(path, 'encode'); mkdirSync(modelDir); mkdirSync(evidenceRoot);
  const worker = save(join(path, 'never-executed.py'), 'THIS IS NOT A MODEL WORKER');
  const manifest = save(join(path, 'synthetic-manifest.json'), { synthetic: true });
  const calibration = { status: 'QUALIFIED', minimumTopScore: .5, minimumGap: .1, counts: null };
  const policy = save(join(path, 'synthetic-policy.json'), { format: 'MEMORY_SELF_TASK_POLICY_V1',
    binding: { embeddingRevision: 'intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3',
      manifestSha256: manifest.sha256, workerSha256: worker.sha256, concept },
    result: { status: 'QUALIFIED', policy: { version: 2, poolKind: 'native-4',
      featureSchema: 'memory-hybrid-bm25-dense-metadata-query-signals-v2', coefficients: Array(20).fill(0),
      centers: Array(19).fill(0), scales: Array(19).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } } } });
  return { embedding: { pythonPath: process.execPath, workerPath: worker.path, workerSha256: worker.sha256,
    modelDir, manifestPath: manifest.path, manifestSha256: manifest.sha256, evidenceRoot }, policy,
    conflictReference: 'empty-reference-v1', permissions, ownerCurrent: () => true, bindTraceProducer: bindSyntheticTraceProducer,
    formationBudget: { contextTokens: 12288, maxTokens: 4096, maxFinalBytes: 16384 } };
}
function base(path: string): Cp1LocalBindingsConfig {
  const run = join(path, 'run'); mkdirSync(run);
  return cp1BodyFixtureConfig(path, run);
}

test('assembly is opt-in and preserves the full prepared subject and original N recipe', async t => {
  const path = root(t), options = softwareOptions(path), original = base(path);
  const before = JSON.stringify(original), ports = createWakingMemoryPorts(original, options);
  t.after(() => ports.close());
  const candidate = { ...original, perceptualMemory: ports.perceptualMemory };
  assert.equal(JSON.stringify(original), before);
  for (const key of Object.keys(original) as (keyof Cp1LocalBindingsConfig)[]) assert.equal(candidate[key], original[key], key);
  const { formation, recall } = candidate.perceptualMemory;
  assert.equal(formation.rawConfig.endpoint, original.http.endpoint);
  assert.equal(formation.rawConfig.model, original.http.model);
  assert.deepEqual(formation.rawConfig.requestRecipe, original.http.requestRecipe);
  assert.equal(original.http.maxTokens, 256); assert.equal(formation.rawConfig.maxTokens, 4096);
  assert.deepEqual(formation.phaseBudgets, { extraction: { maxTokens: 4096, maxFinalBytes: 16384 }, conflict: { maxTokens: 4096, maxFinalBytes: 16384 } });
  assert.deepEqual(formation.bank.records, []); assert.deepEqual(formation.bank.embeddings, []);
  assert.equal(recall.strategy, 'concept-q-v2'); assert.equal(recall.policy.version, 2);
  assert.equal(recall.scope, 'native-4'); assert.equal(recall.limit, 1);
  assert.equal(formation.embedding.encode, recall.encode);
  assert.deepEqual(readdirSync(options.embedding.evidenceRoot), []);
  assert.throws(() => createWakingMemoryPorts(candidate, options), /ALREADY_ENABLED/);
});

test('artifact hashes, V2 pool, encoder pairing and calibrated policy are checked before use', t => {
  const path = root(t), options = softwareOptions(path), config = base(path);
  assert.throws(() => createWakingMemoryPorts(config, { ...options, policy: { ...options.policy, sha256: '0'.repeat(64) } }), /ARTIFACT_HASH/);
  assert.throws(() => createWakingMemoryPorts(config, { ...options, embedding: { ...options.embedding, workerSha256: '0'.repeat(64) } }), /ARTIFACT_HASH/);
  const source = JSON.parse(readFileSync(options.policy.path, 'utf8'));
  for (const [name, change] of [
    ['v3', (a: typeof source) => { a.result.policy.version = 3; }],
    ['full', (a: typeof source) => { a.result.policy.poolKind = 'full-2000'; }],
    ['encoder', (a: typeof source) => { a.binding.manifestSha256 = '0'.repeat(64); }],
    ['unqualified', (a: typeof source) => { a.result.policy.calibration.hybrid.status = 'NO_QUALIFIED_POLICY'; }],
  ] as const) {
    const changed = structuredClone(source); change(changed);
    assert.throws(() => createWakingMemoryPorts(config, { ...options, policy: save(join(path, name + '.json'), changed) }), /POLICY_BINDING/);
  }
  assert.deepEqual(readdirSync(options.embedding.evidenceRoot), []);
});

test('owner loss and close fence CPU work without granting permissions or claiming a Raw request settled', async t => {
  const path = root(t), options = softwareOptions(path), config = base(path);
  let current = false, nativeGate = 0;
  const ports = createWakingMemoryPorts(config, { ...options, ownerCurrent: () => current,
    permissions: { ...permissions, publish: false, invalidate: false } });
  assert.equal(ports.perceptualMemory.permissions.publish, false);
  assert.equal(ports.perceptualMemory.formation.validateBeforeSend({ requestId: 'f', dialogueId: 'd', phase: 'extraction', ordinal: 1, inputSha256: '0'.repeat(64) }), false);
  const input = { requestId: 'no-spawn', query: 'synthetic', candidates: [], signal: new AbortController().signal,
    validateBeforeSend: () => { nativeGate++; return true; } };
  await assert.rejects(ports.perceptualMemory.recall.encode(input), /NOT_CURRENT/);
  current = true;
  const closing = ports.close(); assert.equal(ports.close(), closing); await closing;
  await assert.rejects(ports.perceptualMemory.recall.encode(input), /NOT_CURRENT/);
  assert.throws(() => ports.perceptualMemory.formation.budget.countPromptTokens([{ role: 'user', content: 'no worker' }]), /TOKENIZER_UNAVAILABLE/);
  assert.equal(nativeGate, 0); assert.deepEqual(readdirSync(options.embedding.evidenceRoot), []);
});

type ActualSpec = Readonly<{ policy: WakingMemoryOptions['policy']; embedding: Omit<WakingMemoryOptions['embedding'], 'evidenceRoot'>;
  tokenizer: Cp1LocalBindingsConfig['tokenizer'] }>;
function actualSpec(): ActualSpec {
  const file = process.env.WAKING_MEMORY_SPEC, expected = process.env.WAKING_MEMORY_SPEC_SHA256;
  assert.ok(file && expected, 'Explicit private artifact paths and hash are required.');
  const bytes = readFileSync(file); assert.equal(sha(bytes), expected); return JSON.parse(bytes.toString('utf8')) as ActualSpec;
}
const code = 'A1B2C3D4E5';
const notes = [`The dispatch bay for code ${code} is bay-4.`, `The storage bay for code ${code} is bay-9.`,
  `The inspection bay for code ${code} is bay-0.`, 'Previous controlled task: completed.'];
function content(messages: readonly RawTextMessage[]) {
  for (const m of messages) if (typeof m.content === 'string') {
    try { const parsed = JSON.parse(m.content); if (parsed.purpose === 'bounded-cognitive-cycle-context') return parsed as { memory: { text: string }[] }; }
    catch { /* The system protocol is text. */ }
  }
  throw new Error('ACTUAL_CONTEXT_MISSING');
}
const decision = (option: 'RECALL' | 'SILENT', payloads: DecisionV5['payloads'] = {}) => JSON.stringify({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(k => [k, k === option ? 4 : -4])), payloads });
const response = (text: string) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
  message: { role: 'assistant', content: text } }] }), { headers: { 'content-type': 'application/json' } });

test('pinned trained V2 and real CPU E5 reach original CP1 form/approve/bind/recall; other-language results remain observations',
  { skip: process.env.WAKING_MEMORY_SPEC === undefined, timeout: 180_000 }, async t => {
    const path = root(t), assets = actualSpec(), evidenceRoot = join(path, 'encode'); mkdirSync(evidenceRoot);
    const { body: _body, ...original } = base(path);
    const config: Cp1LocalBindingsConfig = { ...original, tokenizer: assets.tokenizer,
      perception: { journalId: original.perception.journalId, body: { body_id: 'body', label: 'Synthetic' } },
      vault: { ...original.vault, maxCalls: 12 }, limits: { total: 12, hourly: 12, daily: 12 }, timeoutMs: 120_000,
      http: { ...original.http, maxRequestBytes: 131072 }, maxInputTokens: 8192 };
    let current = true, formationCalls = 0, head = decision('SILENT');
    const hostWires: { messages: RawTextMessage[] }[] = [], formationWires: unknown[] = [];
    const ports = createWakingMemoryPorts(config, { ...assets, embedding: { ...assets.embedding, evidenceRoot },
      conflictReference: 'empty-reference-v1', permissions, ownerCurrent: () => current,
      formationBudget: { contextTokens: 12288, maxTokens: 4096, maxFinalBytes: 16384 },
      fetch: async (url, init) => {
        assert.equal(String(url), config.http.endpoint); formationCalls++;
        const body = JSON.parse(init!.body as string); formationWires.push(body);
        assert.equal(body.model, config.http.model); assert.equal(body.max_tokens, 4096);
        const input = JSON.parse(body.messages[1].content);
        assert.equal(input.dialogue.turns[0].text, notes.join('\n'));
        return response(JSON.stringify({ version: 1, dialogueId: input.dialogue.dialogueId,
          items: notes.map((statement, id) => ({ id, op: 'assert', kind: 'fact', statement, validFrom: input.dialogue.date, validTo: null,
            evidence: [{ turn: 0, quote: statement }], targets: [], semantics: {
              subject: { text: id === 3 ? 'Previous controlled task' : `code ${code}`, kind: 'named' },
              relation: id === 3 ? 'outcome' : ['dispatch bay', 'storage bay', 'inspection bay'][id],
              value: { kind: 'text', text: ['bay-4', 'bay-9', 'bay-0', 'completed'][id], unit: null },
              polarity: 'positive', modality: 'asserted' } })) }));
      } });
    const priorFetch = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
      assert.equal(String(url), config.http.endpoint); hostWires.push(JSON.parse(init!.body as string)); return response(head);
    };
    let bindings: Cp1LocalBindings | undefined;
    const lifetime = new AbortController(), deadline = setTimeout(() => lifetime.abort(), 150_000);
    const stopFile = process.env.WAKING_MEMORY_STOP;
    const stopPoll = stopFile === undefined ? undefined : setInterval(() => {
      if (existsSync(stopFile)) { lifetime.abort(); current = false; void ports.close(); }
    }, 100);
    stopPoll?.unref();
    t.after(async () => { lifetime.abort(); current = false; clearTimeout(deadline); clearInterval(stopPoll);
      try { await bindings?.close(); } finally { await ports.close(); globalThis.fetch = priorFetch; } });
    bindings = createCp1LocalBindings({ ...config, perceptualMemory: ports.perceptualMemory }, { send: () => 'not_sent' });
    const native = bindings.host as AnchoredPublishedMemoryLiveDeliveryHost;
    assert.equal(bindings.perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'body', session: 'memory', seq: 1,
      nonce: bindings.perception.probe().nonce, clocks: { edge: 100 } }).outcome, 'ADMITTED');
    assert.equal(bindings.perception.receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: 'body', session: 'memory', seq: 2,
      artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100,
      clock: 'edge', clock_unc: 0, valid_until: null, stage: 'final', segment: 2, content: notes.join('\n'), confidence: .8,
      alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
      addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
    const candidate = await bindings.perceptualMemory!.form({ historyIndex: 0, requestId: 'synthetic-form', language: 'en',
      date: new Date().toISOString().slice(0, 10), targetSourceRefs: [], signal: lifetime.signal });
    assert.equal(candidate.status, 'FORMED_NOT_PUBLISHED');
    if (candidate.status !== 'FORMED_NOT_PUBLISHED') assert.fail(JSON.stringify(candidate));
    assert.equal(candidate.memories.length, 4); assert.equal(candidate.invocations.embedding, 0);
    assert.deepEqual(readdirSync(evidenceRoot), []); // Empty conflict bank is not an E5/model call.
    const roles = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const;
    const itemRoles = notes.map((_, itemId) => ({ itemId, role: roles[itemId]! }));
    assert.throws(() => bindings!.perceptualMemory!.bind({ record: candidate.record, itemRoles }), /NOT_PUBLISHED/);
    const published = bindings.perceptualMemory!.approve({ candidateSha256: candidate.candidateSha256, itemIds: [0, 1, 2, 3], invalidations: [] });
    assert.ok('results' in published); assert.equal(published.results.length, 4);
    const bound = bindings.perceptualMemory!.bind({ record: candidate.record, itemRoles });
    assert.deepEqual(bound.refs, published.results.map(r => r.ref));
    const observations: unknown[] = [];
    let seq = 0;
    async function call(option: 'RECALL' | 'SILENT', query?: string) {
      head = decision(option, query === undefined ? {} : { RECALL: { query } });
      const result = await bindings!.host.considerCognitive({ requestId: 'memory-cycle-' + ++seq, selection: bindings!.select() });
      for (let i = 0; i < 200 && native.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
      assert.equal(native.snapshot().actualPending, false);
      assert.equal(result.kind === 'SELECTED' && result.option, option);
      return result;
    }
    for (const query of ['dispatch bay ' + code, '代码 ' + code + ' 应该使用哪个发货区？']) {
      await call('RECALL', query); const atRecall = content(hostWires.at(-1)!.messages);
      await call('SILENT'); const next = content(hostWires.at(-1)!.messages);
      observations.push({ query, before: atRecall.memory, after: next.memory });
      // Software/source binding only. Preserve the policy's real acceptance OR abstention.
      assert.ok(next.memory.every(item => notes.includes(item.text)));
    }
    assert.equal(formationCalls, 1); assert.equal(hostWires.length, 4);
    const runs = readdirSync(evidenceRoot); assert.equal(runs.length, 2);
    const reports = runs.map(name => JSON.parse(readFileSync(join(evidenceRoot, name, 'output', 'report.json'), 'utf8')));
    for (const report of reports) { assert.equal(report.status, 'complete'); assert.equal(report.policy.device, 'cpu');
      assert.equal(report.policy.training, false); assert.equal(report.actual.rowsWritten, 5); }
    const receipt = { kind: 'SYNTHETIC_CP1_REAL_CPU_MEMORY', policySha256: assets.policy.sha256,
      manifestSha256: assets.embedding.manifestSha256, workerSha256: assets.embedding.workerSha256,
      nModelCalls: 0, scriptedRawCalls: formationCalls + hostWires.length, realCpuEncoderBatches: reports.length,
      actualPublications: published.results, actualBinding: bound, observations, modelQuality: 'NOT_EVALUATED',
      scope: 'English dispatch policy; non-English query is an observation, not qualified generalization.' };
    writeFileSync(join(path, 'actual-consumption.json'), JSON.stringify(receipt, null, 2) + '\n');
    writeFileSync(join(path, 'synthetic-requests.json'), JSON.stringify({ formationWires, hostWires }, null, 2) + '\n');
    t.diagnostic('WAKING_MEMORY_ACTUAL: ' + JSON.stringify(receipt));
  });
