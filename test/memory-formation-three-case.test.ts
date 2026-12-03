import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import * as consumer from '../scripts/memory-formation-eval.ts';
import type { FormationEvalConfig, FormationEvalOutcome } from '../scripts/memory-formation-eval.ts';
import { prepareRetrieval, retrievalEmbeddingInput } from '../scripts/memory-retrieval-eval.ts';
import type { RetrievalVectorBank } from '../scripts/memory-retrieval-eval.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';
import type { FormationBank, FormationDialogue, FormationEncoderIdentity, FormationPublicMemory, FormationRawReceipt, MemoryFormationConfig } from '../src/memory-formation.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { TEACHER_TOKENIZER_ASSETS } from '../src/corpus-teacher-tokenizer.ts';

function textContent(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected text-only fixture content');
  return value;
}

// Independent public synthetic fixtures only. In-memory numeric vectors and scripted transport/counter
// are test doubles, never E5/model provenance. No E5 report, embeddings artifact or actual worker is made.
const sha = (data: string) => createHash('sha256').update(data).digest('hex'), pin = sha('independent synthetic profile fixture');
const profile = 'schema-probe-3' as const;
const encoder: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: pin, workerSha256: pin,
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const axis = (): number[] => Array.from({ length: 384 }, (_, i) => Number(i === 0));
const rawConfig: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions', model: 'synthetic-probe-test',
  protocol: 'openai-chat-completions', responseProfile: 'vllm-0.31-final-v1',
  requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 },
  maxRequestBytes: 65536, maxResponseBytes: 65536, maxFinalBytes: 16384, maxTokens: 4096 };
function dialogues(count = 3): FormationDialogue[] {
  return Array.from({ length: count }, (_, i) => ({ dialogueId: 'public-probe-' + i, lang: 'en', date: '2026-02-03',
    turns: [{ lang: 'en', speaker: 'partner', text: 'Synthetic vessel ' + i + ' contains brass beads.' }] }));
}
function memory(memoryId: string): FormationPublicMemory {
  return { memoryId, sourceEventId: 'event-' + memoryId, lang: 'en', kind: 'fact', basis: 'self_report',
    statement: 'Synthetic vessel ' + memoryId + ' contains copper beads.', createdAt: '2026-02-01T00:00:00Z',
    validFrom: '2026-02-01', validTo: null, revoked: false };
}
function bank(): FormationBank {
  const records = [memory('prior-0'), memory('prior-1')];
  return { sourceSha256: pin, records, encoder, embeddings: records.map(r => ({ memoryId: r.memoryId, embedding: axis() })) };
}
function probeInput() { return { ownerRunId: 'public-probe-once', profile, dialogues: dialogues(), bank: bank(), rawConfig,
  structuredOutput: 'json-schema-v1' as const, diagnostics: 'synthetic-eval-v1' as const }; }
function configInput(): FormationEvalConfig {
  const path = (name: string) => resolve(tmpdir(), 'synthetic-probe-config', name), file = (name: string) => ({ path: path(name), sha256: pin });
  return { format: 'memory-formation-eval-v1', owner: { ownerRunId: 'public-probe-once', operatorId: 'synthetic-owner',
    qualification: 'OWNER_DECLARED_NOT_MODEL_AUTHENTICATION', backend: { runtimeId: 'synthetic-runtime', device: 'synthetic-device',
      modelId: STUDENT_TARGET.repo, modelRevision: STUDENT_TARGET.revision } },
    source: { commit: '1'.repeat(40) }, runtime: { node: process.versions.node, platform: process.platform, arch: process.arch },
    inputs: { dialogues: file('dialogues.jsonl'), memories: file('memories.jsonl'), prepared: file('prepared.json'),
      prepareResult: file('result.json'), vectorManifest: file('vectors.json') }, raw: rawConfig,
    tokenizer: { pythonPath: path('python'), pythonSha256: pin, assetRoot: path('tokenizer'), ...TEACHER_TOKENIZER_ASSETS,
      runtime: { python: '3.11.0', tokenizers: '0.22.0', jinja2: '3.1.0', markupsafe: '3.0.0' } },
    embedding: { pythonPath: path('python'), pythonSha256: pin, workerPath: path('worker.py'), workerSha256: pin,
      modelDir: path('model'), manifestPath: path('manifest.json'), manifestSha256: pin, device: 'cpu' },
    budget: { contextTokens: 12288, dialogueTimeoutMs: 900000, settlementObservationMs: 30000, tokenizerTimeoutMs: 15000 } };
}
type Payload = { dialogue: FormationDialogue; pageId?: number; prior?: readonly FormationPublicMemory[] };
function fixture(options: { emptyCase?: number; invalid?: boolean; status?: number; count?: (p: Payload) => number } = {}) {
  const wires: string[] = [], order: string[] = []; let encodes = 0;
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const body = String(init!.body); wires.push(body);
    const wire = JSON.parse(body) as { messages: RawTextMessage[] }, p = JSON.parse(textContent(wire.messages[1]!.content)) as Payload;
    order.push('send:' + p.dialogue.dialogueId + ':' + (p.pageId ?? 'extract'));
    if (options.status) return new Response('{"error":"synthetic unsupported schema"}', { status: options.status });
    const empty = options.emptyCase === -2 || p.dialogue.dialogueId === 'public-probe-' + (options.emptyCase ?? 2);
    const content = options.invalid ? '{' : JSON.stringify(p.pageId === undefined
      ? { version: 1, dialogueId: p.dialogue.dialogueId, items: empty ? [] : [{ id: 0, op: 'assert', kind: 'fact',
        statement: p.dialogue.turns[0]!.text, validFrom: p.dialogue.date, validTo: null,
        evidence: [{ turn: 0, start: 0, end: p.dialogue.turns[0]!.text.length }], targets: [] }] }
      : { version: 1, dialogueId: p.dialogue.dialogueId, pageId: p.pageId, relations: [] });
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content } }] }),
      { headers: { 'content-type': 'application/json' } });
  } });
  const embedding: MemoryFormationConfig['embedding'] = { async encode(request) {
    encodes++; assert.equal(request.validateBeforeSend(), true); return { query: axis(), candidates: [] };
  } };
  const countPromptTokens = (messages: readonly RawTextMessage[]): number => {
    const p = JSON.parse(textContent(messages[1]!.content)) as Payload;
    order.push('plan:' + p.dialogue.dialogueId + ':' + (p.pageId ?? 'extract') + ':' + (p.prior?.length ?? 0));
    return options.count?.(p) ?? 100;
  };
  return { raw, embedding, countPromptTokens, wires, order, encodes: () => encodes };
}

test('profile3 is explicit, closed, requires both modes and leaves legacy config bytes unchanged', () => {
  const base = consumer.decodeFormationEvalConfig(configInput()); assert.equal(Object.hasOwn(base, 'profile'), false);
  const enabled = consumer.decodeFormationEvalConfig({ ...configInput(), profile,
    structuredOutput: 'json-schema-v1', diagnostics: 'synthetic-eval-v1' });
  assert.equal(enabled.profile, profile);
  const { profile: _p, structuredOutput: _s, diagnostics: _d, ...unchanged } = enabled;
  assert.equal(JSON.stringify(unchanged), JSON.stringify(base));
  for (const bad of ['off', 'formal-60', undefined, null])
    assert.throws(() => consumer.decodeFormationEvalConfig({ ...configInput(), profile: bad }), /PROFILE/);
  for (const mode of [{}, { structuredOutput: 'json-schema-v1' }, { diagnostics: 'synthetic-eval-v1' },
    { structuredOutput: 'off', diagnostics: 'synthetic-eval-v1' }, { structuredOutput: 'json-schema-v1', diagnostics: 'off' }])
    assert.throws(() => consumer.decodeFormationEvalConfig({ ...configInput(), profile, ...mode }), /PROBE_MODES/);
});

test('profile3 accepts exactly three distinct single-turn prepare-compatible dialogues; default still requires60', () => {
  assert.equal(consumer.decodeFormationDialogues(dialogues(), profile).length, 3);
  assert.throws(() => consumer.decodeFormationDialogues(dialogues()), /ROSTER_60/);
  assert.equal(consumer.decodeFormationDialogues(dialogues(60)).length, 60);
  for (const count of [0, 1, 2, 4, 60]) assert.throws(() => consumer.decodeFormationDialogues(dialogues(count), profile), /ROSTER_3/);
  const dup = dialogues(); dup[2] = dup[0]!; assert.throws(() => consumer.decodeFormationDialogues(dup, profile), /DUPLICATE/);
  for (const patch of [{ turns: [dialogues()[0]!.turns[0]!, dialogues()[0]!.turns[0]!] },
    { turns: [{ lang: 'en', speaker: 'partner', text: 'x'.repeat(257) }] }, { lang: 'mixed' }]) {
    const rows = [Object.assign({}, dialogues()[0], patch), ...dialogues().slice(1)];
    assert.throws(() => consumer.decodeFormationDialogues(rows, profile), /PROBE_QUERY/);
  }
});

test('profile3 preserves original prepare two passages plus three exact queries and checks all five loaded row bindings', () => {
  const ds = dialogues(), records = bank().records;
  const queries = ds.map(d => ({ queryId: d.dialogueId, lang: d.lang, text: d.turns[0]!.text, asOf: d.date }));
  const prepared = prepareRetrieval(records, queries, 'full', '2026-02-03T00:00:00Z', { memoriesSha256: pin, queriesSha256: sha(JSON.stringify(queries)) });
  const rows = retrievalEmbeddingInput(prepared);
  assert.deepEqual(rows.map(r => r.id), ['m:prior-0', 'm:prior-1', ...ds.map(d => 'q:' + d.dialogueId)]);
  const loaded: RetrievalVectorBank = { modelManifestSha256: pin, workerSha256: pin,
    vectors: new Map(rows.map(row => [row.id, axis()])) }; // In-memory unit fixture, not a worker receipt.
  const receipt = { sourceMemories: 2, revoked: 0, eligibleMemories: 2, queries: 3, embeddingRows: 5,
    inputs: prepared.inputs, snapshotAsOfMs: prepared.snapshotAsOfMs };
  consumer.verifyFormationEvalCoverage(profile, ds, records, prepared, receipt, loaded);
  const projected = consumer.projectFormationBank(records, pin, prepared, loaded, encoder);
  assert.equal(projected.embeddings.length, 2); assert.deepEqual(projected.embeddings.map(r => r.memoryId), ['prior-0', 'prior-1']);
  assert.throws(() => consumer.verifyFormationEvalCoverage(undefined, ds, records, prepared, receipt, loaded), /FORMAL_BANK_COVERAGE/);
  for (const patch of [{ queries: 300 }, { embeddingRows: 2333 }, { sourceMemories: 3 }, { revoked: 1 }, { snapshotAsOfMs: 0 }])
    assert.throws(() => consumer.verifyFormationEvalCoverage(profile, ds, records, prepared, { ...receipt, ...patch }, loaded), /PROBE_BANK_COVERAGE/);
  const changed = { ...prepared, queries: [{ ...prepared.queries[0]!, text: 'unbound synthetic text' }, ...prepared.queries.slice(1)] };
  assert.throws(() => consumer.verifyFormationEvalCoverage(profile, ds, records, changed, receipt, loaded), /PROBE_QUERY_BINDING/);
  assert.throws(() => consumer.verifyFormationEvalCoverage(profile, ds, records, prepared, receipt,
    { ...loaded, vectors: new Map([...loaded.vectors, ['q:extra', axis()]]) }), /PROBE_BANK_COVERAGE/);
  assert.throws(() => consumer.projectFormationBank(records, sha('wrong source'), prepared, loaded, encoder), /BANK_SOURCE_BINDING/);
});


function artifact(name: string, values: Record<string, unknown>): void {
  const source = realpathSync(fileURLToPath(new URL('../', import.meta.url))), temporary = realpathSync(tmpdir());
  const remainder = relative(source, temporary);
  assert.ok(remainder.startsWith('..' + sep) || isAbsolute(remainder), 'synthetic outputs must stay outside source');
  const dir = mkdtempSync(join(temporary, name + '-'));
  writeFileSync(join(dir, 'INDEX.json'), JSON.stringify({ scope: 'SYNTHETIC_TEST_DOUBLES_ONLY', files: Object.keys(values) }) + '\n', { flag: 'wx' });
  for (const [file, value] of Object.entries(values))
    writeFileSync(join(dir, file), JSON.stringify(value) + '\n', { flag: 'wx' });
}

type Schema = { properties: { dialogueId: { const: string }; pageId?: { const: number };
  relations?: { items: { properties: { memoryId: { enum: string[] } } } } } };
type Wire = { messages: RawTextMessage[]; response_format?: { type: string; json_schema: { strict: boolean; schema: Schema } } };
function checkWires(outcomes: readonly FormationEvalOutcome[], wires: readonly string[]): void {
  let at = 0;
  for (const row of outcomes) for (const call of row.result!.receipts.calls) {
    const receipt: FormationRawReceipt = call, serialized = wires[at++]!, wire = JSON.parse(serialized) as Wire;
    const payload = JSON.parse(textContent(wire.messages[1]!.content)) as Payload, format = wire.response_format!;
    assert.equal(format.type, 'json_schema'); assert.equal(format.json_schema.strict, true);
    assert.equal(format.json_schema.schema.properties.dialogueId.const, row.dialogueId);
    if (payload.pageId !== undefined) {
      assert.equal(format.json_schema.schema.properties.pageId!.const, payload.pageId);
      assert.deepEqual(format.json_schema.schema.properties.relations!.items.properties.memoryId.enum, payload.prior!.map(m => m.memoryId));
    }
    assert.equal(receipt.plannedBodySha256, sha(serialized)); assert.equal(receipt.plannedBodyBytes, Buffer.byteLength(serialized));
    assert.equal(receipt.raw!.actualBodyUtf8, serialized); assert.equal(receipt.raw!.actualBodyUtf8Sha256, sha(serialized));
    const event = row.diagnostics!.find(e => e.kind === 'MODEL_RETURN' && e.call.requestId === receipt.call.requestId);
    assert.ok(event && event.kind === 'MODEL_RETURN');
    assert.equal(event.contentUtf8Sha256, receipt.raw!.returnedContentUtf8Sha256);
  }
  assert.equal(at, wires.length);
}

test('profile3 native five-call chain persists all three rows and distinguishes a valid empty extraction', async () => {
  const f = fixture(), saved: (readonly FormationEvalOutcome[])[] = [];
  const result = await consumer.evaluateFormationRoster(probeInput(), { ...f,
    saveProgress(p) { saved.push(p.outcomes); assert.equal(p.predictions.length, 3); } }, { now: () => 0 });
  assert.equal(result.denominator, 3); assert.equal(result.complete, 3); assert.equal(result.status, 'COMPLETE');
  assert.equal(result.totals.rawInvocations, 5); assert.equal(result.totals.postInvocations, 5); assert.equal(f.encodes(), 2);
  assert.equal(f.wires.length, 5); assert.ok(saved.every(rows => rows.length === 3));
  assert.deepEqual(saved[0]!.map(r => r.status), ['NOT_RUN', 'NOT_RUN', 'NOT_RUN']);
  assert.ok(saved.some(rows => rows[0]!.status === 'UNKNOWN' && rows[0]!.diagnostics?.length === 1));
  checkWires(result.outcomes, f.wires);
  const empty = result.outcomes[2]!; assert.equal(empty.status, 'COMPLETE'); assert.equal(empty.predictionMeaning, 'CORE_PUBLIC_OUTPUT');
  assert.equal(empty.result!.status, 'COMPLETE');
  if (empty.result!.status !== 'COMPLETE') throw new Error('expected native COMPLETE');
  assert.deepEqual(empty.result!.actions.items, []); assert.deepEqual(empty.result!.output.memories, []);
  assert.equal(empty.result!.receipts.rawInvocations, 1); assert.equal(empty.result!.receipts.encodeInvocations, 0);
  artifact('probe-five-calls', { 'result.json': result, 'requests.json': f.wires });
});

test('profile3 original budget shrink plans both pages before conflict dispatch and permits nine actual Raw calls', async () => {
  const f = fixture({ emptyCase: -1, count: p => (p.prior?.length ?? 0) > 1 ? 8193 : 100 });
  const result = await consumer.evaluateFormationRoster(probeInput(), f, { now: () => 0 });
  assert.equal(result.complete, 3); assert.equal(result.denominator, 3); assert.equal(f.wires.length, 9);
  assert.equal(result.totals.rawInvocations, 9); assert.equal(result.totals.postInvocations, 9);
  for (const d of dialogues()) {
    const order = f.order.filter(event => event.includes(':' + d.dialogueId + ':'));
    const page1 = order.indexOf('plan:' + d.dialogueId + ':1:1');
    assert.ok(order.includes('plan:' + d.dialogueId + ':0:2')); assert.ok(order.includes('plan:' + d.dialogueId + ':0:1'));
    assert.ok(page1 >= 0 && page1 < order.indexOf('send:' + d.dialogueId + ':0'));
    assert.deepEqual(order.filter(event => event.startsWith('send:')), ['extract', '0', '1'].map(page => 'send:' + d.dialogueId + ':' + page));
  }
  checkWires(result.outcomes, f.wires);
  artifact('probe-nine-calls', { 'result.json': result, 'requests.json': f.wires, 'order.json': f.order });
});

test('profile3 original REQUEST_BUDGET refuses all conflict dispatch when even one record cannot fit', async () => {
  const f = fixture({ emptyCase: -1, count: p => p.pageId === undefined ? 100 : 8193 });
  const result = await consumer.evaluateFormationRoster(probeInput(), f, { now: () => 0 });
  assert.equal(result.denominator, 3); assert.equal(result.complete, 0); assert.equal(f.wires.length, 3);
  assert.ok(result.outcomes.every(row => row.status === 'INCOMPLETE' && row.reason === 'REQUEST_BUDGET'
    && row.predictionMeaning === 'SCORER_ZERO_PREDICTION_PLACEHOLDER'));
  assert.ok(f.order.filter(event => event.startsWith('send:')).every(event => event.endsWith(':extract')));
});

test('profile3 rejects wrong modes and noncurrent/nonexact banks before any provider or progress invocation', async () => {
  const good = probeInput(), original = bank();
  const invalidBanks = [
    { ...original, records: original.records.slice(1) },
    { ...original, records: [...original.records, memory('extra')] },
    { ...original, records: [original.records[0]!, original.records[0]!] },
    { ...original, records: [{ ...original.records[0]!, revoked: true }, original.records[1]!] },
    { ...original, records: [{ ...original.records[0]!, validTo: '2026-02-02' }, original.records[1]!] },
    { ...original, embeddings: original.embeddings.slice(1) },
    { ...original, embeddings: [original.embeddings[0]!, original.embeddings[0]!] },
  ];
  for (const input of [ ...invalidBanks.map(bank => ({ ...good, bank })),
    { ...good, structuredOutput: 'off' as const }, { ...good, diagnostics: 'off' as const } ]) {
    const f = fixture(); let writes = 0;
    await assert.rejects(consumer.evaluateFormationRoster(input, { ...f, saveProgress() { writes++; } }), /PROBE_/);
    assert.equal(f.wires.length, 0); assert.equal(f.encodes(), 0); assert.equal(writes, 0);
  }
});

test('profile3 HTTP400 and malformed return remain failures rather than successful empty predictions', async () => {
  for (const options of [{ status: 400 }, { invalid: true }]) {
    const f = fixture(options), result = await consumer.evaluateFormationRoster(probeInput(), f, { now: () => 0 });
    assert.equal(result.denominator, 3); assert.equal(result.complete, 0); assert.equal(f.wires.length, 3);
    assert.ok(result.outcomes.every(row => row.status === 'INCOMPLETE' && row.predictionMeaning === 'SCORER_ZERO_PREDICTION_PLACEHOLDER'));
    assert.ok(result.predictions.every(row => row.memories.length === 0));
    for (const row of result.outcomes) {
      assert.equal(row.reason, options.status ? 'RAW_FAILED' : 'EXTRACTION_INVALID');
      const diagnostic = row.result!.receipts.calls[0]!.raw!.diagnostic!;
      if (options.status) { assert.equal(diagnostic.httpStatus, 400); assert.equal(diagnostic.failureStage, 'HEADERS'); assert.deepEqual(row.diagnostics, []); }
      else {
        assert.deepEqual(row.diagnostics!.map(event => event.kind), ['MODEL_RETURN', 'VALIDATION_FAILURE']);
        const event = row.diagnostics![1]!; assert.equal(event.kind, 'VALIDATION_FAILURE');
        if (event.kind === 'VALIDATION_FAILURE') assert.equal(event.check, 'JSON_PARSE');
      }
    }
    assert.ok(f.wires.every(body => Object.hasOwn(JSON.parse(body), 'response_format')));
  }
});


test('profile3 progress and diagnostic write failures preserve three rows and stop later dispatch without retry', async () => {
  for (const phase of ['before-send', 'diagnostic', 'complete']) {
    const f = fixture(), failure = new Error('synthetic disk failure at ' + phase);
    let attempts = 0, last: readonly FormationEvalOutcome[] = [];
    await assert.rejects(consumer.evaluateFormationRoster(probeInput(), { ...f, saveProgress(p) {
      last = p.outcomes;
      const row = last[0]!;
      if ((phase === 'before-send' && row.status === 'UNKNOWN')
        || (phase === 'diagnostic' && (row.diagnostics?.length ?? 0) > 0)
        || (phase === 'complete' && row.status === 'COMPLETE')) { attempts++; throw failure; }
    } }, { now: () => 0 }), error => error === failure);
    assert.equal(attempts, 1); assert.equal(last.length, 3); assert.ok(last.slice(1).every(row => row.status === 'NOT_RUN'));
    assert.equal(last[0]!.status, phase === 'complete' ? 'COMPLETE' : 'UNKNOWN');
    assert.equal(f.wires.length, phase === 'before-send' ? 0 : phase === 'diagnostic' ? 1 : 2);
    if (phase !== 'before-send') assert.equal(f.raw.snapshot()!.settled, true);
  }
});

test('profile3 cancelled pending native Raw seals UNKNOWN and two NOT_RUN rows without late upgrade or replay', async () => {
  let release!: (response: Response) => void, started!: () => void, posts = 0, writes = 0;
  const begun = new Promise<void>(done => { started = done; });
  const response = new Promise<Response>(done => { release = done; });
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async () => { posts++; started(); return response; } });
  const f = fixture(), controller = new AbortController();
  const running = consumer.evaluateFormationRoster(probeInput(), { raw, embedding: f.embedding, countPromptTokens: f.countPromptTokens,
    signal: controller.signal, saveProgress(p) { writes++; assert.equal(p.outcomes.length, 3); } }, { now: () => 0, settlementObservationMs: 1 });
  await Promise.race([begun, running]); controller.abort();
  const result = await running, before = JSON.stringify(result), saved = writes;
  assert.equal(result.denominator, 3); assert.equal(result.complete, 0);
  assert.deepEqual(result.outcomes.map(row => row.status), ['UNKNOWN', 'NOT_RUN', 'NOT_RUN']);
  assert.equal(result.outcomes[0]!.reason, 'CANCELLED'); assert.equal(raw.snapshot()!.settled, false);
  assert.ok(result.outcomes.every(row => row.remoteModelStopped === 'NOT_PROVEN'));
  release(new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant',
    content: JSON.stringify({ version: 1, dialogueId: 'public-probe-0', items: [] }) } }] })));
  for (let i = 0; i < 20 && !raw.snapshot()!.settled; i++) await new Promise<void>(done => setImmediate(done));
  assert.equal(raw.snapshot()!.settled, true); assert.equal(posts, 1); assert.equal(f.encodes(), 0);
  assert.equal(writes, saved); assert.equal(JSON.stringify(result), before);
});

test('default60 keeps original native result and wire bytes with no profile or diagnostic/schema keys', async () => {
  const outputs: string[] = [], wires: string[][] = [];
  for (const off of [false, true]) {
    const f = fixture({ emptyCase: -2 });
    const result = await consumer.evaluateFormationRoster({ ownerRunId: 'public-legacy-byte-fixture', dialogues: dialogues(60), bank: bank(), rawConfig,
      ...(off ? { diagnostics: 'off' as const, structuredOutput: 'off' as const } : {}) }, f, { now: () => 0 });
    assert.equal(result.denominator, 60); assert.equal(result.complete, 60); assert.equal(f.wires.length, 60);
    assert.ok(result.outcomes.every(row => !Object.hasOwn(row, 'diagnostics')));
    assert.ok(f.wires.every(body => !Object.hasOwn(JSON.parse(body), 'response_format')));
    outputs.push(JSON.stringify(result)); wires.push(f.wires);
  }
  assert.equal(outputs[0], outputs[1]); assert.deepEqual(wires[0], wires[1]);
  // The frozen RED run and final run compare these actual native bytes outside source, not a fabricated acceptance receipt.
  artifact('default60-byte-fixture', { 'result.json': JSON.parse(outputs[0]!), 'requests.json': wires[0] });
});
