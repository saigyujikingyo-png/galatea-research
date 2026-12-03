import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import test from 'node:test';
import { decodeFormationDialogues, decodeFormationEvalConfig, evaluateFormationRoster,
  projectFormationBank, verifyFormationPinnedBytes } from '../scripts/memory-formation-eval.ts';
import type { FormationEvalConfig, FormationEvalOutcome } from '../scripts/memory-formation-eval.ts';
import { createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig } from '../src/raw-text-http.ts';
import type { FormationBank, FormationDialogue, FormationEncoderIdentity, FormationPublicMemory,
  FormationResult, FormationDiagnostic, MemoryFormationConfig } from '../src/memory-formation.ts';
import type { PreparedRetrieval, RetrievalVectorBank } from '../scripts/memory-retrieval-eval.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { TEACHER_TOKENIZER_ASSETS } from '../src/corpus-teacher-tokenizer.ts';

// Entirely synthetic adapter tests. No formal inputs, tokenizer, subprocess, model, device or real network.
const sha = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
const pin = sha('synthetic artifact identity');
const rawConfig: RawTextHttpConfig = { endpoint: 'http://127.0.0.1:9999/v1/chat/completions', model: 'owner-served-alias',
  protocol: 'openai-chat-completions', responseProfile: 'vllm-0.31-final-v1',
  requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 },
  maxRequestBytes: 65536, maxResponseBytes: 65536, maxFinalBytes: 16384, maxTokens: 4096 };
const encoder: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: pin, workerSha256: pin,
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const axis = (at: number) => Array.from({ length: 384 }, (_, i) => i === at ? 1 : 0);
function memory(memoryId: string, patch: Partial<FormationPublicMemory> = {}): FormationPublicMemory {
  return { memoryId, sourceEventId: 'event-' + memoryId, lang: 'en', kind: 'fact', basis: 'self_report',
    statement: 'Synthetic amber container ' + memoryId, createdAt: '2026-01-03T00:00:00.000Z',
    validFrom: '2026-01-01', validTo: null, revoked: false, ...patch };
}
function roster(): readonly FormationDialogue[] {
  return Array.from({ length: 60 }, (_, i) => ({ dialogueId: 'case-' + i, lang: 'en' as const, date: '2026-01-04',
    turns: [{ lang: 'en' as const, speaker: 'partner' as const, text: 'Synthetic dialogue ' + i }] }));
}
function bank(): FormationBank {
  return { sourceSha256: pin, records: [memory('live')], encoder, embeddings: [{ memoryId: 'live', embedding: axis(0) }] };
}
const noEmbedding: MemoryFormationConfig['embedding'] = { async encode() { throw new Error('unexpected synthetic embedding'); } };
function complete(dialogueId: string): FormationResult {
  return { status: 'COMPLETE', output: { dialogueId, memories: [] }, actions: { items: [], relations: [] },
    receipts: { bankReuseKey: pin, encoderQualification: 'OWNER_DECLARED_NOT_MODEL_AUTHENTICATION',
      retrievalPoolSize: 1, candidateMemoryIds: [], rawInvocations: 0, encodeInvocations: 0, calls: [] } };
}
function incomplete(): FormationResult {
  return { status: 'INCOMPLETE', reason: 'RAW_FAILED', receipts: complete('unused').receipts };
}
function handle() {
  return createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async () => { throw new Error('unexpected fetch'); } });
}
function configInput(): FormationEvalConfig {
  const path = (name: string) => resolve(tmpdir(), 'synthetic-memory-formation', name);
  const file = (name: string) => ({ path: path(name), sha256: pin });
  return { format: 'memory-formation-eval-v1',
    owner: { ownerRunId: 'synthetic-once', operatorId: 'synthetic-owner', qualification: 'OWNER_DECLARED_NOT_MODEL_AUTHENTICATION',
      backend: { runtimeId: 'synthetic-runtime', device: 'synthetic-device', modelId: STUDENT_TARGET.repo, modelRevision: STUDENT_TARGET.revision } },
    source: { commit: '1'.repeat(40) }, runtime: { node: process.versions.node, platform: process.platform, arch: process.arch },
    inputs: { dialogues: file('dialogues.jsonl'), memories: file('memories.jsonl'), prepared: file('prepared.json'),
      prepareResult: file('result.json'), vectorManifest: file('vectors.json') },
    raw: rawConfig, tokenizer: { pythonPath: path('python'), pythonSha256: pin, assetRoot: path('tokenizer'),
      ...TEACHER_TOKENIZER_ASSETS, runtime: { python: '3.11.0', tokenizers: '0.22.0', jinja2: '3.1.0', markupsafe: '3.0.0' } },
    embedding: { pythonPath: path('python'), pythonSha256: pin, workerPath: path('worker.py'), workerSha256: pin,
      modelDir: path('model'), manifestPath: path('manifest.json'), manifestSha256: pin, device: 'cpu' },
    budget: { contextTokens: 12288, dialogueTimeoutMs: 900000, settlementObservationMs: 30000, tokenizerTimeoutMs: 15000 } };
}

test('closed config retains an owner alias and rejects undeclared knobs, weak pins and a changed recipe', () => {
  const value = configInput(), decoded = decodeFormationEvalConfig(value);
  assert.equal(decoded.raw.model, 'owner-served-alias');
  assert.equal(decoded.owner.backend.modelId, STUDENT_TARGET.repo);
  assert.ok(Object.isFrozen(decoded.raw));
  assert.throws(() => decodeFormationEvalConfig({ ...value, provider: 'replacement' }), /FIELDS/);
  assert.throws(() => decodeFormationEvalConfig({ ...value, source: { commit: 'branch-name' } }), /SOURCE_COMMIT/);
  assert.throws(() => decodeFormationEvalConfig({ ...value, raw: { ...value.raw, seed: 1 } }), /FIELDS/);
  assert.throws(() => decodeFormationEvalConfig({ ...value, raw: { ...value.raw, maxTokens: 1024 } }), /RAW_RECIPE/);
  assert.throws(() => decodeFormationEvalConfig({ ...value, inputs: { ...value.inputs, dialogues: { path: 'relative', sha256: pin } } }), /ABSOLUTE_PATH/);
  assert.throws(() => decodeFormationEvalConfig({ ...value, tokenizer: { ...value.tokenizer, templateSha256: pin } }), /TOKENIZER_ASSETS/);
});

test('input byte hashes and the complete distinct 60-ID roster are binding', () => {
  const data = Buffer.from('synthetic public bytes\n');
  verifyFormationPinnedBytes(data, sha(data));
  assert.throws(() => verifyFormationPinnedBytes(Buffer.from('changed'), sha(data)), /FILE_HASH/);
  assert.throws(() => decodeFormationDialogues(roster().slice(1)), /ROSTER_60/);
  const duplicate = [...roster()]; duplicate[1] = duplicate[0]!;
  assert.throws(() => decodeFormationDialogues(duplicate), /DUPLICATE_DIALOGUE/);
  const extra = [...roster()]; extra[0] = { ...extra[0]!, extra: true } as FormationDialogue;
  assert.throws(() => decodeFormationDialogues(extra), /FIELDS/);
  const decoded = decodeFormationDialogues(roster());
  assert.deepEqual(decoded, roster()); assert.ok(Object.isFrozen(decoded[0]!.turns[0]));
  const longer = [...roster()];
  longer[0] = { ...longer[0]!, turns: Array.from({ length: 17 }, (_, i) => ({ lang: 'en' as const,
    speaker: 'partner' as const, text: 'Synthetic complete turn ' + i })) };
  assert.deepEqual(decodeFormationDialogues(longer)[0]!.turns, longer[0]!.turns);
  assert.equal(decodeFormationDialogues(longer)[0]!.turns.length, 17);
});

test('bank projection binds every metadata field, retains revoked/history and excludes all q: vectors', () => {
  const records = [memory('a', { kind: 'episode', validTo: '2026-01-02' }), memory('b', { kind: 'preference' }), memory('r', { revoked: true })];
  const prepared: PreparedRetrieval = { format: 'memory-retrieval-prepared-v1', pool: 'full', snapshotAsOfMs: 1,
    inputs: { memoriesSha256: pin, queriesSha256: sha('synthetic old queries') }, sourceMemoryCount: 3, revokedIds: ['r'],
    memories: records.filter(row => !row.revoked) as PreparedRetrieval['memories'],
    queries: [{ queryId: 'old', lang: 'en', text: 'old query must not reach form', asOf: '2026-01-01' }] };
  const vectors = new Map([['m:a', axis(0)], ['m:b', axis(1)], ['q:old', axis(2)]]);
  const loaded: RetrievalVectorBank = { modelManifestSha256: pin, workerSha256: pin, vectors };
  const actual = projectFormationBank(records, pin, prepared, loaded, encoder);
  assert.deepEqual(actual.records, records);
  assert.equal(actual.records[0]!.validTo, '2026-01-02'); assert.equal(actual.records[2]!.revoked, true);
  assert.deepEqual(actual.embeddings.map(row => row.memoryId), ['a', 'b']);
  assert.equal(JSON.stringify(actual).includes('old query must not reach form'), false);
  assert.ok(Object.isFrozen(actual.records[0])); assert.ok(Object.isFrozen(actual.embeddings[0]!.embedding));
  const changed = records.map(row => row.memoryId === 'a' ? { ...row, basis: 'observation' } : row);
  assert.throws(() => projectFormationBank(changed, pin, prepared, loaded, encoder), /METADATA_BINDING/);
  assert.throws(() => projectFormationBank(records, sha('wrong source'), prepared, loaded, encoder), /SOURCE_BINDING/);
  assert.throws(() => projectFormationBank(records, pin, prepared, { ...loaded, vectors: new Map([['q:a', axis(0)], ['m:b', axis(1)]]) }, encoder), /VECTOR_BINDING/);
});

test('each dialogue receives a fresh core with the same immutable bank and exact original Raw port', async () => {
  const original = handle(), sharedBank = bank(), seen: MemoryFormationConfig[] = [], seenIds: string[] = [];
  const output = await evaluateFormationRoster({ ownerRunId: 'isolation', dialogues: roster(), bank: sharedBank, rawConfig },
    { raw: original, embedding: noEmbedding, countPromptTokens: () => 1 }, {
      createFormation(configuration) {
        seen.push(configuration);
        assert.equal(configuration.rawText, original.port); assert.equal(configuration.bank, sharedBank);
        assert.equal(configuration.bank.records[0]!.statement, 'Synthetic amber container live');
        assert.ok(Object.isFrozen(configuration.bank.records[0]));
        return { async form(input) {
          seenIds.push(input.dialogue.dialogueId);
          const result = complete(input.dialogue.dialogueId);
          return input.dialogue.dialogueId === 'case-0' ? { ...result, status: 'COMPLETE' as const,
            output: { dialogueId: 'case-0', memories: [{ statement: 'New synthetic candidate', kind: 'fact' as const,
              validFrom: '2026-01-04', validTo: null, conflicts: [] }] }, actions: { items: [], relations: [] } } : result;
        } };
      } });
  assert.equal(seen.length, 60); assert.equal(new Set(seen).size, 60);
  assert.deepEqual(seenIds.slice(0, 2), ['case-0', 'case-1']);
  assert.equal(output.status, 'COMPLETE'); assert.equal(output.predictions[0]!.memories.length, 1);
  assert.equal(output.predictions[1]!.memories.length, 0);
});

test('partial execution keeps 60 scorer rows and distinguishes a placeholder from a complete empty model output', async () => {
  const output = await evaluateFormationRoster({ ownerRunId: 'partial', dialogues: roster(), bank: bank(), rawConfig },
    { raw: handle(), embedding: noEmbedding, countPromptTokens: () => 1 }, {
      createFormation: () => ({ async form(input) { return input.dialogue.dialogueId === 'case-0' ? incomplete() : complete(input.dialogue.dialogueId); } }) });
  assert.equal(output.status, 'PARTIAL'); assert.equal(output.denominator, 60); assert.equal(output.predictions.length, 60);
  assert.equal(output.complete, 59); assert.deepEqual(output.predictions[0], { dialogueId: 'case-0', memories: [] });
  assert.equal(output.outcomes[0]!.predictionMeaning, 'SCORER_ZERO_PREDICTION_PLACEHOLDER');
  assert.equal(output.outcomes[1]!.predictionMeaning, 'CORE_PUBLIC_OUTPUT');
  assert.equal(output.outcomes[0]!.result?.status, 'INCOMPLETE');
});

test('a complete result for a different dialogue is retained as evidence but cannot replace a roster ID', async () => {
  let calls = 0;
  const output = await evaluateFormationRoster({ ownerRunId: 'result-binding', dialogues: roster(), bank: bank(), rawConfig },
    { raw: handle(), embedding: noEmbedding, countPromptTokens: () => 1 }, {
      createFormation: () => ({ async form() { calls++; return complete('different-dialogue'); } }) });
  assert.equal(calls, 1); assert.equal(output.outcomes[0]!.status, 'UNKNOWN');
  assert.equal(output.outcomes[0]!.result!.status, 'COMPLETE');
  assert.deepEqual(output.predictions[0], { dialogueId: 'case-0', memories: [] });
  assert.equal(output.outcomes.filter(row => row.status === 'NOT_RUN').length, 59);
});

test('real core receives the diagnostic factory identity and observes the original raw body and Promise', async () => {
  let posts = 0;
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    posts++;
    const body = JSON.parse(String(init!.body)) as { messages: { content: string }[] };
    const payload = JSON.parse(body.messages[1]!.content) as { dialogue: { dialogueId: string } };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant',
      content: JSON.stringify({ version: 1, dialogueId: payload.dialogue.dialogueId, items: [] }) } }],
      usage: { prompt_tokens: 20, completion_tokens: 8, total_tokens: 28 } }), { headers: { 'content-type': 'application/json' } });
  } });
  const output = await evaluateFormationRoster({ ownerRunId: 'original-port', dialogues: roster(), bank: bank(), rawConfig },
    { raw, embedding: noEmbedding, countPromptTokens: messages => { assert.deepEqual(messages.map(m => m.role), ['system', 'user']); return 20; } });
  assert.equal(output.status, 'COMPLETE'); assert.equal(posts, 60);
  const first = output.outcomes[0]!.result!.receipts.calls[0]!;
  assert.equal(first.raw!.settlement, 'OBSERVED'); assert.equal(first.raw!.postInvocationCount, 1);
  assert.equal(first.raw!.actualBodyUtf8Sha256, first.plannedBodySha256);
  assert.equal(output.totals.rawInvocations, 60); assert.equal(output.totals.postInvocations, 60);
  assert.equal(output.totals.encodeInvocations, 0); assert.equal(output.totals.provider.promptTokens, 1200);
  assert.equal(output.totals.provider.qualification, 'PROVIDER_REPORTED_UNVERIFIED');
  assert.equal(readRawTextRequestObservation(raw.port, Promise.resolve('replacement')), null);
});

test('a blocking counter crossing the deadline cannot open the final send gate', async () => {
  let now = 0, posts = 0;
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async () => { posts++; throw new Error('must not send'); } });
  const output = await evaluateFormationRoster({ ownerRunId: 'counter-deadline', dialogues: roster(), bank: bank(), rawConfig },
    { raw, embedding: noEmbedding, countPromptTokens: () => { now = 100; return 1; } }, { now: () => now, dialogueTimeoutMs: 50, settlementObservationMs: 1 });
  assert.equal(posts, 0); assert.equal(output.outcomes[0]!.status, 'UNKNOWN');
  assert.equal(output.outcomes[0]!.result!.receipts.rawInvocations, 0);
  assert.equal(output.outcomes[1]!.status, 'NOT_RUN');
});

test('pending timeout keeps the original task, stops the other 59 cases and never upgrades or replays its outcome', async () => {
  let invocations = 0, release!: (result: FormationResult) => void;
  const original = new Promise<FormationResult>(done => { release = done; });
  const output = await evaluateFormationRoster({ ownerRunId: 'pending', dialogues: roster(), bank: bank(), rawConfig },
    { raw: handle(), embedding: noEmbedding, countPromptTokens: () => 1 }, {
      dialogueTimeoutMs: 2, settlementObservationMs: 2,
      createFormation: () => ({ form() { invocations++; return original; } }) });
  assert.equal(invocations, 1); assert.equal(output.predictions.length, 60);
  assert.equal(output.outcomes[0]!.status, 'UNKNOWN'); assert.equal(output.outcomes[0]!.localFormSettlement, 'PENDING');
  assert.equal(output.outcomes[0]!.result, null); assert.equal(output.outcomes[0]!.usage.rawInvocations, null);
  assert.equal(output.totals.provider.totalTokens, null); assert.equal(output.totals.rawInvocations, null);
  assert.equal(output.outcomes.filter(row => row.status === 'NOT_RUN').length, 59);
  release(complete('case-0')); await original; await Promise.resolve();
  assert.equal(invocations, 1); assert.equal(output.outcomes[0]!.status, 'UNKNOWN');
  assert.equal(output.outcomes[0]!.remoteModelStopped, 'NOT_PROVEN');
});

test('progress retains all 60 rows, marks entry unknown and preserves earlier terminal results', async () => {
  const snapshots: Array<{ states: string[]; predictions: number[] }> = [];
  let calls = 0;
  const output = await evaluateFormationRoster({ ownerRunId: 'progress', dialogues: roster(), bank: bank(), rawConfig }, {
    raw: handle(), embedding: noEmbedding, countPromptTokens: () => 1,
    saveProgress(progress) {
      assert.equal(progress.predictions.length, 60); assert.equal(progress.outcomes.length, 60);
      snapshots.push({ states: progress.outcomes.map(row => row.status), predictions: progress.predictions.map(row => row.memories.length) });
    } }, {
    createFormation: () => ({ async form(input) {
      assert.equal(snapshots.at(-1)!.states[calls], 'UNKNOWN'); calls++;
      return input.dialogue.dialogueId === 'case-1' ? incomplete() : complete(input.dialogue.dialogueId);
    } }) });
  assert.ok(snapshots[0]!.states.every(state => state === 'NOT_RUN'));
  assert.ok(snapshots.some(view => view.states[0] === 'COMPLETE' && view.states[1] === 'NOT_RUN'));
  assert.equal(snapshots.at(-1)!.states[0], 'COMPLETE');
  assert.equal(snapshots.at(-1)!.states[1], 'INCOMPLETE'); assert.equal(output.status, 'PARTIAL');
});

test('a failed progress write prevents the next physical invocation', async () => {
  let calls = 0;
  await assert.rejects(evaluateFormationRoster({ ownerRunId: 'write-failure', dialogues: roster(), bank: bank(), rawConfig }, {
    raw: handle(), embedding: noEmbedding, countPromptTokens: () => 1,
    saveProgress(progress) { if (progress.outcomes[0]!.status === 'COMPLETE') throw new Error('synthetic disk failure'); }
  }, { createFormation: () => ({ async form(input) { calls++; return complete(input.dialogue.dialogueId); } }) }), /synthetic disk failure/);
  assert.equal(calls, 1);
});

test('an unsettled original Raw port prevents entry into every new core', async () => {
  let release!: (response: Response) => void, cores = 0;
  const response = new Promise<Response>(done => { release = done; });
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: () => response });
  const controller = new AbortController();
  const original = raw.port.generate({ requestId: 'already-in-flight', messages: [{ role: 'user', content: 'synthetic' }],
    signal: controller.signal, validateBeforeSend: () => true });
  assert.equal(raw.snapshot()!.settled, false);
  const output = await evaluateFormationRoster({ ownerRunId: 'raw-pending', dialogues: roster(), bank: bank(), rawConfig },
    { raw, embedding: noEmbedding, countPromptTokens: () => 1 }, {
      createFormation() { cores++; return { async form(input) { return complete(input.dialogue.dialogueId); } }; }
    });
  assert.equal(cores, 0); assert.ok(output.outcomes.every(row => row.status === 'NOT_RUN' && row.reason === 'RAW_PHYSICAL_PENDING'));
  release(new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: 'synthetic' } }] }),
    { headers: { 'content-type': 'application/json' } }));
  await original;
  assert.equal(cores, 0); assert.equal(raw.snapshot()!.settled, true);
});


test('diagnostics config is explicit, closed and defaults off without changing decoded old fields', () => {
  const input = configInput(), off = decodeFormationEvalConfig(input);
  assert.equal('diagnostics' in off, false);
  for (const diagnostics of ['off', 'synthetic-eval-v1'] as const) {
    const decoded = decodeFormationEvalConfig({ ...input, diagnostics });
    assert.equal(decoded.diagnostics, diagnostics);
    const { diagnostics: _mode, ...unchanged } = decoded; assert.deepEqual(unchanged, off);
  }
  for (const diagnostics of ['on', true, null, undefined])
    assert.throws(() => decodeFormationEvalConfig({ ...input, diagnostics }), /DIAGNOSTICS/);
});

function diagnosticRaw(content?: string) {
  let posts = 0; const wires: string[] = [];
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    posts++; wires.push(String(init!.body));
    const wire = JSON.parse(String(init!.body)) as { messages: { content: string }[] };
    const payload = JSON.parse(wire.messages[1]!.content) as { dialogue: FormationDialogue };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
      message: { role: 'assistant', content: content ?? JSON.stringify({ version: 1, dialogueId: payload.dialogue.dialogueId, items: [] }) } }] }),
    { headers: { 'content-type': 'application/json' } });
  } });
  return { raw, posts: () => posts, wires };
}

test('diagnostics off leaves existing eval output bytes and callback absence unchanged', async () => {
  const snapshots: string[] = [];
  for (const diagnostics of [undefined, 'off'] as const) {
    const h = diagnosticRaw();
    const result = await evaluateFormationRoster({ ownerRunId: 'off-comparison', dialogues: roster(), bank: bank(), rawConfig,
      ...(diagnostics === undefined ? {} : { diagnostics }) }, {
      raw: h.raw, embedding: noEmbedding, countPromptTokens: () => 1,
      saveProgress(progress) { assert.ok(progress.outcomes.every(row => !Object.hasOwn(row, 'diagnostics'))); }
    }, { now: () => 0 });
    assert.equal(h.posts(), 60); snapshots.push(JSON.stringify(result));
  }
  assert.equal(snapshots[0], snapshots[1]);
});

test('diagnostics persist original valid and invalid returns on existing full-denominator outcome rows', async () => {
  for (const content of [undefined, '{']) {
    const h = diagnosticRaw(content), saved: FormationEvalOutcome[][] = [];
    const result = await evaluateFormationRoster({ ownerRunId: 'diag-progress', dialogues: roster(), bank: bank(), rawConfig,
      diagnostics: 'synthetic-eval-v1' }, { raw: h.raw, embedding: noEmbedding, countPromptTokens: () => 1,
      saveProgress(progress) { saved.push([...progress.outcomes]); } }, { now: () => 0 });
    assert.equal(h.posts(), 60); assert.equal(result.denominator, 60);
    assert.ok(saved.every(rows => rows.length === 60));
    const row = result.outcomes[0]!;
    assert.equal(row.status, content === undefined ? 'COMPLETE' : 'INCOMPLETE');
    assert.equal(row.diagnostics!.length, content === undefined ? 1 : 2);
    assert.ok(saved.some(rows => rows[0]!.status === 'UNKNOWN' && rows[0]!.diagnostics?.[0]?.kind === 'MODEL_RETURN'));
    const event = row.diagnostics![0]!; assert.equal(event.kind, 'MODEL_RETURN');
    if (event.kind === 'MODEL_RETURN') assert.equal(event.contentUtf8Sha256, row.result!.receipts.calls[0]!.raw!.returnedContentUtf8Sha256);
    assert.equal('diagnostics' in row.result!, false); assert.equal('diagnostics' in row.result!.receipts, false);
  }
});

test('diagnostics write failure cancels current form, observes settlement and prevents all subsequent Raw work without retry', async () => {
  const h = diagnosticRaw(), failure = new Error('synthetic diagnostic disk failure');
  let attempts = 0, last: readonly FormationEvalOutcome[] = [], signal: AbortSignal | undefined;
  let originalSettled = false;
  // The replacement factory is only an observer of the real core returned by the imported constructor below.
  const { createMemoryFormation } = await import('../src/memory-formation.ts');
  await assert.rejects(evaluateFormationRoster({ ownerRunId: 'diag-failure', dialogues: roster(), bank: bank(), rawConfig,
    diagnostics: 'synthetic-eval-v1' }, { raw: h.raw, embedding: noEmbedding, countPromptTokens: () => 1,
    saveProgress(progress) {
      last = progress.outcomes;
      if (progress.outcomes[0]!.diagnostics?.length) { attempts++; throw failure; }
    } }, { createFormation(config) {
      assert.equal(config.rawText, h.raw.port);
      const core = createMemoryFormation(config);
      return { form(input) {
        signal = input.signal;
        const original = core.form(input);
        void original.then(() => { originalSettled = true; });
        return original;
      } };
    } }), error => error === failure);
  assert.equal(attempts, 1); assert.equal(h.posts(), 1); assert.equal(signal!.aborted, true); assert.equal(originalSettled, true);
  assert.equal(h.raw.snapshot()!.settled, true); assert.equal(last.length, 60);
  assert.equal(last[0]!.status, 'UNKNOWN'); assert.ok(last.slice(1).every(row => row.status === 'NOT_RUN'));
});

test('diagnostics late after deadline cannot write or promote an UNKNOWN row or release pending ownership', async () => {
  let callback: MemoryFormationConfig['onDiagnostic'], release!: (result: FormationResult) => void, writes = 0, calls = 0;
  const pending = new Promise<FormationResult>(resolve => { release = resolve; });
  const output = await evaluateFormationRoster({ ownerRunId: 'late-diag', dialogues: roster(), bank: bank(), rawConfig,
    diagnostics: 'synthetic-eval-v1' }, { raw: handle(), embedding: noEmbedding, countPromptTokens: () => 1,
    saveProgress() { writes++; } }, { dialogueTimeoutMs: 2, settlementObservationMs: 1,
    createFormation(config) { callback = config.onDiagnostic; return { form() { calls++; return pending; } }; } });
  assert.equal(output.outcomes[0]!.status, 'UNKNOWN'); assert.equal(output.outcomes[0]!.localFormSettlement, 'PENDING');
  const frozen = JSON.stringify(output), saved = writes;
  const event: FormationDiagnostic = { kind: 'MODEL_RETURN', call: { requestId: 'late', dialogueId: 'case-0', phase: 'extraction', ordinal: 0,
    inputSha256: pin }, contentStatus: 'COMPLETE', contentUtf8: '{}', contentUtf8Bytes: 2, contentUtf8Sha256: sha('{}') };
  assert.ok(callback);
  await assert.rejects(async () => { await callback!(event); });
  release(complete('case-0')); await pending; await Promise.resolve();
  assert.equal(writes, saved); assert.equal(calls, 1); assert.equal(JSON.stringify(output), frozen);
});


test('structured output eval config is closed and optional alongside diagnostics', () => {
  const original = decodeFormationEvalConfig(configInput()); assert.equal(Object.hasOwn(original, 'structuredOutput'), false);
  for (const structuredOutput of ['off', 'json-schema-v1'] as const) {
    const config = decodeFormationEvalConfig({ ...configInput(), structuredOutput, diagnostics: 'synthetic-eval-v1' });
    assert.equal(config.structuredOutput, structuredOutput); assert.equal(config.diagnostics, 'synthetic-eval-v1');
    const { structuredOutput: _mode, diagnostics: _diag, ...rest } = config; assert.deepEqual(rest, original);
  }
  for (const structuredOutput of ['on', true, null, undefined])
    assert.throws(() => decodeFormationEvalConfig({ ...configInput(), structuredOutput }), /STRUCTURED_OUTPUT/);
});

test('structured output eval passes the explicit mode to native Raw and keeps off output bytes unchanged', async () => {
  const outputs: string[] = [], bodies: string[][] = [];
  for (const mode of [undefined, 'off', 'json-schema-v1'] as const) {
    const h = diagnosticRaw();
    const result = await evaluateFormationRoster({ ownerRunId: 'schema-eval', dialogues: roster(), bank: bank(), rawConfig,
      ...(mode === undefined ? {} : { structuredOutput: mode }), diagnostics: 'synthetic-eval-v1' }, {
      raw: h.raw, embedding: noEmbedding, countPromptTokens: () => 1,
    }, { now: () => 0 });
    assert.equal(result.complete, 60); assert.equal(h.posts(), 60);
    assert.ok(result.outcomes.every(row => row.diagnostics!.length === 1));
    for (const [index, body] of h.wires.entries()) {
      const wire = JSON.parse(body) as { response_format?: { json_schema: { schema: { properties: { dialogueId: { const: string } } } } } };
      if (mode === 'json-schema-v1') assert.equal(wire.response_format!.json_schema.schema.properties.dialogueId.const, 'case-' + index);
      else assert.equal(Object.hasOwn(wire, 'response_format'), false);
      assert.equal(result.outcomes[index]!.result!.receipts.calls[0]!.raw!.actualBodyUtf8Sha256, sha(body));
    }
    outputs.push(JSON.stringify(result)); bodies.push(h.wires);
  }
  assert.equal(outputs[0], outputs[1]); assert.deepEqual(bodies[0], bodies[1]); assert.notEqual(bodies[1]![0], bodies[2]![0]);
});
