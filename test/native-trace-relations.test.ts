import type {MemoryTrace,MemoryTraceV1} from '../src/memory-trace.ts';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import { createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig } from '../src/raw-text-http.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import type { FormationEncoderIdentity } from '../src/memory-formation.ts';
import { EDGE_LIMITS } from '../src/edge-percept-contract.ts';
import type { ReadEntry } from '../src/percept-history.ts';
import type { ReadingRow } from '../src/effector-ledger.ts';
import { createMemoryFactConceptIndex, memoryFactPassages } from '../src/memory-fact-concepts.ts';
import { fitEntityPairScorer, SYNTHETIC_FACT_EMBEDDING } from '../src/memory-entity-resolution.ts';
import type { EntityMentionPoint, EntityResolution, EntityTrainingPair } from '../src/memory-entity-resolution.ts';
import { reconstructFiniteMemory } from '../src/finite-memory-reconstruction.ts';
import { assessClaimMetamemory } from '../src/claim-metamemory-core.ts';
import { DAY, FORMAT, LANGUAGES, PROFILES, freezeCorpus, generateCorpus, newDirectory, oracle, readPinned, sha, writeJson } from '../research/native-trace-relations-1/corpus.ts';
import type { CorpusManifest, FilePin, NativeCase } from '../research/native-trace-relations-1/corpus.ts';
import { captureSplit, createResearchRawTextPort, fitNativeRelations, nativeKnowledgeCollection, predictNativeRelations, producerRecipeSha256, scoreNativeRelations } from '../research/native-trace-relations-1/experiment.ts';
import type { CaptureCase, Pins, Ports } from '../research/native-trace-relations-1/experiment.ts';

// Synthetic HTTP/embedding/NLI boundaries only. Native ingress, original formation, Store,
// extraction, grouping, reconstruction and scoring remain the real implementation.
// These tests make no model-quality assertion. The runner owns TEMP/TMP/TMPDIR.
function directory(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'native-trace-relations-'));
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, retain: true }) + '\n', { flag: 'wx' });
  t.diagnostic('retained synthetic fixture: ' + root); return root;
}
const sourceCommit = '2d28fb2b10beb99a284739decbb8202ea8c263c5';
const encoder: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small', revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3',
  manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64), dimension: 384, maxLength: 512,
  queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const vector = Array.from({ length: 384 }, (_, i) => Number(i === 0));
const signal = () => new AbortController().signal;
function fixturePorts(onNli: () => void, rawOverride: Partial<RawTextHttpConfig> = {}) {
  const wires: string[] = [], parseTexts: string[] = [];
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions',
    model: STUDENT_TARGET.repo, maxTokens: 4096, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const,
      thinking: 'off' as const, temperature: 0, topP: 1 }, ...rawOverride };
  const raw = createResearchRawTextPort(rawConfig, { fetch: async (_url, init) => {
    const body = String(init?.body); wires.push(body);
    const wire = JSON.parse(body) as { messages: { content: string }[] };
    const payload = JSON.parse(wire.messages[1]!.content) as {
      memories?: { memoryId: string; originalText: string }[];
      dialogue?: { dialogueId: string; turns: { text: string }[] }; pageId?: number };
    let response: unknown;
    if (payload.memories) {
      response = { version: 1, memories: payload.memories.map(memory => {
        const text = memory.originalText; parseTexts.push(text);
        const name = /Asterion(?:-aux)?/u.exec(text)?.[0]; assert(name);
        const serial = /NTR-31-A/u.exec(text), number = text.indexOf('17 kg'); assert(number >= 0);
        const first = '2032-01-02T00:00:00.000Z', end = '2032-01-22T00:00:00.000Z';
        return { memoryId: memory.memoryId, mentions: [{ id: 'subject', span: [text.indexOf(name), text.indexOf(name) + name.length],
          context: [0, text.length], kind: 'named', entityType: 'device', canonical: name,
          identity: serial ? { namespace: 'serial', value: serial[0], span: [serial.index, serial.index + serial[0].length] } : null,
          unresolved: false }], facts: [{ id: 'fact', span: [0, text.length], subject: 'subject', relation: 'payload_mass',
          value: { kind: 'number', value: '17', unit: 'kg', mention: null, span: [number, number + 2] },
          polarity: text.includes('不为') ? 'negative' : 'positive', modality: 'asserted',
          time: { kind: 'explicit', start: first, end, span: [text.indexOf(first), text.indexOf(end) + end.length] }, unresolved: [] }] };
      }) };
    } else {
      assert(payload.dialogue);
      if (payload.pageId !== undefined) response = { version: 1, dialogueId: payload.dialogue.dialogueId, pageId: payload.pageId, relations: [] };
      else {
        const text = payload.dialogue.turns[0]!.text, name = /Asterion(?:-aux)?/u.exec(text)?.[0]; assert(name);
        const serial = /NTR-31-A/u.exec(text)?.[0], negative = text.includes('不是');
        const statement = name + (serial ? ' 序列号' + serial : '')
          + ' 在2032-01-02T00:00:00.000Z至2032-01-22T00:00:00.000Z期间载荷质量'
          + (negative ? '不为' : '为') + '17 kg。' + (text.includes('也称Asterion-aux') ? '别名Asterion-aux。' : '');
        response = { version: 1, dialogueId: payload.dialogue.dialogueId, items: [{ id: 0, op: 'assert', kind: 'fact', statement,
          validFrom: '2032-01-02', validTo: '2032-01-21', evidence: [{ turn: 0, quote: text }], targets: [],
          semantics: { subject: { text: name + (serial ? ' 序列号' + serial : ''), kind: 'named' }, relation: '载荷质量', value: { kind: 'number', text: '17', unit: 'kg' },
            polarity: negative ? 'negative' : 'positive', modality: 'asserted' } }] };
      }
    }
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify(response) } }] }),
      { headers: { 'content-type': 'application/json' } });
  } });
  const embedding: Ports['formation']['embedding'] = {
    async encode(request) {
      assert(request.validateBeforeSend());
      return { query: vector, candidates: request.candidates.map(c => ({ ref: c.ref, embedding: vector })) };
    },
  };
  const ports: Ports = { formation: { rawText: raw, rawConfig, encoder, embedding,
    budget: { contextTokens: 16384, countPromptTokens: () => 100 } },
    refinement: { raw, model: { repo: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision, maxTokens: 4096 },
      tokenizer: { kind: 'SYNTHETIC_TEST_ONLY', thinking: 'off', count: () => 100 }, timeoutMs: 1000 },
    factEmbedding: { kind: 'SYNTHETIC_TEST_ONLY', encode: embedding.encode },
    nli: { async score(pairs, context) {
      assert(context.validateBeforeSend());
      const outputUtf8 = pairs.map(p => JSON.stringify({ id: p.id, modelKey: 'synthetic-nli', pairSha256: sha(JSON.stringify([p.premise, p.hypothesis])),
        claimText: p.hypothesis, evidenceText: p.premise, logits: [1, 0, 0], missing: { nli: false }, status: 'SCORED',
        scoreBinding: { nliModelKey: 'synthetic-nli', claimText: p.hypothesis, evidenceText: p.premise },
        tokenization: { truncated: false, removedTokens: 0 } })).join('\n') + '\n';
      onNli(); return { outputUtf8, report: { status: 'COMPLETE', stage: 'done', modelKey: 'synthetic-nli', inputPairs: pairs.length,
        writtenPairs: pairs.length, unwrittenPairs: 0 }, receipt: { physicalSettled: true, exitCode: 0,
        inputSha256: sha(pairs.map(p => JSON.stringify(p)).join('\n') + '\n'), outputSha256: sha(outputUtf8) } };
    } } };
  return { ports, wires, parseTexts };
}

test('18 semantic profiles retain exact split/class/modality counts and independent interval/cutoff labels', () => {
  const { inputs, labels } = generateCorpus(); assert.equal(inputs.length, 432); assert.equal(labels.length, 432);
  assert.equal(new Set(PROFILES.map(p => JSON.stringify([p.subject, p.relation, p.time]))).size, 18);
  assert.equal(new Set(inputs.map(r => r.id)).size, 432);
  const byId = new Map(labels.map(l => [l.id, l]));
  for (const p of PROFILES) for (const language of LANGUAGES) {
    const cases = inputs.filter(r => r.family === p.id && r.language === language);
    assert.equal(cases.length, 8); assert.equal(cases.filter(r => r.modality === 'heard').length, 4);
    assert.deepEqual(cases.map(r => byId.get(r.id)!.expected), ['SUPPORTED', 'REFUTED', 'SUPPORTED', 'REFUTED', 'SUPPORTED', 'REFUTED', 'CONFLICT', 'CONFLICT']);
    for (const c of cases) { const l = byId.get(c.id)!; assert.equal(oracle(l.facts, l.query, c.at, c.asOf), l.expected); }
    const end = cases[3]!, endLabel = byId.get(end.id)!;
    assert.equal(oracle(endLabel.facts, endLabel.query, end.at - 1, end.asOf), 'CONFLICT');
    const cutoff = cases[5]!, cutoffLabel = byId.get(cutoff.id)!;
    assert.equal(oracle(cutoffLabel.facts, cutoffLabel.query, cutoff.at, cutoff.asOf + 2 * DAY), 'CONFLICT');
  }
  assert.equal(inputs.filter(r => r.split === 'held').length, 288);
  assert.equal(PROFILES.filter(p => p.split === 'fit').length, 3); assert.equal(PROFILES.filter(p => p.split === 'cal').length, 3);
});

test('exclusive freeze, actual heard/READ formation, processed-only parsing, full failures and frozen scoring', async t => {
  const root = directory(t), corpusRoot = join(root, 'data'), manifest = freezeCorpus(corpusRoot, sourceCommit);
  const manifestPin: FilePin = { file: 'manifest.json', sha256: sha(readFileSync(join(corpusRoot, 'manifest.json'))) };
  assert.throws(() => freezeCorpus(corpusRoot, sourceCommit));
  assert.throws(() => readPinned(corpusRoot, { ...manifest.files.fit.inputs, sha256: '0'.repeat(64) }), /PIN_MISMATCH/);
  // Capture's view physically contains no labels. Same bytes/pins, no label read is possible here.
  const inputView = join(root, 'input-only'); newDirectory(inputView, 'INPUT_ONLY_TEST_VIEW');
  for (const pin of [manifestPin, ...Object.values(manifest.files).map(f => f.inputs)])
    writeFileSync(join(inputView, pin.file), readFileSync(join(corpusRoot, pin.file)), { flag: 'wx' });
  const pins: Pins = { sourceCommit, protocolSha256: manifest.protocolSha256, corpusManifestSha256: manifestPin.sha256,
    rawModelId: STUDENT_TARGET.repo, rawRevision: STUDENT_TARGET.revision, rawAdmissionSha256: 'c'.repeat(64), tokenizerSha256: 'd'.repeat(64),
    embeddingManifestSha256: encoder.manifestSha256, embeddingWorkerSha256: encoder.workerSha256, nliModelKey: 'synthetic-nli', nliAdmissionSha256: 'e'.repeat(64) };
  const cancel = new AbortController(); let nliCalls = 0;
  const model = fixturePorts(() => { if (++nliCalls === 2) cancel.abort(); });
  const base = { corpusRoot: inputView, manifest: manifestPin, mode: 'MECHANICS_ONLY' as const, pins, ports: model.ports };
  await assert.rejects(captureSplit({ ...base, split: 'held', output: join(root, 'early-held'), signal: signal() }), /FIT_FREEZE_REQUIRED/);
  assert.equal(model.wires.length, 0);
  const fitCapture = await captureSplit({ ...base, split: 'fit', output: join(root, 'fit-capture'), signal: cancel.signal });
  assert.equal(fitCapture.value.cases.length, 72); const first = fitCapture.value.cases[0]!, second = fitCapture.value.cases[1]!;
  assert.deepEqual(first.errors, []); assert.deepEqual(second.errors, []); assert.equal(nliCalls, 2);
  for (const c of [first, second]) {
    assert.equal(c.receipts.length, 2); assert.equal(c.evidenceMemoryIds.length, 1); assert(!c.evidenceMemoryIds.includes(c.queryMemoryId!));
    assert.equal(c.direct.rows.length, 2); assert(c.direct.rows.every(r => r.mentions[0]!.unresolved && r.mentions[0]!.identity === null));
    assert.equal(c.parsed.rows.length, 2); assert(c.parsed.rows.every(r => r.status === 'COMPLETE'));
    assert(c.raw.every(r => r.settlement === 'OBSERVED' && r.postInvocationCount === 1 && !Object.hasOwn(r, 'actualBodyUtf8')));
    for (const record of c.records) assert.equal(c.parsed.rows.find(r => r.memory.memoryId === record.id)!.memory.observedAt, originalTraceV1(record.trace).source.receivedAtMs);
    const db = new DatabaseSync(join(fitCapture.root, c.id, 'e.sqlite'), { readOnly: true });
    try { const bodies = JSON.stringify(db.prepare('SELECT body,search_text FROM nodes').all());
      const input = generateCorpus().inputs.find(r => r.id === c.id)!;
      assert(!bodies.includes(input.observations[0]!.text)); assert(!JSON.stringify(c).includes(input.observations[0]!.text));
    } finally { db.close(); }
  }
  assert.equal(originalTraceV1(first.records[1]!.trace).source.percept, 'heard'); assert.equal(originalTraceV1(second.records[1]!.trace).source.percept, 'read');
  assert(model.parseTexts.every(text => [first, second].some(c => c.records.some(r => r.statement === text))));
  assert(fitCapture.value.cases.slice(2).every(c => c.errors.includes('CANCELLED_NOT_ATTEMPTED')));
  const stopped = new AbortController(); stopped.abort();
  const calCapture = await captureSplit({ ...base, split: 'cal', output: join(root, 'cal-capture'), signal: stopped.signal });
  const fit = fitNativeRelations({ fitCapture, calCapture, corpusRoot, manifest: manifestPin, output: join(root, 'fitted') });
  assert.equal(fit.value.recipes.parsed.entity?.status, 'LOCAL_UNCALIBRATED');
  const fitPredictions = predictNativeRelations({ capture: fitCapture, fit, output: join(root, 'fit-predictions') });
  const parsed = fitPredictions.value.rows.find(r => r.id === first.id && r.arm === 'parsed')!;
  assert.equal(parsed.result?.status, 'ASSESSED');
  if (parsed.result?.status === 'ASSESSED') assert.equal(parsed.result.reconstruction.status, 'PRIOR_ONLY');
  assert.equal(parsed.qualified, false); // Missing calibration cannot be made a quality pass.
  const originalDigest = producerRecipeSha256(model.ports);
  const sameRecipe = fixturePorts(() => assert.fail('cancelled control must not call NLI'));
  const samePorts: Ports = { ...model.ports, refinement: { ...model.ports.refinement, raw: sameRecipe.ports.refinement.raw } };
  assert.notEqual(samePorts.refinement.raw, model.ports.refinement.raw);
  assert.equal(producerRecipeSha256(samePorts), originalDigest);
  for (const [name, override] of [
    ['endpoint', { endpoint: 'https://another-synthetic.invalid/v1/chat/completions' }],
    ['temperature', { requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .7, topP: 1 } }],
  ] as const) {
    const changed = fixturePorts(() => assert.fail('rejected recipe must not call NLI'), override);
    const changedPorts: Ports = { ...model.ports, refinement: { ...model.ports.refinement, raw: changed.ports.refinement.raw } };
    assert.notEqual(producerRecipeSha256(changedPorts), originalDigest);
    await assert.rejects(captureSplit({ ...base, ports: changedPorts, split: 'held', fit: fit.freeze,
      output: join(root, 'rejected-' + name), signal: stopped.signal }), /FIT_BINDING/);
    assert.throws(() => producerRecipeSha256({ ...model.ports, formation: { ...model.ports.formation,
      rawText: changed.ports.formation.rawText } }), /FORMATION_RAW_CONFIG_MISMATCH/);
    const changedFormation: Ports = { ...model.ports, formation: { ...model.ports.formation,
      rawText: changed.ports.formation.rawText, rawConfig: changed.ports.formation.rawConfig } };
    await assert.rejects(captureSplit({ ...base, ports: changedFormation, split: 'held', fit: fit.freeze,
      output: join(root, 'rejected-formation-' + name), signal: stopped.signal }), /FIT_BINDING/);
    assert.equal(changed.wires.length, 0);
  }
  const held = await captureSplit({ ...base, ports: samePorts, split: 'held', fit: fit.freeze, output: join(root, 'held-capture'), signal: stopped.signal });
  assert.equal(sameRecipe.wires.length, 0);
  const predictions = predictNativeRelations({ capture: held, fit, output: join(root, 'held-predictions') });
  assert.equal(predictions.value.rows.length, 576);
  const score = scoreNativeRelations({ predictions, corpusRoot, manifest: manifestPin, output: join(root, 'score') });
  for (const arm of ['direct', 'parsed']) {
    const result = score.value.arms[arm]!; assert.equal(result.pooled.total, 288); assert.equal(result.pooled.unknown, 288);
    assert.equal(result.pooled.perClass.SUPPORTED.positives, 108); assert.equal(result.pooled.perClass.REFUTED.positives, 108);
    assert.equal(result.pooled.perClass.CONFLICT.positives, 72); assert.equal(result.pooled.pass, false); assert.equal(result.quality, 'NOT_RUN');
  }
  assert.throws(() => scoreNativeRelations({ predictions: { root: predictions.root, pin: { ...predictions.pin, sha256: 'f'.repeat(64) } },
    corpusRoot, manifest: manifestPin, output: join(root, 'tampered-score') }), /PREDICTIONS_NOT_FROZEN/);
  assert.equal(score.value.format, FORMAT);
});

test('research Raw constructor preserves original port observations and captures nested recipes', async () => {
  const model = fixturePorts(() => undefined), before = producerRecipeSha256(model.ports);
  const config = { ...model.ports.formation.rawConfig, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const,
    thinking: 'off' as const, temperature: 0, topP: 1 } };
  let sent: Record<string, unknown> | null = null;
  const port = createResearchRawTextPort(config, { fetch: async (_url, init) => {
    sent = JSON.parse(String(init?.body)) as Record<string, unknown>;
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: 'synthetic' } }] }),
      { headers: { 'content-type': 'application/json' } });
  } });
  const withRefinement = (raw: Ports['refinement']['raw']): Ports => ({ ...model.ports, refinement: { ...model.ports.refinement, raw } });
  assert.equal(producerRecipeSha256(withRefinement(port)), before);
  config.requestRecipe.temperature = 1;
  assert.equal(producerRecipeSha256(withRefinement(port)), before);
  const originalPromise = port.generate({ requestId: 'synthetic-recipe-capture', messages: [{ role: 'user', content: 'synthetic' }],
    signal: signal(), validateBeforeSend: () => true });
  assert.equal(await originalPromise, 'synthetic'); assert(sent);
  assert.equal((sent as Record<string, unknown>).temperature, 0);
  assert.equal(readRawTextRequestObservation(port, originalPromise)?.settlement, 'OBSERVED');
  const foreign = createRawTextHttpPortWithDiagnostics(model.ports.formation.rawConfig).port;
  assert.throws(() => producerRecipeSha256(withRefinement(foreign)), /RESEARCH_RAW_RECIPE_UNBOUND/);
});

// Reuse the original anchored resolver's independent numeric calibration fixture.
// These points are synthetic mechanism training only, never this research's fit data,
// extracted FactRows, gold identity substitutions or model-quality evidence.
function mechanismScorer() {
  const unit = (values: readonly number[]) => Array.from({ length: 384 }, (_, i) => (values[i] ?? 0) / Math.hypot(...values));
  function family(name: string): EntityTrainingPair[] {
    const keyA = name.toUpperCase() + '-17', keyB = name.toUpperCase() + '-93';
    const a = 'Keeper ' + name, aa = 'Curator ' + name, b = 'Guide ' + name, bb = 'Attendant ' + name;
    const definitions = [
      [a, a + ', tag ' + keyA + ', also called ' + aa + ', keeps a brass tray.', keyA, [1, 3, 0, .1], 'A'],
      [aa, aa + ', tag ' + keyA + ', carried a copper tray yesterday.', keyA, [1, -3, 0, .1], 'A'],
      [b, b + ', tag ' + keyB + ', also called ' + bb + ', keeps an ink pot.', keyB, [-1, 3, 0, .1], 'B'],
      [bb, bb + ', tag ' + keyB + ', carried no ink pot yesterday.', keyB, [-1, -3, 0, .1], 'B'],
      [aa, aa + ' carries no tray today.', null, [1, -2, 0, .1], 'A'],
      [bb, bb + ' carries an ink pot today.', null, [-1, 2, 0, .1], 'B'],
      ['Visitor ' + name, 'Visitor ' + name + ' asks about the museum.', null, [0, 0, 1, 0], 'C'],
    ] as const;
    const points: EntityMentionPoint[] = definitions.map(([surface, context, identity, values], i) => {
      const id = name + '-' + i, start = context.indexOf(surface), identityStart = identity === null ? -1 : context.indexOf(identity);
      return { id, surface, context, start, end: start + surface.length, kind: 'named', entityType: 'person', canonical: null,
        identity: identity === null ? null : { namespace: 'public-tag', value: identity, span: [identityStart, identityStart + identity.length] },
        unresolved: false, vector: { id, kind: 'mention', textSha256: sha(context), modelId: SYNTHETIC_FACT_EMBEDDING.modelId,
          modelRevision: SYNTHETIC_FACT_EMBEDDING.revision, provenance: 'SYNTHETIC_TEST_ONLY', embedding384: unit(values) } };
    });
    const pairs: EntityTrainingPair[] = [];
    for (let i = 0; i < points.length; i++) for (let j = i + 1; j < points.length; j++)
      pairs.push({ family: name, left: points[i]!, right: points[j]!, sameEntity: definitions[i]![4] === definitions[j]![4] });
    return pairs;
  }
  const scorer = fitEntityPairScorer({ mode: 'SYNTHETIC_TEST_ONLY', algorithm: 'anchored-diagonal-v1',
    fit: ['Cedar', 'Birch', 'Maple', 'Willow', 'Pine', 'Elm', 'Ash', 'Alder'].flatMap(family),
    calibration: ['Copper', 'Silver', 'Tin', 'Zinc'].flatMap(family) });
  assert.equal(scorer.status, 'CALIBRATED'); return scorer;
}
function cutoffRelation(c: CaptureCase, entities: EntityResolution) {
  const query = c.parsed.rows.find(r => r.memory.memoryId === c.queryMemoryId)!;
  const evidence = c.parsed.rows.filter(r => c.evidenceMemoryIds.includes(r.memory.memoryId));
  const domain = { id: 'synthetic:cutoff-domain', revision: 1 }, prior = { id: 'synthetic:cutoff-prior', revision: 1 };
  const observationModel = { id: 'synthetic:cutoff-missing', revision: 1 };
  const text = query.memory.originalText, binding = { queryId: c.id, claimId: c.id + '-claim', querySha256: sha(text), claimTextSha256: sha(text), domain };
  const refs = evidence.map(r => ({ id: r.memory.memoryId, revision: r.memory.revision }));
  const closure = [...new Map([...refs, ...evidence.flatMap(r => r.memory.rootEventRefs)].map(r => [JSON.stringify(r), r])).values()];
  const reconstruction = reconstructFiniteMemory({ query: { id: c.id, text }, claimId: binding.claimId, claimText: text,
    domain: { ref: domain, definition: 'Synthetic cutoff mechanism only.', candidates: [
      { candidateId: 'claim', role: 'VALUE', otherDefinition: null, origins: { direct: refs, closure } },
      { candidateId: 'other', role: 'OTHER', otherDefinition: 'All other values.', origins: { direct: [domain], closure: [domain] } }] },
    prior: { model: prior, binding, origins: { direct: [prior], closure: [prior] },
      logP: ['claim', 'other'].map(candidateId => ({ candidateId, value: Math.log(.5) })) },
    observation: { status: 'MISSING', id: 'synthetic:cutoff-observation', basis: 'CONFIRMED_NO_INFORMATION', origins: { direct: [], closure: [] } },
    observationModel: { model: observationModel, binding, observationId: 'synthetic:cutoff-observation', kind: 'EXPLICIT_UNINFORMATIVE_MISSING',
      conditionedOnPrior: prior, sharedSourceIds: [], origins: { direct: [observationModel], closure: [observationModel] },
      logLikelihood: ['claim', 'other'].map(candidateId => ({ candidateId, value: 0 })) },
    sourceSnapshot: { id: 'synthetic:cutoff-snapshot', states: [...c.sourceStates, ...[domain, prior, observationModel]
      .map(ref => ({ ref, access: 'readable' as const, reason: 'current' as const }))] } });
  assert.equal(reconstruction.status, 'PRIOR_ONLY');
  const result = assessClaimMetamemory({ binding, reconstruction, claim: { id: binding.claimId, text, language: c.language, evidence: c.nli },
    calibration: { modelKey: 'synthetic-nli', temperature: 1 }, sourceKinds: refs.map(ref => ({ ref, kind: 'trace' as const })),
    relationEvidence: { query: { row: query, factId: query.facts[0]!.id, at: c.at }, asOf: c.asOf, evidence, entities,
      cardinality: c.cardinality, timeSemantics: 'UTC_HALF_OPEN_EXPLICIT_BOUNDS' } });
  assert.equal(result.status, 'ASSESSED'); if (result.status !== 'ASSESSED') throw new Error('expected assessment');
  assert(result.relationCheck); return result.relationCheck;
}

test('future native identity anchors cannot change historical keyless resolution or PR165 relations', async t => {
  const root = directory(t), corpusRoot = join(root, 'data'), original = freezeCorpus(corpusRoot, sourceCommit);
  // A separate mechanics-only input, not a change to the frozen benchmark: the source
  // itself omits the past/query serial. No model row or extracted identity is edited.
  const template = generateCorpus().inputs.find(c => c.family === 'nr01' && c.language === 'zh' && c.caseIndex === 5)!;
  const keyless = (text: string) => text.replace('（序列号NTR-31-A）', '');
  const input: NativeCase = { ...template, observations: [
    { ...template.observations[0]!, text: keyless(template.observations[0]!.text) }, template.observations[1]!],
    query: { ...template.query, text: keyless(template.query.text) } };
  const inputView = join(root, 'mechanism-input-only'); newDirectory(inputView, 'SYNTHETIC_CUTOFF_MECHANISM');
  const inputPin = writeJson(inputView, 'fit.inputs.json', [input]);
  const manifest: CorpusManifest = { ...original, files: { ...original.files, fit: { ...original.files.fit, inputs: inputPin } } };
  const manifestPin = writeJson(inputView, 'manifest.json', manifest);
  const pins: Pins = { sourceCommit, protocolSha256: manifest.protocolSha256, corpusManifestSha256: manifestPin.sha256,
    rawModelId: STUDENT_TARGET.repo, rawRevision: STUDENT_TARGET.revision, rawAdmissionSha256: 'c'.repeat(64), tokenizerSha256: 'd'.repeat(64),
    embeddingManifestSha256: encoder.manifestSha256, embeddingWorkerSha256: encoder.workerSha256, nliModelKey: 'synthetic-nli', nliAdmissionSha256: 'e'.repeat(64) };
  const capture = await captureSplit({ corpusRoot: inputView, manifest: manifestPin, split: 'fit', mode: 'MECHANICS_ONLY', pins,
    ports: fixturePorts(() => undefined).ports, output: join(root, 'capture'), signal: signal() });
  const c = capture.value.cases[0]!; assert.deepEqual(c.errors, []); assert.deepEqual(c.parsed.errors, []);
  assert.equal(c.parsed.rows.length, 3); assert.equal(c.receipts.length, 3); assert.equal(c.evidenceMemoryIds.length, 2);
  const query = c.parsed.rows.find(r => r.memory.memoryId === c.queryMemoryId)!;
  const past = c.parsed.rows.find(r => c.evidenceMemoryIds.includes(r.memory.memoryId) && r.memory.observedAt <= c.asOf)!;
  const future = c.parsed.rows.find(r => c.evidenceMemoryIds.includes(r.memory.memoryId) && r.memory.observedAt > c.asOf)!;
  assert(query.memory.observedAt > c.asOf); assert.equal(query.mentions[0]!.identity, null); assert.equal(past.mentions[0]!.identity, null);
  assert.equal(future.mentions[0]!.identity?.value, 'NTR-31-A'); assert.equal(past.facts[0]!.polarity, 'negative');
  assert(c.parsed.rows.every(r => r.status === 'COMPLETE' && r.mentions.every(m => !m.unresolved)));
  for (const row of c.parsed.rows) assert.equal(row.memory.observedAt, originalTraceV1(c.records.find(r => r.id === row.memory.memoryId)!.trace).source.receivedAtMs);
  const scorer = mechanismScorer(), futureIds = new Set(memoryFactPassages([future]).map(p => p.id));
  const index = (collection: ReturnType<typeof nativeKnowledgeCollection>) => {
    const result = createMemoryFactConceptIndex({ namespace: 'synthetic-cutoff', mode: 'SYNTHETIC_TEST_ONLY', forgetHalfLifeMs: 30 * DAY,
      entityScorer: scorer }).upsert({ ...collection, asOf: query.memory.observedAt });
    assert.equal(result.status, 'COMPLETE'); assert(result.entityResolution); return result.entityResolution;
  };
  const removed: CaptureCase = { ...c, evidenceMemoryIds: c.evidenceMemoryIds.filter(id => id !== future.memory.memoryId),
    nli: c.nli.filter(e => e.sourceRef.id !== future.memory.memoryId), parsed: { ...c.parsed,
      rows: c.parsed.rows.filter(r => r !== future), vectors: c.parsed.vectors.filter(v => !futureIds.has(v.id)) } };
  const changed: CaptureCase = { ...c, parsed: { ...c.parsed, vectors: c.parsed.vectors.map(v => futureIds.has(v.id)
    ? { ...v, embedding384: Array.from({ length: 384 }, (_, i) => Number(i === 2)) } : v) } };
  const baseline = index(nativeKnowledgeCollection(removed, 'parsed'));
  assert(baseline.assignments.every(a => a.resolution === 'LOCAL'));
  for (const variant of [removed, c, changed]) {
    const entities = index(nativeKnowledgeCollection(variant, 'parsed'));
    assert.deepEqual(entities, baseline); assert.equal(entities.assignments.length, 2);
    const relation = cutoffRelation(variant, entities); assert.equal(relation.status, 'UNKNOWN');
    if (variant !== removed) assert(relation.facts.some(f => f.reasons.includes('RECORDED_AFTER_AS_OF')));
  }
  // Demonstrate that the same actual model rows trigger the old bug when future
  // vectors are allowed into the original resolver, even though PR165 excludes its fact.
  const leaky = index(c.parsed); assert(leaky.assignments.every(a => a.resolution === 'RESOLVED'));
  assert.equal(new Set(leaky.assignments.map(a => a.entityId)).size, 1);
  assert.equal(cutoffRelation(c, leaky).status, 'REFUTED');
});

test('long non-BMP READ uses actual codepoint time and preserves the frozen receipt endpoint', async t => {
  const root = directory(t), corpusRoot = join(root, 'data'), original = freezeCorpus(corpusRoot, sourceCommit);
  const template = generateCorpus().inputs.find(c => c.family === 'nr01' && c.language === 'zh' && c.caseIndex === 0)!;
  // Independent mechanism input: exercise a full first READ longer than one second,
  // with codepoint cursors that deliberately differ from UTF-16 length. No benchmark edit.
  const first = template.observations[0]!;
  const input: NativeCase = { ...template, modality: 'read', observations: [{ ...first, text: first.text + ' 🛰'.repeat(70) }] };
  const inputView = join(root, 'mechanism-input-only'); newDirectory(inputView, 'SYNTHETIC_LONG_READ_MECHANISM');
  const inputPin = writeJson(inputView, 'fit.inputs.json', [input]);
  const manifest: CorpusManifest = { ...original, files: { ...original.files, fit: { ...original.files.fit, inputs: inputPin } } };
  const manifestPin = writeJson(inputView, 'manifest.json', manifest);
  const pins: Pins = { sourceCommit, protocolSha256: manifest.protocolSha256, corpusManifestSha256: manifestPin.sha256,
    rawModelId: STUDENT_TARGET.repo, rawRevision: STUDENT_TARGET.revision, rawAdmissionSha256: 'c'.repeat(64), tokenizerSha256: 'd'.repeat(64),
    embeddingManifestSha256: encoder.manifestSha256, embeddingWorkerSha256: encoder.workerSha256, nliModelKey: 'synthetic-nli', nliAdmissionSha256: 'e'.repeat(64) };
  const capture = await captureSplit({ corpusRoot: inputView, manifest: manifestPin, split: 'fit', mode: 'MECHANICS_ONLY', pins,
    ports: fixturePorts(() => undefined).ports, output: join(root, 'capture'), signal: signal() });
  const c = capture.value.cases[0]!; assert.deepEqual(c.errors, []); assert.equal(c.receipts.length, 2);
  assert([...input.observations[0]!.text].length > EDGE_LIMITS.maxReadUnitsPerSecond);
  assert.notEqual([...input.observations[0]!.text].length, input.observations[0]!.text.length);
  for (const [suffix, observation] of [['e', input.observations[0]!], ['q', input.query]] as const) {
    const journal = new DatabaseSync(join(capture.root, c.id, suffix + '-journal', 'perceptual.sqlite'), { readOnly: true });
    try {
      const history = journal.prepare("SELECT payload FROM perceptual_events WHERE stream='history' ORDER BY sequence").all();
      assert.equal(history.length, 1);
      const read = JSON.parse(history[0]!.payload as string) as ReadEntry;
      const request = JSON.parse(journal.prepare("SELECT payload FROM perceptual_events WHERE stream='reading' ORDER BY sequence LIMIT 1")
        .get()!.payload as string) as Extract<ReadingRow, { row: 'requested' }>;
      const units = [...observation.text].length, duration = Math.max(1, Math.ceil(units / EDGE_LIMITS.maxReadUnitsPerSecond));
      assert.equal(read.entry, 'read'); assert.equal(read.text, observation.text); assert.equal(read.complete, true);
      assert.equal(read.from, 0); assert.equal(read.upto, units); assert.equal(read.total, units); assert.equal(read.read_s, duration);
      assert.equal(request.row, 'requested'); assert.equal(request.at.t, observation.receivedAtMs / 1000 - duration);
      assert.equal(read.at.t, observation.receivedAtMs / 1000); assert.equal(read.received * 1000, observation.receivedAtMs);
      assert.equal(journal.prepare("SELECT count(*) AS n FROM perceptual_events WHERE stream='faults'").get()!.n, 0);
    } finally { journal.close(); }
  }
  for (const record of c.records) assert.equal(c.parsed.rows.find(r => r.memory.memoryId === record.id)!.memory.observedAt, originalTraceV1(record.trace).source.receivedAtMs);
});

function originalTraceV1(trace:MemoryTrace|undefined):MemoryTraceV1{assert(trace?.version===1);return trace;}
