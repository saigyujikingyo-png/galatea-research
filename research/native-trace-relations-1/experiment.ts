import { mkdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MemoryStore } from '../../src/store.ts';
import type { MemoryRecord, SourceRef } from '../../src/contracts.ts';
import type { Frozen } from '../../src/curation-types.ts';
import { createPerceptualCycle } from '../../src/perceptual-cycle.ts';
import { createManualLiveChoiceClock } from '../../src/passive-time.ts';
import { EDGE_IFACE, EDGE_LIMITS } from '../../src/edge-percept-contract.ts';
import type { EffectorCommand, ReadCommand } from '../../src/edge-percept-contract.ts';
import { createPerceptualMemoryFormation } from '../../src/perceptual-memory-formation.ts';
import { memoryTraceFactRow } from '../../src/memory-trace.ts';
import type { PerceptualMemoryReceipt } from '../../src/memory-trace.ts';
import type { FormationBank, MemoryFormationConfig } from '../../src/memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation, resolveRawTextHttpConfig } from '../../src/raw-text-http.ts';
import { createExactCounter } from '../../scripts/cognitive-eval.ts';
import type { RawTextHttpConfig, RawTextPort } from '../../src/raw-text-http.ts';
import type { RawTextRequestObservation } from '../../src/native-seven-observation-types.ts';
import { STUDENT_TARGET } from '../../src/corpus-teacher-types.ts';
import { TEACHER_TOKENIZER_ASSETS } from '../../src/corpus-teacher-tokenizer.ts';
import { startMemoryFactExtraction, encodeMemoryFactPassages, memoryFactPassages, createMemoryFactConceptIndex,
  calibrateFactConcepts } from '../../src/memory-fact-concepts.ts';
import type { FactExtractionRow, FactEncodingSource, FactConceptDevSample, FactConceptCalibration, GroundedFact, GroundedMention } from '../../src/memory-fact-concepts.ts';
import { fitEntityPairScorer, FACT_EMBEDDING } from '../../src/memory-entity-resolution.ts';
import type { EntityMentionPoint, EntityPairScorer, EntityTrainingPair, PassageVector, VectorMode } from '../../src/memory-entity-resolution.ts';
import { reconstructFiniteMemory } from '../../src/finite-memory-reconstruction.ts';
import { assessClaimMetamemory } from '../../src/claim-metamemory-core.ts';
import type { ClaimMetamemoryResult } from '../../src/claim-metamemory-core.ts';
import { DEFAULT_CLAIM_POLICY } from '../../src/cognitive-claim-assessment.ts';
import type { ClaimEvidence, NliLogits } from '../../src/cognitive-claim-assessment.ts';
import type { MemoryFeelingSource } from '../../src/memory-feeling-core.ts';
import { FORMAT, LANGUAGES, PROFILES, sha, newDirectory, readPinned, writeJson } from './corpus.ts';
import type { CaseLabel, CorpusManifest, FilePin, Label, NativeCase, OracleFact, Split } from './corpus.ts';

export type Mode = 'FORMAL' | 'MECHANICS_ONLY';
const NLI_BASE = { modelId: 'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli', revision: '8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c' } as const;
const nliKeyPattern = /^MoritzLaurer\/mDeBERTa-v3-base-mnli-xnli@8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c;assets=([a-f0-9]{64});fp32;device=(?:cpu|cuda(?::[0-9]+)?);max=512;tokenizer=[A-Za-z0-9_]+$/u;
export type Pins = Readonly<{ sourceCommit: string; protocolSha256: string; corpusManifestSha256: string;
  rawModelId: string; rawRevision: string; rawAdmissionSha256: string; tokenizerSha256: string;
  embeddingManifestSha256: string; embeddingWorkerSha256: string; nliModelKey: string; nliAdmissionSha256: string }>;
type Refinement = Pick<Parameters<typeof startMemoryFactExtraction>[0], 'raw' | 'model' | 'tokenizer' | 'timeoutMs'>;
export type NliPair = Readonly<{ id: string; premise: string; hypothesis: string }>;
export type NliReply = Readonly<{ outputUtf8: string; report: unknown;
  receipt: Readonly<{ exitCode: number | null; physicalSettled: boolean; inputSha256: string; outputSha256: string }> }>;
export type Ports = Readonly<{
  formation: Omit<MemoryFormationConfig, 'bank' | 'validateBeforeSend' | 'onDiagnostic'>;
  refinement: Refinement; factEmbedding: FactEncodingSource;
  nli: Readonly<{ score(pairs: readonly NliPair[], context: Readonly<{ requestId: string; signal: AbortSignal;
    validateBeforeSend(): boolean }>): Promise<NliReply> }>;
}>;
type RawReceipt = Omit<RawTextRequestObservation, 'actualBodyUtf8'> & Readonly<{ wireModel: string | null }>;
type ArmCapture = Readonly<{ rows: readonly FactExtractionRow[]; vectors: readonly PassageVector[]; errors: readonly string[] }>;
export type CaptureCase = Readonly<{ id: string; family: string; split: Split; language: NativeCase['language']; caseIndex: number;
  at: number; asOf: number; cardinality: NativeCase['cardinality']; queryMemoryId: string | null;
  evidenceMemoryIds: readonly string[]; records: readonly Frozen<MemoryRecord>[]; receipts: readonly PerceptualMemoryReceipt[];
  sourceStates: readonly MemoryFeelingSource[]; raw: readonly RawReceipt[];
  direct: ArmCapture; parsed: ArmCapture; nli: readonly ClaimEvidence[]; nliRun: NliReply | null;
  durationMs: number; stopAfterUnknown: boolean; errors: readonly string[] }>;
export type Capture = Readonly<{ format: typeof FORMAT; kind: 'CAPTURE'; mode: Mode; split: Split; pins: Pins;
  producerRecipeSha256: string; inputSha256: string; ids: readonly string[]; fitSha256: string | null; cases: readonly CaptureCase[] }>;
export type Artifact<T> = Readonly<{ root: string; pin: FilePin; value: T }>;
function check(v: unknown, code: string): asserts v { if (!v) throw new Error(code); }
const canonical = (v: unknown): string => JSON.stringify(v);
const refKey = (r: Readonly<SourceRef>) => JSON.stringify([r.id, r.revision]);
const uniqueRefs = (refs: readonly Readonly<SourceRef>[]) => [...new Map(refs.map(r => [refKey(r), r])).values()];
const err = (e: unknown) => e instanceof Error ? e.message.replace(/[^A-Z0-9_: -]/giu, '').slice(0, 180) : 'UNKNOWN';
const noRaw = (row: RawTextRequestObservation): RawReceipt => { const { actualBodyUtf8, ...safe } = row;
  let wireModel: string | null = null;
  if (actualBodyUtf8 !== null) try { const value = JSON.parse(actualBodyUtf8).model; if (typeof value === 'string') wireModel = value; } catch { /* unavailable */ }
  return { ...safe, wireModel }; };
const sourcePin = () => sha(readFileSync(fileURLToPath(new URL('./PROTOCOL.md', import.meta.url))));
type ActualRawRecipe = ReturnType<typeof resolveRawTextHttpConfig>;
const researchRawRecipes = new WeakMap<RawTextPort, ActualRawRecipe>();
/** A narrow research constructor, not model authentication. Core captures the scalar config
 * and a copied/frozen requestRecipe. Return its original diagnostic port unchanged: no wrapper,
 * generate replacement, Promise adoption, or registration of caller-supplied ports. */
export function createResearchRawTextPort(config: RawTextHttpConfig,
  dependencies: Readonly<{ apiKey?: string; fetch?: typeof fetch }> = {}): RawTextPort {
  const captured = resolveRawTextHttpConfig(config);
  const { port } = createRawTextHttpPortWithDiagnostics(captured, dependencies);
  researchRawRecipes.set(port, captured); return port;
}
function actualRawRecipe(port: RawTextPort): ActualRawRecipe {
  const recipe = researchRawRecipes.get(port); check(recipe, 'RESEARCH_RAW_RECIPE_UNBOUND'); return recipe;
}
function rawRecipeDigestInput(recipe: ActualRawRecipe) {
  const { endpoint, ...raw } = recipe; return { raw, endpointSha256: sha(endpoint) };
}
export function producerRecipeSha256(ports: Ports): string {
  const formation = actualRawRecipe(ports.formation.rawText), refinement = actualRawRecipe(ports.refinement.raw);
  check(canonical(formation) === canonical(resolveRawTextHttpConfig(ports.formation.rawConfig)), 'FORMATION_RAW_CONFIG_MISMATCH');
  return sha(canonical({ formationRaw: rawRecipeDigestInput(formation), encoder: ports.formation.encoder,
    contextTokens: ports.formation.budget.contextTokens, phaseBudgets: ports.formation.phaseBudgets ?? null,
    semanticMode: 'subject-relation-v1', evidenceMode: 'quote-v1', itemPolicy: 'reject-invalid-v1', structuredOutput: 'json-schema-v1',
    refinement: { raw: rawRecipeDigestInput(refinement), model: ports.refinement.model, timeoutMs: ports.refinement.timeoutMs, tokenizer: ports.refinement.tokenizer.kind,
      thinking: ports.refinement.tokenizer.thinking, runtime: ports.refinement.tokenizer.kind === 'ORIGINAL_EXACT_COUNTER' ? ports.refinement.tokenizer.config.runtime : null },
    factEmbeddingKind: ports.factEmbedding.kind }));
}
function validatePins(p: Pins, mode: Mode, ports?: Ports): void {
  check(/^[a-f0-9]{40}$/.test(p.sourceCommit) && p.protocolSha256 === sourcePin(), 'SOURCE_PROTOCOL_BINDING');
  for (const [key, value] of Object.entries(p)) if (key.endsWith('Sha256')) check(/^[a-f0-9]{64}$/.test(value), 'BAD_PIN');
  check(mode === 'FORMAL' || mode === 'MECHANICS_ONLY', 'MODE');
  if (mode === 'FORMAL') {
    check(p.rawModelId === STUDENT_TARGET.repo && p.rawRevision === STUDENT_TARGET.revision
      && p.tokenizerSha256 === TEACHER_TOKENIZER_ASSETS.tokenizerSha256 && nliKeyPattern.test(p.nliModelKey), 'OFFICIAL_MODEL_REQUIRED');
    if (ports) check(ports.refinement.model.repo === p.rawModelId && ports.refinement.model.revision === p.rawRevision
      && ports.refinement.tokenizer.kind === 'ORIGINAL_EXACT_COUNTER' && ports.factEmbedding.kind === 'NATIVE_E5'
      && ports.formation.encoder.modelId === FACT_EMBEDDING.modelId && ports.formation.encoder.revision === FACT_EMBEDDING.revision
      && ports.formation.encoder.manifestSha256 === p.embeddingManifestSha256
      && ports.formation.encoder.workerSha256 === p.embeddingWorkerSha256 && ports.formation.rawConfig.model === p.rawModelId
      && sha(readFileSync(join(ports.refinement.tokenizer.config.assetRoot, 'tokenizer.json'))) === p.tokenizerSha256
      && ports.factEmbedding.config.manifestSha256 === p.embeddingManifestSha256
      && sha(readFileSync(ports.factEmbedding.config.workerPath)) === p.embeddingWorkerSha256, 'PRODUCER_BINDING');
  }
}
/** The wrapper returns the ORIGINAL promise. The observation is read from the original port/promise pair,
 * not claimed to be enrolled under this wrapper. Its raw request text is never persisted. */
function trackRaw(original: RawTextPort, sink: RawReceipt[], failures: string[], mode: Mode, expectedModel: string): RawTextPort {
  return Object.freeze({ generate(input: Parameters<RawTextPort['generate']>[0]): Promise<string> {
    const promise = original.generate(input);
    const capture = () => {
      const observation = readRawTextRequestObservation(original, promise);
      if (observation) sink.push(noRaw(observation));
      if (mode === 'FORMAL' && (!observation || observation.requestId !== input.requestId || observation.sendGate !== 'PASSED'
        || observation.settlement !== 'OBSERVED' || observation.postInvocationCount !== 1
        || observation.diagnostic?.outcome !== 'ACCEPTED' || !observation.diagnostic.settled
        || noRaw(observation).wireModel !== expectedModel)) failures.push('RAW_RECEIPT_UNAVAILABLE');
    };
    // Registered after the original port's settlement observer, before formation awaits it.
    void promise.then(capture, capture); return promise;
  } });
}
function inputCheck(rows: readonly NativeCase[], split: Split, mode: Mode, manifest: CorpusManifest): void {
  check(Array.isArray(rows) && rows.length > 0 && new Set(rows.map(r => r.id)).size === rows.length, 'INPUT_IDS');
  if (mode === 'FORMAL') check(rows.length === manifest.counts[split], 'FULL_DENOMINATOR_REQUIRED');
  for (const row of rows) {
    check(row.split === split && PROFILES.some(p => p.id === row.family && p.split === split)
      && LANGUAGES.includes(row.language) && Number.isInteger(row.caseIndex) && row.caseIndex >= 0 && row.caseIndex < 8
      && row.id === sha(JSON.stringify([FORMAT, row.family, row.language, row.caseIndex])).slice(0, 28)
      && Number.isSafeInteger(row.at) && Number.isSafeInteger(row.asOf) && row.at > 0 && row.asOf > 0
      && ['heard', 'read'].includes(row.modality)
      && row.observations.length > 0 && row.observations.length <= 4 && row.cardinality === 'SINGLE_VALUE_AT_INSTANT', 'CASE_BINDING');
    for (const obs of [...row.observations, row.query]) check(typeof obs.text === 'string' && obs.text.length > 0 && obs.text.length <= 4096
      && Number.isSafeInteger(obs.receivedAtMs) && obs.receivedAtMs > 1000, 'OBSERVATION_SHAPE');
    check(row.observations.every((o: NativeCase['query'], i: number) => o.receivedAtMs <= row.query.receivedAtMs
      && (i === 0 || row.observations[i - 1]!.receivedAtMs < o.receivedAtMs)), 'OBSERVATION_ORDER');
  }
}
const readSeconds = (text: string) => Math.max(1, Math.ceil([...text].length / EDGE_LIMITS.maxReadUnitsPerSecond));
function nativeInput(root: string, id: string, initialMs: number) {
  mkdirSync(root);
  const wall = createManualLiveChoiceClock(initialMs / 1000), mono = createManualLiveChoiceClock(100);
  let sequence = 0, lastMs = initialMs; const commands: EffectorCommand[] = [];
  const body = 'synthetic-' + id, session = 'session-' + id, clock = 'synthetic-edge';
  const cycle = createPerceptualCycle({ instanceDirectory: root, journalId: id, body: { body_id: body, label: 'synthetic research' },
    clock: wall.sample, monotonic: mono.sample, send(command) { commands.push(command); return 'handed_over'; } });
  const envelope = () => ({ iface: EDGE_IFACE, body_id: body, session, seq: ++sequence });
  const admit = (v: Readonly<Record<string, unknown> & { kind: string }>) => {
    const result = cycle.receive(v);
    check(result.outcome === 'ADMITTED', 'NATIVE_INGRESS_REFUSED:' + v.kind + ':' + (result.code ?? result.outcome));
  };
  const anchor = () => { const probe = cycle.probe(); admit({ ...envelope(), kind: 'link_echo', nonce: probe.nonce, clocks: { [clock]: wall.read() } }); };
  anchor();
  function advance(ms: number) {
    check(ms >= lastMs, 'RECEIPT_CLOCK_REVERSED'); mono.advanceTo(mono.read() + (ms - lastMs) / 1000); wall.advanceTo(ms / 1000); lastMs = ms;
  }
  return { cycle, advance, admitObservation(obs: NativeCase['query'], modality: NativeCase['modality']) {
    if (modality === 'heard') {
      advance(obs.receivedAtMs); anchor();
      admit({ ...envelope(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic-final-report' }, label_ns: 'synthetic', calib: { asr: null },
        t_start: wall.read() - .1, t_end: wall.read(), clock, clock_unc: 0, valid_until: null, stage: 'final', segment: sequence,
        content: obs.text, confidence: .9, alternatives: [], lang: null, affect_other: null, events: [], track_id: 'speaker', speaker_hyp: null,
        addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null });
    } else {
      const duration = readSeconds(obs.text), units = [...obs.text].length;
      advance(obs.receivedAtMs - duration * 1000); anchor(); const item = 'item-' + sequence;
      admit({ ...envelope(), kind: 'text_arrival', device: 'chat', item, sender_label: 'Synthetic source', t_arrival: wall.read(), clock, size: 'short' });
      const snapshot = cycle.port.capture(); const requestId = 'read-' + id + '-' + sequence;
      cycle.port.commit({ requestId, snapshot, action: { kind: 'read', item: snapshot.readableItems[0]! }, validateBeforeSend: () => true });
      const command = commands.at(-1) as ReadCommand; check(command?.kind === 'read', 'READ_COMMAND_REQUIRED');
      const start = wall.read(); advance(obs.receivedAtMs);
      admit({ ...envelope(), kind: 'read_result', action: command.action, nonce: command.nonce, device: command.device, item: command.item,
        sender_label: 'Synthetic source', text: obs.text, from: command.from, upto: units, total: units,
        complete: true, read_s: duration, interrupted_by: null, t_start: start, t_end: wall.read(), clock });
    }
  } };
}
function emptyBank(ports: Ports): FormationBank {
  return { sourceSha256: sha('[]'), records: [], embeddings: [], encoder: ports.formation.encoder };
}
async function bankFrom(records: readonly Frozen<MemoryRecord>[], ports: Ports, signal: AbortSignal, id: string): Promise<FormationBank> {
  if (!records.length) return emptyBank(ports);
  const selected = records.slice(-4);
  const encoded = await ports.formation.embedding.encode({ requestId: id + '-bank', query: 'Independent published memory statements.',
    candidates: selected.map(r => ({ ref: { id: r.id, revision: r.revision }, text: r.statement })), signal, validateBeforeSend: () => !signal.aborted });
  check(encoded.candidates.length === selected.length, 'BANK_EMBEDDING_COVERAGE');
  const rows = selected.map(r => { check(r.trace, 'NATIVE_TRACE_REQUIRED'); return {
    memoryId: r.id, sourceEventId: r.sourceRefs[0]!.id, lang: r.trace.language, kind: r.trace.semanticKind, basis: r.basis,
    statement: r.statement, createdAt: new Date(r.recordedAt).toISOString(), validFrom: r.trace.validFromDay, validTo: r.trace.validToDay, revoked: false,
  }; });
  return { sourceSha256: sha(canonical(rows)), records: rows, encoder: ports.formation.encoder,
    embeddings: selected.map(r => { const vector = encoded.candidates.find(v => refKey(v.ref) === refKey(r)); check(vector, 'BANK_VECTOR_BINDING');
      return { memoryId: r.id, embedding: vector.embedding }; }) };
}
async function captureOne(input: NativeCase, root: string, ports: Ports, mode: Mode, pins: Pins, signal: AbortSignal): Promise<CaptureCase> {
  newDirectory(root, 'CASE'); const began = performance.now();
  const errors: string[] = [], raw: RawReceipt[] = [], receipts: PerceptualMemoryReceipt[] = [];
  const stores: MemoryStore[] = [], native: ReturnType<typeof nativeInput>[] = [];
  let records: readonly Frozen<MemoryRecord>[] = [], queryMemoryId: string | null = null, evidenceMemoryIds: string[] = [], sourceStates: MemoryFeelingSource[] = [];
  let direct: ArmCapture = { rows: [], vectors: [], errors: [] }, parsed: ArmCapture = { rows: [], vectors: [], errors: [] }, nli: ClaimEvidence[] = [];
  let nliRun: NliReply | null = null;
  try {
    const rawText = trackRaw(ports.formation.rawText, raw, errors, mode, pins.rawModelId);
    const make = (suffix: string, observations: readonly NativeCase['query'][]) => {
      // Anchor before the first receipt's full READ cost; never move a frozen receipt endpoint.
      const first = observations[0]!, initialMs = first.receivedAtMs - (input.modality === 'read' ? readSeconds(first.text) : 1) * 1000;
      const owner = nativeInput(join(root, suffix + '-journal'), input.id + '-' + suffix, initialMs); native.push(owner);
      let time = observations[0]!.receivedAtMs;
      const store = new MemoryStore(join(root, suffix + '.sqlite'), { schemaVersion: 3, clock: { wall: () => time, monotonic: () => 0 } }); stores.push(store);
      const scope = store.ensureScope({ tenantId: 'synthetic-research', subjectId: 'synthetic-source', personaId: 'native-trace', relationshipId: input.id + suffix });
      const run = store.beginRun(scope); const published: Frozen<MemoryRecord>[] = [];
      const controllers: ReturnType<typeof createPerceptualMemoryFormation>[] = [];
      return { store, run, published, controllers, setTime(value: number) { time = value; }, async formAll() {
        for (const [index, obs] of observations.entries()) {
          check(!signal.aborted, 'CANCELLED'); time = obs.receivedAtMs; owner.admitObservation(obs, input.modality);
          const bank = await bankFrom(published, ports, signal, input.id + '-' + suffix + index);
          const controller = createPerceptualMemoryFormation({ cycle: owner.cycle, store, run,
            formation: { ...ports.formation, rawText, bank, structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1',
              evidenceMode: 'quote-v1', itemPolicy: 'reject-invalid-v1', validateBeforeSend: () => !signal.aborted,
              budget: mode === 'FORMAL' && ports.refinement.tokenizer.kind === 'ORIGINAL_EXACT_COUNTER'
                ? { contextTokens: ports.formation.budget.contextTokens, countPromptTokens: createExactCounter(ports.refinement.tokenizer.config,
                  ports.formation.rawConfig.requestRecipe?.thinking ?? 'off') } : ports.formation.budget },
            permissions: { transientRawText: true, publish: true, invalidate: false, recall: true } }); controllers.push(controller);
          const candidate = await controller.form({ historyIndex: index, requestId: input.id + '-' + suffix + '-' + index,
            language: input.language, date: new Date(obs.receivedAtMs).toISOString().slice(0, 10), targetSourceRefs: [], signal });
          check(candidate.status === 'FORMED_NOT_PUBLISHED', 'FORMATION_INCOMPLETE');
          if (mode === 'FORMAL') check(!errors.includes('RAW_RECEIPT_UNAVAILABLE')
            && raw.some(r => r.actualBodyUtf8Sha256 === candidate.extractionRecipeSha256), 'FORMATION_RAW_RECIPE_UNBOUND');
          const eligible = candidate.memories.filter(m => m.eligibility === 'ELIGIBLE').map(m => m.itemId);
          if (eligible.length !== candidate.memories.length || candidate.rejected.length > 0) errors.push('FORMATION_EXCLUDED_ITEMS');
          const receipt = controller.approve({ candidateSha256: candidate.candidateSha256, itemIds: eligible, invalidations: [] });
          if (!eligible.length) errors.push('FORMATION_NO_ELIGIBLE_ITEMS');
          if ('status' in receipt) continue;
          receipts.push(receipt);
          for (const result of receipt.results) { const record = store.read(run, result.ref); check(record?.trace, 'PUBLICATION_NOT_READABLE'); published.push(record); }
        }
      } };
    };
    const evidence = make('e', input.observations); await evidence.formAll();
    const query = make('q', [input.query]); await query.formAll(); check(query.published.length === 1, 'QUERY_NOT_SINGLE_MEMORY');
    const q = query.published[0]!; queryMemoryId = q.id; evidence.setTime(input.query.receivedAtMs);
    // Literal recall is the existing native entry. A lost alias is a measured miss, never a gold-selected ref.
    const term = q.trace!.semantics.subject?.text; check(term && term.length <= 256, 'QUERY_SUBJECT_UNAVAILABLE');
    const recalled = evidence.controllers.at(-1)!.recall({ query: term, limit: 4 }); check(recalled.length > 0, 'NO_RECALL');
    evidenceMemoryIds = recalled.map(r => r.id); records = [q, ...recalled];
    evidence.store.validateRun(evidence.run); query.store.validateRun(query.run);
    const roots = evidence.store.publishedEventSources(evidence.run, recalled.map(r => ({ id: r.id, revision: r.revision })));
    sourceStates = uniqueRefs([...recalled.map(r => ({ id: r.id, revision: r.revision })), ...roots])
      .map(ref => ({ ref, access: 'readable' as const, reason: 'current' as const }));
    const baseRows = records.map(memoryTraceFactRow);
    const encode = async (rows: readonly FactExtractionRow[], arm: string): Promise<ArmCapture> => {
      const result = await encodeMemoryFactPassages({ rows, source: ports.factEmbedding, requestId: input.id + '-' + arm,
        signal, validateBeforeSend: () => !signal.aborted });
      return { rows, vectors: result.vectors, errors: result.status === 'COMPLETE' ? [] : [result.reason ?? 'ENCODING_UNKNOWN'] };
    };
    direct = await encode(baseRows, 'direct');
    const parsedRows: FactExtractionRow[] = []; const parseErrors: string[] = [];
    for (let at = 0; at < baseRows.length; at += 4) {
      const attempt = startMemoryFactExtraction({ ...ports.refinement, memories: baseRows.slice(at, at + 4).map(r => r.memory),
        requestId: input.id + '-parse-' + at, signal, validateBeforeSend: () => !signal.aborted });
      const result = await attempt.result; parsedRows.push(...result.rows);
      if (result.observation) raw.push(noRaw(result.observation));
      if (result.status !== 'COMPLETE') parseErrors.push(result.reason ?? 'PARSE_INCOMPLETE');
      if (result.outcome === 'UNKNOWN' && (result.observation?.settlement !== 'OBSERVED' || !result.observation.diagnostic?.settled))
        throw new Error('PHYSICAL_SETTLEMENT_UNKNOWN');
      if (mode === 'FORMAL' && (result.outcome !== 'RETURNED' || result.observation?.settlement !== 'OBSERVED'
        || result.observation?.diagnostic?.outcome !== 'ACCEPTED' || !result.observation.diagnostic.settled
        || result.observation.sendGate !== 'PASSED' || result.observation.postInvocationCount !== 1 || result.observation.actualMaxTokens !== 4096
        || noRaw(result.observation).wireModel !== pins.rawModelId)) parseErrors.push('PARSE_RECEIPT_UNAVAILABLE');
    }
    const encoded = await encode(parsedRows, 'parsed'); parsed = { ...encoded, errors: [...parseErrors, ...encoded.errors] };
    const pairs = recalled.map((r, i) => ({ id: input.id + '-n' + i, premise: r.statement, hypothesis: q.statement }));
    check(!signal.aborted, 'CANCELLED');
    let reply: NliReply;
    try { reply = await ports.nli.score(pairs, { requestId: input.id + '-nli', signal, validateBeforeSend: () => !signal.aborted }); }
    catch { errors.push('PHYSICAL_SETTLEMENT_UNKNOWN'); throw new Error('NLI_CALL_WITHOUT_COMPLETION_RECEIPT'); }
    nliRun = reply;
    nli = bindNli(pairs, recalled, reply, pins.nliModelKey, mode);
  } catch (e) { errors.push(err(e)); }
  finally {
    for (const owner of native) try { owner.cycle.close(); } catch { errors.push('NATIVE_CLOSE_UNKNOWN'); }
    for (const store of stores) try { store.close(); } catch { errors.push('STORE_CLOSE_UNKNOWN'); }
  }
  return { id: input.id, family: input.family, split: input.split, language: input.language, caseIndex: input.caseIndex,
    at: input.at, asOf: input.asOf, cardinality: input.cardinality, queryMemoryId, evidenceMemoryIds, records, receipts, sourceStates, raw, direct, parsed, nli, nliRun,
    durationMs: performance.now() - began, stopAfterUnknown: errors.some(e => ['PHYSICAL_SETTLEMENT_UNKNOWN', 'NATIVE_CLOSE_UNKNOWN', 'STORE_CLOSE_UNKNOWN'].includes(e))
      || (mode === 'FORMAL' && errors.includes('RAW_RECEIPT_UNAVAILABLE')) || raw.some(r => r.settlement !== 'OBSERVED' || !r.diagnostic?.settled)
      || (nliRun !== null && !nliRun.receipt.physicalSettled), errors };
}
function bindNli(pairs: readonly NliPair[], records: readonly Frozen<MemoryRecord>[], reply: NliReply, modelKey: string, mode: Mode): ClaimEvidence[] {
  const report = reply.report as Record<string, unknown>;
  check(typeof reply.outputUtf8 === 'string' && Buffer.byteLength(reply.outputUtf8) <= 1024 * 1024, 'NLI_OUTPUT_BOUND');
  const rows: unknown[] = reply.outputUtf8.trimEnd().split('\n').map(line => JSON.parse(line));
  check(rows.length === pairs.length && reply.receipt.physicalSettled && reply.receipt.exitCode === 0
    && reply.receipt.inputSha256 === sha(pairs.map(p => canonical(p)).join('\n') + '\n')
    && reply.receipt.outputSha256 === sha(reply.outputUtf8), 'NLI_COMPLETION_BINDING');
  if (mode === 'FORMAL') check(report.status === 'COMPLETE' && report.stage === 'done' && report.modelKey === modelKey
    && report.modelId === NLI_BASE.modelId && report.revision === NLI_BASE.revision && report.assetsSha256 === nliKeyPattern.exec(modelKey)?.[1]
    && report.inputPairs === pairs.length && report.writtenPairs === pairs.length && report.unwrittenPairs === 0, 'NLI_REPORT');
  const byId = new Map(rows.map(value => { const r = value as Record<string, unknown>; return [r.id, r] as const; }));
  check(byId.size === pairs.length, 'NLI_DUPLICATE');
  return pairs.map((p, i) => {
    const row = byId.get(p.id); check(row && row.modelKey === modelKey && row.claimText === p.hypothesis && row.evidenceText === p.premise
      && row.pairSha256 === sha(JSON.stringify([p.premise, p.hypothesis])), 'NLI_PAIR_BINDING');
    const tokenization = row.tokenization as Record<string, unknown>, missing = row.missing as { nli: boolean };
    const logits = row.logits as NliLogits | null;
    const binding = row.scoreBinding as Record<string, unknown>;
    check(binding?.nliModelKey === modelKey && binding.claimText === p.hypothesis && binding.evidenceText === p.premise, 'NLI_SCORE_BINDING');
    check(typeof missing?.nli === 'boolean', 'NLI_MISSING_MASK');
    check(missing?.nli === true ? logits === null && row.status === 'TRUNCATED_NOT_SCORED'
      : row.status === 'SCORED' && Array.isArray(logits) && logits.length === 3 && logits.every(Number.isFinite)
        && tokenization?.truncated === false && tokenization.removedTokens === 0, 'NLI_SCORE_SHAPE');
    return { sourceRef: { id: records[i]!.id, revision: records[i]!.revision }, sourceText: p.premise, exactText: p.premise,
      range: { unit: 'UTF8_BYTES' as const, startInclusive: 0, endExclusive: Buffer.byteLength(p.premise, 'utf8') }, nliLogits: logits, claimEmbedding: null, evidenceEmbedding: null,
      missing: { nli: missing.nli, embedding: true }, scoreBinding: { nliModelKey: modelKey, claimText: p.hypothesis, evidenceText: p.premise } };
  });
}
export async function captureSplit(input: Readonly<{ corpusRoot: string; manifest: FilePin; split: Split; mode: Mode;
  pins: Pins; ports: Ports; output: string; signal: AbortSignal; fit?: Readonly<{ root: string; pin: FilePin }> }>): Promise<Artifact<Capture>> {
  validatePins(input.pins, input.mode, input.ports);
  const manifest = readPinned<CorpusManifest>(input.corpusRoot, input.manifest);
  check(input.manifest.sha256 === input.pins.corpusManifestSha256 && manifest.protocolSha256 === input.pins.protocolSha256
    && manifest.sourceCommit === input.pins.sourceCommit && manifest.format === FORMAT
    && manifest.generatorSha256 === sha(readFileSync(fileURLToPath(new URL('./corpus.ts', import.meta.url))))
    && canonical(manifest.profiles) === canonical(PROFILES)
    && canonical(manifest.counts) === canonical({ fit: 72, cal: 72, held: 288 }), 'CORPUS_BINDING');
  const rows = readPinned<NativeCase[]>(input.corpusRoot, manifest.files[input.split].inputs);
  inputCheck(rows, input.split, input.mode, manifest);
  const recipeSha256 = producerRecipeSha256(input.ports); let fitSha256: string | null = null;
  if (input.split === 'held') {
    check(input.fit, 'FIT_FREEZE_REQUIRED');
    // This public marker contains hashes/configuration only. Do not open the fitted bundle:
    // it contains development labels. Capture never reads any label file or label-bearing bundle.
    const fit = readPinned<FitFreeze>(input.fit.root, input.fit.pin);
    check(fit.format === FORMAT && fit.kind === 'FIT_FREEZE' && canonical(fit.pins) === canonical(input.pins) && fit.mode === input.mode
      && fit.producerRecipeSha256 === recipeSha256 && /^[a-f0-9]{64}$/.test(fit.fit.sha256), 'FIT_BINDING');
    fitSha256 = fit.fit.sha256;
  }
  newDirectory(input.output, 'CAPTURE_' + input.split); const cases: CaptureCase[] = []; let stopped = false;
  writeJson(input.output, 'RUN-PINS.json', { format: FORMAT, mode: input.mode, split: input.split, pins: input.pins,
    producerRecipeSha256: recipeSha256, fitSha256, inputSha256: manifest.files[input.split].inputs.sha256, ids: rows.map(r => r.id) });
  for (const row of rows) {
    if (input.signal.aborted || stopped) cases.push({ id: row.id, family: row.family, split: row.split, language: row.language, caseIndex: row.caseIndex,
      at: row.at, asOf: row.asOf, cardinality: row.cardinality, queryMemoryId: null, evidenceMemoryIds: [], records: [], receipts: [], sourceStates: [], raw: [],
      direct: { rows: [], vectors: [], errors: [] }, parsed: { rows: [], vectors: [], errors: [] }, nli: [], nliRun: null, durationMs: 0, stopAfterUnknown: stopped,
      errors: [stopped ? 'NOT_ATTEMPTED_AFTER_UNSETTLED_CALL' : 'CANCELLED_NOT_ATTEMPTED'] });
    else { const result = await captureOne(row, join(input.output, row.id), input.ports, input.mode, input.pins, input.signal);
      writeJson(join(input.output, row.id), 'capture-case.json', result); cases.push(result); stopped ||= result.stopAfterUnknown; }
  }
  const value: Capture = { format: FORMAT, kind: 'CAPTURE', mode: input.mode, split: input.split, pins: input.pins,
    producerRecipeSha256: recipeSha256, inputSha256: manifest.files[input.split].inputs.sha256, ids: rows.map(r => r.id), fitSha256, cases };
  const pin = writeJson(input.output, 'capture.json', value); writeJson(input.output, 'COMPLETE.json', pin); return { root: input.output, pin, value };
}

type Arm = 'direct' | 'parsed';
const ARMS: readonly Arm[] = ['direct', 'parsed'];
type Location = Readonly<{ root: string; pin: FilePin }>;
type FitRecipe = Readonly<{ entity: EntityPairScorer | null; concept: FactConceptCalibration | null;
  counts: Readonly<{ fitCases: number; calCases: number; fitPairs: number; calPairs: number;
    boundMentions: number; unboundMentions: number; conceptSamples: number }>; errors: readonly string[] }>;
export type FitFreeze = Readonly<{ format: typeof FORMAT; kind: 'FIT_FREEZE'; mode: Mode; pins: Pins; producerRecipeSha256: string; fit: FilePin }>;
export type FitBundle = Readonly<{ format: typeof FORMAT; kind: 'FIT'; mode: Mode; pins: Pins;
  capturePins: Readonly<{ fit: FilePin; cal: FilePin }>; labelPins: Readonly<{ fit: FilePin; cal: FilePin }>;
  fit: Capture; cal: Capture; fitLabels: readonly CaseLabel[]; calLabels: readonly CaseLabel[];
  recipes: Readonly<Record<Arm, FitRecipe>> }>;
const modeOf = (mode: Mode): VectorMode => mode === 'FORMAL' ? 'E5' : 'SYNTHETIC_TEST_ONLY';
const norm = (value: string) => value.normalize('NFKC').toLowerCase().trim();
/** The current query is always a matching input. Only evidence known by the native
 * receipt-time cutoff may supply identity/concept anchors; world fact time is separate.
 * Keep the complete capture outside this collection for PR165's explicit exclusions. */
export function nativeKnowledgeCollection(c: CaptureCase, arm: Arm): Pick<ArmCapture, 'rows' | 'vectors'> {
  const rows = c[arm].rows.filter(row => row.memory.memoryId === c.queryMemoryId
    || (c.evidenceMemoryIds.includes(row.memory.memoryId) && row.memory.observedAt <= c.asOf));
  const passageIds = new Set(memoryFactPassages(rows).map(p => p.id));
  return { rows, vectors: c[arm].vectors.filter(v => passageIds.has(v.id)) };
}
function captureCheck(c: Capture, split: Split, pins: Pins, mode: Mode): void {
  check(c.format === FORMAT && c.kind === 'CAPTURE' && c.split === split && c.mode === mode
    && /^[a-f0-9]{64}$/.test(c.producerRecipeSha256)
    && canonical(c.pins) === canonical(pins) && c.ids.length === c.cases.length
    && new Set(c.ids).size === c.ids.length && c.cases.every((row, i) => row.id === c.ids[i] && row.split === split
      && PROFILES.some(p => p.id === row.family && p.split === split) && LANGUAGES.includes(row.language)
      && Number.isInteger(row.caseIndex) && row.caseIndex >= 0 && row.caseIndex < 8
      && row.id === sha(JSON.stringify([FORMAT, row.family, row.language, row.caseIndex])).slice(0, 28)), 'CAPTURE_BINDING');
  if (mode === 'FORMAL') check(c.cases.length === (split === 'held' ? 288 : 72), 'FULL_DENOMINATOR_REQUIRED');
}
function labelsCheck(labels: readonly CaseLabel[], c: Capture): void {
  check(Array.isArray(labels) && labels.length === c.cases.length && new Set(labels.map(l => l.id)).size === labels.length, 'LABEL_DENOMINATOR');
  const cases = new Map(c.cases.map(row => [row.id, row]));
  for (const label of labels) { const row = cases.get(label.id); check(row && row.family === label.family && row.split === label.split
    && row.language === label.language && row.caseIndex === label.caseIndex
    && ['SUPPORTED', 'REFUTED', 'CONFLICT'].includes(label.expected), 'LABEL_BINDING'); }
}
function mentionGold(row: FactExtractionRow, mention: GroundedMention, label: CaseLabel): string | null {
  if (mention.identity !== null) {
    const identity = mention.identity;
    return row.memory.originalText.slice(...identity.span) === identity.value && label.identities.includes(identity.value) ? identity.value : null;
  }
  const names = Object.entries(label.names), surface = row.memory.originalText.slice(...mention.span);
  const exact = names.filter(([name]) => norm(name) === norm(surface) || (mention.canonical !== null && norm(name) === norm(mention.canonical)));
  return new Set(exact.map(([, identity]) => identity)).size === 1 ? exact[0]![1] : null;
}
function boundPoints(c: CaptureCase, arm: Arm, label: CaseLabel) {
  const collection = nativeKnowledgeCollection(c, arm), vectors = new Map(collection.vectors.map(v => [v.id, v])); let unbound = 0;
  const result: { point: EntityMentionPoint; gold: string }[] = [];
  for (const row of collection.rows) {
    if (row.status !== 'COMPLETE') continue;
    const passages = memoryFactPassages([row]).filter(p => p.kind === 'mention');
    for (const [i, m] of row.mentions.entries()) {
      const p = passages[i]!, vector = vectors.get(p.id), gold = mentionGold(row, m, label);
      if (!vector || gold === null) { unbound++; continue; }
      result.push({ gold, point: { id: p.id, surface: row.memory.originalText.slice(...m.span), context: p.text,
        start: m.span[0] - m.context[0], end: m.span[1] - m.context[0], kind: m.kind, entityType: m.entityType,
        canonical: m.canonical, identity: m.identity === null ? null : { namespace: m.identity.namespace, value: m.identity.value,
          span: [m.identity.span[0] - m.context[0], m.identity.span[1] - m.context[0]] }, unresolved: m.unresolved, vector } });
    }
  }
  return { result, unbound };
}
function trainingPairs(capture: Capture, labels: readonly CaseLabel[], arm: Arm) {
  const byId = new Map(labels.map(l => [l.id, l])); const pairs: EntityTrainingPair[] = []; let bound = 0, unbound = 0;
  for (const c of capture.cases) {
    try {
      const points = boundPoints(c, arm, byId.get(c.id)!); bound += points.result.length; unbound += points.unbound;
      for (let a = 0; a < points.result.length; a++) for (const b of points.result.slice(a + 1)) {
        const left = points.result[a]!;
        // The original scorer calls a candidate collection "family". These are case collections,
        // not additional independent corpus families. Every language/case remains in its original split.
        pairs.push({ family: c.family + '/' + c.language + '/' + c.caseIndex, left: left.point, right: b.point, sameEntity: left.gold === b.gold });
      }
    } catch { unbound++; }
  }
  return { pairs, bound, unbound };
}
function factGold(row: FactExtractionRow, fact: GroundedFact, label: CaseLabel, isQuery: boolean): OracleFact | null {
  if (row.status !== 'COMPLETE' || fact.subject === null || fact.unresolved.length > 0 || fact.modality !== 'asserted'
    || fact.value.kind !== 'number' || fact.time.kind !== 'explicit' || fact.time.start === null || fact.time.end === null) return null;
  const mention = row.mentions.find(m => m.id === fact.subject); if (!mention || mention.unresolved) return null;
  const identity = mentionGold(row, mention, label); if (identity === null) return null;
  const start = fact.time.start, end = fact.time.end;
  const exactInstant = (text: string, time: number) => { const iso = new Date(time).toISOString(); return text === iso || text === iso.replace('.000Z', 'Z'); };
  const allowed = isQuery ? [label.query] : label.facts;
  return allowed.find(f => f.subject === identity && f.value === fact.value.value && f.unit === fact.value.unit
    && f.polarity === fact.polarity && exactInstant(start, f.from) && exactInstant(end, f.to) && f.receivedAtMs === row.memory.observedAt
    && (f.relation === 'audit_counter' ? ['audit_counter', 'audit counter', '审计计数', '監査カウンター'] : label.relationForms)
      .some(relation => norm(relation).replaceAll('_', ' ') === norm(fact.relation).replaceAll('_', ' '))) ?? null;
}
const goldFactKey = (f: OracleFact) => sha(canonical([f.subject, f.relation, f.value, f.unit, f.polarity, f.from, f.to]));
function conceptSamples(capture: Capture, labels: readonly CaseLabel[], arm: Arm): FactConceptDevSample[] {
  const byId = new Map(labels.map(l => [l.id, l])), samples: FactConceptDevSample[] = [];
  for (const c of capture.cases) {
    try {
      const label = byId.get(c.id)!, collection = nativeKnowledgeCollection(c, arm), vectors = new Map(collection.vectors.map(v => [v.id, v]));
      const atoms = collection.rows.flatMap(row => {
        if (row.status !== 'COMPLETE') return [];
        const passages = memoryFactPassages([row]).filter(p => p.kind === 'atom');
        return row.facts.flatMap((f, i) => { const p = passages[i]!, vector = vectors.get(p.id), query = row.memory.memoryId === c.queryMemoryId;
          const gold = factGold(row, f, label, query);
          return !gold || !vector ? [] : [{ query, concept: goldFactKey(gold), passage: { id: p.id, text: p.text, vector } }]; });
      });
      const queries = atoms.filter(a => a.query), candidates = atoms.filter(a => !a.query).map(a => ({ concept: a.concept, passage: a.passage }));
      if (queries.length === 1 && candidates.length > 0) samples.push({ family: c.family, query: queries[0]!.passage, candidates,
        expectedConcept: candidates.some(a => a.concept === queries[0]!.concept) ? queries[0]!.concept : null });
    } catch { /* Missing/unbound passages stay absent from calibration coverage, not fabricated. */ }
  }
  return samples;
}
function deriveFit(fit: Capture, cal: Capture, fitLabels: readonly CaseLabel[], calLabels: readonly CaseLabel[], arm: Arm): FitRecipe {
  const f = trainingPairs(fit, fitLabels, arm), c = trainingPairs(cal, calLabels, arm), samples = conceptSamples(cal, calLabels, arm);
  let entity: EntityPairScorer | null = null, concept: FactConceptCalibration | null = null; const errors: string[] = [];
  try { entity = fitEntityPairScorer({ mode: modeOf(fit.mode), fit: f.pairs, calibration: c.pairs, algorithm: 'anchored-diagonal-v1' }); }
  catch (e) { errors.push('ENTITY_FIT:' + err(e)); }
  try { concept = calibrateFactConcepts({ mode: modeOf(fit.mode), devSamples: samples }); }
  catch (e) { errors.push('CONCEPT_CAL:' + err(e)); }
  return { entity, concept, counts: { fitCases: fit.cases.length, calCases: cal.cases.length, fitPairs: f.pairs.length, calPairs: c.pairs.length,
    boundMentions: f.bound + c.bound, unboundMentions: f.unbound + c.unbound, conceptSamples: samples.length }, errors };
}
export function fitNativeRelations(input: Readonly<{ fitCapture: Location; calCapture: Location;
  corpusRoot: string; manifest: FilePin; output: string }>): Artifact<FitBundle> & Readonly<{ freeze: Artifact<FitFreeze> }> {
  const fit = readPinned<Capture>(input.fitCapture.root, input.fitCapture.pin), cal = readPinned<Capture>(input.calCapture.root, input.calCapture.pin);
  validatePins(fit.pins, fit.mode); captureCheck(fit, 'fit', fit.pins, fit.mode); captureCheck(cal, 'cal', fit.pins, fit.mode);
  check(input.manifest.sha256 === fit.pins.corpusManifestSha256 && fit.producerRecipeSha256 === cal.producerRecipeSha256, 'CORPUS_PRODUCER_BINDING');
  const manifest = readPinned<CorpusManifest>(input.corpusRoot, input.manifest);
  check(fit.inputSha256 === manifest.files.fit.inputs.sha256 && cal.inputSha256 === manifest.files.cal.inputs.sha256, 'FIT_INPUT_BINDING');
  const fitLabels = readPinned<CaseLabel[]>(input.corpusRoot, manifest.files.fit.labels), calLabels = readPinned<CaseLabel[]>(input.corpusRoot, manifest.files.cal.labels);
  labelsCheck(fitLabels, fit); labelsCheck(calLabels, cal);
  newDirectory(input.output, 'FIT');
  const recipes = { direct: deriveFit(fit, cal, fitLabels, calLabels, 'direct'), parsed: deriveFit(fit, cal, fitLabels, calLabels, 'parsed') };
  const value: FitBundle = { format: FORMAT, kind: 'FIT', mode: fit.mode, pins: fit.pins,
    capturePins: { fit: input.fitCapture.pin, cal: input.calCapture.pin }, labelPins: { fit: manifest.files.fit.labels, cal: manifest.files.cal.labels },
    fit, cal, fitLabels, calLabels, recipes };
  const pin = writeJson(input.output, 'fit.json', value), freeze: FitFreeze = { format: FORMAT, kind: 'FIT_FREEZE', mode: value.mode,
    pins: value.pins, producerRecipeSha256: fit.producerRecipeSha256, fit: pin };
  const freezePin = writeJson(input.output, 'FIT-FROZEN.json', freeze);
  return { root: input.output, pin, value, freeze: { root: input.output, pin: freezePin, value: freeze } };
}
function readFitFreeze(location: Location): FitBundle {
  const marker = JSON.parse(readFileSync(join(location.root, 'FIT-FROZEN.json'), 'utf8')) as FitFreeze;
  check(marker.kind === 'FIT_FREEZE' && canonical(marker.fit) === canonical(location.pin), 'FIT_NOT_FROZEN');
  const bundle = readPinned<FitBundle>(location.root, location.pin);
  check(bundle.format === FORMAT && bundle.kind === 'FIT', 'FIT_REQUIRED'); validatePins(bundle.pins, bundle.mode);
  captureCheck(bundle.fit, 'fit', bundle.pins, bundle.mode); captureCheck(bundle.cal, 'cal', bundle.pins, bundle.mode);
  check(bundle.fit.producerRecipeSha256 === bundle.cal.producerRecipeSha256 && marker.producerRecipeSha256 === bundle.fit.producerRecipeSha256
    && canonical(marker.pins) === canonical(bundle.pins) && marker.mode === bundle.mode, 'FIT_PRODUCER_BINDING');
  labelsCheck(bundle.fitLabels, bundle.fit); labelsCheck(bundle.calLabels, bundle.cal);
  check(sha(canonical(bundle.fit) + '\n') === bundle.capturePins.fit.sha256 && sha(canonical(bundle.cal) + '\n') === bundle.capturePins.cal.sha256
    && sha(canonical(bundle.fitLabels) + '\n') === bundle.labelPins.fit.sha256 && sha(canonical(bundle.calLabels) + '\n') === bundle.labelPins.cal.sha256, 'FIT_EMBEDDED_BINDING');
  return bundle;
}
function restoreFit(location: Location): Readonly<{ bundle: FitBundle; recipes: Record<Arm, FitRecipe> }> {
  const bundle = readFitFreeze(location);
  const recipes = { direct: deriveFit(bundle.fit, bundle.cal, bundle.fitLabels, bundle.calLabels, 'direct'),
    parsed: deriveFit(bundle.fit, bundle.cal, bundle.fitLabels, bundle.calLabels, 'parsed') };
  check(canonical(recipes) === canonical(bundle.recipes), 'FIT_REPRODUCTION_MISMATCH'); return { bundle, recipes };
}

export type Prediction = Readonly<{ id: string; family: string; language: NativeCase['language']; caseIndex: number; arm: Arm;
  relation: Label | 'UNKNOWN'; qualified: boolean; errors: readonly string[]; result: ClaimMetamemoryResult | null;
  rows: readonly FactExtractionRow[]; queryMemoryId: string | null; evidenceMemoryIds: readonly string[];
  index: ReturnType<ReturnType<typeof createMemoryFactConceptIndex>['snapshot']> | null }>;
export type Predictions = Readonly<{ format: typeof FORMAT; kind: 'PREDICTIONS'; mode: Mode; split: Split; pins: Pins;
  captureSha256: string; fitSha256: string; inputSha256: string; ids: readonly string[]; rows: readonly Prediction[];
  captureCoverage: Readonly<{ expected: number; formedQuery: number; recalled: number; nativeReceipts: number; rawCalls: number;
    nliCalls: number; durationMs: number; directRows: number; parsedRows: number; failures: number }>;
  fits: Readonly<Record<Arm, FitRecipe>> }>;
function predictOne(c: CaptureCase, arm: Arm, recipe: FitRecipe, mode: Mode, pins: Pins): Prediction {
  const errors = [...c.errors, ...c[arm].errors, ...recipe.errors]; let result: ClaimMetamemoryResult | null = null;
  let index: Prediction['index'] = null, relation: Prediction['relation'] = 'UNKNOWN';
  try {
    const rows = c[arm].rows, query = rows.find(r => r.memory.memoryId === c.queryMemoryId);
    check(query?.status === 'COMPLETE' && query.facts.length === 1, 'QUERY_FACT_UNAVAILABLE');
    const evidence = rows.filter(r => c.evidenceMemoryIds.includes(r.memory.memoryId));
    check(evidence.length > 0 && evidence.length <= 4 && evidence.length === c.evidenceMemoryIds.length
      && !c.evidenceMemoryIds.includes(query.memory.memoryId) && rows.length === evidence.length + 1, 'EVIDENCE_COVERAGE');
    check(c.nli.length === evidence.length && c.nli.every(e => evidence.some(r => refKey(e.sourceRef) === refKey({ id: r.memory.memoryId, revision: r.memory.revision }))), 'NLI_COVERAGE');
    // The query may participate in identity matching, as in the original relation contract.
    // It is never an evidence row, citation, candidate origin or recalled source.
    const collection = nativeKnowledgeCollection(c, arm);
    index = createMemoryFactConceptIndex({ namespace: c.id + '-' + arm, mode: modeOf(mode), forgetHalfLifeMs: 30 * 86400000,
      entityScorer: recipe.entity, factCalibration: recipe.concept }).upsert({ ...collection,
      asOf: Math.max(...collection.rows.map(r => r.memory.observedAt)) });
    check(index.entityResolution, 'ENTITY_RESOLUTION_UNAVAILABLE');
    const text = query.memory.originalText, domain = { id: 'schema:domain:' + pins.protocolSha256.slice(0, 24), revision: 1 };
    const priorModel = { id: 'schema:uniform-prior-v1', revision: 1 }, missingModel = { id: 'schema:uninformative-missing-v1', revision: 1 };
    const binding = { queryId: c.id, claimId: c.id + '-claim', querySha256: sha(text), claimTextSha256: sha(text), domain };
    const schemaOrigins = (ref: SourceRef) => ({ direct: [ref], closure: [ref] });
    const evidenceRefs = evidence.map(r => ({ id: r.memory.memoryId, revision: r.memory.revision }));
    const closure = uniqueRefs([...evidenceRefs, ...evidence.flatMap(r => r.memory.rootEventRefs)]);
    const reconstruction = reconstructFiniteMemory({ query: { id: c.id, text }, claimId: binding.claimId, claimText: text,
      domain: { ref: domain, definition: 'Fixed two-candidate research wrapper; not an empirical world model.', candidates: [
        { candidateId: 'claim', role: 'VALUE', otherDefinition: null, origins: { direct: evidenceRefs, closure } },
        { candidateId: 'other', role: 'OTHER', otherDefinition: 'All alternatives within this declared finite research domain.', origins: schemaOrigins(domain) }] },
      prior: { model: priorModel, binding, origins: schemaOrigins(priorModel), logP: ['claim', 'other'].map(candidateId => ({ candidateId, value: Math.log(.5) })) },
      observation: { status: 'MISSING', id: c.id + '-missing', basis: 'CONFIRMED_NO_INFORMATION', origins: { direct: [], closure: [] } },
      observationModel: { model: missingModel, binding, observationId: c.id + '-missing', kind: 'EXPLICIT_UNINFORMATIVE_MISSING',
        conditionedOnPrior: priorModel, sharedSourceIds: [], origins: schemaOrigins(missingModel),
        logLikelihood: ['claim', 'other'].map(candidateId => ({ candidateId, value: 0 })) },
      sourceSnapshot: { id: c.id + '-captured-snapshot', states: [...c.sourceStates, ...[domain, priorModel, missingModel]
        .map(ref => ({ ref, access: 'readable' as const, reason: 'current' as const }))] } });
    check(reconstruction.status === 'PRIOR_ONLY', 'RECONSTRUCTION_' + reconstruction.status);
    result = assessClaimMetamemory({ binding, reconstruction, claim: { id: binding.claimId, text, language: c.language, evidence: c.nli },
      calibration: { modelKey: pins.nliModelKey, temperature: 1 }, policy: DEFAULT_CLAIM_POLICY,
      sourceKinds: evidenceRefs.map(ref => ({ ref, kind: 'trace' as const })), relationEvidence: { query: { row: query, factId: query.facts[0]!.id, at: c.at },
        asOf: c.asOf, evidence, entities: index.entityResolution, cardinality: c.cardinality, timeSemantics: 'UTC_HALF_OPEN_EXPLICIT_BOUNDS' } });
    relation = result.status === 'ASSESSED' ? result.relationCheck?.status ?? 'UNKNOWN' : 'UNKNOWN';
    if (rows.some(r => r.status !== 'COMPLETE' || r.facts.length === 0 || r.facts.some(f => f.unresolved.length > 0 || f.time.kind !== 'explicit')
      || r.mentions.some(m => m.unresolved))) errors.push('UNRESOLVED_MODEL_FACTS');
    if (index.status !== 'COMPLETE' || index.semanticStatus !== 'CALIBRATED') errors.push('UNCALIBRATED_GROUPING');
    if (c.nli.some(e => e.missing.nli)) errors.push('MISSING_NLI');
  } catch (e) { errors.push(err(e)); }
  return { id: c.id, family: c.family, language: c.language, caseIndex: c.caseIndex, arm, relation,
    qualified: errors.length === 0 && relation !== 'UNKNOWN', errors, result, rows: c[arm].rows, queryMemoryId: c.queryMemoryId,
    evidenceMemoryIds: c.evidenceMemoryIds, index };
}
export function predictNativeRelations(input: Readonly<{ capture: Location; fit: Location; output: string }>): Artifact<Predictions> {
  const { bundle, recipes } = restoreFit(input.fit), capture = readPinned<Capture>(input.capture.root, input.capture.pin);
  captureCheck(capture, capture.split, bundle.pins, bundle.mode);
  check(capture.producerRecipeSha256 === bundle.fit.producerRecipeSha256, 'PREDICTION_PRODUCER_BINDING');
  if (capture.split === 'held') check(capture.fitSha256 === input.fit.pin.sha256, 'HELD_BEFORE_FIT_FREEZE');
  newDirectory(input.output, 'PREDICTION');
  const rows = capture.cases.flatMap(c => ARMS.map(arm => predictOne(c, arm, recipes[arm], bundle.mode, bundle.pins)));
  const value: Predictions = { format: FORMAT, kind: 'PREDICTIONS', mode: bundle.mode, split: capture.split, pins: bundle.pins,
    captureSha256: input.capture.pin.sha256, fitSha256: input.fit.pin.sha256, inputSha256: capture.inputSha256, ids: capture.ids, rows, fits: bundle.recipes,
    captureCoverage: { expected: capture.cases.length, formedQuery: capture.cases.filter(c => c.queryMemoryId !== null).length,
      recalled: capture.cases.filter(c => c.evidenceMemoryIds.length > 0).length, nativeReceipts: capture.cases.reduce((n, c) => n + c.receipts.length, 0),
      rawCalls: capture.cases.reduce((n, c) => n + c.raw.reduce((v, r) => v + r.postInvocationCount, 0), 0),
      nliCalls: capture.cases.filter(c => c.nliRun !== null).length, durationMs: capture.cases.reduce((n, c) => n + c.durationMs, 0),
      directRows: capture.cases.reduce((n, c) => n + c.direct.rows.length, 0), parsedRows: capture.cases.reduce((n, c) => n + c.parsed.rows.length, 0),
      failures: capture.cases.filter(c => c.errors.length > 0).length } };
  const pin = writeJson(input.output, 'predictions.json', value); writeJson(input.output, 'PREDICTIONS-FROZEN.json', { pin,
    fitSha256: value.fitSha256, captureSha256: value.captureSha256, corpusManifestSha256: value.pins.corpusManifestSha256 });
  return { root: input.output, pin, value };
}

type ScoredRow = Readonly<{ id: string; family: string; language: NativeCase['language']; caseIndex: number; arm: Arm;
  expected: Label; predicted: Label | 'UNKNOWN'; correct: boolean; errors: readonly string[];
  formedFacts: number; exactBoundFacts: number; queryExact: boolean }>;
function metrics(rows: readonly ScoredRow[]) {
  const classes = ['SUPPORTED', 'REFUTED', 'CONFLICT'] as const;
  const perClass = Object.fromEntries(classes.map(label => {
    const positives = rows.filter(r => r.expected === label).length, negatives = rows.length - positives;
    const tp = rows.filter(r => r.expected === label && r.predicted === label).length,
      fp = rows.filter(r => r.expected !== label && r.predicted === label).length;
    const detection = positives ? tp / positives : null, falsePositiveRate = negatives ? fp / negatives : null;
    return [label, { positives, negatives, tp, fp, fn: positives - tp, detection, falsePositiveRate,
      f1: positives + tp + fp ? 2 * tp / (positives + tp + fp) : 0,
      pass: detection !== null && detection >= .80 && falsePositiveRate !== null && falsePositiveRate <= .10 }];
  })) as Record<Label, { positives: number; negatives: number; tp: number; fp: number; fn: number; detection: number | null; falsePositiveRate: number | null; f1: number; pass: boolean }>;
  return { total: rows.length, correct: rows.filter(r => r.correct).length, unknown: rows.filter(r => r.predicted === 'UNKNOWN').length,
    accuracy: rows.length ? rows.filter(r => r.correct).length / rows.length : null, macroF1: classes.reduce((n, l) => n + perClass[l].f1, 0) / 3,
    perClass, confusion: classes.map(expected => ({ expected, cells: [...classes, 'UNKNOWN'].map(predicted => ({ predicted,
      count: rows.filter(r => r.expected === expected && r.predicted === predicted).length })) })), pass: classes.every(l => perClass[l].pass) };
}
export function scoreNativeRelations(input: Readonly<{ predictions: Location; corpusRoot: string; manifest: FilePin; output: string }>) {
  // The prediction freeze marker is verified before the only held-label read in the harness.
  const frozen = JSON.parse(readFileSync(join(input.predictions.root, 'PREDICTIONS-FROZEN.json'), 'utf8')) as {
    pin: FilePin; fitSha256: string; captureSha256: string; corpusManifestSha256: string };
  check(canonical(frozen.pin) === canonical(input.predictions.pin) && frozen.corpusManifestSha256 === input.manifest.sha256, 'PREDICTIONS_NOT_FROZEN');
  const predictions = readPinned<Predictions>(input.predictions.root, input.predictions.pin); validatePins(predictions.pins, predictions.mode);
  check(predictions.format === FORMAT && predictions.kind === 'PREDICTIONS' && predictions.fitSha256 === frozen.fitSha256
    && predictions.captureSha256 === frozen.captureSha256 && predictions.pins.corpusManifestSha256 === frozen.corpusManifestSha256, 'PREDICTION_BINDING');
  const manifest = readPinned<CorpusManifest>(input.corpusRoot, input.manifest);
  check(predictions.inputSha256 === manifest.files[predictions.split].inputs.sha256, 'SCORE_INPUT_BINDING');
  const labels = readPinned<CaseLabel[]>(input.corpusRoot, manifest.files[predictions.split].labels), byId = new Map(labels.map(l => [l.id, l]));
  if (predictions.mode === 'FORMAL') check(labels.length === manifest.counts[predictions.split], 'FULL_DENOMINATOR_REQUIRED');
  check(byId.size === labels.length && predictions.ids.length === labels.length && new Set(predictions.ids).size === labels.length
    && predictions.ids.every(id => byId.has(id)) && predictions.rows.length === labels.length * 2, 'SCORE_DENOMINATOR');
  check(new Set(predictions.rows.map(r => r.id + '/' + r.arm)).size === labels.length * 2, 'PREDICTION_DUPLICATE');
  const rows: ScoredRow[] = predictions.rows.map(p => {
    const l = byId.get(p.id); check(l && ARMS.includes(p.arm) && p.family === l.family && p.language === l.language && p.caseIndex === l.caseIndex, 'SCORE_ROW_BINDING');
    const actual = p.qualified ? p.relation : 'UNKNOWN'; let bound = 0, count = 0, queryExact = false;
    for (const row of p.rows) for (const fact of row.facts) { count++; const match = factGold(row, fact, l, row.memory.memoryId === p.queryMemoryId);
      if (match) { bound++; if (row.memory.memoryId === p.queryMemoryId) queryExact = true; } }
    return { id: p.id, family: p.family, language: p.language, caseIndex: p.caseIndex, arm: p.arm, expected: l.expected,
      predicted: actual, correct: actual === l.expected, errors: p.errors, formedFacts: count, exactBoundFacts: bound, queryExact };
  });
  const arms = Object.fromEntries(ARMS.map(arm => { const selected = rows.filter(r => r.arm === arm), pooled = metrics(selected);
    const languages = Object.fromEntries(LANGUAGES.map(language => [language, metrics(selected.filter(r => r.language === language))]));
    const families = Object.fromEntries(PROFILES.filter(p => p.split === predictions.split).map(p => [p.id, metrics(selected.filter(r => r.family === p.id))]));
    const cases = Object.fromEntries(Array.from({ length: 8 }, (_, i) => [i, metrics(selected.filter(r => r.caseIndex === i))]));
    const recipe = predictions.fits[arm], calibrated = recipe.errors.length === 0 && recipe.entity?.status === 'CALIBRATED'
      && recipe.concept?.calibration.status === 'CALIBRATED_ON_DEV';
    return [arm, { pooled, languages, families, cases, fit: recipe, arithmeticPass: pooled.pass && Object.values(languages).every(m => m.pass) && calibrated,
      quality: predictions.mode !== 'FORMAL' ? 'NOT_RUN' : pooled.pass && Object.values(languages).every(m => m.pass) && calibrated ? 'PASS' : 'FAIL' }]; }));
  newDirectory(input.output, 'SCORE'); const value = { format: FORMAT, kind: 'SCORE', mode: predictions.mode, split: predictions.split,
    pins: predictions.pins, predictionsSha256: input.predictions.pin.sha256, labelsSha256: manifest.files[predictions.split].labels.sha256,
    rows, arms, captureCoverage: predictions.captureCoverage, limitations: ['Synthetic families and translations are correlated.', 'PRIOR_ONLY wrapper is not reconstruction quality.',
      'Model claims are not world truth.', 'Source states describe capture-time Store reads, not live authority after close.'] };
  const pin = writeJson(input.output, 'score.json', value); writeJson(input.output, 'COMPLETE.json', pin); return { root: input.output, pin, value };
}
