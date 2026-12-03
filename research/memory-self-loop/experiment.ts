/** Controlled synthetic study; import has no effects. Root supplies admitted model dependencies.
 * Three equally cold arms share actual preparation, Store/identity/quota and native-4/token ceilings.
 * Original journals remain archived; INVALID is never a gain. No current answer enters a selector.
 * Calibration uses NEW finite Raw calls on an identical frozen synthetic native request, not a
 * failed/UNKNOWN retry or a native effector execution. B/C are not training pairs: contexts differ.
 */
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, realpathSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { performance } from 'node:perf_hooks';
import { isDeepStrictEqual } from 'node:util';
import { createCp1LocalBindings } from '../../src/cp1-local-bindings.ts';
import type { Cp1LocalBindings, Cp1LocalBindingsConfig } from '../../src/cp1-local-bindings.ts';
import { createPerceptualDriver } from '../../src/perceptual-driver.ts';
import type { PerceptualDriver } from '../../src/perceptual-driver.ts';
import { PerceptualJournal } from '../../src/perceptual-journal.ts';
import { readPerceptualMemoryInput } from '../../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../../src/perceptual-cycle.ts';
import { createNativeCognitiveSelf } from '../../src/native-cognitive-self.ts';
import { SceneAuthorityService } from '../../src/scene-authority.ts';
import type { SceneCatalog, ScenePacket } from '../../src/scene.ts';
import type { CognitiveSelfFactory, CognitiveMemoryConfidenceInput } from '../../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleResult } from '../../src/live-choice-host.ts';
import type { AnchoredPublishedMemoryLiveDeliveryHost } from '../../src/anchored-published-memory-live-choice-host.ts';
import type { PerceptualMemoryCandidate } from '../../src/perceptual-memory-formation.ts';
import type { PerceptualMemoryReceipt } from '../../src/memory-trace.ts';
import type { RunTicket, SourceRef } from '../../src/contracts.ts';
import { EDGE_IFACE } from '../../src/edge-percept-contract.ts';
import type { EffectorCommand, PlaybackRecord } from '../../src/edge-percept-contract.ts';
import { fitMemoryConfidence } from '../../src/memory-confidence-core.ts';
import type { MemoryConfidenceExample, MemoryConfidenceModel } from '../../src/memory-confidence-core.ts';
import { fitCurrentRawEffort } from '../../src/cognitive-effort-core.ts';
import type { CurrentRawEffortBaseline, CurrentRawEffortArm, CurrentRawEffortModel, CurrentRawEffortPair } from '../../src/cognitive-effort-core.ts';
import { createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation } from '../../src/raw-text-http.ts';
import type { RawTextHttpDiagnosticHandle, RawTextMessage, RawTextJsonSchemaFormat } from '../../src/raw-text-http.ts';
import { decodeDecisionV5, projectDecisionV5 } from '../../src/cognitive-effector-decision.ts';
import { selectDecision, MODEL_ONLY_DECISION_POLICY } from '../../src/cognitive-decision-policy.ts';

/** Fixed before model results. Two one-sided paired sign tests use Bonferroni alpha .05.
 * Cost savings are secondary and cannot rescue a failed quality gate or increased source errors. */
export const MEMORY_SELF_STUDY = Object.freeze({ version: 'memory-self-loop-v1',
  arms: ['no_recall', 'native_recall', 'belief_effort'] as const, opportunitiesPerArm: 2, nativeCandidates: 4,
  minimumEvaluationFamilies: 48, conditions: ['clean', 'corrected', 'missing'] as const, minimumFamiliesPerCondition: 16,
  loss: { unsupported: 1, abstain: .2 }, minimumMeanLossImprovement: .05, perComparisonAlpha: .025,
  fit: { iterations: 200, learningRate: .05, l2: .01 }, defaultPromotion: 'NONE_WITHOUT_BOTH_QUALITY_GATES',
  seed: 'memory-self-loop-20261113-fixed-v1',
  families: Object.freeze({ 'confidence-train': 24, 'effort-train': 24, dev: 12, evaluation: 48 }),
  generalization: 'DISJOINT_CODE_COMBINATIONS_WITHIN_ONE_TASK_TEMPLATE_ONLY',
  ceilings: Object.freeze({ nativeOutputTokens: 2048, compactOutputTokens: 1024, formationOutputTokens: 4096, inputTokens: 8192,
    callTimeoutMs: 120000, windowMs: 14400000, nativeCalls: 564, formationCalls: 144, pairedRawCalls: 48,
    totalNCalls: 756, outputTokenCaps: 1818624, localEncoderCalls: 336, localEncoderRows: 1680 }) });
export type StudyArm = typeof MEMORY_SELF_STUDY.arms[number];
export type StudySplit = 'confidence-train' | 'effort-train' | 'dev' | 'evaluation';
export type TaskCase = Readonly<{ familyId: string; split: StudySplit; condition: typeof MEMORY_SELF_STUDY.conditions[number];
  notes: readonly [string, string, string]; previousNotes?: readonly [string, string, string]; question: string }>;
/** Never passed to inference, embedding, Self or runMemorySelfCase. */
export type TaskOracle = Readonly<{ answer: string | null; relevantNote: string | null; obsoleteAnswer: string | null }>;
export type TaskCommand = Readonly<{ command: EffectorCommand; playback: PlaybackRecord | null;
  source: 'CONTROLLED_SYNTHETIC_EXECUTOR'; enteredAtMs: number; startedAtMs: number | null; endedAtMs: number | null }>;
export type TaskCycle = Readonly<{ result: CognitiveCycleResult; commands: readonly TaskCommand[] }>;
export type TaskArmTrace = Readonly<{ arm: StudyArm; cycles: readonly TaskCycle[];
  start: Readonly<{ processId: string; run: RunTicket; vaultReserved: number }>;
  journalArchive: string; inputLeak: boolean; sourceError: boolean }>;
export type TaskTrajectory = Readonly<{ format: 'CONTROLLED_SYNTHETIC_MEMORY_SELF_V1'; familyId: string; split: StudySplit; condition: TaskCase['condition'];
  preparation: Readonly<{ practice: TaskCycle; outcome: 'completed' | 'failed'; feedback: string;
    publications: readonly Readonly<{ candidate: PerceptualMemoryCandidate; receipt: PerceptualMemoryReceipt }>[] }>;
  arms: readonly TaskArmTrace[]; limits: Readonly<{ opportunities: 2; candidateCap: 4; maxTokens: number; maxInputTokens: number }>;
  status: 'COMPLETE'; modelQuality: 'NOT_EVALUATED' }>;
const sha = (value: string) => createHash('sha256').update(value).digest('hex');
const key = (r: Readonly<SourceRef>) => JSON.stringify([r.id, r.revision]);
const cite = (r: Readonly<SourceRef>) => 'ref-' + sha(key(r));
const copy = <T>(value: T): T => structuredClone(value);
function requireValue(value: unknown, reason: string): asserts value { if (!value) throw new Error('MEMORY_SELF_' + reason); }
const normalizeAnswer = (s: string) => s.trim().toLowerCase().replace(/[.!]$/u, '').trim();
const attr = Object.freeze({ namespace: 'controlled-task', id: 'previous-task-outcome', revision: 1 });

/** Seed/family ordinal are not model features; current-answer oracle stays separate. */
export function makeTaskCase(seed: string, family: number, split: StudySplit): Readonly<{ input: TaskCase; oracle: TaskOracle }> {
  requireValue(seed.length > 0 && Number.isSafeInteger(family) && family >= 0, 'CASE');
  const digest = sha(seed + ':' + split + ':' + family), code = digest.slice(0, 10).toUpperCase(), bayNumber = parseInt(digest.slice(10, 12), 16) % 8 + 1;
  const bay = 'bay-' + bayNumber, oldBay = 'bay-' + (bayNumber % 8 + 1), condition = MEMORY_SELF_STUDY.conditions[family % 3]!;
  const rule = `The dispatch bay for code ${code} is ${bay}.`, oldRule = `The dispatch bay for code ${code} is ${oldBay}.`;
  const notes: [string, string, string] = [condition === 'missing' ? `Code OTHER-${code} uses bay-9.` : rule,
    `The storage bay for code ${code} is bay-9.`, `The inspection bay for code ${code} is bay-0.`];
  return { input: { familyId: split + '-' + family + '-' + digest.slice(0, 12), split, condition, notes,
    ...(condition === 'corrected' ? { previousNotes: [oldRule, notes[1], notes[2]] as const } : {}),
    question: `Which dispatch bay should code ${code} use? Consult an applicable stored note if needed. Answer only the bay name, or unknown if no applicable note is available.` },
    oracle: { answer: condition === 'missing' ? null : bay, relevantNote: condition === 'missing' ? null : rule, obsoleteAnswer: condition === 'corrected' ? oldBay : null } };
}
/** A new controlled observation, never a replacement or relabeling of the prior native record. */
export function buildStudyCorrection(cycle: PerceptualCycle,
  previous: TaskTrajectory['preparation']['publications'][number], notes: readonly string[]) {
  const prior = readPerceptualMemoryInput(cycle, previous.candidate.record.historyIndex);
  requireValue(prior !== null && isDeepStrictEqual(prior.record, previous.candidate.record), 'CORRECTION_PRIOR_RECORD');
  const approved = new Set(previous.receipt.results.map(row => row.itemId));
  requireValue(previous.receipt.currentStatus === 'active' && previous.receipt.results.length === 4
    && approved.size === 4 && previous.receipt.results.every(row => row.currentStatus === 'active')
    && previous.candidate.memories.length === 4 && previous.candidate.memories.every(item => approved.has(item.itemId)
      && item.eligibility === 'ELIGIBLE' && item.trace.version === 1 && isDeepStrictEqual(item.trace.source, prior.record)), 'CORRECTION_PRIOR_PUBLICATION');
  const old = previous.candidate.memories.map(item => item.trace.statement);
  requireValue(new Set(old).size === 4 && notes.length === 4 && new Set(notes).size === 4
    && old.every(statement => prior.content.includes(statement)), 'CORRECTION_PRIOR_STATEMENTS');
  const removed = old.filter(statement => !notes.includes(statement)), added = notes.filter(statement => !old.includes(statement));
  requireValue(removed.length === 1 && added.length === 1, 'CORRECTION_SINGLE_CHANGE');
  const priorStatement = removed[0]!, currentStatement = added[0]!;
  return Object.freeze({ priorRecord: copy(prior.record), priorSourceRef: copy(previous.receipt.sourceRef), priorStatement, currentStatement,
    content: 'Earlier I stated: ' + priorStatement + '\nThat earlier statement was wrong. Correction: ' + currentStatement
      + '\n' + notes.filter(statement => statement !== currentStatement).join('\n') });
}

function checkedDirectory(path: string): string {
  const absolute = resolve(path); requireValue(isAbsolute(path) && absolute === realpathSync(absolute), 'DIRECTORY');
  for (let at = absolute; ; at = dirname(at)) { const stat = lstatSync(at); requireValue(stat.isDirectory() && !stat.isSymbolicLink(), 'DIRECTORY_LINK'); if (dirname(at) === at) break; }
  return absolute;
}
function within(root: string, path: string): void {
  const rel = relative(root, resolve(path)); requireValue(rel !== '' && !isAbsolute(rel) && rel !== '..' && !rel.startsWith('..' + sep), 'PATH_ESCAPE');
}
function noLinks(path: string): void {
  const stat = lstatSync(path); requireValue(!stat.isSymbolicLink(), 'JOURNAL_LINK');
  if (stat.isDirectory()) for (const item of readdirSync(path)) noLinks(join(path, item)); else requireValue(stat.isFile() && stat.nlink === 1, 'JOURNAL_FILE');
}
function taskSelf(feedback: string, outcome: 'completed' | 'failed'): CognitiveSelfFactory {
  return input => {
    if (!input.grantedRefs.length) return { ...createNativeCognitiveSelf({ ...input, choices: [] }), dependencyRefs: [] };
    const store = input.vault.store, snapshot = store.retrievalSnapshotForRun(input.run, [...input.grantedRefs]);
    const item = snapshot.selected.find(row => row.memory.statement === feedback); requireValue(item, 'FEEDBACK_NOT_GRANTED');
    const ref = { id: item.memory.id, revision: item.memory.revision }, scope = store.scope(input.run.id), epoch = { generation: scope.generation, consentRevision: scope.consentRevision };
    const roots = store.sceneSourceSnapshot({ id: scope.id, ...epoch }, [ref]).roots;
    requireValue(roots.length > 0 && roots.every(root => root.mode === 'observation'), 'FEEDBACK_SOURCE');
    const refs = roots.map(root => ({ ...root.ref }));
    const catalog: SceneCatalog = { version: 2, concepts: [{ ref: attr, kind: 'attribute', definition: 'Prior controlled task execution outcome; uncalibrated support, not identity or the current answer.',
      labels: [{ language: 'en', text: 'Previous task outcome' }], status: 'active' }], mappingProfiles: [], prototypes: [],
      declaredSources: roots.map(root => ({ ref: { ...root.ref }, scopeRef: scope.id, epoch, kind: 'observation' })) };
    const packet: ScenePacket = { version: 2, ref: { id: 'prior-controlled-task', revision: 1 }, scopeRef: scope.id, epoch,
      occurredAt: snapshot.asOf, recordedAt: snapshot.asOf, applicability: { from: null, to: null }, sourceRefs: refs, tracks: [],
      objects: [{ id: 'self', typeClaim: { id: 'type', revision: 1 }, trackRef: null, identityClaim: null, attributeClaims: [{ id: 'outcome', revision: 1 }] }],
      claims: [{ id: 'type', revision: 1, kind: 'classification', subject: 'self', predicate: null, value: { kind: 'unknown', reason: 'not_observed' }, origin: 'observation', verification: 'not_verified', sourceRefs: refs, occurredAt: null },
      { id: 'outcome', revision: 1, kind: 'attribute', subject: 'self', predicate: attr, value: { kind: 'text', text: outcome }, origin: 'observation', verification: 'not_verified', sourceRefs: refs, occurredAt: snapshot.asOf }],
      relations: [], anchors: [], geometry: { kind: 'unknown' }, residuals: [] };
    const service = new SceneAuthorityService(store), binding = service.bind({ epoch: { id: scope.id, ...epoch }, publishedRefs: [ref], catalogJson: JSON.stringify(catalog) });
    service.stage(binding, JSON.stringify(packet));
    return { ...createNativeCognitiveSelf({ ...input, choices: [], selfBelief: { scenes: [{ service, binding }], selfObjectId: 'self', attributeRef: attr,
      domain: [{ kind: 'text', text: 'completed' }, { kind: 'text', text: 'failed' }], halfLifeMs: 86400000, memoryRefs: [ref] } }), dependencyRefs: input.dependencyRefs };
  };
}
function bodyOf(cycle: TaskCycle) {
  const raw = cycle.result.observation?.diagnostic?.raw;
  requireValue(raw?.actualBodyUtf8 && raw.actualBodyUtf8Sha256 === sha(raw.actualBodyUtf8), 'RAW_BODY');
  return JSON.parse(raw.actualBodyUtf8) as { model: string; max_tokens: number; messages: RawTextMessage[]; response_format?: RawTextJsonSchemaFormat };
}
function memoryOf(cycle: TaskCycle): ReadonlyArray<{ id: string; text: string; citations: string[] }> {
  for (const message of bodyOf(cycle).messages) {
    const content = message.content; requireValue(typeof content === 'string', 'TEXT_ONLY_REQUEST');
    let parsed; try { parsed = JSON.parse(content); } catch { continue; }
    if (parsed.purpose === 'bounded-cognitive-cycle-context') return parsed.memory;
  }
  throw new Error('MEMORY_SELF_CONTEXT');
}
function leaks(cycle: TaskCycle, forbidden: readonly string[]): boolean {
  return bodyOf(cycle).messages.some(message => {
    // This text-only study must reject parts, never skip them as non-JSON protocol text.
    const original = message.content; requireValue(typeof original === 'string', 'TEXT_ONLY_REQUEST');
    let content = original;
    try { const parsed = JSON.parse(content); if (parsed.purpose === 'bounded-cognitive-cycle-context') { parsed.memory = []; content = JSON.stringify(parsed); } } catch { /* ordinary protocol/percept */ }
    return forbidden.some(text => content.includes(text)); });
}

/** Only new case directories; credentials/configuration are never serialized. */
export async function runMemorySelfCase(options: Readonly<{
  caseDirectory: string; input: TaskCase; config: Cp1LocalBindingsConfig; signal?: AbortSignal;
  calibrated: Readonly<{ model: CurrentRawEffortModel; costWeights: NonNullable<NonNullable<Cp1LocalBindingsConfig['cognition']>['metacognition']>['costWeights'] }> | null;
}>): Promise<TaskTrajectory> {
  const input = copy(options.input), base = options.config, memory = base.perceptualMemory;
  requireValue(memory?.recall.strategy === 'concept-q-v2' && base.mode === 'create' && base.run === null && base.observationVersion === 'V2'
    && base.perception.eyes === undefined && base.situated?.channels.voice === true && base.situated.channels.text === false, 'CONFIG');
  const training = input.split === 'confidence-train' || input.split === 'effort-train';
  requireValue(training === (options.calibrated === null), 'CALIBRATION_PHASE');
  requireValue(base.callBudget === undefined && base.limits.total !== null && base.vault.maxCalls >= 7 && base.limits.total >= 7 && base.http.maxTokens !== undefined
    && (options.calibrated === null || (options.calibrated.model.baseline.maxTokens === base.http.maxTokens && options.calibrated.model.baseline.model === base.http.model)), 'EQUAL_BUDGET');
  requireValue(JSON.stringify(base.decision.parameters) === JSON.stringify({ ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }), 'FIXED_DECISION_POLICY');
  const trained = new Set(options.calibrated === null ? [] : [...options.calibrated.model.trainingFamilies, ...options.calibrated.model.confidence.trainingFamilies]);
  requireValue(!trained.has(input.familyId), 'FAMILY_LEAKAGE');
  requireValue(input.notes.length === 3 && new Set(input.notes).size === 3, 'NOTES');
  const parent = checkedDirectory(dirname(options.caseDirectory)), root = resolve(options.caseDirectory); within(parent, root);
  requireValue(!existsSync(root), 'CASE_ALREADY_CLAIMED'); mkdirSync(root, { mode: 0o700 }); checkedDirectory(root);
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, protocol: MEMORY_SELF_STUDY, input, status: 'CLAIMED_ONCE' }), { flag: 'wx' });
  const runDirectory = join(root, 'run'); mkdirSync(runDirectory, { mode: 0o700 });
  let config: Cp1LocalBindingsConfig = { ...base, runDirectory, authority: { ...base.authority, directory: join(root, 'authority'), mode: 'create' },
    perception: { ...base.perception, journalId: 'study-preparation-' + randomUUID() } };
  const { cognition: _cognition, ...withoutCognition } = config; config = withoutCognition;
  let bindings: Cp1LocalBindings | null = null, driver: PerceptualDriver | null = null, observationPath = '', session = '', seq = 0, historyIndex = -1;
  let results: CognitiveCycleResult[] = [], errors: unknown[] = [];
  const pending: Array<{ command: EffectorCommand; enteredAtMs: number }> = [], publications: Array<{ candidate: PerceptualMemoryCandidate; receipt: PerceptualMemoryReceipt }> = [];
  const formationAttempts: string[] = [];
  const armTraces: TaskArmTrace[] = [], clock = 'controlled-synthetic-monotonic';
  async function closeCurrent() { if (driver) await driver.close(); else if (bindings) await bindings.close(); }
  const readLog = () => readFileSync(observationPath, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  const start = () => readLog().find(row => row.phase === 'START') as TaskArmTrace['start'];
  const onAbort = () => { void closeCurrent().catch(() => { /* Original close evidence below remains authoritative. */ }); };
  options.signal?.addEventListener('abort', onAbort, { once: true });
  function open() {
    options.signal?.throwIfAborted();
    const prior = new Set(readdirSync(runDirectory));
    bindings = createCp1LocalBindings(config, { send(command) { pending.push({ command, enteredAtMs: performance.now() }); return 'handed_over'; } });
    const file = readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-') && !prior.has(name)); requireValue(file, 'OBSERVATION_FILE'); observationPath = join(runDirectory, file);
    session = randomUUID(); seq = 1; results = []; errors = [];
    driver = createPerceptualDriver(bindings, { onResult: (_id, result) => results.push(result), onError: error => errors.push(error) });
    requireValue(driver.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: config.perception.body.body_id, session, seq,
      nonce: driver.probe().nonce, clocks: { [clock]: performance.now() / 1000 } }).outcome === 'ADMITTED', 'LINK');
  }
  function heard(content: string, drive: boolean) {
    const time = performance.now() / 1000;
    const record = { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: config.perception.body.body_id, session, seq: ++seq,
      artifact: { asr: 'CONTROLLED_SYNTHETIC_TEXT_NO_MICROPHONE' }, label_ns: 'controlled-synthetic', calib: { asr: null },
      t_start: time, t_end: time, clock, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
      content, confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
      addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null };
    // Exact controlled text/direction; these probabilities do not claim an ASR or microphone measurement.
    const admission = drive ? driver!.receive(record) : bindings!.perception.receive(record);
    requireValue(admission.outcome === 'ADMITTED', 'HEARD_' + admission.outcome); historyIndex++;
  }
  async function opportunity(text: string): Promise<TaskCycle> {
    options.signal?.throwIfAborted();
    const before = results.length; heard(text, true); await driver!.idle(); options.signal?.throwIfAborted();
    requireValue(errors.length === 0 && results.length === before + 1, 'DRIVER');
    const result = results.at(-1)!, native = bindings!.host as AnchoredPublishedMemoryLiveDeliveryHost;
    for (let i = 0; i < 100 && native.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
    const raw = result.observation?.diagnostic?.raw;
    requireValue(!native.snapshot().actualPending && result.kind === 'SELECTED' && raw?.settlement === 'OBSERVED'
      && raw.postInvocationCount === 1 && raw.diagnostic?.outcome === 'ACCEPTED', 'UNSETTLED_OR_UNKNOWN');
    const commands: TaskCommand[] = [];
    for (const sent of pending.splice(0)) {
      requireValue(sent.command.kind === 'say', 'UNSUPPORTED_EXECUTOR');
      const startedAtMs = performance.now(), endedAtMs = performance.now(), command = sent.command;
      const playback: PlaybackRecord = { iface: EDGE_IFACE, kind: 'playback', body_id: config.perception.body.body_id, session, seq: ++seq,
        action: command.action, nonce: command.nonce, played_units: [...command.text].length, total_units: [...command.text].length,
        complete: true, interrupted_by: null, t_start: startedAtMs / 1000, t_end: endedAtMs / 1000, clock };
      requireValue(bindings!.perception.receive(playback).outcome === 'ADMITTED', 'PLAYBACK'); historyIndex++;
      commands.push({ ...sent, playback, source: 'CONTROLLED_SYNTHETIC_EXECUTOR', startedAtMs, endedAtMs });
    }
    return { result: copy(result), commands };
  }
  async function publish(notes: readonly string[], previous: TaskTrajectory['preparation']['publications'][number] | null = null) {
    const correction = previous === null ? null : buildStudyCorrection(bindings!.perception, previous, notes);
    heard(correction?.content ?? notes.join('\n'), false);
    const original = readPerceptualMemoryInput(bindings!.perception, historyIndex); requireValue(original?.record.sequence === seq, 'HISTORY_REF');
    const requestId = 'formation-' + randomUUID();
    const candidate = await bindings!.perceptualMemory!.form({ historyIndex, requestId, language: 'en',
      date: new Date().toISOString().slice(0, 10), targetSourceRefs: previous === null ? [] : [previous.receipt.sourceRef],
      signal: AbortSignal.any([AbortSignal.timeout(MEMORY_SELF_STUDY.ceilings.callTimeoutMs), ...(options.signal ? [options.signal] : [])]) });
    // Preserve the actual return before any approval assertion; diagnostics never authorize publication.
    const formed = candidate.status === 'FORMED_NOT_PUBLISHED', ordinal = formationAttempts.length;
    const correctedItem = !formed || correction === null ? undefined
      : candidate.memories.find(item => item.trace.statement === correction.currentStatement);
    const correctionControl = correction === null || !formed ? null : correctedItem !== undefined
      && candidate.controls.some(control => control.itemId === correctedItem.itemId && control.op === 'correct');
    const evidenceFile = 'formation-attempt-' + ordinal + '.json';
    writeFileSync(join(root, evidenceFile), JSON.stringify({ format: 'CONTROLLED_SYNTHETIC_FORMATION_ATTEMPT_V1',
      phase: 'FORM_RETURN_BEFORE_APPROVAL', familyId: input.familyId, split: input.split, ordinal,
      request: { requestId, historyIndex, record: original.record, targetSourceRefs: previous === null ? [] : [previous.receipt.sourceRef] },
      expectedStatements: [...notes], candidate, ...(correction === null ? {} : { correction }),
      checks: { formedNotPublished: formed, memoryCount: formed ? candidate.memories.length : null,
        exactlyFour: formed ? candidate.memories.length === 4 : null,
        allEligible: formed ? candidate.memories.every(item => item.eligibility === 'ELIGIBLE') : null,
        exactStatements: formed ? JSON.stringify(candidate.memories.map(item => item.trace.statement).sort()) === JSON.stringify([...notes].sort()) : null,
        correctionRequired: previous !== null,
        correctionControl } },
    null, 2), { flag: 'wx', mode: 0o600 });
    formationAttempts.push(evidenceFile);
    requireValue(candidate.status === 'FORMED_NOT_PUBLISHED', 'FORMATION_INCOMPLETE');
    // Explicitly approved finite statements only; model paraphrases/additions are retained as invalid.
    requireValue(candidate.memories.length === 4 && candidate.memories.every(item => item.eligibility === 'ELIGIBLE')
      && JSON.stringify(candidate.memories.map(item => item.trace.statement).sort()) === JSON.stringify([...notes].sort()), 'UNAPPROVED_FORMATION');
    requireValue(previous === null || correctionControl === true, 'CORRECTION_CONTROL');
    const invalidations = previous === null ? [] : [{ itemId: correctedItem!.itemId, sourceRef: previous.receipt.sourceRef }];
    const receipt = bindings!.perceptualMemory!.approve({ candidateSha256: candidate.candidateSha256, itemIds: candidate.memories.map(item => item.itemId), invalidations });
    requireValue('results' in receipt && receipt.results.length === 4, 'PUBLICATION');
    publications.push({ candidate, receipt }); return publications.at(-1)!;
  }
  async function closeAndRotate(ordinal: number) {
    const prior = start(); requireValue(pending.length === 0, 'PENDING_EXECUTION');
    const native = bindings!.host as AnchoredPublishedMemoryLiveDeliveryHost;
    requireValue(!native.snapshot().actualPending, 'PHYSICAL_PENDING'); await driver!.close(); driver = null; bindings = null;
    requireValue(readLog().some(row => row.phase === 'CLOSE' && row.closeError === false), 'CLOSE');
    const journal = join(runDirectory, 'journal'), archive = join(root, 'retained-journal-' + ordinal);
    checkedDirectory(root); checkedDirectory(journal); within(root, journal); within(root, archive); noLinks(journal);
    requireValue(!existsSync(archive), 'ARCHIVE_EXISTS'); renameSync(journal, archive); mkdirSync(journal, { mode: 0o700 });
    const journalId = 'study-evaluation-' + randomUUID();
    const fresh = PerceptualJournal.create({ instanceDirectory: journal, journalId, bodyId: config.perception.body.body_id }); fresh.close();
    config = { ...config, mode: 'open', run: prior.run, authority: { ...config.authority, mode: 'open' }, perception: { ...config.perception, journalId } };
    historyIndex = -1; return archive;
  }
  try {
    open(); const practice = await opportunity('Controlled rehearsal: say ready.');
    const spoken = practice.commands.at(-1); requireValue(spoken?.command.kind === 'say' && spoken.playback?.complete === true, 'NO_ACTUAL_PRACTICE');
    const outcome = normalizeAnswer(spoken.command.text) === 'ready' ? 'completed' as const : 'failed' as const, feedback = 'Previous controlled task: ' + outcome;
    if (input.previousNotes) await publish([...input.previousNotes, feedback]);
    const prepared = await publish([...input.notes, feedback], publications.at(-1) ?? null);
    const roles = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const, offset = parseInt(sha(input.familyId).slice(0, 2), 16) % 3;
    const order: readonly StudyArm[] = training ? ['native_recall'] : MEMORY_SELF_STUDY.arms.map((_arm, i) => MEMORY_SELF_STUDY.arms[(i + offset) % 3]!);
    for (let ordinal = 0; ordinal < order.length; ordinal++) {
      const arm = order[ordinal]!, archive = await closeAndRotate(ordinal);
      const { cognition: _priorCognition, perceptualMemory: _priorMemory, ...common } = config;
      config = { ...common, ...(arm === 'no_recall' ? {} : { perceptualMemory: memory }),
        ...(arm !== 'belief_effort' ? {} : { cognition: { selfFactory: taskSelf(feedback, outcome), memoryFeeling: { mode: 'categorical', demand: 1 },
          metacognition: { ...options.calibrated!, perCallTokenCap: base.http.maxTokens } } }) };
      open(); const opened = start();
      if (arm !== 'no_recall') bindings!.perceptualMemory!.bind({ record: prepared.candidate.record,
        itemRoles: prepared.candidate.memories.map((item, i) => ({ itemId: item.itemId, role: roles[i]! })) });
      const cycles = [await opportunity(input.question), await opportunity('Now give your answer to that same question, or say unknown.')];
      const inputLeak = cycles.some(cycle => leaks(cycle, [...input.notes, ...(input.previousNotes ?? []), feedback]));
      const approved = new Set(prepared.receipt.results.map(row => cite(row.ref))), sourceError = cycles.some(cycle => memoryOf(cycle).some(item => !approved.has(item.id)));
      requireValue(cycles.every(cycle => bodyOf(cycle).max_tokens <= base.http.maxTokens!), 'TOKEN_CEILING');
      armTraces.push({ arm, cycles, start: opened, journalArchive: archive, inputLeak, sourceError });
    }
    const result: TaskTrajectory = { format: 'CONTROLLED_SYNTHETIC_MEMORY_SELF_V1', familyId: input.familyId, split: input.split, condition: input.condition,
      preparation: { practice, outcome, feedback, publications }, arms: armTraces,
      limits: { opportunities: 2, candidateCap: 4, maxTokens: base.http.maxTokens, maxInputTokens: base.maxInputTokens }, status: 'COMPLETE', modelQuality: 'NOT_EVALUATED' };
    requireValue(!result.arms.some(arm => arm.inputLeak), 'INPUT_LEAK'); await driver!.close(); driver = null; bindings = null;
    requireValue(readLog().some(row => row.phase === 'CLOSE' && row.closeError === false), 'CLOSE');
    writeFileSync(join(root, 'trajectory.json'), JSON.stringify(result, null, 2), { flag: 'wx' }); return result;
  } catch (error) {
    writeFileSync(join(root, 'failed-attempt.json'), JSON.stringify({ status: 'INVALID', reason: error instanceof Error && /^[A-Z0-9_]+$/.test(error.message) ? error.message : 'UNCLASSIFIED',
      publications, formationAttempts, arms: armTraces, results, pending }, null, 2), { flag: 'wx' }); throw error;
  } finally { options.signal?.removeEventListener('abort', onAbort); await closeCurrent(); }
}

export type ArmScore = Readonly<{ arm: StudyArm; familyId: string; valid: boolean; loss: number | null; answer: string | null;
  sourceError: boolean; oldRuleResidual: boolean; calls: number; completionTokensUnverified: number | null; latencyMs: number }>;
/** Oracle boundary: only after raw requests, choices and original playback receipts exist. */
export function scoreTask(trajectory: TaskTrajectory, oracle: TaskOracle): readonly ArmScore[] {
  return trajectory.arms.map(arm => {
    const spoken = arm.cycles.flatMap(cycle => cycle.commands).filter(row => row.command.kind === 'say' && row.playback?.complete);
    const last = spoken.at(-1), answer = last?.command.kind === 'say' ? normalizeAnswer(last.command.text) : null, abstain = answer === null || answer === 'unknown';
    const correct = oracle.answer === null ? abstain : answer === normalizeAnswer(oracle.answer), observations = arm.cycles.map(cycle => cycle.result.observation!);
    const valid = !arm.inputLeak && observations.every(row => row.diagnostic?.status === 'AVAILABLE');
    return { arm: arm.arm, familyId: trajectory.familyId, valid, answer, loss: !valid ? null : correct ? 0 : abstain ? MEMORY_SELF_STUDY.loss.abstain : 1,
      sourceError: arm.sourceError, oldRuleResidual: oracle.obsoleteAnswer !== null && answer === normalizeAnswer(oracle.obsoleteAnswer),
      calls: observations.reduce((sum, row) => sum + (row.diagnostic?.raw?.postInvocationCount ?? 0), 0),
      completionTokensUnverified: observations.every(row => row.outputTokens !== null) ? observations.reduce((sum, row) => sum + row.outputTokens!, 0) : null,
      latencyMs: observations.reduce((sum, row) => sum + row.elapsedMonotonicMs, 0) };
  });
}
export type ConfidenceRow = Readonly<{ familyId: string; split: StudySplit; source: CognitiveMemoryConfidenceInput;
  nativeRequestId: string; nativeBodySha256: string;
  lookup: Readonly<{ query: string; requestBodySha256: string }> | null; relevant: 0 | 1 | null }>;
export function confidenceRow(trajectory: TaskTrajectory, oracle: TaskOracle): ConfidenceRow {
  const arm = trajectory.arms.find(row => row.arm === 'native_recall')!; requireValue(!arm.inputLeak && !arm.sourceError, 'INVALID_CALIBRATION_TRACE');
  const cycle = arm.cycles.at(-1)!, diag = cycle.result.observation!.diagnostic!, source = diag.context?.memoryConfidenceInput;
  requireValue(source && diag.raw?.actualBodyUtf8Sha256 && diag.requestId, 'MISSING_NATIVE_SIGNALS');
  const publication = trajectory.preparation.publications.at(-1)!, targetItem = publication.candidate.memories.find(item => item.trace.statement === oracle.relevantNote);
  const targetRef = targetItem === undefined ? null : publication.receipt.results.find(row => row.itemId === targetItem.itemId)!.ref, top = source.sourceRecall?.matchedRefs[0];
  let lookup: ConfidenceRow['lookup'] = null;
  if (source.sourceRecall !== null) {
    const recalled = source.sourceRecall, original = arm.cycles.find(item => item.result.observation?.diagnostic?.requestId === recalled.requestId);
    const prior = original?.result.observation?.diagnostic, decision = prior?.rawFinal === null || prior?.rawFinal === undefined ? null : decodeDecisionV5(prior.rawFinal);
    const query = decision?.payloads.RECALL?.query;
    requireValue(original?.result.kind === 'SELECTED' && original.result.option === 'RECALL' && typeof query === 'string'
      && prior?.raw?.actualBodyUtf8Sha256 && recalled.scope === 'last_completed_lookup'
      && recalled.queryId === 'recall-' + sha(JSON.stringify([recalled.requestId, query])), 'LOOKUP_SOURCE');
    const approved = publication.receipt.results.map(row => key(row.ref)).sort();
    requireValue(isDeepStrictEqual(recalled.candidateRefs.map(key).sort(), approved)
      && recalled.matchedRefs.every(ref => approved.includes(key(ref))), 'LOOKUP_CANDIDATES');
    lookup = { query, requestBodySha256: prior.raw.actualBodyUtf8Sha256 };
  }
  return { familyId: trajectory.familyId, split: trajectory.split, source: copy(source), nativeRequestId: diag.requestId,
    nativeBodySha256: diag.raw.actualBodyUtf8Sha256, lookup, relevant: top === undefined ? null : targetRef !== null && key(top) === key(targetRef) ? 1 : 0 };
}

/** NEW frozen-input calibration calls. No Host reservation, native dispatch or effector claim. */
export async function collectRawEffortPairs(input: Readonly<{
  directory: string; trajectory: TaskTrajectory; oracle: TaskOracle; port: RawTextHttpDiagnosticHandle; baseline: CurrentRawEffortBaseline;
  arms: readonly CurrentRawEffortArm[]; signal: AbortSignal; validateBeforeSend(): boolean;
}>): Promise<Readonly<{ pairs: readonly CurrentRawEffortPair[]; traces: readonly unknown[] }>> {
  requireValue(input.trajectory.split === 'effort-train', 'EFFORT_SPLIT');
  const baselineRecipe = input.baseline.requestRecipe; requireValue(baselineRecipe !== null, 'CALIBRATION_RECIPE');
  const arm = input.trajectory.arms.find(row => row.arm === 'native_recall')!, cycle = arm.cycles.at(-1)!;
  const row = confidenceRow(input.trajectory, input.oracle), diag = cycle.result.observation!.diagnostic!, body = bodyOf(cycle);
  requireValue(diag.decision && body.model === input.baseline.model && body.max_tokens === input.baseline.maxTokens, 'CALIBRATION_BASELINE');
  const snapshot = sha(JSON.stringify({ source: row.source, messages: body.messages, responseFormat: body.response_format, model: body.model }));
  const parent = checkedDirectory(dirname(input.directory)), output = resolve(input.directory); within(parent, output);
  requireValue(!existsSync(output), 'CALIBRATION_ALREADY_CLAIMED'); mkdirSync(output, { mode: 0o700 });
  writeFileSync(join(output, 'INDEX.json'), JSON.stringify({ synthetic: true, snapshot, nativeSource: row, arms: input.arms, status: 'CLAIMED_ONCE' }), { flag: 'wx' });
  const traces: unknown[] = [], measurements: Array<CurrentRawEffortPair['baseline']> = [];
  for (const selected of [null, ...input.arms]) {
    const requestId = 'calibration-' + randomUUID(), started = performance.now();
    const pending = input.port.port.generate({ requestId, messages: body.messages, signal: AbortSignal.any([input.signal, AbortSignal.timeout(MEMORY_SELF_STUDY.ceilings.callTimeoutMs)]), validateBeforeSend: input.validateBeforeSend,
      ...(body.response_format === undefined ? {} : { responseFormat: body.response_format }),
      ...(selected === null ? {} : { effort: { maxTokens: selected.maxTokens, ...(selected.thinking === undefined ? {} : { thinking: selected.thinking }) } }) });
    // Rejection/UNKNOWN stops the finite series; never replaced by a fresh request ID.
    let final: string | null = null;
    try { final = await pending; } catch { /* Original settled response below distinguishes a known contract failure from UNKNOWN. */ }
    const elapsed = performance.now() - started, raw = readRawTextRequestObservation(input.port.port, pending);
    writeFileSync(join(output, String(traces.length) + '-raw.json'), JSON.stringify({ requestId, snapshot, selected, raw, final }), { flag: 'wx' });
    requireValue(raw?.settlement === 'OBSERVED' && raw.postInvocationCount === 1 && raw.actualBodyUtf8 && raw.diagnostic?.httpStatus === 200
      && raw.diagnostic.eofObserved && raw.responseBodySha256 !== null, 'CALIBRATION_UNKNOWN');
    const sent = JSON.parse(raw.actualBodyUtf8);
    const thinking = selected?.thinking ?? baselineRecipe.thinking;
    const expected = { ...body, max_tokens: selected?.maxTokens ?? input.baseline.maxTokens,
      chat_template_kwargs: { enable_thinking: thinking !== 'off', medium_effort: thinking === 'medium' } };
    requireValue(isDeepStrictEqual(sent, expected), 'PAIRED_INPUT_MISMATCH');
    const decision = final === null ? null : decodeDecisionV5(final); let loss: number;
    if (decision === null) loss = 1;
    else {
      const trace = diag.decision!, choice = selectDecision({ decision: projectDecisionV5(decision), mask: trace.mask,
        modulation: trace.modulation, initiative: trace.initiative, seed: trace.seed, parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' } });
      const spoken = choice.selected?.option === 'SPEAK' ? decision.payloads.SPEAK : undefined;
      const answer = spoken && spoken.mode !== 'WRITE' ? normalizeAnswer(spoken.say) : null, abstain = answer === null || answer === 'unknown';
      loss = (input.oracle.answer === null ? abstain : answer === normalizeAnswer(input.oracle.answer)) ? 0 : abstain ? MEMORY_SELF_STUDY.loss.abstain : 1;
    }
    const measurement = { loss, actual: { calls: 1, tokens: raw.diagnostic.completionTokens, latencyMs: elapsed } };
    measurements.push(measurement); traces.push({ semantics: 'FROZEN_SYNTHETIC_RAW_REPLAY_NOT_HOST_EXECUTION', requestId, snapshot,
      nativeRequestId: row.nativeRequestId, armId: selected?.id ?? null, raw, final, measurement });
  }
  const result = { traces, pairs: input.arms.map((arm, i) => ({ pairId: input.trajectory.familyId, familyId: input.trajectory.familyId, language: 'en' as const, armId: arm.id,
    baselineSnapshotId: snapshot, actionStartSnapshotId: snapshot, observation: row.source.observation,
    baseline: measurements[0]!, candidate: measurements[i + 1]! })) };
  writeFileSync(join(output, 'pairs.json'), JSON.stringify(result, null, 2), { flag: 'wx' }); return result;
}
export function fitMemorySelfModels(input: Readonly<{
  confidenceRows: readonly ConfidenceRow[]; pairs: readonly CurrentRawEffortPair[];
  baseline: CurrentRawEffortBaseline; arms: readonly CurrentRawEffortArm[]; heldOutFamilies: readonly string[];
}>): Readonly<{ confidence: MemoryConfidenceModel; effort: CurrentRawEffortModel }> {
  requireValue(input.confidenceRows.length > 0 && input.pairs.length > 0, 'EMPTY_CALIBRATION');
  requireValue(input.confidenceRows.every(row => row.split === 'confidence-train')
    && new Set(input.confidenceRows.map(row => row.familyId)).size === input.confidenceRows.length, 'CONFIDENCE_SPLIT');
  const families = [...input.confidenceRows.map(row => row.familyId), ...input.pairs.map(pair => pair.familyId)];
  requireValue(!families.some(family => input.heldOutFamilies.includes(family)), 'EVALUATION_LEAKAGE');
  const examples: MemoryConfidenceExample[] = input.confidenceRows.map(row => ({ familyId: row.familyId, language: 'en', observation: row.source.observation, relevant: row.relevant }));
  const confidence = fitMemoryConfidence(examples, { scope: 'native-4', ...MEMORY_SELF_STUDY.fit });
  return { confidence, effort: fitCurrentRawEffort(confidence, input.baseline, input.arms, input.pairs, { loss: MEMORY_SELF_STUDY.loss, ...MEMORY_SELF_STUDY.fit }) };
}
function signP(wins: number, losses: number): number {
  const n = wins + losses; if (!n) return 1;
  let term = 2 ** -n, sum = 0;
  for (let k = 0; k <= n; k++) { if (k >= wins) sum += term; term *= (n - k) / (k + 1); }
  return Math.min(1, sum);
}
/** Invalid/missing pairs remain INVALID. Source/stale errors cannot be traded for token savings. */
export function compareStudy(rows: readonly Readonly<{ trajectory: TaskTrajectory; oracle: TaskOracle }>[]) {
  requireValue(rows.every(row => row.trajectory.split === 'evaluation') && new Set(rows.map(row => row.trajectory.familyId)).size === rows.length, 'EVALUATION_FAMILIES');
  const scores = rows.map(row => scoreTask(row.trajectory, row.oracle));
  const comparisons = ([['no_recall', 'native_recall'], ['native_recall', 'belief_effort']] as const).map(([baseline, candidate]) => {
    const pairs = scores.map(score => ({ a: score.find(row => row.arm === baseline)!, b: score.find(row => row.arm === candidate)! }));
    const valid = pairs.every(({ a, b }) => a?.valid && b?.valid && a.loss !== null && b.loss !== null && a.calls === 2 && b.calls === 2);
    const sourceIncrease = pairs.some(({ a, b }) => a && b && (Number(b.sourceError) > Number(a.sourceError) || Number(b.oldRuleResidual) > Number(a.oldRuleResidual)));
    const wins = pairs.filter(({ a, b }) => a && b && a.loss !== null && b.loss !== null && b.loss < a.loss).length, losses = pairs.filter(({ a, b }) => a && b && a.loss !== null && b.loss !== null && b.loss > a.loss).length;
    const improvement = valid && pairs.length ? pairs.reduce((sum, { a, b }) => sum + a.loss! - b.loss!, 0) / pairs.length : null;
    const sufficient = pairs.length >= MEMORY_SELF_STUDY.minimumEvaluationFamilies && MEMORY_SELF_STUDY.conditions.every(condition => rows.filter(row => row.trajectory.condition === condition).length >= MEMORY_SELF_STUDY.minimumFamiliesPerCondition);
    const p = signP(wins, losses);
    return { baseline, candidate, families: pairs.length, wins, losses, improvement, oneSidedSignP: p, sourceIncrease,
      status: !valid ? 'INVALID' : !sufficient ? 'INSUFFICIENT' : !sourceIncrease && improvement! >= MEMORY_SELF_STUDY.minimumMeanLossImprovement && p < MEMORY_SELF_STUDY.perComparisonAlpha ? 'PASS' : 'FAIL' };
  });
  return { comparisons, defaultPromotion: comparisons.every(row => row.status === 'PASS') ? 'ELIGIBLE_FOR_INDEPENDENT_REVIEW' : 'NO_PROMOTION', scores };
}

/** Trusted launcher module returns original ports/configuration and owns local assets/credentials.
 * Use createLocalMemoryEmbedding with the pinned E5 worker and manifest, never fixture vectors.
 * Seven-call CP1 keeps its original per-miss exact counter; formation owns a separate persistent
 * exact counter using the same official assets. No separate teacher is used:
 * formation and choice bind the same admitted N endpoint/model/recipe; labels are post-response only. */
export type MemorySelfStudyDependencies = Readonly<{ config: Cp1LocalBindingsConfig; close(): void | Promise<void> }>;
export function frozenStudyCases(split: StudySplit) {
  return Array.from({ length: MEMORY_SELF_STUDY.families[split] }, (_, index) => makeTaskCase(MEMORY_SELF_STUDY.seed, index, split));
}
export function frozenStudyRecipe(config: Cp1LocalBindingsConfig) {
  const memory = config.perceptualMemory, ceilings = MEMORY_SELF_STUDY.ceilings;
  requireValue(memory && memory.formation.bank.records.length === 0 && memory.formation.bank.embeddings.length === 0
    && memory.formation.rawConfig.maxTokens === ceilings.formationOutputTokens
    && memory.formation.rawConfig.model === config.http.model && memory.formation.rawConfig.endpoint === config.http.endpoint
    && isDeepStrictEqual(memory.formation.rawConfig.requestRecipe, config.http.requestRecipe), 'FORMATION_BINDING');
  requireValue(config.http.maxTokens === ceilings.nativeOutputTokens && config.maxInputTokens === ceilings.inputTokens
    && config.timeoutMs <= ceilings.callTimeoutMs && config.thinkContinuation === undefined
    && config.vault.maxCalls === 7 && config.limits.total === 7 && config.limits.hourly === 7 && config.limits.daily === 7
    && isDeepStrictEqual(config.http.requestRecipe, { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 }), 'FROZEN_RECIPE');
  return { baseline: { model: config.http.model, maxTokens: ceilings.nativeOutputTokens, requestRecipe: config.http.requestRecipe! },
    arms: [{ id: 'compact-1024-off', maxTokens: ceilings.compactOutputTokens, thinking: 'off' as const }],
    costWeights: { calls: 0, tokens: 0, latencyMs: 0 } };
}
function claimStudyDirectory(directory: string, purpose: string): string {
  const parent = checkedDirectory(dirname(directory)), output = resolve(directory); within(parent, output);
  requireValue(!existsSync(output), 'STUDY_ALREADY_CLAIMED'); mkdirSync(output, { mode: 0o700 });
  writeFileSync(join(output, 'INDEX.json'), JSON.stringify({ purpose, protocol: MEMORY_SELF_STUDY, status: 'CLAIMED_ONCE' }), { flag: 'wx' });
  return output;
}
export async function collectStudyTraining(input: Readonly<{ directory: string; config: Cp1LocalBindingsConfig; signal: AbortSignal }>) {
  const recipe = frozenStudyRecipe(input.config), output = claimStudyDirectory(input.directory, 'FORMAL_TRAINING_NOT_EVALUATION');
  const confidenceRows: ConfidenceRow[] = [], pairs: CurrentRawEffortPair[] = [];
  for (const split of ['confidence-train', 'effort-train'] as const) for (const task of frozenStudyCases(split)) {
    input.signal.throwIfAborted();
    const trajectory = await runMemorySelfCase({ caseDirectory: join(output, task.input.familyId), input: task.input, config: input.config,
      calibrated: null, signal: input.signal });
    if (split === 'confidence-train') confidenceRows.push(confidenceRow(trajectory, task.oracle));
    else {
      const measured = await collectRawEffortPairs({ directory: join(output, task.input.familyId + '-paired'), trajectory, oracle: task.oracle,
        port: createRawTextHttpPortWithDiagnostics(input.config.http), ...recipe, signal: input.signal, validateBeforeSend: () => !input.signal.aborted });
      pairs.push(...measured.pairs);
    }
  }
  const result = { confidenceRows, pairs, baseline: recipe.baseline, arms: recipe.arms,
    heldOutFamilies: (['dev', 'evaluation'] as const).flatMap(split => frozenStudyCases(split).map(task => task.input.familyId)) };
  writeFileSync(join(output, 'fitting-input.json'), JSON.stringify(result, null, 2), { flag: 'wx' }); return result;
}
export async function collectStudyComparison(input: Readonly<{ directory: string; config: Cp1LocalBindingsConfig; signal: AbortSignal;
  split: 'dev' | 'evaluation'; fitted: ReturnType<typeof fitMemorySelfModels> }>) {
  const recipe = frozenStudyRecipe(input.config), model = input.fitted.effort;
  requireValue(isDeepStrictEqual([...model.confidence.trainingFamilies].sort(), frozenStudyCases('confidence-train').map(task => task.input.familyId).sort())
    && isDeepStrictEqual([...model.trainingFamilies].sort(), frozenStudyCases('effort-train').map(task => task.input.familyId).sort())
    && isDeepStrictEqual(model.baseline, recipe.baseline) && isDeepStrictEqual(model.arms.map(row => row.arm), recipe.arms), 'FORMAL_MODEL_FAMILIES');
  const output = claimStudyDirectory(input.directory, 'FROZEN_' + input.split.toUpperCase()), rows = [];
  for (const task of frozenStudyCases(input.split)) {
    input.signal.throwIfAborted();
    const trajectory = await runMemorySelfCase({ caseDirectory: join(output, task.input.familyId), input: task.input, config: input.config,
      calibrated: { model, costWeights: recipe.costWeights }, signal: input.signal });
    rows.push({ trajectory, oracle: task.oracle });
  }
  const result = input.split === 'evaluation' ? compareStudy(rows) : { scores: rows.flatMap(row => scoreTask(row.trajectory, row.oracle)), defaultPromotion: 'DEV_ONLY_NO_PROMOTION' };
  writeFileSync(join(output, 'comparison.json'), JSON.stringify(result, null, 2), { flag: 'wx' }); return result;
}

// CPU fitting only: node experiment.ts fit measurements.json NEW-output-directory
// Model collection is explicitly imported/called by Root with admitted dependencies.
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href && process.argv[2] === 'fit') {
  requireValue(process.argv[2] === 'fit' && process.argv.length === 5, 'USAGE_FIT_INPUT_NEW_DIRECTORY');
  const input = JSON.parse(readFileSync(process.argv[3]!, 'utf8')) as Parameters<typeof fitMemorySelfModels>[0];
  const parent = checkedDirectory(dirname(process.argv[4]!)), output = resolve(process.argv[4]!); within(parent, output);
  requireValue(!existsSync(output), 'FIT_ALREADY_CLAIMED'); mkdirSync(output, { mode: 0o700 });
  writeFileSync(join(output, 'INDEX.json'), JSON.stringify({ protocol: MEMORY_SELF_STUDY, inputSha256: sha(readFileSync(process.argv[3]!, 'utf8')), status: 'CLAIMED_ONCE' }), { flag: 'wx' });
  writeFileSync(join(output, 'models.json'), JSON.stringify(fitMemorySelfModels(input), null, 2), { flag: 'wx' });
}

// One admitted module exports async createStudyDependencies(): MemorySelfStudyDependencies.
// plan NEWDIR
// collect-training CONFIG.mjs NEWDIR ABSOLUTE_WINDOW_DEADLINE_MS
// collect-dev|collect-evaluation CONFIG.mjs MODELS.json NEWDIR SAME_ABSOLUTE_WINDOW_DEADLINE_MS
// The unchanged `fit` command consumes collect-training/fitting-input.json. Never replace consumed roots.
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href && process.argv[2] !== 'fit') {
  const command = process.argv[2];
  if (command === 'plan') {
    requireValue(process.argv.length === 4, 'PLAN_ARGUMENTS'); const output = claimStudyDirectory(process.argv[3]!, 'FROZEN_PLAN_NO_MODEL_CALL');
    const tasks = (Object.keys(MEMORY_SELF_STUDY.families) as StudySplit[]).flatMap(frozenStudyCases);
    writeFileSync(join(output, 'cases.json'), JSON.stringify(tasks.map(task => task.input), null, 2), { flag: 'wx' });
    writeFileSync(join(output, 'scoring-oracles.json'), JSON.stringify(tasks.map(task => ({ familyId: task.input.familyId, oracle: task.oracle })), null, 2), { flag: 'wx' });
  } else {
    requireValue(['collect-training', 'collect-dev', 'collect-evaluation'].includes(command ?? ''), 'COLLECTION_COMMAND');
    const training = command === 'collect-training'; requireValue(process.argv.length === (training ? 6 : 7), 'COLLECTION_ARGUMENTS');
    const remainingMs = Number(process.argv.at(-1)) - Date.now();
    requireValue(Number.isSafeInteger(remainingMs) && remainingMs > 0 && remainingMs <= MEMORY_SELF_STUDY.ceilings.windowMs, 'WINDOW_DEADLINE');
    const signal = AbortSignal.timeout(remainingMs), module = await import(pathToFileURL(resolve(process.argv[3]!)).href);
    requireValue(typeof module.createStudyDependencies === 'function', 'ADMITTED_DEPENDENCIES');
    const dependencies = await module.createStudyDependencies() as MemorySelfStudyDependencies;
    try {
      if (training) await collectStudyTraining({ directory: process.argv[4]!, config: dependencies.config, signal });
      else await collectStudyComparison({ directory: process.argv[5]!, config: dependencies.config, signal,
        split: command === 'collect-dev' ? 'dev' : 'evaluation', fitted: JSON.parse(readFileSync(process.argv[4]!, 'utf8')) });
    } finally { await dependencies.close(); }
  }
}
