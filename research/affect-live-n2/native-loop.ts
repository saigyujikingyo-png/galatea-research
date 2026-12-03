/** Finite, controlled-synthetic native Host collection. This is not a model, device
 * simulator service, scheduler, tokenizer or training launcher. Each arm opens a new
 * original Vault/authority/perception instance and sees only its own actual sends.
 * All times in the input are absolute Core monotonic milliseconds. Synthetic edge
 * seconds use the same origin, established by the original probe/echo exchange. */
import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../../src/anchored-codec.ts';
import { AnchoredVault } from '../../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../../src/anchored-published-memory-live-choice-host.ts';
import { recordNativeAffectFact } from '../../src/affect-event-input.ts';
import { AFFECT_FEATURE_IFACE, denseEventForN2, nativeEventForN2 } from '../../src/affect-feature-input.ts';
import type { AffectFeatureGroup, AffectFeatureRecord } from '../../src/affect-feature-input.ts';
import { loadLiveNetwork } from '../../src/affect-live-network.ts';
import type { LiveNetworkWeights } from '../../src/affect-live-network.ts';
import { loadLiveNetworkN2 } from '../../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Weights } from '../../src/affect-live-network-n2.ts';
import { createChatHttpService } from '../../src/chat-http-service.ts';
import { FIXED_DECISION_POLICY } from '../../src/cognitive-decision-policy.ts';
import type { DecisionModulation } from '../../src/cognitive-decision-policy.ts';
import type { CognitiveCycleConfig } from '../../src/cognitive-cycle-runtime.ts';
import { copyDecisionV5 } from '../../src/cognitive-effector-decision.ts';
import type { DecisionV5 } from '../../src/cognitive-effector-decision.ts';
import { decodeEdgeRecord, EDGE_IFACE } from '../../src/edge-percept-contract.ts';
import type { HeardRecord, PlaybackRecord, RecordRef, SayCommand, TurnObservation } from '../../src/edge-percept-contract.ts';
import type { CognitiveCycleResult } from '../../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../../src/passive-time.ts';
import type { AffectFeatureJournalEntry } from '../../src/percept-history.ts';
import { createPerceptualCycle, readNativePerceptualAffectSession } from '../../src/perceptual-cycle.ts';
import type { PerceptualTaskFeedbackResult } from '../../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../../src/perceptual-journal.ts';
import { captureTaskFeedback, projectTaskFeedback, TASK_FEEDBACK_PROFILE } from '../../src/task-feedback-input.ts';
import type { TaskFeedbackInput, TaskFeedbackRecord, TaskFeedbackProjection } from '../../src/task-feedback-input.ts';
import { createRawTextHttpPort } from '../../src/raw-text-http.ts';
import { closedRecord } from '../../src/sensory-validation.ts';
import { createSubjectSelfModelCore } from '../../src/subject-self-model-core.ts';
import { buildNativeN1Scene, labelNativeHorizons } from '../affect-live-n1/native-labels.ts';
import type { NativeN1SceneInput } from '../affect-live-n1/native-labels.ts';

export type NativeLoopOutcome = Readonly<{
  dispatch: 'handed_over' | 'not_sent' | 'unknown';
  playbackStartAfterMs: number | null; terminalAfterMs: number | null;
  terminal: 'complete' | 'speech_to_her' | 'fault' | 'cancelled' | null;
}>;
type At = Readonly<{ id: string; atMs: number }>;
export type NativeLoopStep = At & (
  Readonly<{ kind: 'heard'; sampleStartMs: number; sampleEndMs: number; text: string;
    turn?: TurnObservation; addressed?: 'to_her' | 'other' | 'unknown' }>
  | Readonly<{ kind: 'features'; sampleStartMs: number; sampleEndMs: number; sourceHeardId: string | null;
    groups: Readonly<Partial<Record<'B12' | 'D6', AffectFeatureGroup>>> }>
  | Readonly<{ kind: 'decide'; decision: DecisionV5; outcome: NativeLoopOutcome }>
  | Readonly<{ kind: 'task_feedback'; feedback: TaskFeedbackInput }>
);
export type NativeLoopScenario = Readonly<{ format: 'affect-native-loop/1'; sceneId: string; familyId: string;
  split: 'train' | 'dev' | 'test'; startMs: number; endMs: number; schedule: readonly NativeLoopStep[] }>;
export type NativeLoopArm = Readonly<{ mode: 'neutral' }>
  | Readonly<{ mode: 'n1'; weights: LiveNetworkWeights }>
  | Readonly<{ mode: 'n2'; weights: LiveNetworkN2Weights }>;
/** Optional task-world research seam. It does not implement another Host or labeler.
 * Rows returned before a decision are already observed facts, never future labels. */
export type NativeLoopResearch = Readonly<{
  beforeDecision(step: Readonly<{ id: string; atMs: number }>): Promise<readonly NativeLoopStep[]>;
  afterDecision(point: Readonly<{ id: string; atMs: number; eventCut: number;
    result: CognitiveCycleResult; commands: NativeN1SceneInput['commands']; attempts: NativeN1SceneInput['attempts'] }>): Promise<void | readonly NativeLoopStep[]>;
  /** Default retains the original ignored callback result. Opt-in admits only now-arriving rows. */
  afterDecisionSteps?: 'observed-steps-v1';
  beforeFinish(): Promise<readonly NativeLoopStep[]>;
  decision?: CognitiveCycleConfig['decision'];
  actionValue?: CognitiveCycleConfig['actionValue'];
  /** Preserve original producer IDs in the research numeric projection; no identity synthesis. */
  measurementProfile?: 'source-sample-v1';
  taskFeedbackProfile?: typeof TASK_FEEDBACK_PROFILE;
}>;
const BODY = 'controlled-affect-body', SESSION = 'controlled-affect-session', CLOCK = 'controlled-affect-clock';
const JOURNAL = 'controlled-affect-journal';
const neutral: DecisionModulation = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5,
  restBias: .5, verbosity: .5, riskAversion: .5 });
const parameters = Object.freeze({ ...FIXED_DECISION_POLICY, temperatureBase: .7, temperatureSlope: 0, selection: 'top' as const });
const sha = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
const copy = <T>(value: T): T => structuredClone(value);
function need(condition: unknown, code: string): asserts condition { if (!condition) throw new Error('NATIVE_LOOP_' + code); }
function time(value: unknown): asserts value is number { need(typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1e12, 'TIME'); }
function id(value: unknown): asserts value is string { need(typeof value === 'string' && /^[A-Za-z0-9_.-]{1,100}$/.test(value), 'ID'); }
function ref(seq: number): RecordRef { return { body_id: BODY, session: SESSION, seq }; }
function heard(step: Extract<NativeLoopStep, { kind: 'heard' }>, seq: number): HeardRecord {
  const addressed = step.addressed ?? 'to_her', words = addressed === 'to_her';
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', ...ref(seq), artifact: { asr: 'controlled-synthetic' },
    label_ns: 'controlled-synthetic', calib: {}, t_start: step.sampleStartMs / 1000, t_end: step.sampleEndMs / 1000,
    clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: words ? step.text : null, confidence: words ? 1 : null, alternatives: [], lang: 'en', affect_other: null,
    events: [], track_id: null, speaker_hyp: null, addressed: { value: addressed, confidence: 1 },
    retain: words ? 'text' : 'event_only', self_output: false, raw_ref: null, ...(step.turn === undefined ? {} : { turn: step.turn }) };
}
function features(step: Extract<NativeLoopStep, { kind: 'features' }>, seq: number, sourceRef: RecordRef | null): AffectFeatureRecord {
  return { iface: AFFECT_FEATURE_IFACE, kind: 'affect_features', ...ref(seq), t_start: step.sampleStartMs / 1000,
    t_end: step.sampleEndMs / 1000, clock: CLOCK, sourceRef, groups: step.groups };
}
/** Validate the complete frozen script before opening any native instance. It cannot
 * prescribe labels, action identities, future feedback for a quiet choice, or WRITE/READ. */
export function captureNativeLoopScenario(value: unknown): NativeLoopScenario {
  const r = closedRecord(value, ['format', 'sceneId', 'familyId', 'split', 'startMs', 'endMs', 'schedule']);
  need(r.format === 'affect-native-loop/1', 'FORMAT'); id(r.sceneId); id(r.familyId);
  need(['train', 'dev', 'test'].includes(r.split as string), 'SPLIT'); time(r.startMs); time(r.endMs);
  need(r.endMs > r.startMs && Array.isArray(r.schedule) && r.schedule.length > 0, 'SCENE');
  let previous = r.startMs, decisions = 0; const ids = new Set<string>(), heardIds = new Set<string>();
  for (const unknownStep of r.schedule) {
    const k = (unknownStep as { kind?: unknown })?.kind;
    need(['heard', 'features', 'decide', 'task_feedback'].includes(k as string), 'STEP');
    const s = closedRecord(unknownStep, k === 'heard' ? ['kind', 'id', 'atMs', 'sampleStartMs', 'sampleEndMs', 'text']
      : k === 'features' ? ['kind', 'id', 'atMs', 'sampleStartMs', 'sampleEndMs', 'sourceHeardId', 'groups']
      : k === 'task_feedback' ? ['kind', 'id', 'atMs', 'feedback']
      : ['kind', 'id', 'atMs', 'decision', 'outcome'], k === 'heard' ? ['turn', 'addressed'] : []);
    id(s.id); need(!ids.has(s.id), 'DUPLICATE_ID'); ids.add(s.id); time(s.atMs);
    need(s.atMs >= previous && s.atMs <= r.endMs, 'ORDER'); previous = s.atMs;
    if (k === 'decide') {
      decisions++; const decision = copyDecisionV5(s.decision); need(decision !== null, 'DECISION');
      need(decision.payloads.ACT === undefined && decision.payloads.RECALL === undefined, 'SAY_ONLY');
      for (const output of [decision.payloads.SPEAK, decision.payloads.ASK]) need(output === undefined || output.mode === 'SAY', 'SAY_ONLY');
      const o = closedRecord(s.outcome, ['dispatch', 'playbackStartAfterMs', 'terminalAfterMs', 'terminal']);
      need(['handed_over', 'not_sent', 'unknown'].includes(o.dispatch as string), 'OUTCOME');
      if (o.playbackStartAfterMs !== null) time(o.playbackStartAfterMs);
      if (o.terminalAfterMs !== null) time(o.terminalAfterMs);
      need([null, 'complete', 'speech_to_her', 'fault', 'cancelled'].includes(o.terminal as null | string), 'OUTCOME');
      need((o.terminal === null) === (o.terminalAfterMs === null), 'OUTCOME');
      if (o.terminal !== null && o.terminal !== 'cancelled') need(o.playbackStartAfterMs !== null, 'PLAYBACK_START');
      if (o.playbackStartAfterMs !== null && o.terminalAfterMs !== null) need(o.terminalAfterMs >= o.playbackStartAfterMs, 'OUTCOME_ORDER');
      if (o.dispatch === 'not_sent') need(o.playbackStartAfterMs === null && o.terminalAfterMs === null, 'NOT_SENT_FEEDBACK');
    } else if (k === 'task_feedback') {
      captureTaskFeedback(s.feedback);
    } else {
      time(s.sampleStartMs); time(s.sampleEndMs);
      need(s.sampleStartMs <= s.sampleEndMs && s.sampleEndMs <= s.atMs, 'SAMPLE_TIME');
      if (k === 'heard') {
        need(typeof s.text === 'string', 'TEXT'); decodeEdgeRecord(heard(s as unknown as Extract<NativeLoopStep, { kind: 'heard' }>, 2)); heardIds.add(s.id);
      } else {
        const groups = closedRecord(s.groups, [], ['B12', 'D6']); need(Object.keys(groups).length > 0, 'GROUPS');
        need(s.sourceHeardId === null || heardIds.has(s.sourceHeardId as string), 'HEARD_REFERENCE');
        decodeEdgeRecord(features(s as unknown as Extract<NativeLoopStep, { kind: 'features' }>, 3, s.sourceHeardId === null ? null : ref(2)));
      }
    }
  }
  need(decisions >= 1 && decisions <= 32, 'ORIGINAL_CALL_BUDGET');
  return copy(r) as unknown as NativeLoopScenario;
}

type MutableInput = { -readonly [K in keyof NativeN1SceneInput]: NativeN1SceneInput[K] extends readonly (infer T)[] ? T[] : NativeN1SceneInput[K] };
type DenseOrder = { kind: 'dense'; seq: number } | { kind: 'native'; index: number } | { kind: 'task'; index: number };
type Work = { atMs: number; order: number; step: NativeLoopStep; prepared?: true } | {
  atMs: number; order: number; feedback: 'start' | 'terminal'; command: SayCommand; commandRef: string;
  sendMs: number; outcome: NativeLoopOutcome;
} | { atMs: number; order: number; finishResearch: true; prepared?: true };
/** directory must not already exist. Keys are fresh RAM-only synthetic keys; the
 * resulting encrypted vault is retained as evidence, not a reopenable real identity. */
export async function collectNativeLoopScene(value: unknown, options: Readonly<{ directory: string; arm: NativeLoopArm; research?: NativeLoopResearch }>) {
  const scenario = captureNativeLoopScenario(value), arm = options.arm;
  const measurementProfile = options.research?.measurementProfile;
  const taskFeedbackProfile = options.research?.taskFeedbackProfile, afterDecisionSteps = options.research?.afterDecisionSteps;
  need(taskFeedbackProfile === undefined || taskFeedbackProfile === TASK_FEEDBACK_PROFILE, 'TASK_FEEDBACK_PROFILE');
  need(afterDecisionSteps === undefined || afterDecisionSteps === 'observed-steps-v1', 'AFTER_DECISION_STEPS');
  need(taskFeedbackProfile !== undefined || !scenario.schedule.some(s => s.kind === 'task_feedback'), 'TASK_FEEDBACK_PROFILE');
  need(measurementProfile === undefined || measurementProfile === 'source-sample-v1', 'MEASUREMENT_PROFILE');
  if (measurementProfile !== undefined && arm.mode === 'n2') need(arm.weights.measurementProfile === measurementProfile, 'MEASUREMENT_PROFILE');
  if (taskFeedbackProfile !== undefined && arm.mode === 'n2') need(arm.weights.taskFeedbackProfile === taskFeedbackProfile, 'TASK_FEEDBACK_PROFILE');
  need(['neutral', 'n1', 'n2'].includes(arm.mode), 'ARM');
  const root = resolve(options.directory); mkdirSync(root, { mode: 0o700 });
  const output = (name: string, data: unknown) => writeFileSync(join(root, name), JSON.stringify(data, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  output('scenario.json', scenario);
  const processId = 'synthetic-' + process.pid + '-' + randomUUID();
  const processStart = { recordRef: 'start', processId, affectSession: { startMs: scenario.startMs, timeBasis: 'CORE_MONOTONIC_MS' as const } };
  const input: MutableInput = { sceneId: scenario.sceneId, familyId: scenario.familyId,
    source: { kind: 'controlled-synthetic', recordRef: 'scenario' }, start: processStart, endMs: scenario.endMs,
    records: [], commands: [], playbacks: [], attempts: [], receipts: [], coverage: [], insertedQuiet: [] };
  const arrivals: { recordRef: string; atMs: number; wire: unknown; result: unknown }[] = [];
  const decisions: { id: string; atMs: number; result: CognitiveCycleResult }[] = [], posts: string[] = [];
  const denseOrder: DenseOrder[] = [], captureErrors: string[] = [], closeErrors: string[] = [];
  const taskFeedback: { recordRef: string; atMs: number; result: PerceptualTaskFeedbackResult; projection: TaskFeedbackProjection | null }[] = [];
  const cleanups: (() => void)[] = []; let completed = false, seq = 0, now = scenario.startMs;
  let recordedParameters: unknown = parameters, recordedSeed: unknown = 11;
  let active: Extract<NativeLoopStep, { kind: 'decide' }> | null = null;
  const work: Work[] = scenario.schedule.map((step, order) => ({ atMs: step.atMs, order, step }));
  let workOrder = work.length;
  const materialized = [...scenario.schedule];
  if (options.research !== undefined) work.push({ atMs: scenario.endMs, order: workOrder++, finishResearch: true });
  const insertObserved = (rows: readonly NativeLoopStep[], beforeMs: number) => {
    need(Array.isArray(rows) && rows.length <= 10000, 'RESEARCH_ROWS');
    for (const row of rows) need((row.kind === 'heard' || row.kind === 'features'
      || (row.kind === 'task_feedback' && taskFeedbackProfile !== undefined)) && row.atMs >= now && row.atMs <= beforeMs, 'RESEARCH_CAUSAL_ROW');
    const merged = [...materialized, ...rows].sort((a, b) => a.atMs - b.atMs);
    captureNativeLoopScenario({ ...scenario, schedule: merged });
    materialized.push(...rows);
    for (const row of rows) work.push({ atMs: row.atMs, order: workOrder++, step: copy(row) });
  };
  const visibleEvents = () => denseOrder.reduce((n, row) => n + (row.kind !== 'native'
    || input.records[row.index]!.affect.event !== null ? 1 : 0), 0);
  const queuedAfterEnd: Work[] = [];
  const enqueue = (w: Work) => { if (w.atMs <= scenario.endMs) work.push(w); else queuedAfterEnd.push(w); };
  let recovered: ReturnType<PerceptualJournal['recover']> | null = null;
  const perceptionDir = join(root, 'perception'); mkdirSync(perceptionDir, { mode: 0o700 });
  try {
    const monoMs = createManualLiveChoiceClock(now), edgeSeconds = createManualLiveChoiceClock(now / 1000);
    const perception = createPerceptualCycle({ instanceDirectory: perceptionDir, journalId: JOURNAL,
      body: { body_id: BODY, label: 'Controlled synthetic body' }, observationVersion: 'V2',
      clock: edgeSeconds.sample, monotonic: edgeSeconds.sample, affectNetwork: 'n2',
      ...(taskFeedbackProfile === undefined ? {} : { taskFeedback: true as const }),
      affectEventSink(facts) {
        try { for (const fact of facts) {
          const index = input.records.length;
          input.records.push({ recordRef: 'fact-' + index, processId, affect: recordNativeAffectFact(fact) });
          denseOrder.push({ kind: 'native', index });
        } } catch { captureErrors.push('FACT_CAPTURE_FAILED'); }
      },
      send(command) {
        need(active !== null && command.kind === 'say', 'UNEXPECTED_SEND');
        const commandRef = 'command-' + input.commands.length, outcome = active.outcome, sendMs = monoMs.read();
        input.commands.push({ recordRef: commandRef, command: copy(command) });
        input.attempts.push({ recordRef: 'attempt-' + input.attempts.length, commandRef, kind: 'send-entry',
          at: { source: 'core', recordRef: 'send-' + input.attempts.length, processId, tMs: sendMs } });
        if (outcome.playbackStartAfterMs !== null) enqueue({ atMs: sendMs + outcome.playbackStartAfterMs, order: workOrder++,
          feedback: 'start', command, commandRef, sendMs, outcome });
        if (outcome.terminalAfterMs !== null) enqueue({ atMs: sendMs + outcome.terminalAfterMs, order: workOrder++,
          feedback: 'terminal', command, commandRef, sendMs, outcome });
        if (outcome.dispatch === 'unknown') throw new Error('CONTROLLED_UNKNOWN_SEND');
        return outcome.dispatch;
      } });
    cleanups.push(() => perception.close());
    const actualStart = readNativePerceptualAffectSession(perception.port); need(actualStart !== null, 'NATIVE_START');
    input.start = { ...processStart, affectSession: actualStart };
    const receive = (wire: unknown, recordRef: string) => {
      const result = perception.receive(wire); arrivals.push({ recordRef, atMs: now, wire: copy(wire), result }); return result;
    };
    const echo = { iface: EDGE_IFACE, kind: 'link_echo', ...ref(++seq), nonce: perception.probe().nonce, clocks: { [CLOCK]: now / 1000 } };
    need(receive(echo, 'anchor').outcome === 'ADMITTED', 'LINK');
    const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' });
    cleanups.push(() => authority.close());
    const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic-instance',
      storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 32, { clock: { wall: monoMs.read, monotonic: monoMs.read } });
    cleanups.push(() => vault.close());
    const identity = { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
    const scope = vault.store.ensureScope(identity), run = vault.store.beginRun(vault.store.scope(scope.id));
    const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
      { platform: 'linux', clock: monoMs.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
    cleanups.push(() => memory.close());
    const raw = createRawTextHttpPort({ endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions',
      model: 'SCRIPTED_RAW_NOT_A_MODEL', maxRequestBytes: 65536, maxTokens: 1024,
      requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    { fetch: (async (_url, init) => {
      need(active !== null, 'UNSCRIPTED_RAW'); posts.push(String(init?.body));
      return new Response(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: JSON.stringify(active.decision) }, finish_reason: 'stop' }] }),
        { status: 200, headers: { 'content-type': 'application/json' } });
    }) as typeof fetch });
    const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 32, hourly: 32, daily: 32 }, clock: monoMs.read });
    const service = createChatHttpService({ publicOrigin: 'https://synthetic.invalid', sender: { id: 'synthetic-sender', displayName: 'Synthetic' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic' }, clock: { wall: monoMs.read, monotonic: monoMs.read } });
    cleanups.push(() => service.owner.close());
    const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-self', scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
    const affect = arm.mode === 'neutral' ? { mode: 'off' as const } : arm.mode === 'n1'
      ? { mode: 'network' as const, weights: arm.weights } : { mode: 'network-n2' as const, weights: arm.weights };
    const originalCognition: CognitiveCycleConfig = {
      context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536,
        tokenizerId: 'SYNTHETIC_MESSAGE_COUNT_NOT_A_TOKENIZER', countMessages: messages => messages.length },
      self: () => self.context({ kind: 'identity' }), perception: perception.port,
      diagnostics: { version: 'V2', maxBytes: 131072 },
      decision: { parameters, seed: 11, affect, read: () => ({ modulation: neutral, initiative: false }) },
    };
    const cognitiveCycle: CognitiveCycleConfig = { ...originalCognition,
      ...(options.research?.decision === undefined ? {} : { decision: options.research.decision }),
      ...(options.research?.actionValue === undefined ? {} : { actionValue: options.research.actionValue }) };
    if (options.research?.decision !== undefined) {
      recordedParameters = cognitiveCycle.decision?.parameters; recordedSeed = cognitiveCycle.decision?.seed;
    }
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity, service,
      route: { lease: 'synthetic-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
      timeoutMs: 5000, clock: monoMs.read, cognitiveCycle });
    cleanups.push(() => host.close());
    const heardRefs = new Map<string, RecordRef>();
    while (work.length) {
      // This finite array contains only the frozen exogenous script and at most two
      // callbacks per actual send. Same-time exogenous rows retain their array order.
      work.sort((a, b) => a.atMs - b.atMs || a.order - b.order);
      const task = work.shift()!;
      if (options.research !== undefined && !('feedback' in task) && task.prepared !== true
        && ('finishResearch' in task || task.step.kind === 'decide')) {
        const rows = 'finishResearch' in task ? await options.research.beforeFinish()
          : await options.research.beforeDecision({ id: task.step.id, atMs: task.atMs });
        insertObserved(rows, task.atMs);
        work.push({ ...task, order: workOrder++, prepared: true }); continue;
      }
      now = task.atMs; monoMs.advanceTo(now); edgeSeconds.advanceTo(now / 1000);
      if ('finishResearch' in task) continue;
      if ('step' in task) {
        const step = task.step;
        if (step.kind === 'heard') {
          const wire = heard(step, ++seq); heardRefs.set(step.id, ref(seq)); receive(wire, step.id);
        } else if (step.kind === 'features') {
          const source = step.sourceHeardId === null ? null : heardRefs.get(step.sourceHeardId);
          need(source !== undefined, 'HEARD_REFERENCE'); const wire = features(step, ++seq, source);
          if (receive(wire, step.id).outcome === 'ADMITTED') denseOrder.push({ kind: 'dense', seq });
        } else if (step.kind === 'task_feedback') {
          need(perception.observeTaskFeedback !== undefined, 'TASK_FEEDBACK_PROFILE');
          const result = perception.observeTaskFeedback(step.feedback), index = taskFeedback.length;
          const eligible = result.outcome === 'ADMITTED' && result.networkInput === 'ELIGIBLE';
          const projection = eligible ? projectTaskFeedback(result.record) : null;
          need(!eligible || projection !== null, 'TASK_PROJECTION');
          taskFeedback.push({ recordRef: step.id, atMs: now, result, projection });
          if (eligible) denseOrder.push({ kind: 'task', index });
        } else {
          active = step;
          try {
            const eventCut = visibleEvents(), commandStart = input.commands.length, attemptStart = input.attempts.length;
            const selection = host.select({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
            const result = await host.considerCognitive({ requestId: step.id, selection });
            decisions.push({ id: step.id, atMs: now, result });
            const observed = await options.research?.afterDecision({ id: step.id, atMs: now, eventCut, result,
              commands: copy(input.commands.slice(commandStart)), attempts: copy(input.attempts.slice(attemptStart)) });
            if (afterDecisionSteps !== undefined) {
              need(Array.isArray(observed), 'RESEARCH_ROWS'); insertObserved(observed, now);
            }
          } finally { active = null; }
        }
      } else if (task.feedback === 'start') {
        input.playbacks.push({ recordRef: 'playback-' + input.playbacks.length, commandRef: task.commandRef,
          start: { source: 'core', recordRef: 'first-sound-' + input.playbacks.length, processId, tMs: monoMs.read() } });
      } else {
        const { command, outcome } = task, total = Array.from(command.text).length, complete = outcome.terminal === 'complete';
        const started = outcome.playbackStartAfterMs === null ? now : task.sendMs + outcome.playbackStartAfterMs;
        const wire: PlaybackRecord = { iface: EDGE_IFACE, kind: 'playback', ...ref(++seq), action: command.action, nonce: command.nonce,
          played_units: complete ? total : outcome.playbackStartAfterMs === null ? 0 : Math.max(0, total - 1), total_units: total,
          complete, interrupted_by: complete ? null : outcome.terminal === 'cancelled' ? 'stopped' : outcome.terminal as 'speech_to_her' | 'fault',
          t_start: started / 1000, t_end: now / 1000, clock: CLOCK };
        const recordRef = 'receipt-' + seq;
        if (receive(wire, recordRef).outcome === 'ADMITTED') input.receipts.push({ recordRef, receipt: wire, receivedMs: monoMs.read() });
      }
    }
    now = scenario.endMs; monoMs.advanceTo(now); edgeSeconds.advanceTo(now / 1000);
    need(captureErrors.length === 0, 'INCOMPLETE_FACT_CAPTURE');
    // Full coverage is asserted only after the whole controlled source and every
    // due response were consumed. It is not inferred from CLOSE or a planned end.
    input.coverage.push({ recordRef: 'completed-controlled-capture', startMs: scenario.startMs, endMs: now });
    completed = true;
  } finally {
    for (const close of cleanups.reverse()) { try { close(); } catch { closeErrors.push('NATIVE_CLOSE_FAILED'); } }
    output('raw-evidence.json', { schema: 'controlled-native-loop-evidence/1', source: 'CONTROLLED_SYNTHETIC',
      model: 'SCRIPTED_RAW_NOT_A_MODEL', tokenizer: 'SYNTHETIC_MESSAGE_COUNT_NOT_A_TOKENIZER', processId,
      arm: arm.mode, parameters: recordedParameters, seed: recordedSeed, completed, now, captureErrors, closeErrors, input, arrivals, decisions, posts, denseOrder, queuedAfterEnd,
      ...(taskFeedbackProfile === undefined ? {} : { taskFeedback }) });
  }
  need(closeErrors.length === 0, 'NATIVE_CLOSE');
  const journal = PerceptualJournal.open({ instanceDirectory: perceptionDir, journalId: JOURNAL, bodyId: BODY });
  try { recovered = journal.recover(); } finally { journal.close(); }
  output('journal.json', recovered);
  if (options.research !== undefined) output('materialized-scenario.json', { ...scenario,
    schedule: materialized.sort((a, b) => a.atMs - b.atMs) });
  // Commands formed by the original Host but stopped before ports.send are not
  // attempted sends. Preserve the original cycle/dispatch evidence explicitly.
  const sentActions = new Set(input.commands.map(row => row.command.action));
  for (const row of recovered.records) if (row.stream === 'cycles') {
    const cycle = row.value as { requestId: string; commands: readonly SayCommand[] };
    for (const command of cycle.commands) if (!sentActions.has(command.action)) {
      need(command.kind === 'say', 'SAY_ONLY');
      const commandRef = 'journal-command-' + row.sequence + '-' + input.commands.length;
      input.commands.push({ recordRef: commandRef, command }); sentActions.add(command.action);
      const dispatched = recovered.records.find(r => r.stream === 'dispatch'
        && (r.value as { actionId?: string }).actionId === command.action);
      if ((dispatched?.value as { state?: string } | undefined)?.state === 'NOT_SENT') {
        const at = decisions.find(d => d.id === cycle.requestId)?.atMs; need(at !== undefined, 'GUARD_WITNESS');
        input.attempts.push({ recordRef: 'guard-' + dispatched!.sequence, commandRef, kind: 'guard-rejected',
          at: { source: 'core', recordRef: 'journal-' + dispatched!.sequence, processId, tMs: at } });
      }
    }
  }
  const dense = new Map<number, AffectFeatureJournalEntry>();
  for (const row of recovered.records) if (row.stream === 'events' && (row.value as { event?: unknown })?.event === 'affect_features') {
    const value = row.value as AffectFeatureJournalEntry; dense.set(value.ref.seq, value);
  }
  const events: (LiveNetworkN2Event & { recordRef: string })[] = [];
  for (const row of denseOrder) {
    if (row.kind === 'dense') {
      const stored = dense.get(row.seq); need(stored !== undefined, 'DENSE_JOURNAL_BINDING');
      events.push({ recordRef: 'dense-' + row.seq, ...denseEventForN2(stored.record, stored.arrivalMs, stored.ageMs, measurementProfile) });
    } else if (row.kind === 'task') {
      const admitted = taskFeedback[row.index]!;
      const matches = recovered.records.filter(r => r.stream === 'events'
        && (r.value as { event?: unknown }).event === 'task_feedback'
        && JSON.stringify((r.value as { record: TaskFeedbackRecord }).record) === JSON.stringify(admitted.result.record));
      need(matches.length === 1, 'TASK_JOURNAL_BINDING');
      const projected = admitted.projection; need(projected !== null, 'TASK_PROJECTION');
      events.push({ recordRef: 'task-' + admitted.recordRef, ...projected });
    } else {
      const native = input.records[row.index]!;
      if (native.affect.event !== null) events.push({ recordRef: native.recordRef, ...nativeEventForN2(native.affect.event) });
    }
  }
  const n1 = buildNativeN1Scene(input);
  const eventTimes = new Set(events.map(e => e.arrivalMs));
  const times = [...new Set([...n1.scene.points.map(p => p.asOfMs), ...eventTimes])].sort((a, b) => a - b);
  const detailedLabels = times.map(asOfMs => ({ asOfMs, labels: labelNativeHorizons(input, asOfMs) }));
  const n2 = { sceneId: scenario.sceneId, familyId: scenario.familyId, startMs: input.start.affectSession.startMs,
    endMs: input.endMs, events, points: detailedLabels.map(point => ({ asOfMs: point.asOfMs, phase: 'original' as const,
      labels: Object.fromEntries(Object.entries(point.labels).map(([head, label]) => [head,
        { y: label.y, status: label.status, targetRef: label.targetRef }])) })) };
  output('label-input.json', input); output('labels-detailed.json', detailedLabels);
  output('n1.scene.json', n1.scene); output('n1.audit.json', n1.audit); output('n2.scene.json', n2);
  const receipt = { schema: 'controlled-native-loop-result/1', sceneId: scenario.sceneId, familyId: scenario.familyId,
    split: scenario.split, arm: arm.mode, processId, startMs: input.start.affectSession.startMs, endMs: input.endMs,
    qualityAcceptance: 'NOT_RUN', nativeCalls: posts.length, opportunities: decisions.length,
    actualSends: input.attempts.filter(a => a.kind === 'send-entry').length,
    guardRejected: input.attempts.filter(a => a.kind === 'guard-rejected').length,
    actualPlaybackStarts: input.playbacks.length, admittedReceipts: input.receipts.length,
    n1Events: n1.scene.events.length, n2Events: events.length, retainedAfterEnd: queuedAfterEnd.length,
    files: Object.fromEntries(['scenario.json', 'raw-evidence.json', 'journal.json', 'label-input.json', 'labels-detailed.json',
      'n1.scene.json', 'n1.audit.json', 'n2.scene.json'].map(name => [name, sha(readFileSync(join(root, name)))])) };
  output('result.json', receipt); return { receipt, n1: n1.scene, n2, input, decisions, detailedLabels };
}

/** Explicit local CLI. --scenarios is one frozen JSON array; no implicit test split
 * promotion, global training manifest, model download, retry or real HTTP endpoint. */
export async function runNativeLoopCli(args: readonly string[]) {
  const allowed = ['--scenarios', '--output', '--arm', '--manifest', '--weights', '--sha256'];
  const opts = new Map<string, string>();
  need(args.length % 2 === 0, 'CLI');
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i]!, value = args[i + 1]!; need(allowed.includes(key) && !opts.has(key) && value.length > 0, 'CLI'); opts.set(key, value);
  }
  const inputPath = opts.get('--scenarios'), outputPath = opts.get('--output'), mode = opts.get('--arm');
  need(inputPath !== undefined && outputPath !== undefined && ['neutral', 'n1', 'n2'].includes(mode ?? ''), 'CLI');
  const values: unknown = JSON.parse(readFileSync(inputPath, 'utf8')); need(Array.isArray(values) && values.length > 0, 'SCENARIOS');
  const scenarios = values.map(captureNativeLoopScenario), seen = new Set<string>();
  for (const scenario of scenarios) { need(!seen.has(scenario.sceneId), 'DUPLICATE_SCENE'); seen.add(scenario.sceneId); }
  let arm: NativeLoopArm;
  if (mode === 'neutral') {
    need(!opts.has('--manifest') && !opts.has('--weights') && !opts.has('--sha256'), 'NEUTRAL_WEIGHTS'); arm = { mode };
  } else {
    const manifestPath = opts.get('--manifest'), weightsPath = opts.get('--weights'), expected = opts.get('--sha256');
    need(manifestPath !== undefined && weightsPath !== undefined && expected !== undefined, 'WEIGHT_PIN');
    const manifest: unknown = JSON.parse(readFileSync(manifestPath, 'utf8')), bytes = readFileSync(weightsPath);
    arm = mode === 'n1' ? { mode, weights: loadLiveNetwork(manifest, bytes, expected) }
      : { mode: 'n2', weights: loadLiveNetworkN2(manifest, bytes, expected) };
  }
  const root = resolve(outputPath); mkdirSync(root, { mode: 0o700 });
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ source: 'CONTROLLED_SYNTHETIC', scenariosSha256: sha(readFileSync(inputPath)),
    arm: arm.mode, weightsSha256: arm.mode === 'neutral' ? null : arm.weights.sha256, parentPid: process.ppid, pid: process.pid,
    noModelOrTokenizer: true, noTraining: true }, null, 2), { flag: 'wx' });
  const results = [];
  for (const scenario of scenarios) results.push((await collectNativeLoopScene(scenario, { directory: join(root, scenario.sceneId), arm })).receipt);
  writeFileSync(join(root, 'results.json'), JSON.stringify(results, null, 2), { flag: 'wx' });
  return results;
}
if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { await runNativeLoopCli(process.argv.slice(2)); }
  catch (error) { process.stderr.write((error instanceof Error ? error.message : 'NATIVE_LOOP_FAILED') + '\n'); process.exitCode = 1; }
}
