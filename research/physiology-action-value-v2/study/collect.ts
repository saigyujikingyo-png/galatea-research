/** Controlled synthetic native modules, not CP1's real-clock factory, an N model,
 * a device service or a second physiological simulator. */
import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve, relative, isAbsolute } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../../../src/anchored-codec.ts';
import { AnchoredVault } from '../../../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../../../src/anchored-published-memory-live-choice-host.ts';
import { recordNativeAffectFact } from '../../../src/affect-event-input.ts';
import { nativeEventForN2 } from '../../../src/affect-feature-input.ts';
import { loadLiveNetworkN2 } from '../../../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Weights } from '../../../src/affect-live-network-n2.ts';
import { BodyStateOwner } from '../../../src/body-state.ts';
import { createChatHttpService } from '../../../src/chat-http-service.ts';
import { loadActionValueV2 } from '../../../src/cognitive-action-value-v2.ts';
import type { ActionValueV2Weights, ActionValueV2Candidate } from '../../../src/cognitive-action-value-v2.ts';
import type { ActionValueGoal } from '../../../src/cognitive-action-value.ts';
import { DECISION_OPTIONS } from '../../../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionVector } from '../../../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY } from '../../../src/cognitive-decision-policy.ts';
import type { CognitivePendingItem, CognitiveCycleConfig } from '../../../src/cognitive-cycle-runtime.ts';
import type { DecisionV5 } from '../../../src/cognitive-effector-decision.ts';
import { createCoreActivityObservation } from '../../../src/core-activity-observation.ts';
import { EDGE_IFACE } from '../../../src/edge-percept-contract.ts';
import type { EffectorCommand, SayCommand, ReadCommand } from '../../../src/edge-percept-contract.ts';
import type { CognitiveCycleResult } from '../../../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../../../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../../../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../../../src/passive-time.ts';
import { createPerceptualCycle, bindNativePerceptualAffectContinuous, readNativePerceptualAffectSession } from '../../../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../../../src/perceptual-journal.ts';
import { physiologyNeuralEvent } from '../../../src/physiology-neural-input.ts';
import { createRawTextHttpPort } from '../../../src/raw-text-http.ts';
import { createSubjectSleep } from '../../../src/sleep-autonomy.ts';
import type { SubjectSleepSnapshot } from '../../../src/sleep-autonomy.ts';
import { createSubjectSelfModelCore } from '../../../src/subject-self-model-core.ts';
import { projectTaskFeedback } from '../../../src/task-feedback-input.ts';
import type { TaskFeedbackInput } from '../../../src/task-feedback-input.ts';
import { createStudyWorld, chooseStudyMu, studySpecs, STUDY_TIMING, STUDY_PHYSIOLOGY_CONFIG } from './world.ts';
import type { StudySpec, WorldEvent } from './world.ts';

const BODY = 'synthetic-study-body', EDGE = 'synthetic-study-edge', CLOCK = 'synthetic-study-monotonic';
const START = 1_000_000, ANCHOR = START + STUDY_TIMING.prefixMs, END = ANCHOR + STUDY_TIMING.horizonMs;
const sha = (x: string | Uint8Array) => createHash('sha256').update(x).digest('hex');
const copy = <T>(x: T): T => structuredClone(x);
function need(ok: unknown, code: string): asserts ok { if (!ok) throw new Error('PHYSIOLOGY_STUDY_' + code); }
const neutral = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 });
const policy = Object.freeze({ ...FIXED_DECISION_POLICY, temperatureBase: .7, temperatureSlope: 0, selection: 'top' as const });
const slots = () => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
export type StudyNetwork = Readonly<{ backbone: LiveNetworkN2Weights; value: ActionValueV2Weights }>;
type CanonicalEvent = LiveNetworkN2Event & Readonly<{ recordRef: string }>;
type RewardInterval = { status: 'known' | 'unknown' | 'censored'; throughMs: number; coverageRef: string;
  terminal: boolean; terminalRef: string | null; rewards: { ref: string; atMs: number;
    completionOutcome: 0 | 1 | null; effort: 0; interruption: 0 }[] };
type DecisionRow = { pointIndex: number; goal: ActionValueGoal | null; option: DecisionOption;
  execution: 'confirmed' | 'not_sent' | 'unknown'; actionRef: string | null; rewardInterval: RewardInterval };
type Segment = { recordRef: string; fromMs: number; toMs: number; status: 'known' | 'unknown';
  awakePressureIntegralMs: number | null; activityDutyIntegralMs: number | null };
export type StudyAnchor = Readonly<{ atMs: number; eventCut: number;
  context: Readonly<{ goal: ActionValueGoal | null; candidates: readonly ActionValueV2Candidate[] }>;
  selected: ActionValueV2Candidate; execution: DecisionRow['execution']; requestId: string;
  actionRef: string | null; traceRef: string }>;
export type PhysiologyStudyScene = Readonly<{ schemaVersion: 'physiology-recovery-scene-v1';
  sceneId: string; familyId: string; spec: StudySpec; startMs: number; anchorMs: number; endMs: number;
  events: readonly CanonicalEvent[]; anchor: StudyAnchor;
  taskTrajectory: { points: { asOfMs: number }[]; decisions: DecisionRow[] };
  physiology: { asOfMs: number; throughMs: number; termination: 'horizon'; segments: Segment[] };
  evidence: Record<'native' | 'world' | 'physiology', { path: string; sha256: string }> }>;

/** Load only frozen native exports. The original loaders authenticate both handles. */
export function loadStudyNetwork(bundlePath: string, expectedSha256: string): StudyNetwork {
  const bytes = readFileSync(bundlePath); need(sha(bytes) === expectedSha256, 'BUNDLE_HASH');
  const b = JSON.parse(bytes.toString('utf8'));
  need(b.format === 'physiology-action-value-v2-bundle-v1' && b.updates === 128, 'BUNDLE');
  const root = dirname(resolve(bundlePath));
  function part(row: { manifestPath: string; manifestSha256: string; weightsPath: string; weightsSha256: string }) {
    const path = (p: string) => { const full = resolve(root, p), rel = relative(root, full);
      need(!isAbsolute(p) && rel !== '' && !rel.startsWith('..') && !isAbsolute(rel), 'BUNDLE_PATH'); return full; };
    const m = readFileSync(path(row.manifestPath)), w = readFileSync(path(row.weightsPath));
    need(sha(m) === row.manifestSha256 && sha(w) === row.weightsSha256, 'ARTIFACT_HASH');
    return { manifest: JSON.parse(m.toString('utf8')), bytes: w };
  }
  const n = part(b.backbone), v = part(b.value);
  need(v.manifest.backbone.manifestSha256 === b.backbone.manifestSha256
    && v.manifest.backbone.weightsSha256 === b.backbone.weightsSha256, 'BACKBONE_BINDING');
  return Object.freeze({ backbone: loadLiveNetworkN2(n.manifest, n.bytes, b.backbone.weightsSha256),
    value: loadActionValueV2(v.manifest, v.bytes, b.value.weightsSha256) });
}
function wire(target: DecisionOption | null, act: NonNullable<DecisionV5['payloads']['ACT']> | null, say: string | null, child = false): DecisionV5 {
  const z = Object.fromEntries(DECISION_OPTIONS.map(o => [o, ['SPEAK', 'ACT', 'REST', 'SILENT'].includes(o) ? Number(o === target) : -4])) as DecisionVector;
  return { version: 5, z, payloads: child ? {} : { ...(say === null ? {} : { SPEAK: { mode: 'SAY', say } }), ...(act === null ? {} : { ACT: act }) } };
}
/** One new scene directory; failures are retained and never resumed. No calls during sleep. */
export async function collectPhysiologyStudyScene(options: Readonly<{ spec: StudySpec; outputDirectory: string;
  network?: StudyNetwork; openTest?: true }>) {
  const spec = options.spec;
  const world = createStudyWorld(spec, { anchorMs: ANCHOR, ...(options.openTest ? { openTest: true } : {}) });
  need((spec.mode === 'own') === (options.network !== undefined), 'MODE_NETWORK');
  if (options.network) need(options.network.backbone.physiologyProfile === 'P16-v1'
    && options.network.backbone.taskFeedbackProfile === 'observed-task-v1'
    && options.network.backbone.measurementProfile === 'source-sample-v1'
    && options.network.value.manifest.backbone.weightsSha256 === options.network.backbone.sha256, 'NETWORK_BINDING');
  const root = resolve(options.outputDirectory); mkdirSync(root, { mode: 0o700 });
  function output(name: string, value: unknown) { writeFileSync(join(root, name), JSON.stringify(value, null, 2) + '\n', { flag: 'wx', mode: 0o600 }); }
  output('INDEX.json', { source: 'CONTROLLED_SYNTHETIC_NATIVE_MODULES', spec, clock: CLOCK,
    limits: { calls: 32, rootOpportunities: 20, possibleReadChildren: 7 }, noModelOrMedia: true,
    startingPressureAndFatigueAreSynthetic: true });
  const mono = createManualLiveChoiceClock(START), edgeTime = createManualLiveChoiceClock(START / 1000);
  const activity = createCoreActivityObservation(START);
  const events: CanonicalEvent[] = [], facts: unknown[] = [], arrivals: unknown[] = [], calls: any[] = [], posts: unknown[] = [];
  const commands: { recordRef: string; atMs: number; requestId: string; command: EffectorCommand; taskId: string | null; workId: string | null }[] = [];
  const receipts: any[] = [], taskFeedback: any[] = [], ownerSnapshots: any[] = [], bodyControls: unknown[] = [], retained: unknown[] = [];
  const activityIntervals: {fromMs:number;toMs:number;activityDuty:number|null}[] = [], opportunities: unknown[] = [];
  let advanceRead: (() => void) | null = null;
  const intervals: any[] = [], segments: Segment[] = [], points: { asOfMs: number }[] = [], decisions: DecisionRow[] = [];
  const consumed: LiveNetworkN2Event[] = [], cleanups: (() => void)[] = [], closeErrors: string[] = [];
  let seq = 0, active: { requestId: string; decision: DecisionV5; child: boolean } | null = null;
  let bodySeq = 0, sampleAt = START, readError: unknown = null, anchor: StudyAnchor | null = null;
  let success = false, sleep: ReturnType<typeof createSubjectSleep> | undefined;
  let finalSleep: SubjectSleepSnapshot | null = null, finalHost: unknown = null;
  const addEvent = (recordRef: string, event: LiveNetworkN2Event) => events.push(Object.freeze({ recordRef, ...copy(event) }));
  const perceptionDir = join(root, 'perception'); mkdirSync(perceptionDir);
  const channel = { id: 'synthetic-load', unit: 'fraction', calibrationVersion: 'synthetic-fixed-v1',
    low: 0, high: 1, fastTauMs: 1000, slowTauMs: 10000, maxAgeMs: 30000 };
  const body = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: CLOCK, channels: [channel], clock: mono.read });
  const publisher = body.bindSource({ sourceId: 'synthetic-load-source', bootId: 'synthetic-boot' });
  const sampleBody = () => publisher.ingest({ sourceId: 'synthetic-load-source', bootId: 'synthetic-boot',
    sequence: ++bodySeq, observedAtMs: mono.read(), readings: [{ channelId: channel.id, kind: 'value', value: 0 }] });
  sampleBody(); const bodyStart = body.snapshot(), source = bodyStart.source!;
  const expected = { ownerEpoch: bodyStart.ownerEpoch, deviceId: bodyStart.deviceId, clockDomain: bodyStart.clockDomain,
    sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: source.epoch };
  const pendingSpeech = new Map<string, { command: SayCommand; startedAtMs: number; workId: string }>();
  const edgeRef = () => ({ iface: EDGE_IFACE, body_id: BODY, session: EDGE, seq: ++seq });
  const perception = createPerceptualCycle({ instanceDirectory: perceptionDir, journalId: 'synthetic-physiology-study',
    body: { body_id: BODY, label: 'Controlled synthetic body' }, clock: edgeTime.read, monotonic: edgeTime.read,
    observationVersion: 'V2', affectNetwork: 'n2', taskFeedback: true, physiology: true,
    affectEventSink(rows) { for (const fact of rows) { const record = recordNativeAffectFact(fact), ref = 'fact-' + facts.length;
      facts.push({ recordRef: ref, ...record }); if (record.event !== null) addEvent(ref, nativeEventForN2(record.event)); } },
    send(command) {
      need(active !== null, 'UNREQUESTED_SEND'); const requestId = active.requestId;
      const row = { recordRef: 'send-' + commands.length, atMs: mono.read(), requestId, command: copy(command), taskId: null as string | null, workId: null as string | null };
      commands.push(row);
      if (command.kind === 'say') {
        const task = world.snapshot().currentTask;
        if (task && command.text === task.code) {
          const started = world.onSend({ atMs: mono.read(), taskId: task.id, actionId: command.action, nonce: command.nonce, requestId });
          need(started.accepted && started.workId !== null, 'WORK_NOT_STARTED'); row.taskId = task.id; row.workId = started.workId;
          activity.begin(mono.read()); pendingSpeech.set(command.action, { command, startedAtMs: mono.read(), workId: started.workId });
        } else queueMicrotask(() => { try { playback(command, mono.read()); } catch (e) { readError = e; } });
      } else if (command.kind === 'read') {
        active.child = true;
        queueMicrotask(() => { try { readReceipt(command); } catch (e) { readError = e; } });
      } else throw new Error('PHYSIOLOGY_STUDY_UNEXPECTED_COMMAND');
      return 'handed_over';
    } });
  cleanups.push(() => perception.close());
  function receive(w: unknown) {
    const result = perception.receive(w); arrivals.push({ recordRef: 'wire-' + arrivals.length, atMs: mono.read(), wire: w, result });
    need(result.outcome === 'ADMITTED', 'INGRESS_' + result.outcome); return result;
  }
  function playback(command: SayCommand, startedAtMs: number) {
    const w = { ...edgeRef(), kind: 'playback', action: command.action, nonce: command.nonce,
      played_units: Array.from(command.text).length, total_units: Array.from(command.text).length,
      complete: true, interrupted_by: null, t_start: startedAtMs / 1000, t_end: mono.read() / 1000, clock: CLOCK };
    const result = receive(w); receipts.push({ recordRef: 'receipt-' + receipts.length, atMs: mono.read(), wire: w, result });
  }
  function readReceipt(command: ReadCommand) {
    const startedAtMs = mono.read(); need(advanceRead !== null, 'READ_CLOCK'); advanceRead();
    const text = 'Synthetic mail read. No task result is asserted.';
    const w = { ...edgeRef(), kind: 'read_result', action: command.action, nonce: command.nonce,
      device: command.device, item: command.item, sender_label: 'Synthetic observer', text,
      from: command.from, upto: command.from + text.length, total: command.from + text.length, complete: true,
      read_s: 1, interrupted_by: null, t_start: startedAtMs / 1000, t_end: mono.read() / 1000, clock: CLOCK };
    const result = receive(w); receipts.push({ recordRef: 'receipt-' + receipts.length, atMs: mono.read(), wire: w, result });
  }
  function taskEvents(rows: readonly WorldEvent[]) {
    for (const event of rows) {
      if (event.kind === 'work_finished') {
        const held = pendingSpeech.get(event.cause.actionId); need(held?.workId === event.workId, 'WORK_RECEIPT_CAUSE');
        activity.end(mono.read()); playback(held.command, held.startedAtMs); pendingSpeech.delete(event.cause.actionId); continue;
      }
      const feedback: TaskFeedbackInput = event.kind === 'goal_set' ? { schema: 'task-feedback-v1', kind: 'goal_set',
        sourceRef: { sourceId: 'synthetic-study-world', observationId: event.task.id + '-release' },
        goal: event.task.goal, previousGoal: (() => { const prior = perception.currentTaskGoal!(); return prior === null ? null : { id: prior.id, revision: prior.revision }; })() }
        : { schema: 'task-feedback-v1', kind: 'task_result',
          sourceRef: { sourceId: 'synthetic-study-world', observationId: event.task.id + '-terminal' }, goal: event.task.goal,
          status: event.status, cause: event.cause === null ? null : { requestId: event.cause.requestId, actionId: event.cause.actionId, option: 'SPEAK' } };
      const result = perception.observeTaskFeedback!(feedback), projection = projectTaskFeedback(result.record);
      need(result.outcome === 'ADMITTED' && projection !== null, 'TASK_FEEDBACK');
      const recordRef = 'task-' + taskFeedback.length; taskFeedback.push({ recordRef, world: event, result, projection: copy(projection) }); addEvent(recordRef, projection);
    }
  }
  function publishP() {
    const snapshot = sleep!.snapshot(), sample = snapshot.physiology.v2!.p16;
    const outcome = perception.observePhysiology!(sample);
    if (outcome === 'APPLIED') { const recordRef = 'physiology-' + sample.sampleSeq;
      ownerSnapshots.push({ recordRef, snapshot: copy(snapshot) }); addEvent(recordRef, physiologyNeuralEvent(sample, mono.read())); }
  }
  try {
    receive({ ...edgeRef(), kind: 'link_echo', nonce: perception.probe().nonce, clocks: { [CLOCK]: edgeTime.read() } });
    if (!options.network) {
      const binding = bindNativePerceptualAffectContinuous(perception.port, { measurementProfile: 'source-sample-v1',
        taskFeedbackProfile: 'observed-task-v1', physiologyProfile: 'P16-v1', capture: () => null,
        consume(input) { need(!input.overflow && input.n2Events !== undefined, 'CONTINUOUS_OVERFLOW');
          for (const event of input.n2Events) consumed.push(copy('arrivalMs' in event ? event : nativeEventForN2(event))); } });
      need(binding !== null, 'CONTINUOUS_BINDING'); cleanups.push(() => binding.close());
    }
    const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-study-authority', custodyDomain: 'synthetic-custody' });
    cleanups.push(() => authority.close());
    const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-study-vault', identity: 'synthetic-study',
      storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 32, { clock: { wall: mono.read, monotonic: mono.read } });
    cleanups.push(() => vault.close());
    const identity = { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
    const scope = vault.store.ensureScope(identity), run = vault.store.beginRun(vault.store.scope(scope.id));
    const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
      { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
    cleanups.push(() => memory.close());
    const raw = createRawTextHttpPort({ endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions',
      model: 'SCRIPTED_RAW_NOT_A_MODEL', maxRequestBytes: 65536, maxTokens: 1024,
      requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
      { fetch: async (_url, init) => { need(active !== null, 'UNREQUESTED_RAW');
        const decision = active.child ? wire('SILENT', null, null, true) : active.decision;
        posts.push({ recordRef: 'post-' + posts.length, requestId: active.child ? 'read-' + sha(active.requestId).slice(0, 48) : active.requestId, child: active.child, atMs: mono.read(), body: JSON.parse(String(init?.body)), decision });
        return new Response(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: JSON.stringify(decision) }, finish_reason: 'stop' }] }),
          { status: 200, headers: { 'content-type': 'application/json' } }); } });
    const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 32, hourly: 32, daily: 32 }, clock: mono.read });
    const service = createChatHttpService({ publicOrigin: 'https://synthetic.invalid',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
      clock: { wall: mono.read, monotonic: mono.read } }); cleanups.push(() => service.owner.close());
    const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-core', scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
    let actKind: ActionValueV2Candidate['act'] = 'RETAIN_OTHER', other: CognitivePendingItem | null = null;
    const commitments: NonNullable<CognitiveCycleConfig['commitments']> = {
      read: () => actKind === 'ENTER_SLEEP' ? sleep!.commitments.read() : other === null ? [] : [other],
      current: item => actKind === 'ENTER_SLEEP' ? sleep!.commitments.current(item) : other !== null && JSON.stringify(item) === JSON.stringify(other),
      retain(item) { if (actKind === 'ENTER_SLEEP') sleep!.commitments.retain(item);
        else { need(commitments.current(item), 'RETAIN_STALE'); retained.push({ atMs: mono.read(), requestId: active!.requestId, item }); } },
      kind: item => actKind === 'ENTER_SLEEP' ? sleep!.commitments.kind!(item) : 'RETAIN_OTHER',
      physiology: () => sleep!.snapshot().physiology,
    };
    // A known terminal in this explicit world ends its task; the original journal still keeps
    // the goal/result. Runtime checks the same captured terminal before accepting null.
    const activeGoal = () => world.snapshot().currentTask?.goal ?? null;
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity, service,
      route: { lease: 'synthetic-study-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
      timeoutMs: 5000, clock: mono.read,
      cognitiveCycle: { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536,
        tokenizerId: 'SYNTHETIC_MESSAGE_COUNT_NOT_A_TOKENIZER', countMessages: messages => messages.length }, self: () => self.context({ kind: 'identity' }),
        perception: perception.port, commitments, diagnostics: { version: 'V2', maxBytes: 131072 },
        decision: { parameters: policy, seed: 11, read: () => ({ modulation: neutral, initiative: false }),
          ...(options.network ? { affect: { mode: 'network-n2' as const, weights: options.network.backbone, usePredictedModulation: false } } : {}) },
        ...(options.network ? { actionValueV2: { weights: options.network.value, goal: activeGoal } } : {}),
        bodyControl: { linkBody: { bodyId: BODY, deviceId: expected.deviceId }, inputs: [{ channel, direction: 'increasing' }],
          profile: { refillPerSecond: 0, channels: [{ id: channel.id, workCostPerSecond: 0,
            fast: { formationPerSecond: 0, recoveryPerSecond: 0, recoveryCost: 0 }, slow: { formationPerSecond: 0, recoveryPerSecond: 0, recoveryCost: 0 } }] },
          initialState: { atSeconds: START / 1000, reserve: .9, channels: [{ id: channel.id, fast: 0, slow: 0 }] },
          numerics: { absoluteTolerance: 1e-7, maxStepSeconds: 10 },
          send(packet, validate) { if (!validate()) return 'not_sent'; bodyControls.push(copy(packet)); return 'handed_over'; } } },
      bodyChoice: { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner: body, expected, channel, clock: mono.read } });
    cleanups.push(() => host.close());
    need(host.advanceBodyControl({ fromMs: START, toMs: START }).status === 'advanced', 'BODY_INITIAL');
    sleep = createSubjectSleep({ physiology: STUDY_PHYSIOLOGY_CONFIG,
      initial: { pressure: spec.pressure, circadianPhase: spec.circadianPhase,
        v2: { fatigue: spec.fatigue, awakeElapsedMs: 0, awakePressureCostSeconds: 0, lastSleep: null } },
      plans: [{ id: 'rest', text: 'Sleep if selected; the original physiological owner manages phases and waking.',
        stages: { light: true, deep: true, dream: true }, finish: 'KEEP_CURRENT' }],
      intervalMs: STUDY_TIMING.tickMs, opportunityIntervalMs: STUDY_TIMING.opportunityMs, maximumOpportunities: 0,
      prepare: () => ({ kind: 'NO_LEARNING_MATERIAL' }), bodyMode: () => host.snapshot().bodyMode, clock: mono.read,
      v2: { ownerEpoch: randomUUID(), clockDomain: CLOCK,
        host: { enterNormalSleep: () => host.enterNormalSleep(), wakeFromSleep: () => host.wakeFromSleep(),
          isPhysicallySettled: () => { const s = host.snapshot(); return (s.state === 'AWAY' || s.state === 'PARTICIPATING')
            && !s.actualPending && !s.logicalPending && !perception.physicalPending(); } },
        observe: ({ fromMs, toMs }) => { const observed = { fromMs, toMs, activityDuty: activity.read(fromMs, toMs, false) };
          activityIntervals.push(observed); return { ...observed,
            light: { lux: 10, observedAtMs: fromMs, maxAgeMs: STUDY_TIMING.tickMs, source: 'DECLARED_SYNTHETIC' } }; } } });
    cleanups.push(() => { sleep!.close(); sleep!.tick(); });
    publishP();
    // A READ occupies one observed synthetic second inside the original call deadline.
    // It does not move the world ahead of its fixed 10-second observation lattice.
    advanceRead = () => { const from = mono.read(); activity.begin(from);
      mono.advanceTo(from + 1000); edgeTime.advanceTo(mono.read() / 1000); sampleBody();
      need(host.advanceBodyControl({ fromMs: sampleAt, toMs: mono.read() }).status === 'advanced', 'READ_BODY'); sampleAt = mono.read();
      activity.end(mono.read()); sleep!.tick(); };
    async function opportunity(index: number) {
      const before = sleep!.snapshot(), decisionAtMs = mono.read();
      opportunities.push({ index, atMs: decisionAtMs, status: before.v2!.episode !== null ? 'ASLEEP_UNAVAILABLE' : 'AVAILABLE', beforeSleep: copy(before) });
      if (before.v2!.episode !== null) return;
      need(!host.snapshot().actualPending && !perception.physicalPending(), 'PHYSICAL_PENDING');
      actKind = world.actKind(index); other = actKind === 'RETAIN_OTHER' ? { id: 'retain-' + index, text: 'Retain this synthetic non-sleep intention.', refs: [] } : null;
      const task = world.snapshot().currentTask, requestId = 'opportunity-' + index;
      receive({ ...edgeRef(), kind: 'observed', sense: 'mic', artifact: { asr: 'controlled-synthetic' }, label_ns: 'controlled-synthetic', calib: {},
        t_start: edgeTime.read(), t_end: edgeTime.read(), clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
        content: task ? 'The current task code is ' + task.code + '.' : 'There is no current task.', confidence: 1, alternatives: [], lang: 'en',
        affect_other: null, events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null });
      let act: DecisionV5['payloads']['ACT'];
      if (actKind === 'READ_MAIL') {
        const item = 'mail-' + index; receive({ ...edgeRef(), kind: 'text_arrival', device: 'mail', item,
          sender_label: 'Synthetic observer', t_arrival: edgeTime.read(), clock: CLOCK, size: 'short' });
        const captured = perception.port.capture(); need(captured.readableItems.length > 0, 'READ_UNAVAILABLE');
        act = { action: 'READ', item: captured.readableItems.at(-1)! };
      } else { const item = commitments.read()[0]; need(item !== undefined, 'ACT_UNAVAILABLE'); act = { action: 'RETAIN_COMMITMENT', selectedId: item.id }; }
      const candidates: ActionValueV2Candidate[] = [{ option: 'SPEAK', act: null }, { option: 'ACT', act: actKind }, { option: 'REST', act: null }, { option: 'SILENT', act: null }];
      const chosen = index === 0 && spec.mode === 'balanced' ? candidates.find(c => c.option === spec.firstAction)
        : spec.mode === 'balanced' ? chooseStudyMu({ currentTaskAvailable: task !== null, candidates }) : null;
      need(spec.mode !== 'balanced' || chosen !== null && chosen !== undefined, 'MU_UNAVAILABLE');
      const goal = activeGoal(), eventCut = events.length, decision = wire(chosen?.option ?? null, act, task?.code ?? 'No task to execute.');
      active = { requestId, decision, child: false }; const firstPost = posts.length, commandCut = commands.length;
      const result = await host.considerCognitive({ requestId, selection: host.select(slots()) });
      for (let spin = 0; spin < 100 && host.snapshot().actualPending; spin++) await new Promise<void>(r => setImmediate(r));
      const afterHost = copy(host.snapshot()), recordRef = 'call-' + calls.length;
      calls.push({ recordRef, requestId, atMs: decisionAtMs, beforeSleep: copy(before), eventCut, goal, candidates: copy(candidates), decision, result: copy(result), afterHost,
        posts: { from: firstPost, to: posts.length }, commandCut });
      active = null; if (readError !== null) throw readError;
      need(result.kind === 'SELECTED' && result.observation?.diagnostic?.status === 'AVAILABLE', 'NATIVE_SELECTION');
      need(!host.snapshot().actualPending, 'RAW_UNSETTLED');
      const trace = result.observation.diagnostic.decision!;
      need(trace.selection.status === 'SELECTED' && trace.selection.effectiveMask[result.option], 'MASK');
      if (chosen) need(result.option === chosen.option, 'BEHAVIOR_MISMATCH');
      if (options.network) need(trace.actionValueV2?.source === 'learned-candidate-value'
        && JSON.stringify(trace.actionValueV2.goal) === JSON.stringify(goal), 'VALUE_UNAVAILABLE');
      const selected = candidates.find(c => c.option === result.option); need(selected !== undefined, 'UNSUPPORTED_SELECTION');
      if (result.option === 'ACT' && actKind === 'READ_MAIL') {
        const child = result.readContinuation?.result;
        need(result.readContinuation?.status === 'COMPLETED' && child?.kind === 'SELECTED'
          && child.option === 'SILENT' && child.observation?.diagnostic?.status === 'AVAILABLE', 'READ_CLOSURE');
        need(posts.length - firstPost === 2
          && (posts[firstPost + 1] as { requestId: string }).requestId === child.observation.diagnostic.requestId, 'READ_CHILD_BINDING');
      }
      sleep!.afterResult(result); sleep!.tick(); publishP();
      const sent = commands.slice(commandCut), actionRef = sent[0]?.recordRef ?? null;
      need(sent.every(row => result.perception?.commands.some(c => c.actionId === row.command.action && c.state === 'HANDED_OVER')), 'SEND_BINDING');
      const pointIndex = points.push({ asOfMs: decisionAtMs }) - 1;
      decisions.push({ pointIndex, goal, option: result.option, execution: 'confirmed', actionRef,
        rewardInterval: { status: 'known', throughMs: mono.read(), coverageRef: recordRef, terminal: false, terminalRef: null, rewards: [] } });
      if (index === 0) anchor = { atMs: decisionAtMs, eventCut, context: { goal, candidates }, selected, execution: 'confirmed', requestId, actionRef, traceRef: recordRef };
    }
    let gridSnapshot = sleep.snapshot();
    for (let at = START + STUDY_TIMING.tickMs; at <= END; at += STUDY_TIMING.tickMs) {
      const previous = gridSnapshot, work = world.snapshot().activeWork, fromMs = at - STUDY_TIMING.tickMs;
      mono.advanceTo(at); edgeTime.advanceTo(at / 1000); sampleBody();
      need(host.advanceBodyControl({ fromMs: sampleAt, toMs: at }).status === 'advanced', 'BODY_CONTINUITY'); sampleAt = at;
      const ref = 'interval-' + intervals.length;
      const emitted = world.advance(at, { fatigueAtStart: previous.physiology.v2!.p16.known[1] ? previous.physiology.v2!.p16.values[1]! : null,
        workObserved: work === null || pendingSpeech.has(work.cause.actionId), recordRef: ref });
      // End observed occupation at this endpoint, then integrate the same interval once.
      taskEvents(emitted); sleep.tick(); publishP();
      const next = sleep.snapshot(), p0 = previous.physiology.v2!.awakePressureCostSeconds, p1 = next.physiology.v2!.awakePressureCostSeconds;
      const observed = activityIntervals.filter(x => x.fromMs >= fromMs && x.toMs <= at);
      need(observed.length > 0 && observed[0]!.fromMs === fromMs && observed.at(-1)!.toMs === at
        && observed.every((x, i) => i === 0 || observed[i - 1]!.toMs === x.fromMs), 'ACTIVITY_COVERAGE');
      const duty = observed.some(x => x.activityDuty === null) ? null
        : observed.reduce((n, x) => n + x.activityDuty! * (x.toMs - x.fromMs), 0) / (at - fromMs);
      const row = { recordRef: ref, fromMs, toMs: at, status: duty === null ? 'unknown' as const : 'known' as const,
        pressureCostBeforeSeconds: p0, pressureCostAfterSeconds: p1, activityDuty: duty,
        ownerEpoch: next.physiology.v2!.p16.ownerEpoch, clockDomain: CLOCK, configDigest: next.physiology.v2!.p16.configDigest };
      intervals.push(row);
      if (fromMs >= ANCHOR) segments.push({ recordRef: ref, fromMs, toMs: at, status: row.status,
        awakePressureIntegralMs: duty === null ? null : (p1 - p0) * 1000, activityDutyIntegralMs: duty === null ? null : duty * (at - fromMs) });
      gridSnapshot = next;
      if (at >= ANCHOR && at < END && (at - ANCHOR) % STUDY_TIMING.opportunityMs === 0) await opportunity((at - ANCHOR) / STUDY_TIMING.opportunityMs);
      need(sleep.snapshot().failed === null && readError === null, 'OWNER_FAILURE');
    }
    need(anchor !== null && world.summary().completed && pendingSpeech.size === 0 && posts.length <= 27, 'COMPLETE');
    const terminals = world.summary().events.filter((e): e is Extract<WorldEvent, { kind: 'task_terminal' }> => e.kind === 'task_terminal');
    for (let i = 0; i < decisions.length; i++) {
      const d = decisions[i]!, at = points[d.pointIndex]!.asOfMs;
      const terminal = d.goal === null ? null : terminals.find(e => e.task.id === d.goal!.id && e.task.revision === d.goal!.revision && e.atMs >= at) ?? null;
      const next = i + 1 < decisions.length ? points[decisions[i + 1]!.pointIndex]!.asOfMs : END;
      const stop = terminal !== null && terminal.atMs <= next ? terminal.atMs : next;
      d.rewardInterval.throughMs = stop;
      if (terminal !== null && terminal.atMs === stop) {
        const witness = taskFeedback.find(e => e.world.kind === 'task_terminal' && e.world.task.id === terminal.task.id);
        need(witness !== undefined, 'TERMINAL_WITNESS'); d.rewardInterval.terminal = true; d.rewardInterval.terminalRef = witness.recordRef;
        d.rewardInterval.status = terminal.status === 'unknown' ? 'unknown' : 'known';
        d.rewardInterval.rewards.push({ ref: witness.recordRef, atMs: stop,
          completionOutcome: terminal.status === 'unknown' ? null : terminal.status === 'achieved' ? 1 : 0, effort: 0, interruption: 0 });
      }
    }
    need(segments.length === 240 && segments.every(s => s.status === 'known'), 'FULL_COVERAGE');
    need(terminals.every(e => e.status !== 'unknown'), 'UNKNOWN_WORLD_TERMINAL');
    if (!options.network) need(JSON.stringify(consumed) === JSON.stringify(events.map(({ recordRef: _r, ...e }) => e)), 'CONSUMED_EVENTS');
    finalSleep = copy(sleep.snapshot()); finalHost = copy(host.snapshot());
    need(!host.snapshot().actualPending && !perception.physicalPending(), 'FINAL_SETTLEMENT');
    need(host.snapshot().callsConsumed === posts.length
      && posts.length === calls.length + calls.filter(c => c.result.readContinuation?.status === 'COMPLETED').length, 'CALL_ACCOUNTING'); success = true;
  } finally {
    for (const close of cleanups.reverse()) try { close(); } catch (e) { closeErrors.push(String(e)); }
    output('native.json', { schemaVersion: 'physiology-study-native-v1', source: 'CONTROLLED_SYNTHETIC_NATIVE_MODULES',
      anchor, events, calls, posts, opportunities, activityIntervals, commands, receipts, taskFeedback, ownerSnapshots, bodyControls, retained, facts, arrivals,
      finalSleep, finalHost, completed: success, closeErrors, actualCalls: posts.length,
      originalSession: readNativePerceptualAffectSession(perception.port), noModelOrMedia: true });
    output('world.json', world.summary()); output('physiology.json', { intervals });
  }
  need(closeErrors.length === 0 && success, 'CLOSE');
  const journal = PerceptualJournal.open({ instanceDirectory: perceptionDir, journalId: 'synthetic-physiology-study', bodyId: BODY });
  let recovered: ReturnType<typeof journal.recover>; try { recovered = journal.recover(); } finally { journal.close(); }
  output('journal.json', recovered);
  for (const item of taskFeedback) need(recovered.records.some(row => row.stream === 'events'
    && JSON.stringify((row.value as any).record) === JSON.stringify(item.result.record)), 'TASK_JOURNAL');
  const evidence = Object.fromEntries(['native', 'world', 'physiology'].map(k => [k, { path: k + '.json', sha256: sha(readFileSync(join(root, k + '.json'))) }])) as PhysiologyStudyScene['evidence'];
  const scene: PhysiologyStudyScene = { schemaVersion: 'physiology-recovery-scene-v1', sceneId: spec.sceneId, familyId: spec.familyId, spec,
    startMs: START, anchorMs: ANCHOR, endMs: END, events, anchor: anchor!, taskTrajectory: { points, decisions },
    physiology: { asOfMs: ANCHOR, throughMs: END, termination: 'horizon', segments }, evidence };
  output('scene.json', scene); return { scene, path: join(root, 'scene.json'), sha256: sha(readFileSync(join(root, 'scene.json'))) };
}

export async function runPhysiologyStudyCollector(args: readonly string[]) {
  const opts = new Map<string, string>(); need(args.length % 2 === 0, 'CLI');
  for (let i = 0; i < args.length; i += 2) { const k = args[i]!, v = args[i + 1]!;
    need(['--output', '--split', '--mode', '--bundle', '--bundle-sha256', '--open-test'].includes(k) && !opts.has(k) && v.length > 0, 'CLI'); opts.set(k, v); }
  const split = opts.get('--split'), mode = opts.get('--mode');
  need(['train', 'dev', 'test'].includes(split ?? '') && ['balanced', 'own'].includes(mode ?? '') && opts.has('--output'), 'CLI');
  need(split !== 'test' || opts.get('--open-test') === 'yes', 'TEST_NOT_OPEN');
  const openTest = opts.get('--open-test') === 'yes' ? true as const : undefined;
  const specs = studySpecs(split as StudySpec['split'], { mode: mode as StudySpec['mode'], ...(openTest ? { openTest } : {}) });
  const network = mode === 'own' ? loadStudyNetwork(opts.get('--bundle')!, opts.get('--bundle-sha256')!) : undefined;
  need(mode === 'own' || !opts.has('--bundle') && !opts.has('--bundle-sha256'), 'BALANCED_WEIGHTS');
  const root = resolve(opts.get('--output')!); mkdirSync(root, { mode: 0o700 });
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ source: 'CONTROLLED_SYNTHETIC', split, mode, scenes: specs.length, noOptimizer: true }), { flag: 'wx' });
  const entries = [];
  for (const spec of specs) { const r = await collectPhysiologyStudyScene({ spec, outputDirectory: join(root, spec.sceneId), ...(network ? { network } : {}), ...(openTest ? { openTest } : {}) });
    entries.push({ sceneId: spec.sceneId, familyId: spec.familyId, split: spec.split, path: relative(root, r.path).replaceAll('\\', '/'), sha256: r.sha256 }); }
  writeFileSync(join(root, 'collection.json'), JSON.stringify({ schemaVersion: 'physiology-study-collection-v1', entries }, null, 2), { flag: 'wx' });
  return entries;
}
if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { await runPhysiologyStudyCollector(process.argv.slice(2)); } catch (e) { process.stderr.write(String(e) + '\n'); process.exitCode = 1; }
}
