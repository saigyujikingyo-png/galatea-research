/** Controlled synthetic native modules, not CP1's real-clock factory, an N model,
 * a device service or a second physiological simulator. */
import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../../src/anchored-codec.ts';
import { AnchoredVault } from '../../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../../src/anchored-published-memory-live-choice-host.ts';
import { recordNativeAffectFact } from '../../src/affect-event-input.ts';
import { nativeEventForN2 } from '../../src/affect-feature-input.ts';
import type { LiveNetworkN2Event } from '../../src/affect-live-network-n2.ts';
import { BodyStateOwner } from '../../src/body-state.ts';
import { createChatHttpService } from '../../src/chat-http-service.ts';
import type { ActionValueV2Candidate } from '../../src/cognitive-action-value-v2.ts';
import type { ActionValueGoal } from '../../src/cognitive-action-value.ts';
import { DECISION_OPTIONS } from '../../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionVector } from '../../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY } from '../../src/cognitive-decision-policy.ts';
import type { CognitivePendingItem, CognitiveCycleConfig } from '../../src/cognitive-cycle-runtime.ts';
import type { DecisionV5 } from '../../src/cognitive-effector-decision.ts';
import { createCoreActivityObservation } from '../../src/core-activity-observation.ts';
import { EDGE_IFACE } from '../../src/edge-percept-contract.ts';
import type { EffectorCommand, SayCommand } from '../../src/edge-percept-contract.ts';
import type { CognitiveCycleResult } from '../../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../../src/passive-time.ts';
import { createPerceptualCycle, bindNativePerceptualAffectContinuous, readNativePerceptualAffectSession } from '../../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../../src/perceptual-journal.ts';
import { physiologyNeuralEvent } from '../../src/physiology-neural-input.ts';
import { createRawTextHttpPort } from '../../src/raw-text-http.ts';
import { createSubjectSleep } from '../../src/sleep-autonomy.ts';
import type { SubjectSleepSnapshot } from '../../src/sleep-autonomy.ts';
import { createSubjectSelfModelCore } from '../../src/subject-self-model-core.ts';
import { projectTaskFeedback } from '../../src/task-feedback-input.ts';
import type { TaskFeedbackInput } from '../../src/task-feedback-input.ts';
import { createPostwakeWorld, capturePostwakeSpec, chooseStudyMu, postwakeSpecs, TIMING as STUDY_TIMING, STUDY_PHYSIOLOGY_CONFIG, describeCurrentTask } from './world.ts';
import type { PostwakeSpec as StudySpec, WorldEvent } from './world.ts';

const BODY = 'postwake-study-body', EDGE = 'postwake-study-edge', CLOCK = 'postwake-study-monotonic';
const START = 1_000_000, ANCHOR = START + STUDY_TIMING.prefixMs, END = ANCHOR + STUDY_TIMING.horizonMs;
const sha = (x: string | Uint8Array) => createHash('sha256').update(x).digest('hex');
const copy = <T>(x: T): T => structuredClone(x);
function need(ok: unknown, code: string): asserts ok { if (!ok) throw new Error('POSTWAKE_COLLECTOR_' + code); }
const neutral = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 });
const policy = Object.freeze({ ...FIXED_DECISION_POLICY, temperatureBase: .7, temperatureSlope: 0, selection: 'top' as const });
const slots = () => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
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
export type PostwakeScene = Readonly<{ schemaVersion: 'physiology-postwake-scene-v1';
  sceneId: string; familyId: string; spec: StudySpec; startMs: number; anchorMs: number; endMs: number;
  events: readonly CanonicalEvent[]; anchor: StudyAnchor;
  taskTrajectory: { points: { asOfMs: number }[]; decisions: DecisionRow[] };
  physiology: { asOfMs: number; throughMs: number; termination: 'horizon'; segments: Segment[] };
  evidence: Record<'native' | 'world' | 'physiology', { path: string; sha256: string }> }>;

function wire(target: DecisionOption | null, act: NonNullable<DecisionV5['payloads']['ACT']> | null, say: string | null, child = false): DecisionV5 {
  const z = Object.fromEntries(DECISION_OPTIONS.map(o => [o, ['SPEAK', 'ACT', 'REST', 'SILENT'].includes(o) ? Number(o === target) : -4])) as DecisionVector;
  return { version: 5, z, payloads: child ? {} : { ...(say === null ? {} : { SPEAK: { mode: 'SAY', say } }), ...(act === null ? {} : { ACT: act }) } };
}
/** One new scene directory; failures are retained and never resumed. No calls during sleep. */
export async function collectPostwakeScene(options: Readonly<{ spec: StudySpec; outputDirectory: string }>) {
  const spec = capturePostwakeSpec(options.spec);
  const world = createPostwakeWorld(spec, ANCHOR);
  const root = resolve(options.outputDirectory); mkdirSync(root, { mode: 0o700 });
  function output(name: string, value: unknown) { writeFileSync(join(root, name), JSON.stringify(value, null, 2) + '\n', { flag: 'wx', mode: 0o600 }); }
  output('INDEX.json', { source: 'CONTROLLED_SYNTHETIC_NATIVE_MODULES', spec, clock: CLOCK,
    limits: { calls: 32, prefixOpportunities: 1, tailOpportunities: 20, maximumActualCalls: 21, possibleReadChildren: 0 }, noModelOrMedia: true,
    startingPressureAndFatigueAreSynthetic: true });
  const mono = createManualLiveChoiceClock(START), edgeTime = createManualLiveChoiceClock(START / 1000);
  const activity = createCoreActivityObservation(START);
  const events: CanonicalEvent[] = [], facts: unknown[] = [], arrivals: unknown[] = [], calls: any[] = [], posts: unknown[] = [];
  const commands: { recordRef: string; atMs: number; requestId: string; command: EffectorCommand; taskId: string | null; workId: string | null }[] = [];
  const receipts: any[] = [], taskFeedback: any[] = [], ownerSnapshots: any[] = [], bodyControls: unknown[] = [], retained: unknown[] = [];
  const activityIntervals: {fromMs:number;toMs:number;activityDuty:number|null}[] = [], opportunities: unknown[] = [];
  const intervals: any[] = [], segments: Segment[] = [], points: { asOfMs: number }[] = [], decisions: DecisionRow[] = [];
  const consumed: LiveNetworkN2Event[] = [], cleanups: (() => void)[] = [], closeErrors: string[] = [];
  let seq = 0, active: { requestId: string; decision: DecisionV5; child: boolean } | null = null;
  let bodySeq = 0, sampleAt = START, readError: unknown = null, anchor: StudyAnchor | null = null;
  let success = false, sleep: ReturnType<typeof createSubjectSleep> | undefined;
  let finalSleep: SubjectSleepSnapshot | null = null, finalHost: unknown = null;
  let prefixProof: unknown = null;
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
      } else throw new Error('POSTWAKE_UNEXPECTED_COMMAND');
      return 'handed_over';
    } });
  const originalSession = readNativePerceptualAffectSession(perception.port);
  need(originalSession?.startMs === START, 'ORIGINAL_SESSION');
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
    {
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
        decision: { parameters: policy, seed: 11, read: () => ({ modulation: neutral, initiative: false }) },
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
      initial: { pressure: .2, circadianPhase: 0,
        v2: { fatigue: spec.initialFatigue, awakeElapsedMs: 0, awakePressureCostSeconds: 0, lastSleep: null } },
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
    async function opportunity(index: number) {
      const before = sleep!.snapshot(), decisionAtMs = mono.read();
      opportunities.push({ index, atMs: decisionAtMs, status: before.v2!.episode !== null ? 'ASLEEP_UNAVAILABLE' : 'AVAILABLE', beforeSleep: copy(before) });
      if (before.v2!.episode !== null) { need(index > 0, 'CUT_UNAVAILABLE'); return; }
      need(!host.snapshot().actualPending && !perception.physicalPending(), 'PHYSICAL_PENDING');
      actKind = world.actKind(index); other = actKind === 'RETAIN_OTHER' ? { id: 'retain-' + index, text: 'Retain this synthetic non-sleep intention.', refs: [] } : null;
      const task = world.snapshot().currentTask, requestId = index < 0 ? 'prefix-opportunity' : 'opportunity-' + index;
      if (index === 0) {
        need(task === null && before.physiology.v2!.state === 'AWAKE', 'CUT_GOAL_STATE');
        const p = calls.find(c => c.index === -1); need(p !== undefined, 'PREFIX_CALL');
        if (spec.history === 'naturally-woken') need(p.result.option === 'ACT'
          && before.v2!.lastEpisode?.cause === 'SUBJECT_INTENT'
          && before.v2!.lastEpisode?.wakeReason === 'PHYSIOLOGICAL'
          && before.physiology.v2!.lastSleep !== null
          && before.physiology.v2!.lastSleep!.durationMs >= 600000
          && decisionAtMs - before.physiology.v2!.lastSleep!.wokeAtMs >= 60000, 'NATURAL_WAKE_PREFIX');
        else need(p.result.option === 'SILENT' && before.v2!.lastEpisode === null
          && before.physiology.v2!.lastSleep === null, 'NEVER_SLEPT_PREFIX');
        prefixProof = { history: spec.history, prefixCallRef: p.recordRef, cutSleep: copy(before) };
      }
      receive({ ...edgeRef(), kind: 'observed', sense: 'mic', artifact: { asr: 'controlled-synthetic' }, label_ns: 'controlled-synthetic', calib: {},
        t_start: edgeTime.read(), t_end: edgeTime.read(), clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
        content: describeCurrentTask(task), confidence: 1, alternatives: [], lang: 'en',
        affect_other: null, events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null });
      const item = commitments.read()[0]; need(item !== undefined, 'ACT_UNAVAILABLE');
      const act: DecisionV5['payloads']['ACT'] = { action: 'RETAIN_COMMITMENT', selectedId: item.id };
      const candidates: ActionValueV2Candidate[] = [{ option: 'SPEAK', act: null }, { option: 'ACT', act: actKind }, { option: 'REST', act: null }, { option: 'SILENT', act: null }];
      const target = index === -1 ? spec.history === 'naturally-woken' ? 'ACT' : 'SILENT' : index === 0 ? spec.firstAction : null;
      const chosen = target === null ? chooseStudyMu({ currentTaskAvailable: task !== null, candidates }) : candidates.find(c => c.option === target);
      need(chosen !== null && chosen !== undefined, 'MU_UNAVAILABLE');
      const goal = activeGoal(), eventCut = events.length, decision = wire(chosen?.option ?? null, act, task?.code ?? 'No task to execute.');
      active = { requestId, decision, child: false }; const firstPost = posts.length, commandCut = commands.length;
      const result = await host.considerCognitive({ requestId, selection: host.select(slots()) });
      for (let spin = 0; spin < 100 && host.snapshot().actualPending; spin++) await new Promise<void>(r => setImmediate(r));
      const afterHost = copy(host.snapshot()), recordRef = 'call-' + calls.length;
      calls.push({ recordRef, index, requestId, atMs: decisionAtMs, beforeSleep: copy(before), eventCut, goal, candidates: copy(candidates), decision, result: copy(result), afterHost,
        posts: { from: firstPost, to: posts.length }, commandCut });
      active = null; if (readError !== null) throw readError;
      need(result.kind === 'SELECTED' && result.observation?.diagnostic?.status === 'AVAILABLE', 'NATIVE_SELECTION');
      need(!host.snapshot().actualPending, 'RAW_UNSETTLED');
      const trace = result.observation.diagnostic.decision!;
      need(trace.selection.status === 'SELECTED' && trace.selection.effectiveMask[result.option], 'MASK');
      if (chosen) need(result.option === chosen.option, 'BEHAVIOR_MISMATCH');
      need(candidates.every(c => trace.mask[c.option] === true), 'FOUR_LEGAL_MASK');
      const selected = candidates.find(c => c.option === result.option); need(selected !== undefined, 'UNSUPPORTED_SELECTION');
      need(posts.length - firstPost === 1 && result.readContinuation === undefined, 'ONE_CALL');
      sleep!.afterResult(result); sleep!.tick(); publishP();
      const sent = commands.slice(commandCut), actionRef = sent[0]?.recordRef ?? null;
      need(sent.every(row => result.perception?.commands.some(c => c.actionId === row.command.action && c.state === 'HANDED_OVER')), 'SEND_BINDING');
      if (index < 0) return;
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
      need(emitted.every(e => e.kind === 'goal_set' || e.status !== 'unknown'), 'UNKNOWN_WORLD_STOP');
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
      if (at === START + STUDY_TIMING.prefixChoiceMs) await opportunity(-1);
      if (at >= ANCHOR && at < END && (at - ANCHOR) % STUDY_TIMING.opportunityMs === 0) await opportunity((at - ANCHOR) / STUDY_TIMING.opportunityMs);
      need(sleep.snapshot().failed === null && readError === null, 'OWNER_FAILURE');
    }
    need(anchor !== null && world.summary().completed && pendingSpeech.size === 0 && posts.length <= 21, 'COMPLETE');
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
    need(JSON.stringify(consumed) === JSON.stringify(events.map(({ recordRef: _r, ...e }) => e)), 'CONSUMED_EVENTS');
    finalSleep = copy(sleep.snapshot()); finalHost = copy(host.snapshot());
    need(!host.snapshot().actualPending && !perception.physicalPending(), 'FINAL_SETTLEMENT');
    need(host.snapshot().callsConsumed === posts.length
      && posts.length === calls.length, 'CALL_ACCOUNTING'); success = true;
  } catch (error) {
    output('failure.json', { status: 'UNKNOWN_OR_NOT_READY', error: String(error), atMs: mono.read(), actualCalls: posts.length, labels: null });
    throw error;
  } finally {
    for (const close of cleanups.reverse()) try { close(); } catch (e) { closeErrors.push(String(e)); }
    output('native.json', { schemaVersion: 'postwake-native-v1', source: 'CONTROLLED_SYNTHETIC_NATIVE_MODULES',
      anchor, prefixProof, events, calls, posts, opportunities, activityIntervals, commands, receipts, taskFeedback, ownerSnapshots, bodyControls, retained, facts, arrivals,
      finalSleep, finalHost, completed: success, closeErrors, actualCalls: posts.length,
      originalSession, noModelOrMedia: true });
    output('world.json', world.summary()); output('physiology.json', { intervals });
  }
  need(closeErrors.length === 0 && success, 'CLOSE');
  const journal = PerceptualJournal.open({ instanceDirectory: perceptionDir, journalId: 'synthetic-physiology-study', bodyId: BODY });
  let recovered: ReturnType<typeof journal.recover>; try { recovered = journal.recover(); } finally { journal.close(); }
  output('journal.json', recovered);
  for (const item of taskFeedback) need(recovered.records.some(row => row.stream === 'events'
    && JSON.stringify((row.value as any).record) === JSON.stringify(item.result.record)), 'TASK_JOURNAL');
  const evidence = Object.fromEntries(['native', 'world', 'physiology'].map(k => [k, { path: k + '.json', sha256: sha(readFileSync(join(root, k + '.json'))) }])) as PostwakeScene['evidence'];
  const scene: PostwakeScene = { schemaVersion: 'physiology-postwake-scene-v1', sceneId: spec.sceneId, familyId: spec.familyId, spec,
    startMs: START, anchorMs: ANCHOR, endMs: END, events, anchor: anchor!, taskTrajectory: { points, decisions },
    physiology: { asOfMs: ANCHOR, throughMs: END, termination: 'horizon', segments }, evidence };
  output('scene.json', scene); return { scene, path: join(root, 'scene.json'), sha256: sha(readFileSync(join(root, 'scene.json'))) };
}

export async function runPostwakeCollector(args: readonly string[]) {
  const opts = new Map<string, string>(); need(args.length === 4, 'CLI');
  for (let i = 0; i < args.length; i += 2) { const k = args[i]!, v = args[i + 1]!;
    need(['--output', '--split'].includes(k) && !opts.has(k) && v.length > 0, 'CLI'); opts.set(k, v); }
  const split = opts.get('--split'); need((split === 'train' || split === 'dev') && opts.has('--output'), 'CLI');
  const specs = postwakeSpecs(split), root = resolve(opts.get('--output')!); mkdirSync(root, { mode: 0o700 });
  const save = (name: string, x: unknown) => writeFileSync(join(root, name), JSON.stringify(x, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  const protocolSha256 = sha(readFileSync(new URL('./PROTOCOL.md', import.meta.url)));
  const sourcePins = Object.fromEntries(['world.ts', 'collect.ts', 'qualify.py', 'PROTOCOL.md'].map(name => [name, sha(readFileSync(new URL('./' + name, import.meta.url)))]));
  save('INDEX.json', { schemaVersion: 'postwake-collection-v1', split, specs, protocolSha256, sourcePins, noModelOrMedia: true, noOptimizer: true });
  const entries: { sceneId: string; familyId: string; split: string; path: string; sha256: string }[] = [];
  try {
    for (const spec of specs) {
      const row = await collectPostwakeScene({ spec, outputDirectory: join(root, spec.sceneId) });
      entries.push({ sceneId: spec.sceneId, familyId: spec.familyId, split: spec.split,
        path: relative(root, row.path).replaceAll('\\', '/'), sha256: row.sha256 });
    }
  } catch (error) { save('failure.json', { status: 'STOPPED_NO_RETRY', error: String(error), entries, failedSceneId: specs[entries.length]?.sceneId }); throw error; }
  save('collection.json', { schemaVersion: 'postwake-collection-v1', split, protocolSha256, sourcePins, indexSha256: sha(readFileSync(join(root, 'INDEX.json'))), entries }); return entries;
}
if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { await runPostwakeCollector(process.argv.slice(2)); } catch (e) { process.stderr.write(String(e) + '\n'); process.exitCode = 1; }
}
