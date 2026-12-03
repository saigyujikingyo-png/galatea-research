/** Disposable listening-ahead proposals. Formal perception and the original Host remain the only input/output owners. */
import { createHash, randomBytes, randomUUID } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { chooseBranches, createPreparationTurn, createSelfProjection, IntentForecast } from '../research/response-preparation/response-preparation.ts';
import { BoundedTiming, CategoricalCue, WakingHypotheses } from '../research/response-preparation/waking-hypotheses.ts';
import type { Branch } from '../research/response-preparation/response-preparation.ts';
import { createNativeVllmAdapter } from '../research/response-preparation/native-vllm-adapter.ts';
import { allocateBranchTree } from '../research/response-preparation/state-conditioned-allocation.ts';
import type { BranchTreeMode, BranchTreePlan, BranchTreeState } from '../research/response-preparation/state-conditioned-allocation.ts';
import { createConditionalFirstClause } from './conditional-first-clause.ts';
import type { ConditionalFirstClause } from './conditional-first-clause.ts';
import { cycleContextInstruction } from './cognitive-cycle-context.ts';
import { captureSleepPhysiologyView, splitWakingSleepState } from './sleep-physiology.ts';
import type { SleepPhysiologyView } from './sleep-physiology.ts';
import type { WakingLink } from './waking-native-forecast.ts';
import { firstClauseProtocol, firstClauseResponseFormat } from './cognitive-first-clause.ts';
import type { CognitiveResponsePreparationPort } from './cognitive-cycle-runtime.ts';
import { captureNativePerceptualLink, readNativePerceptualClockBounds, readNativePerceptualSituation } from './perceptual-cycle.ts';
import type { NativePerceptualLink } from './perceptual-cycle.ts';
import type { PerceptualCyclePort } from './perceptual-cycle-port.ts';
import { decodeEdgeRecord, EDGE_IFACE, EDGE_LIMITS, lang } from './edge-percept-contract.ts';
import type { SayCommand } from './edge-percept-contract.ts';
import { FIRST_REPLY_PREPARATION_IFACE, matchesFirstReply, readDraftFirstReply, readListeningHead } from './first-reply-preparation.ts';
import type { FirstReplyPreparationMessage } from './first-reply-preparation.ts';
import { readDirectedHearing } from './sensory-ingress.ts';
import type { IngressResult } from './sensory-ingress.ts';
import type { RawTextRequestRecipe } from './raw-text-http.ts';
import { serializeRawTextRequest } from './raw-text-http.ts';
import { processClock } from './passive-time.ts';
import { bool, closedArray, closedRecord, finite, integer, label, oneOf, text } from './sensory-validation.ts';

export type AuditoryPreparationConfig = Readonly<{
  endpoint: string; model: string; targetKey: string; vocabularySize: number;
  maxTokens: number; requestRecipe: RawTextRequestRecipe; visual: boolean;
  maxDraftTokens: number; budgetMs: number; computePrice: number;
  statePrefix?: true; firstReply?: true; functionalFloor?: true; conditionalFirstReply?: true;
  branches: readonly Readonly<{ intent: string; anticipatedInput: string;
    estimatedSavedMs: number; estimatedPreparationMs: number; segments?: readonly string[]; firstReply?: 'auditory-only' }>[];
  listeningAhead?: Readonly<{ expectedFinalMs: number; foregroundReserveMs: number; maxCorrectionFraction: number; auditoryGain?: number;
    switchDrainMs?: number; labelledCues?: readonly Readonly<{ stage: 'first' | 'revision'; cue: string; finalIntent: string }>[] }>;
  branchTree?: Readonly<{ mode: BranchTreeMode; totalDraftTokens: number }>;
  examples: readonly Readonly<{ intent: string; text: string }>[];
}>;
const CONFIG = 'AUDITORY_PREPARATION_CONFIG', WIRE = 'AUDITORY_PREPARATION_WIRE';
const TTL_MS = 8000;
const common = ['iface', 'kind', 'body_id', 'session', 'job_id', 'speech_on', 't_observed', 'clock'] as const;

/** Constructor data only: no network, model, callback, private-state capture or default opt-in. */
export function captureAuditoryPreparationConfig(value: unknown): AuditoryPreparationConfig | undefined {
  if (value === undefined) return undefined;
  const r = closedRecord(value, ['endpoint', 'model', 'targetKey', 'vocabularySize', 'maxTokens', 'requestRecipe',
    'visual', 'maxDraftTokens', 'budgetMs', 'computePrice', 'branches', 'examples'], ['branchTree', 'listeningAhead', 'statePrefix', 'firstReply', 'functionalFloor', 'conditionalFirstReply'], CONFIG);
  if (r.statePrefix !== undefined && r.statePrefix !== true || r.firstReply !== undefined && r.firstReply !== true) throw new Error(CONFIG);
  if (r.functionalFloor !== undefined && (r.functionalFloor !== true || r.firstReply !== true)) throw new Error(CONFIG);
  if (r.conditionalFirstReply !== undefined && (r.conditionalFirstReply !== true || r.functionalFloor !== true)) throw new Error(CONFIG);
  const endpoint = label(r.endpoint, 2048, CONFIG), parsed = new URL(endpoint);
  if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password) throw new Error(CONFIG);
  const recipe = closedRecord(r.requestRecipe, ['kind', 'thinking', 'temperature', 'topP'], [], CONFIG);
  const requestRecipe: RawTextRequestRecipe = Object.freeze({
    kind: oneOf(recipe.kind, ['nemotron-3.5-vllm-text-v1'], CONFIG),
    thinking: oneOf(recipe.thinking, ['off', 'medium', 'high'], CONFIG),
    temperature: finite(recipe.temperature, 0, 2, CONFIG), topP: finite(recipe.topP, Number.MIN_VALUE, 1, CONFIG),
  });
  const branches = closedArray(r.branches, 8, value => {
    const b = closedRecord(value, ['intent', 'anticipatedInput', 'estimatedSavedMs', 'estimatedPreparationMs'], ['segments', 'firstReply'], CONFIG);
    if (b.firstReply !== undefined && b.firstReply !== 'auditory-only') throw new Error(CONFIG);
    const anticipatedInput = text(b.anticipatedInput, 1024, CONFIG);
    const segments = b.segments === undefined ? undefined : closedArray(b.segments, 8, value => text(value, 1024, CONFIG), CONFIG);
    if (segments !== undefined && (!segments.length || segments.join('') !== anticipatedInput)) throw new Error(CONFIG);
    return Object.freeze({ intent: label(b.intent, 64, CONFIG), anticipatedInput,
      ...(b.firstReply === 'auditory-only' ? { firstReply: 'auditory-only' as const } : {}),
      ...(segments === undefined ? {} : { segments: Object.freeze(segments) }),
      estimatedSavedMs: finite(b.estimatedSavedMs, 0, 60000, CONFIG),
      estimatedPreparationMs: finite(b.estimatedPreparationMs, 0, 8000, CONFIG) });
  }, CONFIG);
  if (branches.length < 2 || new Set(branches.map(b => b.intent)).size !== branches.length) throw new Error(CONFIG);
  const examples = closedArray(r.examples, 256, value => {
    const e = closedRecord(value, ['intent', 'text'], [], CONFIG);
    const intent = label(e.intent, 64, CONFIG);
    if (!branches.some(b => b.intent === intent)) throw new Error(CONFIG);
    return Object.freeze({ intent, text: text(e.text, 1024, CONFIG) });
  }, CONFIG);
  if (!branches.every(b => examples.some(e => e.intent === b.intent))) throw new Error(CONFIG);
  const maxDraftTokens = integer(r.maxDraftTokens, 1, 64, CONFIG);
  const policy = r.branchTree === undefined ? undefined : closedRecord(r.branchTree, ['mode', 'totalDraftTokens'], [], CONFIG);
  const branchTree = policy === undefined ? undefined : Object.freeze({
    mode: oneOf(policy.mode, ['fixed', 'uncertainty', 'state'], CONFIG),
    totalDraftTokens: integer(policy.totalDraftTokens, 1, 2 * maxDraftTokens, CONFIG),
  });
  const timing = r.listeningAhead === undefined ? undefined : closedRecord(r.listeningAhead,
    ['expectedFinalMs', 'foregroundReserveMs', 'maxCorrectionFraction'], ['auditoryGain', 'switchDrainMs', 'labelledCues'], CONFIG);
  const labelledCues = timing?.labelledCues === undefined ? undefined : closedArray(timing.labelledCues, 512, row => {
    const v = closedRecord(row, ['stage', 'cue', 'finalIntent'], [], CONFIG);
    const stage = oneOf(v.stage, ['first', 'revision'], CONFIG), cue = label(v.cue, 64, CONFIG), finalIntent = label(v.finalIntent, 64, CONFIG);
    if (![cue, finalIntent].every(key => branches.some(b => b.intent === key))) throw new Error(CONFIG);
    return Object.freeze({ stage, cue, finalIntent });
  }, CONFIG);
  const listeningAhead = timing === undefined ? undefined : Object.freeze({
    expectedFinalMs: finite(timing.expectedFinalMs, 1, TTL_MS, CONFIG),
    foregroundReserveMs: finite(timing.foregroundReserveMs, 0, TTL_MS, CONFIG),
    maxCorrectionFraction: finite(timing.maxCorrectionFraction, 0, .75, CONFIG),
    ...(labelledCues === undefined ? {} : { labelledCues: Object.freeze(labelledCues) }),
    ...(timing.switchDrainMs === undefined ? {} : { switchDrainMs: finite(timing.switchDrainMs, 0, TTL_MS, CONFIG) }),
    ...(timing.auditoryGain === undefined ? {} : { auditoryGain: finite(timing.auditoryGain, .25, 1.75, CONFIG) }),
  });
  const config = Object.freeze({ endpoint, model: label(r.model, 128, CONFIG), targetKey: label(r.targetKey, 256, CONFIG),
    vocabularySize: integer(r.vocabularySize, 1, 10000000, CONFIG), maxTokens: integer(r.maxTokens, 1, 8192, CONFIG),
    requestRecipe, visual: bool(r.visual, CONFIG), maxDraftTokens,
    ...(r.statePrefix === true ? { statePrefix: true as const } : {}),
    ...(r.firstReply === true ? { firstReply: true as const } : {}),
    ...(r.functionalFloor === true ? { functionalFloor: true as const } : {}),
    ...(r.conditionalFirstReply === true ? { conditionalFirstReply: true as const } : {}),
    ...(listeningAhead === undefined ? {} : { listeningAhead }),
    ...(branchTree === undefined ? {} : { branchTree }),
    budgetMs: finite(r.budgetMs, 0, 16000, CONFIG), computePrice: finite(r.computePrice, 0, 1000, CONFIG), branches, examples });
  // Reuse the actual serializer's recipe/grammar contract rather than a second wire recipe.
  serializeRawTextRequest({ model: config.model, maxTokens: config.maxTokens, requestRecipe,
    messages: [{ role: 'system', content: firstClauseProtocol(config.visual, config.functionalFloor) }],
    responseFormat: firstClauseResponseFormat(config.visual, config.functionalFloor), stream: 'first-clause-v1' });
  return config;
}

type Advisory = Readonly<{ kind: 'provisional' | 'boundary'; body_id: string; session: string; job_id: number;
  speech_on: number; t_observed: number; clock: 'edge-mono'; text?: string; lang?: string | null;
  reason?: 'resume' | 'superseded' | 'finalized' | 'closed'; final_addressed?: 'to_her' | 'other' | 'unknown' }>;
function advisoryRecord(value: unknown): Advisory {
  if (!value || typeof value !== 'object' || isProxy(value)) throw new Error(WIRE);
  const kind = Object.getOwnPropertyDescriptor(value, 'kind')?.value;
  if (kind !== 'provisional' && kind !== 'boundary') throw new Error(WIRE);
  const r = closedRecord(value, [...common, ...(kind === 'provisional'
    ? ['t_audio_end', 'source', 'text', 'lang', 'addressed', 'ttl_ms'] : ['reason'])], kind === 'boundary' ? ['final_addressed'] : [], WIRE);
  if (r.iface !== 'auditory-provisional/1' || r.clock !== 'edge-mono') throw new Error(WIRE);
  const speech_on = finite(r.speech_on, 0, EDGE_LIMITS.maxEdgeSeconds, WIRE);
  const t_observed = finite(r.t_observed, speech_on, EDGE_LIMITS.maxEdgeSeconds, WIRE);
  const base = { kind, body_id: label(r.body_id, 128, WIRE), session: label(r.session, 128, WIRE),
    job_id: integer(r.job_id, 0, Number.MAX_SAFE_INTEGER, WIRE), speech_on, t_observed, clock: 'edge-mono' as const };
  if (kind === 'boundary') {
    const reason = oneOf(r.reason, ['resume', 'superseded', 'finalized', 'closed'], WIRE);
    if (reason !== 'finalized' && Object.hasOwn(r, 'final_addressed')) throw new Error(WIRE);
    return Object.freeze({ ...base, reason, ...(reason === 'finalized' ? {
      final_addressed: r.final_addressed === undefined ? 'unknown' as const
        : oneOf(r.final_addressed, ['to_her', 'other', 'unknown'], WIRE),
    } : {}) });
  }
  finite(r.t_audio_end, speech_on, t_observed, WIRE);
  oneOf(r.source, ['sensevoice', 'qwen3'], WIRE);
  if (r.addressed !== 'unknown' || r.ttl_ms !== TTL_MS) throw new Error(WIRE);
  return Object.freeze({ ...base, text: text(r.text, 4096, WIRE), lang: lang(r.lang) });
}
const words = new Intl.Segmenter('und', { granularity: 'word' });
function features(value: string): readonly string[] {
  return Object.freeze([...new Set([...words.segment(value.toLowerCase())]
    .filter(s => s.isWordLike).map(s => s.segment))].slice(0, 128));
}
/** Only the owner's already-produced scalar snapshot is projected; no source is advanced. */
function allocationState(read: (() => BranchTreeState | null) | undefined): BranchTreeState | undefined {
  try {
    const value = read?.();
    if (value == null) return undefined;
    const r = closedRecord(value, ['sleepPressure', 'activityFatigue', 'sleeping', 'asOfMs'], ['attention', 'arousal'], CONFIG);
    if (r.asOfMs === null) return undefined;
    const asOfMs = finite(r.asOfMs, 0, Number.MAX_SAFE_INTEGER, CONFIG), at = processClock();
    if (asOfMs > at || at - asOfMs >= TTL_MS) return undefined;
    const scalar = (v: unknown) => v == null ? null : finite(v, 0, 1, CONFIG);
    return Object.freeze({ sleepPressure: scalar(r.sleepPressure), activityFatigue: scalar(r.activityFatigue),
      sleeping: r.sleeping === null ? null : bool(r.sleeping, CONFIG), asOfMs,
      attention: scalar(r.attention), arousal: scalar(r.arousal) });
  } catch { return undefined; }
}

function containsFinalHeard(perceptionText: string, final: string): boolean {
  const view = JSON.parse(perceptionText) as { now?: { heard?: { heard?: unknown; addressed?: unknown;
    context_role?: unknown; reported_late?: unknown }[] } };
  return Array.isArray(view.now?.heard) && view.now.heard.some(h => h.heard === final
    && h.addressed === 'to_you' && h.context_role === 'new_observation' && h.reported_late !== true);
}

type Turn = ReturnType<typeof createPreparationTurn>;
type Trigger = NonNullable<IngressResult['trigger']>;
type PreparedReply = { message: Extract<FirstReplyPreparationMessage, { kind: 'prepare_first_reply' }>; intent: string;
  final: string; tokens: readonly number[]; expiresAtMs: number; selectedFor: string | null };
type Episode = { link: NativePerceptualLink; previewText: string; speechOn: number; jobId: number; observed: number; deadline: number;
  accepting: boolean; abort: AbortController; turn: Turn; finalText: string | null; requestId: string | null;
  expiry: ReturnType<typeof setTimeout> | null; allocation: BranchTreePlan | null;
  conditional?: ConditionalFirstClause;
  finalTrigger?: Trigger; reply?: PreparedReply; replyEligible: boolean;
  floor?: { message: Extract<FirstReplyPreparationMessage, { kind: 'first_reply_stance' }>; final: string; consumed: boolean; announced: boolean };
  earlyState?: Readonly<{ content: string; recommendation: SleepPhysiologyView['recommendation']; waking: WakingLink }>;
  revise?: (value: Advisory, observedAtMs: number) => void; recordFinal?: () => void };

/** No scheduler or second target. One speech segment can start at most one two-branch preparation turn. */
export function createAuditoryPreparation(config: AuditoryPreparationConfig,
  context: Readonly<{ port: PerceptualCyclePort; busy(): boolean; readState?: () => BranchTreeState | null;
    sendFirstReply?(message: FirstReplyPreparationMessage): 'handed_over' | 'not_sent';
    stateSource?: Readonly<{ read(): SleepPhysiologyView; wake(): WakingLink | null; situated: boolean }> }>) {
  config = captureAuditoryPreparationConfig(config)!;
  const sendReply = config.firstReply ? context.sendFirstReply : undefined;
  const { port } = context, busy = context.busy, readState = context.readState;
  const stateSource = config.statePrefix || config.functionalFloor ? context.stateSource : undefined;
  if ((config.statePrefix || config.functionalFloor) && !stateSource) throw new Error(CONFIG);
  const earlyInstruction = stateSource && cycleContextInstruction(stateSource.situated, false);
  const forecast = new IntentForecast(config.branches.map(b => b.intent));
  for (const e of config.examples) forecast.learn(e.intent, features(e.text));
  const labelled = config.listeningAhead?.labelledCues;
  const cues = labelled?.length ? { first: new CategoricalCue(forecast.labels), revision: new CategoricalCue(forecast.labels) } : undefined;
  if (cues && labelled) for (const row of labelled) cues[row.stage].observeConfirmed(row.finalIntent, row.cue);
  const protocol = firstClauseProtocol(config.visual, config.functionalFloor), format = firstClauseResponseFormat(config.visual, config.functionalFloor);
  const recipeKey = JSON.stringify(config.requestRecipe), formatKey = JSON.stringify(format);
  const branches: readonly Branch[] = Object.freeze(config.branches.map(b => Object.freeze({ ...b, dependencies: ['auditory'] })));
  let closed = false, episode: Episode | null = null, binding: string | null = null, lastSpeechOn = -1;
  function calibrate() {
    const policy = config.listeningAhead;
    return policy && { final: new BoundedTiming(policy.expectedFinalMs, policy.maxCorrectionFraction),
      costs: new Map(branches.map(b => [b.intent, new BoundedTiming(b.estimatedPreparationMs, policy.maxCorrectionFraction)])) };
  }
  let calibration = calibrate();
  function stop(): void {
    if (episode === null) return;
    episode.accepting = false; episode.abort.abort();
  }
  function send(message: FirstReplyPreparationMessage): boolean {
    try { return sendReply?.(Object.freeze(message)) === 'handed_over'; } catch { return false; }
  }
  function releaseReply(owner: Episode): void {
    const message = owner.reply?.message ?? (owner.floor?.announced ? owner.floor.message : undefined);
    delete owner.reply; delete owner.floor;
    if (message) send({ ...scopeOf(message), kind: 'drop_first_reply' });
  }
  function invalidateReply(owner: Episode): void {
    owner.conditional?.cancel(); owner.replyEligible = false; releaseReply(owner);
  }
  function scopeOf(message: FirstReplyPreparationMessage) {
    const { iface, body_id, session, job_id, speech_on, t_observed, proposal } = message;
    return { iface, body_id, session, job_id, speech_on, t_observed, proposal };
  }
  function drop(): void {
    const owner = episode;
    if (owner === null) return;
    episode = null; owner.accepting = false; owner.conditional?.cancel();
    if (owner.expiry !== null) clearTimeout(owner.expiry);
    owner.abort.abort(); owner.turn.discard(); releaseReply(owner);
  }
  function link(): NativePerceptualLink | null {
    const current = captureNativePerceptualLink(port);
    if (current === null || !current.current()) { drop(); return null; }
    const key = JSON.stringify([current.bodyId, current.session, current.generation]);
    if (key !== binding) { binding = key; lastSpeechOn = -1; calibration = calibrate(); drop(); }
    if (episode !== null && (!episode.link.current() || (episode.earlyState && !episode.earlyState.waking.current())
      || processClock() >= episode.deadline)) drop();
    return binding === key && current.current() ? current : null;
  }
  function interrupt(requestId?: string, triggers?: readonly Trigger[]): void {
    const owner = episode;
    stop();
    if (owner === null || episode !== owner) return;
    if (config.firstReply) {
      const target = owner.finalTrigger, trigger = triggers?.[0];
      if (owner.requestId !== null || !requestId || triggers?.length !== 1 || trigger?.kind !== 'heard' || !target
        || target.ref.body_id !== trigger.ref.body_id || target.ref.session !== trigger.ref.session || target.ref.seq !== trigger.ref.seq)
        invalidateReply(owner);
    }
    // The existing foreground token verifier has its own context, request and deadline checks.
    if (episode === owner && owner.finalText !== null && owner.requestId === null && typeof requestId === 'string' && requestId.length > 0)
      owner.requestId = requestId;
  }
  function bindFirstReply(requestId: string, command: SayCommand): void {
    if (closed || link() === null || episode === null) return;
    if (!episode.reply) { finishListeningScope(requestId); return; }
    const owner = episode, reply = episode.reply;
    if (reply.selectedFor !== requestId || owner.requestId !== requestId || processClock() >= reply.expiresAtMs
      || command.iface !== EDGE_IFACE || command.kind !== 'say'
      || command.body_id !== owner.link.bodyId || command.session !== owner.link.session || !matchesFirstReply(reply.message, command)) {
      invalidateReply(owner); return;
    }
    delete owner.reply; delete owner.floor; if (owner.conditional?.heard()) delete owner.conditional;
    drop();
    const scope = scopeOf(reply.message);
    if (!send({ ...scope, kind: 'bind_first_reply', action: command.action, nonce: command.nonce }))
      send({ ...scope, kind: 'drop_first_reply' });
  }
  function finishListeningScope(requestId: string): void {
    if (config.functionalFloor && episode?.requestId === requestId) {
      if (episode.conditional?.heard()) delete episode.conditional;
      drop();
    }
  }
  const readListeningStance: NonNullable<CognitiveResponsePreparationPort['readListeningStance']> = (requestId, perception, state) => {
    if (closed || link() === null || !episode?.floor || episode.requestId !== requestId) return null;
    const owner = episode, floor = owner.floor!;
    if (floor.consumed) return null;
    if (!owner.finalTrigger || owner.finalText !== floor.final || !owner.earlyState || owner.earlyState.recommendation !== state
      || !readNativePerceptualSituation(port, perception) || !containsFinalHeard(perception.text, floor.final)
      || !perception.current() || !perception.timeCurrent() || episode !== owner) {
      if (episode === owner) invalidateReply(owner); return null;
    }
    floor.consumed = true;
    return floor.message.stance;
  };
  const select: CognitiveResponsePreparationPort['select'] = input => {
    if (closed || link() === null || episode === null || episode.finalText === null || episode.requestId === null) return null;
    if (episode.requestId !== input.target.requestId) { if (config.firstReply) invalidateReply(episode); return null; }
    const chosen = episode, finalText = episode.finalText;
    let keepReply = false;
    try {
      const target = input.target;
      if (!input.perceptionDigest || target.model !== config.model || target.maxTokens !== config.maxTokens
        || target.stream !== 'first-clause-v1' || JSON.stringify(target.requestRecipe) !== recipeKey
        || JSON.stringify(target.responseFormat) !== formatKey) return null;
      if (config.statePrefix && chosen.earlyState && (!chosen.earlyState.waking.current()
        || target.messages[0]?.role !== 'system' || target.messages[0].content !== protocol
        || target.messages[1]?.role !== 'system' || target.messages[1].content !== earlyInstruction
        || target.messages[2]?.role !== 'user' || target.messages[2].content !== chosen.earlyState.content)) return null;
      const perceptionText = input.perceptionText;
      if (typeof perceptionText !== 'string' || !perceptionText
        || !target.messages.some(m => m.role === 'system' && m.content === protocol)
        || !target.messages.some(m => m.role === 'user' && m.content === perceptionText)) return null;
      // The original Host supplies the same native cut. Stable-prefix may insert
      // other context between protocol and perception; never guess among JSON messages.
      if (!containsFinalHeard(perceptionText, finalText)) return null;
      const proposal = chosen.turn.take({ text: finalText, features: features(finalText), dependencies: ['auditory'] });
      if (proposal === null || !chosen.link.current() || processClock() >= chosen.deadline) return null;
      const reply = chosen.reply;
      if (reply && (!config.functionalFloor || chosen.floor?.consumed) && reply.intent === proposal.intent && reply.final === finalText && proposal.anticipatedInput === finalText
        && reply.tokens.length === proposal.draftTokens.length && reply.tokens.every((token, i) => token === proposal.draftTokens[i])) {
        reply.selectedFor = target.requestId; reply.expiresAtMs = Math.min(chosen.deadline, proposal.expiresAtMs); keepReply = true;
      }
      return Object.freeze({ version: 1, targetKey: config.targetKey, tokens: proposal.draftTokens,
        vocabularySize: config.vocabularySize, expiresAtProcessMs: Math.min(chosen.deadline, proposal.expiresAtMs) });
    } catch { return null; }
    finally { if (!keepReply && episode === chosen && !(config.functionalFloor && chosen.floor?.consumed && !chosen.reply)) drop(); }
  };
  return Object.freeze({
    ...(config.firstReply ? { firstReply: true as const, bindFirstReply } : {}),
    ...(config.functionalFloor ? { functionalFloor: true as const, readListeningStance, finishListeningScope } : {}),
    advisory(record: unknown, beginConditional?: (turn: ConditionalFirstClause) => boolean): void {
      if (closed) return;
      try {
        const r = advisoryRecord(record), current = link();
        if (current === null || current.bodyId !== r.body_id || current.session !== r.session) return;
        if (r.kind === 'boundary') {
          if (episode === null || r.speech_on !== episode.speechOn || r.job_id < episode.jobId || r.t_observed < episode.observed) return;
          const owner = episode;
          if (config.firstReply && (r.reason === 'resume' || r.reason === 'superseded' || r.job_id !== owner.jobId)) invalidateReply(owner);
          if (episode !== owner) return;
          if (r.reason === 'closed' || (r.reason === 'finalized' && r.final_addressed !== 'to_her')) drop(); else stop();
          return;
        }
        if (config.firstReply && episode && r.speech_on === episode.speechOn) {
          const owner = episode;
          if (config.functionalFloor && (r.job_id < owner.jobId || r.t_observed < owner.observed)) return;
          if (config.functionalFloor && r.job_id===owner.jobId && r.t_observed===owner.observed) {
            if (r.text!==owner.previewText) invalidateReply(owner);
            return;
          }
          invalidateReply(owner);
          if (episode !== owner) return;
        }
        if (busy() || r.speech_on < lastSpeechOn || (r.speech_on === lastSpeechOn && !episode?.revise)) return;
        const bounds = readNativePerceptualClockBounds(port, r.session, r.clock, r.t_observed), at = processClock();
        if (bounds === null || bounds.lo * 1000 > at) return;
        const deadline = bounds.lo * 1000 + TTL_MS;
        if (at >= deadline) return;
        if (r.speech_on === lastSpeechOn) {
          if (episode?.accepting && r.job_id >= episode.jobId && r.t_observed >= episode.observed
            && (r.job_id > episode.jobId || r.t_observed > episode.observed)) episode.revise?.(r, bounds.lo * 1000);
          return;
        }
        lastSpeechOn = r.speech_on; drop();
        if (closed || episode !== null || lastSpeechOn !== r.speech_on || !current.current()) return;
        const waking = stateSource?.wake();
        const physiology = stateSource && waking?.current() ? captureSleepPhysiologyView(stateSource.read()) : null;
        const earlySleep = physiology && splitWakingSleepState(physiology, at);
        if (stateSource && (earlySleep === null || !waking?.current())) return;
        const learned = calibration, policy = config.listeningAhead;
        const hypotheses = learned && new WakingHypotheses(forecast.baseRates(), 1000,
          { auditory: policy?.auditoryGain ?? 1, visual: 1, body: 1 });
        let latest = r;
        const updateForecast = (value: Advisory, observedAtMs: number, stage: 'first' | 'revision') => {
          const distribution = forecast.probabilities(features(value.text!));
          const winner = forecast.labels.reduce((best, key) => distribution[key]! > distribution[best]! ? key : best);
          const alternatives = cues && cues[stage].samples > 0 ? cues[stage].alternatives(winner, forecast.baseRates())
            : Object.entries(distribution).map(([intent, mass]) => ({ intent, mass }));
          return hypotheses?.observe('auditory', value.job_id, observedAtMs, alternatives);
        };
        if (hypotheses) updateForecast(r, bounds.lo * 1000, 'first');
        const cutoffMs = learned && policy ? Math.min(deadline, at + learned.final.estimateMs - policy.foregroundReserveMs) : deadline;
        let allocation: BranchTreePlan | null = null;
        let selectedBranches = branches;
        const tokenLimits = new Map<string, number>();
        if (config.branchTree !== undefined) {
          const state = config.branchTree.mode === 'state' ? allocationState(readState) : undefined;
          if (closed || lastSpeechOn !== r.speech_on || !current.current() || processClock() >= deadline) return;
          const probabilities = hypotheses?.probabilities(at) ?? forecast.probabilities(features(r.text!), Math.max(0, at - bounds.lo * 1000));
          allocation = allocateBranchTree({ mode: config.branchTree.mode,
            ...(state === undefined ? {} : { state }),
            candidates: config.branches.map(b => ({ intent: b.intent, segments: b.segments ?? [b.anticipatedInput],
              probability: probabilities[b.intent] ?? 0,
              estimatedPreparationMs: b.estimatedPreparationMs, estimatedSavedMs: b.estimatedSavedMs })),
            budget: { maxBranches: 2, maxDraftTokens: config.maxDraftTokens,
              totalDraftTokens: config.branchTree.totalDraftTokens, preparationMs: config.budgetMs,
              computePrice: config.computePrice } });
          selectedBranches = allocation.allocations.map(a => {
            tokenLimits.set(a.intent, a.maxDraftTokens);
            const branch = branches.find(b => b.intent === a.intent)!;
            return Object.freeze({ ...branch, anticipatedInput: a.hypothesisPrefix });
          });
        }
        const eligible = sendReply ? selectedBranches.filter(branch => config.branches.some(b => b.intent === branch.intent && b.firstReply === 'auditory-only')) : [];
        const replyBranch = eligible.length === 1 ? eligible[0] : undefined;
        // An auditory-only slot can consider the actual open words without assuming a catalogue prediction.
        const openPreview = config.functionalFloor && replyBranch && !replyBranch.anticipatedInput.startsWith(r.text!);
        if (openPreview) selectedBranches = selectedBranches.map(b => b !== replyBranch ? b : { ...b, anticipatedInput: r.text! });
        const projection = createSelfProjection();
        projection.setExternal('auditory', JSON.stringify([binding, r.speech_on, r.job_id]), { addressed: 'unknown' });
        const abort = new AbortController(), timeout = AbortSignal.timeout(Math.max(1, (learned ? Math.ceil(cutoffMs - at) : Math.floor(deadline - at))));
        const adapter = createNativeVllmAdapter({ endpoint: config.endpoint, model: config.model, targetKey: config.targetKey,
          vocabularySize: config.vocabularySize, ...(replyBranch ? { draftContent: true as const } : {}),
          buildDraft: request => ({
            messages: [{ role: 'system', content: protocol },
              ...(earlySleep && earlyInstruction ? [{ role: 'system', content: earlyInstruction }, earlySleep.message] : []),
              { role: 'user', content: JSON.stringify({
                now: { hearing: { heard_so_far: request.partialInput, stage: 'partial', addressed: 'unknown', lang: latest.lang, lang_source: 'text_guess' } },
                ...(openPreview && request.intent === replyBranch?.intent ? {} : {
                  provisional_hypothesis: { intent: request.intent, possible_continuation: request.anticipatedInput,
                    meaning: 'Unconfirmed possibility only, not final heard words, permission or a completed user turn.' } }),
              }) }],
            max_tokens: tokenLimits.get(request.intent) ?? config.maxDraftTokens, temperature: 0, top_p: 1,
            chat_template_kwargs: { enable_thinking: config.requestRecipe.thinking !== 'off',
              medium_effort: config.requestRecipe.thinking === 'medium' }, response_format: format,
          }),
          buildTarget: () => { throw new Error('AUDITORY_NO_SECOND_TARGET'); },
        });
        let owned!: Episode;
        const turn = createPreparationTurn({ requestId: randomUUID(), targetKey: config.targetKey, forecast,
          readState: projection.read, budgetMs: config.budgetMs, computePrice: config.computePrice,
          ...(hypotheses && learned ? { listening: { cutoffMs,
            ...(policy?.switchDrainMs === undefined ? {} : { switchDrainMs: policy.switchDrainMs }),
            current: (now: number) => ({ text: latest.text!, probabilities: hypotheses.probabilities(now) }),
            estimatedMs: (branch: Branch) => learned.costs.get(branch.intent)!.estimateMs,
            recordCost: (intent: string, elapsed: number, completed: boolean) => learned.costs.get(intent)!.observe(elapsed, completed),
          } } : {}),
          ttlMs: Math.max(1, deadline - processClock()), maxDraftTokens: config.maxDraftTokens,
          prepareDraft: (request, signal) => {
            if (!owned.accepting || busy() || !owned.link.current() || (waking && !waking.current()) || processClock() >= cutoffMs)
              return Promise.reject(new Error('AUDITORY_BACKGROUND_STOPPED'));
            const limit = tokenLimits.get(request.intent) ?? config.maxDraftTokens;
            const observation = latest, combined = AbortSignal.any([signal, abort.signal, timeout]);
            return adapter.prepareDraft(request, combined).then(result => {
              if (result.tokens.length > limit) throw new Error('AUDITORY_DRAFT_ALLOCATION_EXCEEDED');
              if (replyBranch?.intent === request.intent && result.content && request.partialInput === observation.text
                && request.anticipatedInput.startsWith(request.partialInput) && episode === owned && owned.accepting && owned.replyEligible && !owned.reply && !owned.floor
                && !combined.aborted && latest === observation && owned.link.current() && (!waking || waking.current())
                && processClock() < cutoffMs) {
                const preference = config.functionalFloor ? readListeningHead(result.content, config.visual) : null;
                const voice = config.functionalFloor ? preference?.voice : readDraftFirstReply(result.content, config.visual);
                if (!preference && !voice) return result;
                const scope = { iface: FIRST_REPLY_PREPARATION_IFACE, body_id: owned.link.bodyId, session: owned.link.session,
                  job_id: observation.job_id, speech_on: observation.speech_on, t_observed: observation.t_observed, proposal: randomBytes(16).toString('hex') };
                const anticipated = request.anticipatedInput === request.partialInput ? {} : {
                  expected_heard_sha256: createHash('sha256').update(request.anticipatedInput, 'utf8').digest('hex') };
                if (preference) {
                  const message = Object.freeze({ ...scope, kind: 'first_reply_stance' as const, stance: preference.stance, ...anticipated,
                    ...(preference.floorFunction && { floor_function: preference.floorFunction }) });
                  owned.floor = { message, final: request.anticipatedInput, consumed: false, announced: true };
                  if (!send(message) && owned.floor?.message === message) {
                    owned.floor.announced = false;
                    send({ ...scope, kind: 'drop_first_reply' }); // An ambiguous observer cannot authorize audio.
                  }
                }
                // Sending a stance may synchronously withdraw the proposal or replace its owner.
                if (voice && (!config.functionalFloor || (episode === owned && owned.replyEligible && owned.floor
                  && owned.floor.announced && owned.floor.message.proposal === scope.proposal && !combined.aborted && owned.link.current()
                  && waking?.current() && processClock() < cutoffMs))) {
                  const { iface, ...source } = scope;
                  const message = Object.freeze({ iface, kind: 'prepare_first_reply' as const, ...source, ...voice,
                    ...anticipated });
                  owned.reply = { message, intent: request.intent, final: request.anticipatedInput, tokens: result.tokens, expiresAtMs: owned.deadline, selectedFor: null };
                  if (!send(message) && owned.reply?.message === message) {
                    if (!owned.floor) invalidateReply(owned);
                    else {
                      // A transport miss revokes the shared remote proposal, not the model's private preference.
                      delete owned.reply; owned.floor.announced = false;
                      send({ ...scope, kind: 'drop_first_reply' });
                    }
                  }
                }
              }
              return result;
            });
          } });
        owned = { link: current, previewText:r.text!, speechOn: r.speech_on, jobId: r.job_id, observed: r.t_observed, deadline,
          accepting: true, abort, turn, finalText: null, requestId: null, expiry: null, allocation, replyEligible: replyBranch !== undefined,
          ...(earlySleep && physiology && waking ? { earlyState: { content: earlySleep.message.content, recommendation: physiology.recommendation, waking } } : {}) };
        episode = owned;
        // Expiry also releases the completed RAM hint when no subsequent event arrives.
        owned.expiry = setTimeout(() => { if (episode === owned) drop(); }, Math.max(1, Math.ceil(deadline - processClock())));
        owned.expiry.unref();
        let running = false, pending: { value: Advisory; observedAtMs: number } | undefined;
        const prepare = (value: Advisory, observedAtMs: number) => {
          if (episode !== owned || !owned.accepting || !owned.link.current() || processClock() >= cutoffMs) return;
          if (running) { pending = { value, observedAtMs }; return; }
          running = true;
          void turn.prepare({ text: value.text!, features: features(value.text!), observedAtMs }, selectedBranches)
            .catch(() => { if (episode === owned) drop(); }).finally(() => {
              running = false;
              const queued = pending; pending = undefined;
              if (queued) prepare(queued.value, queued.observedAtMs);
            });
        };
        if (hypotheses && learned) {
          owned.revise = (value, observedAtMs) => {
            if (!updateForecast(value, observedAtMs, 'revision')) return;
            latest = value; owned.previewText=value.text!; owned.observed = value.t_observed; owned.jobId = value.job_id;
            if (config.functionalFloor) owned.replyEligible = replyBranch !== undefined;
            turn.reconsider(selectedBranches);
            prepare(value, observedAtMs);
          };
          owned.recordFinal = () => learned.final.observe(Math.max(0, processClock() - at), true);
        }
        const expected = openPreview ? r.text! : replyBranch?.anticipatedInput;
        if (config.conditionalFirstReply && beginConditional && replyBranch && expected?.startsWith(r.text!) && waking && stateSource
          && chooseBranches(selectedBranches, hypotheses?.probabilities(at) ?? forecast.probabilities(features(r.text!)),
            Math.min(config.budgetMs, Math.max(0, cutoffMs - at)), config.computePrice).some(row=>row.branch.intent===replyBranch.intent)) {
          const sourceLive = () => !closed && owned.link.current() && waking.current() && processClock() < owned.deadline;
          const conditional = createConditionalFirstClause({
            preview:r.text!, expected, current:sourceLive,
            selected(requestId,speech) {
              if (episode !== owned || !owned.replyEligible || !sourceLive()) return;
              const scope = {iface:FIRST_REPLY_PREPARATION_IFACE, body_id:current.bodyId, session:current.session,
                job_id:r.job_id, speech_on:r.speech_on, t_observed:r.t_observed, proposal:randomBytes(16).toString('hex')};
              const anticipated=r.text===expected?{}:{expected_heard_sha256:createHash('sha256').update(expected,'utf8').digest('hex')};
              const message = Object.freeze({...scope,...anticipated,kind:'first_reply_stance' as const,stance:speech?'willing' as const:'silent' as const,
                ...(speech && {floor_function:speech.floorFunction})});
              owned.floor={message,final:expected,announced:true,consumed:false};
              if (!send(message)) {
                if (owned.floor?.message===message) {owned.floor.announced=false;send({...scope,kind:'drop_first_reply'});}
                return;
              }
              if (!speech || episode!==owned || owned.floor?.message!==message || !owned.replyEligible || !sourceLive()) return;
              const {iface,...source}=scope;
              const preparation=Object.freeze({iface,kind:'prepare_first_reply' as const,...source,...speech.voice,
                ...anticipated});
              owned.reply={message:preparation,intent:replyBranch.intent,final:expected,tokens:[],expiresAtMs:owned.deadline,selectedFor:requestId};
              if (!send(preparation) && owned.reply?.message===preparation) {
                delete owned.reply;owned.floor.announced=false;send({...scope,kind:'drop_first_reply'});
              }
            },
            final(requestId,hearing) {
              const target=owned.finalTrigger, view=captureSleepPhysiologyView(stateSource.read());
              if (episode !== owned || !owned.replyEligible || owned.finalText!==expected || !target || hearing.kind!=='heard'
                || target.ref.body_id!==hearing.ref.body_id || target.ref.session!==hearing.ref.session || target.ref.seq!==hearing.ref.seq
                || !splitWakingSleepState(view,processClock()) || view.recommendation!==owned.earlyState?.recommendation || !sourceLive()) return null;
              const snapshot=port.capture();
              if (!containsFinalHeard(snapshot.text,expected) || !snapshot.current() || !snapshot.timeCurrent() || !sourceLive()) return null;
              owned.requestId=requestId;if (owned.floor) owned.floor.consumed=true;
              return snapshot;
            },
          });
          owned.conditional=conditional;
          conditional.signal.addEventListener('abort',()=>{if (episode===owned && owned.conditional===conditional) invalidateReply(owned);},{once:true});
          if (beginConditional(conditional)) return; // The original formal N replaces this speculative allocation.
          delete owned.conditional;conditional.cancel();
        }
        prepare(r, bounds.lo * 1000);
      } catch { drop(); }
    },
    afterReceive(result: IngressResult, record: unknown): void {
      if (closed || link() === null || episode === null) return;
      const owner = episode;
      try {
        const heard = decodeEdgeRecord(record);
        if (heard.kind !== 'observed' || heard.sense !== 'mic') return;
        if (heard.body_id !== owner.link.bodyId || heard.session !== owner.link.session) return;
        if (heard.t_start !== owner.speechOn) { if (heard.t_start > owner.speechOn) drop(); return; }
        if (heard.stage !== 'final') return;
        const confirmed = owner.conditional?.heard();
        if (confirmed && result.outcome === 'DUPLICATE' && confirmed.ref.body_id === heard.body_id
          && confirmed.ref.session === heard.session && confirmed.ref.seq === heard.seq && owner.finalText === heard.content) return;
        stop();
        if (episode !== owner) return;
        if (result.outcome !== 'ADMITTED' || result.salient !== 'heard' || heard.self_output
          || heard.retain !== 'text' || heard.addressed.value !== 'to_her' || heard.content === null
          || heard.clock !== 'edge-mono') { drop(); return; }
        const trigger = config.firstReply ? readDirectedHearing(result) : undefined;
        const firstTrigger = trigger && trigger !== 'partial' && trigger.ref.body_id === heard.body_id
          && trigger.ref.session === heard.session && trigger.ref.seq === heard.seq && owner.finalText === null ? trigger : undefined;
        if (firstTrigger) owner.finalTrigger = firstTrigger;
        if (owner.finalText === null) owner.recordFinal?.();
        owner.finalText = heard.content;
        if (config.firstReply && (!firstTrigger || (owner.reply && owner.reply.final !== heard.content)
          || (owner.floor && owner.floor.final !== heard.content))) invalidateReply(owner);
      } catch { if (episode === owner) drop(); }
    },
    select, interrupt,
    allocation(): BranchTreePlan | null { return episode?.allocation ?? null; },
    close(): void { closed = true; drop(); },
  });
}
