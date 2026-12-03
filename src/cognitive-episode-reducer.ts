import type { SourceRef } from './contracts.ts';
import type { AnchoredLiveDeliverySnapshot } from './live-choice-host.ts';
import type { AnchoredReceiptContextEntry as ReceiptContextEntry } from './anchored-published-memory-live-choice-host.ts';
import type { SpeechMemoryCandidate } from './speech-memory-candidate.ts';
import type { LiveChoiceInput, LocalDeliveryResult } from './chat-live-transport.ts';
import type { InboxIdentity } from './text-instance-inbox-journal.ts';
import { inboxIdentity } from './text-instance-inbox-journal-format.ts';
import { liveText } from './live-choice-wire.ts';

/** A bounded, deterministic calculation over already admitted native facts. No I/O or authority. */
export const EPISODE_LIMITS = Object.freeze({ cycles: 64, episodes: 32, obligations: 32,
  inputs: 8, changes: 8, contextRefs: 64, textBytes: 512, terms: 64, projectionBytes: 16_384 });
type NativeCycle = NonNullable<AnchoredLiveDeliverySnapshot['lastCycle']>;
export type EpisodeNativeSource = Readonly<{
  kind: 'LIVE_INPUT_VOLATILE'; serverEpoch: string; roomEpoch: string; clientMessageId: string; messageId: string;
}> | Readonly<{ kind: 'DURABLE_INBOX_INPUT'; journalId: string; identity: InboxIdentity }>
  | Readonly<{ kind: 'PUBLIC_OFFER'; serverEpoch: string; roomEpoch: string; operationId: string }>;
export type EpisodeInput = Readonly<{ kind: 'taken-input' | 'selected-memory';
  ref: Readonly<SourceRef>; text: string }>;
export type EpisodeObligationChange = Readonly<{ key: string; kind: 'question' | 'commitment';
  action: 'open' | 'resolve'; basis: 'taken-input' | 'public-expression';
  text: string; refs: readonly Readonly<SourceRef>[]; nativeSource?: EpisodeNativeSource }>;
export type EpisodeCycleEvent = Readonly<{
  /** The original host cycle and its associated receipt entry, from one fixed native owner. */
  cycle: NativeCycle; receipt: ReceiptContextEntry;
  /** Original consumed context dependency refs, including memory used by THINK. No private note body. */
  contextRefs: readonly Readonly<SourceRef>[];
  /** Only inputs actually consumed in this cycle, resolved under the original Store/grant/TTL. */
  inputs: readonly EpisodeInput[];
  /** The actual native taken input; its identity is not a Store SourceRef. */
  nativeInput?: LiveChoiceInput;
  /** Original committed public expression, not a model draft or THINK content. */
  publicExpression?: Readonly<{ cycleId: string; text: string; refs: readonly Readonly<SourceRef>[];
    delivery?: Readonly<Pick<LocalDeliveryResult, 'serverEpoch' | 'roomEpoch' | 'operationId'>> }>;
  /** Explicit source-grounded questions/commitments/resolutions. Never inferred from an ACK. */
  obligations?: readonly EpisodeObligationChange[];
  /** Original operation's candidate; composition owns its exact cycle/operation association. */
  speech?: SpeechMemoryCandidate;
}>;
export type EpisodeAntecedent = Readonly<{ ordinal: number; kind: EpisodeInput['kind'] | 'public-expression';
  text: string; refs: readonly Readonly<SourceRef>[]; nativeSource?: EpisodeNativeSource }>;
export type EpisodeObligation = Readonly<{ key: string; kind: 'question' | 'commitment'; text: string;
  refs: readonly Readonly<SourceRef>[]; openedAt: number; lastObservedAt: number;
  basis: EpisodeObligationChange['basis']; publicOffer: ReceiptContextEntry['offerResult']; nativeSource?: EpisodeNativeSource }>;
export type EpisodeFeatures = Readonly<{ inputTaken: number; selected: number; publicAttempt: number;
  clientAck: number; durableAck: number; receiptUnknown: number; speechUnknown: number;
  openQuestions: number; openCommitments: number; novelty: number; salience: number;
  noveltyDelta: number; salienceDelta: number }>;
export type CognitiveEpisode = Readonly<{
  ordinal: number; cycleId: string; inputTaken: boolean;
  selection: ReceiptContextEntry['selection']; choice: string | null;
  publicOffer: ReceiptContextEntry['offerResult']; clientAck: ReceiptContextEntry['clientAck'];
  durableState: ReceiptContextEntry['durableState'];
  readByPersonOrSubject: 'NOT_ESTABLISHED'; physicalSettlement: 'NOT_EXPOSED';
  speech: Readonly<{ outcome: SpeechMemoryCandidate['outcome']; playedPrefix: 'UNKNOWN';
    historyExposure: 'UNKNOWN'; userAudibility: 'NOT_EVALUATED' }> | null;
  antecedents: readonly EpisodeAntecedent[]; opened: number; resolved: number; unmatchedResolutions: number;
  features: EpisodeFeatures;
}>;
export type EpisodeOutcomeFacts = Readonly<Pick<CognitiveEpisode, 'ordinal' | 'selection' | 'choice' | 'publicOffer'
  | 'clientAck' | 'durableState' | 'speech' | 'readByPersonOrSubject' | 'physicalSettlement'>>;
export type RankedEpisodeAntecedent = EpisodeAntecedent & Readonly<{ score: number }>;
export type EpisodeProjection = Readonly<{
  kind: 'EPISODE_CONTEXT'; semantics: 'HISTORICAL_PROJECTION_NOT_PERMISSION';
  throughOrdinal: number; missingCycles: number; evictedEpisodes: number; droppedObligations: number;
  omittedAntecedents: number; omittedObligations: number;
  antecedents: readonly RankedEpisodeAntecedent[]; obligations: readonly EpisodeObligation[];
  /** Exact original facts for selected antecedents, joined by ordinal; no guessed dialogue history. */
  outcomes: readonly EpisodeOutcomeFacts[];
  learningFeatures: EpisodeFeatures | null;
  /** Store dependency closure only. Original native-input/output lifetimes remain owned by the caller. */
  dependencyRefs: readonly Readonly<SourceRef>[];
}>;
export type EpisodeAdvanceResult = Readonly<{ kind: 'APPLIED'; episode: CognitiveEpisode }>
  | Readonly<{ kind: 'IGNORED'; reason: 'NON_MONOTONIC' | 'DUPLICATE_CYCLE' | 'CAPACITY' }>;
export type CognitiveEpisodeReducer = Readonly<{
  advance(event: EpisodeCycleEvent): EpisodeAdvanceResult;
  project(query: Readonly<{ text: string; maxItems?: number; maxBytes?: number }>): EpisodeProjection
    | Readonly<{ kind: 'BUDGET_EXCEEDED'; minimumBytes: number }>;
}>;

function requireValue(ok: unknown): asserts ok { if (!ok) throw new Error('INVALID_EPISODE_INPUT'); }
function integer(n: number, min: number, max: number): number {
  requireValue(Number.isSafeInteger(n) && n >= min && n <= max); return n;
}
function boundedText(s: string, max: number = EPISODE_LIMITS.textBytes): string {
  requireValue(typeof s === 'string' && s.trim().length > 0 && Buffer.byteLength(s, 'utf8') <= max);
  return s;
}
function nativeText(s: string): string {
  requireValue(liveText(s)); return s;
}
function refKey(ref: Readonly<SourceRef>): string { return JSON.stringify([ref.id, ref.revision]); }
function copyRef(ref: Readonly<SourceRef>): Readonly<SourceRef> {
  return Object.freeze({ id: boundedText(ref.id, 128), revision: integer(ref.revision, 0, Number.MAX_SAFE_INTEGER) });
}
function refsOf(refs: readonly Readonly<SourceRef>[]): readonly Readonly<SourceRef>[] {
  const distinct = new Map<string, Readonly<SourceRef>>();
  for (const ref of refs) { const copy = copyRef(ref); distinct.set(refKey(copy), copy); }
  return Object.freeze([...distinct.values()]);
}
function copyNativeSource(source: EpisodeNativeSource): EpisodeNativeSource {
  if (source.kind === 'DURABLE_INBOX_INPUT') return Object.freeze({ kind: source.kind,
    journalId: boundedText(source.journalId, 128), identity: inboxIdentity(source.identity) });
  requireValue(source.kind === 'LIVE_INPUT_VOLATILE' || source.kind === 'PUBLIC_OFFER');
  const binding = { kind: source.kind, serverEpoch: boundedText(source.serverEpoch, 128), roomEpoch: boundedText(source.roomEpoch, 128) };
  return source.kind === 'LIVE_INPUT_VOLATILE'
    ? Object.freeze({ ...binding, kind: source.kind, clientMessageId: boundedText(source.clientMessageId, 128), messageId: boundedText(source.messageId, 128) })
    : Object.freeze({ ...binding, kind: source.kind, operationId: boundedText(source.operationId, 128) });
}
function nativeInputSource(input: LiveChoiceInput): EpisodeNativeSource {
  if (input.kind === 'LIVE_INPUT_VOLATILE') return copyNativeSource(input);
  requireValue(input.kind === 'DURABLE_INBOX_INPUT');
  return copyNativeSource({ kind: input.kind, journalId: input.journalId, identity: {
    scope: input.input.scope, source: input.input.source, clientMessageId: input.input.clientMessageId } });
}
/** Surface lexical matching only: Unicode normalization, Latin words and adjacent CJK/kana bigrams. */
function terms(text: string): Set<string> {
  const normalized = text.normalize('NFKC').toLowerCase()
    .replace(/([\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]+)/gu, ' $1 '), out = new Set<string>();
  for (const token of normalized.match(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]+|[\p{L}\p{N}_]+/gu) ?? []) {
    const chars = [...token];
    if (/^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u.test(token)) {
      if (chars.length === 1) out.add(token);
      for (let i = 1; i < chars.length; i++) { if (out.size < EPISODE_LIMITS.terms) out.add(chars[i - 1]! + chars[i]!); }
    } else if (out.size < EPISODE_LIMITS.terms) out.add(token);
    if (out.size >= EPISODE_LIMITS.terms) break;
  }
  return out;
}
function overlap(a: Set<string>, b: Set<string>): number {
  if (a.size === 0) return 0;
  let matched = 0; for (const term of a) if (b.has(term)) matched++;
  return matched / a.size;
}
function bytes(value: unknown): number { return Buffer.byteLength(JSON.stringify(value), 'utf8'); }

export function createCognitiveEpisodeReducer(options: Readonly<{ maxEpisodes?: number; maxObligations?: number }> = {}): CognitiveEpisodeReducer {
  const maxEpisodes = integer(options.maxEpisodes ?? 16, 1, EPISODE_LIMITS.episodes);
  const maxObligations = integer(options.maxObligations ?? 16, 1, EPISODE_LIMITS.obligations);
  let episodes: CognitiveEpisode[] = [], obligations = new Map<string, EpisodeObligation>();
  const cycleIds = new Set<string>(), dependencies = new Map<string, Readonly<SourceRef>>();
  let ordinal = 0, missingCycles = 0, evictedEpisodes = 0, droppedObligations = 0;

  function advance(event: EpisodeCycleEvent): EpisodeAdvanceResult {
    const r = event.receipt, next = integer(r.ordinal, 1, Number.MAX_SAFE_INTEGER);
    if (next <= ordinal) return Object.freeze({ kind: 'IGNORED', reason: 'NON_MONOTONIC' });
    const c = event.cycle, cycleId = boundedText(c.cycleId, 128);
    if (cycleIds.has(cycleId)) return Object.freeze({ kind: 'IGNORED', reason: 'DUPLICATE_CYCLE' });
    if (cycleIds.size === EPISODE_LIMITS.cycles) return Object.freeze({ kind: 'IGNORED', reason: 'CAPACITY' });
    const decision = c.result;
    const choice = decision.kind === 'DECIDED' ? decision.choice : decision.kind === 'UNKNOWN' ? null : decision.option;
    const chosenOffer = decision.kind === 'DECIDED' || decision.kind === 'SELECTED' ? decision.delivery?.kind ?? null : null;
    // The anchored adapter may observe a real offer/ACK before a later decision timeout/commit failure.
    const offer = r.offerResult;
    requireValue(decision.cycleId === cycleId && r.mode === c.mode && r.selection === decision.kind
      && r.input === (c.inputTaken ? 'TAKEN' : 'NOT_TAKEN') && (decision.kind === 'UNKNOWN' || offer === chosenOffer)
      && (decision.kind === 'DECIDED' ? r.choice === choice : r.choice === null)
      && (decision.kind === 'SELECTED' || decision.kind === 'REFUSED' ? r.option === choice : r.option === undefined));
    const isThink = decision.kind === 'SELECTED' && choice === 'THINK';
    requireValue(!isThink || offer === null);
    // V4 may take a real input before selecting THINK. Only old no-take THINK skips input reads.
    const readInputs = !isThink || c.inputTaken;
    requireValue(Array.isArray(event.contextRefs) && event.contextRefs.length <= EPISODE_LIMITS.contextRefs);
    const antecedents: EpisodeAntecedent[] = [], incomingRefs = [...refsOf(event.contextRefs)];
    const takenKeys = new Set<string>(), publicKeys = new Set<string>();
    let speech: CognitiveEpisode['speech'] = null;
    const pending = new Map(obligations);
    let opened = 0, resolved = 0, unmatchedResolutions = 0;
    if (readInputs) {
      requireValue(Array.isArray(event.inputs) && event.inputs.length <= EPISODE_LIMITS.inputs);
      for (const input of event.inputs) {
        requireValue(input.kind === 'selected-memory' || (input.kind === 'taken-input' && c.inputTaken));
        const refs = refsOf([input.ref]); incomingRefs.push(...refs);
        if (input.kind === 'taken-input') takenKeys.add(refKey(refs[0]!));
        antecedents.push(Object.freeze({ ordinal: next, kind: input.kind, text: boundedText(input.text), refs }));
      }
      const native = event.nativeInput;
      if (native !== undefined) {
        requireValue(c.inputTaken);
        const nativeSource = nativeInputSource(native);
        const text = native.kind === 'LIVE_INPUT_VOLATILE' ? native.text : native.input.text;
        antecedents.push(Object.freeze({ ordinal: next, kind: 'taken-input', text: nativeText(text),
          refs: Object.freeze([]), nativeSource }));
      }
    }
    if (!isThink) {
      const expression = event.publicExpression;
      if (expression !== undefined) {
        requireValue(expression.cycleId === cycleId && ['PUBLIC_TEXT', 'SPEAK', 'ASK'].includes(choice ?? '')
          && (decision.kind === 'SELECTED' || decision.kind === 'DECIDED') && offer !== null);
        requireValue(expression.refs.length <= 16);
        let nativeSource: EpisodeNativeSource | undefined;
        if (expression.delivery !== undefined) {
          const actual = decision.kind === 'SELECTED' || decision.kind === 'DECIDED' ? decision.delivery : null;
          requireValue(actual !== null && (actual.kind === 'UNKNOWN' || actual.kind === 'CLIENT_REPORTED_RECEIVED')
            && expression.delivery.operationId === actual.operationId && expression.delivery.serverEpoch === actual.serverEpoch
            && expression.delivery.roomEpoch === actual.roomEpoch);
          nativeSource = copyNativeSource({ kind: 'PUBLIC_OFFER', serverEpoch: expression.delivery.serverEpoch,
            roomEpoch: expression.delivery.roomEpoch, operationId: expression.delivery.operationId });
        }
        requireValue(expression.refs.length > 0 || nativeSource !== undefined);
        const refs = refsOf(expression.refs); incomingRefs.push(...refs);
        for (const ref of refs) publicKeys.add(refKey(ref));
        antecedents.push(Object.freeze({ ordinal: next, kind: 'public-expression', text: nativeText(expression.text), refs,
          ...(nativeSource === undefined ? {} : { nativeSource }) }));
      }
      const candidate = event.speech;
      if (candidate !== undefined) {
        requireValue(candidate.kind === 'speech-memory-candidate' && candidate.semantics === 'HISTORICAL_ONLY_NOT_PERMISSION'
          && candidate.playedPrefix === 'UNKNOWN' && candidate.historyExposure === 'UNKNOWN'
          && candidate.userAudibility === 'NOT_EVALUATED' && candidate.expression.sourceRefs.length <= 16);
        requireValue(['failed_before_dispatch', 'cancelled_before_dispatch', 'backend_completed_reported',
          'stopped_reported', 'unknown_after_dispatch'].includes(candidate.outcome));
        incomingRefs.push(...refsOf(candidate.expression.sourceRefs));
        speech = Object.freeze({ outcome: candidate.outcome, playedPrefix: 'UNKNOWN', historyExposure: 'UNKNOWN', userAudibility: 'NOT_EVALUATED' });
      }
    }
    if (readInputs) {
      const changes = event.obligations ?? [];
      requireValue(Array.isArray(changes) && changes.length <= EPISODE_LIMITS.changes);
      const changed = new Set<string>();
      for (const change of changes) {
        const key = boundedText(change.key, 128), text = boundedText(change.text);
        requireValue(!changed.has(key) && ['question', 'commitment'].includes(change.kind)
          && ['open', 'resolve'].includes(change.action) && ['taken-input', 'public-expression'].includes(change.basis)
          && change.refs.length <= 16);
        changed.add(key);
        const refs = refsOf(change.refs), allowed = change.basis === 'taken-input' ? takenKeys : publicKeys;
        requireValue(refs.every(ref => allowed.has(refKey(ref))));
        const nativeSource = change.nativeSource === undefined ? undefined : copyNativeSource(change.nativeSource);
        const spans = antecedents.filter(item => item.kind === change.basis && item.text.includes(text));
        const nativeMatches = nativeSource !== undefined && spans.some(item => item.nativeSource !== undefined
          && JSON.stringify(item.nativeSource) === JSON.stringify(nativeSource));
        requireValue(nativeSource === undefined || nativeMatches);
        requireValue(refs.length === 0 ? nativeMatches
          : spans.some(item => item.refs.some(ref => refs.some(candidate => refKey(candidate) === refKey(ref)))));
        const previous = pending.get(key);
        if (previous) requireValue(previous.kind === change.kind);
        if (change.action === 'resolve') {
          if (previous) { pending.delete(key); resolved++; } else unmatchedResolutions++;
        } else {
          if (!previous) opened++;
          pending.set(key, Object.freeze({ key, kind: change.kind, text,
            refs: refsOf([...(previous?.refs ?? []), ...refs]), openedAt: previous?.openedAt ?? next,
            lastObservedAt: next, basis: change.basis, publicOffer: change.basis === 'public-expression' ? offer : null,
            ...(nativeSource === undefined ? {} : { nativeSource }) }));
        }
      }
    }
    // Retain commitments before questions, then most recently observed; loss is explicitly counted.
    const kept = [...pending.values()].sort((a, b) => Number(b.kind === 'commitment') - Number(a.kind === 'commitment')
      || b.lastObservedAt - a.lastObservedAt || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
    const lost = Math.max(0, kept.length - maxObligations);
    const nextObligations = new Map(kept.slice(0, maxObligations).map(item => [item.key, item]));
    const vocabulary = terms(antecedents.map(item => item.text).join(' '));
    const previousVocabulary = episodes.map(item => terms(item.antecedents.map(a => a.text).join(' ')));
    let novelty = 0;
    for (const word of vocabulary) novelty += 1 / (1 + previousVocabulary.filter(set => set.has(word)).length);
    novelty = vocabulary.size ? novelty / vocabulary.size : 0;
    const unknown = decision.kind === 'UNKNOWN' || r.offerResult === 'UNKNOWN' || r.durableState === 'unknown';
    const salience = Math.min(1, .4 * novelty + .35 * Number(opened > 0 || resolved > 0)
      + .15 * Number(c.inputTaken) + .1 * Number(unknown || speech?.outcome === 'unknown_after_dispatch'));
    const previous = episodes.at(-1)?.features;
    const features: EpisodeFeatures = Object.freeze({ inputTaken: Number(c.inputTaken),
      selected: Number(decision.kind === 'SELECTED' || decision.kind === 'DECIDED'),
      publicAttempt: Number(offer !== null), clientAck: Number(r.clientAck !== 'NOT_OBSERVED'),
      durableAck: Number(r.durableReconcile === 'ACKNOWLEDGED_RECORDED'), receiptUnknown: Number(unknown),
      speechUnknown: Number(speech !== null),
      openQuestions: [...nextObligations.values()].filter(o => o.kind === 'question').length / maxObligations,
      openCommitments: [...nextObligations.values()].filter(o => o.kind === 'commitment').length / maxObligations,
      novelty, salience, noveltyDelta: novelty - (previous?.novelty ?? 0), salienceDelta: salience - (previous?.salience ?? 0) });
    const episode: CognitiveEpisode = Object.freeze({ ordinal: next, cycleId, inputTaken: c.inputTaken,
      selection: r.selection, choice, publicOffer: r.offerResult, clientAck: r.clientAck, durableState: r.durableState,
      readByPersonOrSubject: 'NOT_ESTABLISHED', physicalSettlement: 'NOT_EXPOSED', speech,
      antecedents: Object.freeze(antecedents), opened, resolved, unmatchedResolutions, features });
    // Commit only after the complete event has been checked/calculated. Never run an effect on ingestion.
    obligations = nextObligations; droppedObligations += lost;
    missingCycles += next - ordinal - 1; ordinal = next; cycleIds.add(cycleId);
    for (const ref of incomingRefs) dependencies.set(refKey(ref), ref);
    episodes.push(episode);
    if (episodes.length > maxEpisodes) { episodes.shift(); evictedEpisodes++; }
    return Object.freeze({ kind: 'APPLIED', episode });
  }

  function project(query: Readonly<{ text: string; maxItems?: number; maxBytes?: number }>): ReturnType<CognitiveEpisodeReducer['project']> {
    requireValue(typeof query.text === 'string' && Buffer.byteLength(query.text, 'utf8') <= 512);
    const maxItems = integer(query.maxItems ?? 8, 1, 32), maxBytes = integer(query.maxBytes ?? 8192, 1024, EPISODE_LIMITS.projectionBytes);
    const sought = terms(query.text);
    const candidates = episodes.flatMap(episode => episode.antecedents.map(item => ({ item,
      score: 4 * overlap(sought, terms(item.text)) + episode.features.salience + .25 / (1 + ordinal - episode.ordinal) })))
      .sort((a, b) => b.score - a.score || b.item.ordinal - a.item.ordinal);
    const rankedObligations = [...obligations.values()].sort((a, b) =>
      (4 * overlap(sought, terms(b.text)) + Number(b.kind === 'commitment'))
      - (4 * overlap(sought, terms(a.text)) + Number(a.kind === 'commitment'))
      || b.lastObservedAt - a.lastObservedAt || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
    const chosenAntecedents: RankedEpisodeAntecedent[] = [], chosenObligations: EpisodeObligation[] = [];
    const dependencyRefs = Object.freeze([...dependencies.values()]);
    const result = (): EpisodeProjection => Object.freeze({ kind: 'EPISODE_CONTEXT', semantics: 'HISTORICAL_PROJECTION_NOT_PERMISSION',
      throughOrdinal: ordinal, missingCycles, evictedEpisodes, droppedObligations,
      omittedAntecedents: candidates.length - chosenAntecedents.length, omittedObligations: rankedObligations.length - chosenObligations.length,
      antecedents: Object.freeze([...chosenAntecedents]), obligations: Object.freeze([...chosenObligations]),
      outcomes: Object.freeze(episodes.filter(episode => chosenAntecedents.some(item => item.ordinal === episode.ordinal))
        .map(episode => Object.freeze({ ordinal: episode.ordinal, selection: episode.selection, choice: episode.choice,
          publicOffer: episode.publicOffer, clientAck: episode.clientAck, durableState: episode.durableState,
          speech: episode.speech, readByPersonOrSubject: episode.readByPersonOrSubject, physicalSettlement: episode.physicalSettlement }))),
      learningFeatures: episodes.at(-1)?.features ?? null, dependencyRefs });
    const minimumBytes = bytes(result());
    if (minimumBytes > maxBytes) return Object.freeze({ kind: 'BUDGET_EXCEEDED', minimumBytes });
    // Reserve at least one slot for an antecedent when both kinds of context exist.
    const obligationSlots = candidates.length > 0 && maxItems > 1 ? maxItems - 1 : maxItems;
    for (const item of rankedObligations) {
      if (chosenObligations.length === obligationSlots) break;
      chosenObligations.push(item); if (bytes(result()) > maxBytes) chosenObligations.pop();
    }
    const seenText = new Set<string>();
    for (const { item, score } of candidates) {
      if (chosenAntecedents.length + chosenObligations.length === maxItems) break;
      const key = JSON.stringify([item.kind, item.text, item.refs, item.nativeSource ?? null]); if (seenText.has(key)) continue;
      chosenAntecedents.push(Object.freeze({ ...item, score }));
      if (bytes(result()) > maxBytes) chosenAntecedents.pop(); else seenText.add(key);
    }
    return result();
  }
  return Object.freeze({ advance, project });
}
