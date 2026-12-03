import { citedContributors, citedSpans, describeEpisodeLeads, isEpisodeLead, planEpisodeRecall } from './episode-memory-recall.ts';
import type { ClaimCandidate, EpisodeContext, EpisodeNavigation, EpisodeQuestion } from './episode-memory-recall.ts';
import { estimateDayClaimQuote } from './day-claim-calibration.ts';
import type { SourceRef } from './contracts.ts';
import { memoryTraceRecords, traceTextDigest } from './memory-trace.ts';
import type { DialogueRecordRef, MemoryTrace, ToolRecordRef } from './memory-trace.ts';
import type { RetrievalSnapshot } from './retrieval-types.ts';
import { fields, integer, oneOf, parseJson, text } from './wf1-json.ts';

type Origin = ToolRecordRef | DialogueRecordRef;
type Memory = RetrievalSnapshot['selected'][number]['memory'];
export type DayClaimQuestion = Readonly<{ dayClaim: 1; subject: string; relation: string; day: string;
  source: Origin['percept']; basis?: 'note' | 'original' }>;
export type DayRecallQuestion = DayClaimQuestion | EpisodeQuestion;
type DayClaimReason = 'INVALID_QUESTION' | 'NO_GRANTED_MATCH' | 'NOT_RETRIEVED' | 'AMBIGUOUS' | 'UNRECORDED_ATTRIBUTE'
  | 'NO_LOOKUP_BUDGET' | 'ORIGINAL_NOT_AUTHORIZED' | 'SOURCE_UNAVAILABLE'
  | 'NO_EXACT_QUOTE' | 'APPROVED_NOTE' | 'EXACT_QUOTE';
type Witness = Readonly<{ ref: Readonly<SourceRef>; origin: Origin; itemId: number; publishedAtMs: number;
  validFromDay: string; validToDay: string | null }>;
export type DayClaimPrediction = Readonly<{
  event: 'CITED_RANGE_CONTAINS_APPROVED_STATEMENT_IF_ORIGINAL_READ'; probability: number | null;
  requestId: string; asOfMs: number; witness: Witness; statementUnits: number; statementSha256: string;
  citedRanges: number; matchingRanges: number; longerRanges: number;
}>;
type DayClaimAttribution = Readonly<{
  basis: 'APPROVED_NOTE' | 'CITED_ORIGINAL_WORDS';
  noteSemantics: Readonly<{ semanticKind: MemoryTrace['semanticKind']; polarity: MemoryTrace['semantics']['polarity'];
    modality: MemoryTrace['semantics']['modality']; qualification: MemoryTrace['qualification'] }>;
  worldTruth: 'NOT_VERIFIED';
}>;
export type DayClaimResult = Readonly<{
  requestId: string; requestAtMs: number; question: DayRecallQuestion | null; episode?: EpisodeContext;
  scope: 'CURRENT_GRANTED_PUBLICATIONS'; action: 'ANSWER' | 'LOOKUP' | 'RETAIN_UNKNOWN';
  outcome: 'ATTRIBUTED_NOTE' | 'ATTRIBUTED_QUOTE' | 'UNKNOWN'; reason: DayClaimReason;
  confidence: Readonly<{ event: 'APPROVED_NOTE_REPORTS_STATEMENT' | 'CITED_RANGE_CONTAINS_STATEMENT'; value: 1 }> | null;
  attribution: DayClaimAttribution | null;
  lookup: Readonly<{ budget: 0 | 1; attempts: 0 | 1; completedReads: 0 | 1 }>;
  preLookup: DayClaimPrediction | null; witness: Witness | null; statement: string | null;
  range: Readonly<{ unit: 'UTF8_BYTES'; startInclusive: number; endExclusive: number }> | null;
}>;
export type NativeDayClaimReader = Readonly<{ budget: 0 | 1; original(source: Origin, prediction: DayClaimPrediction): string }>;

/** Reserved spelling in the existing RECALL query. Ordinary free-text recall is unaffected. */
export function parseDayClaimQuery(query: string): DayRecallQuestion | 'INVALID' | null {
  if (!query.trimStart().startsWith('{') || !/"dayClaim"\s*:/.test(query)) return null;
  try {
    const parsed = parseJson(query, { bytes: 1024, depth: 2, nodes: 12, stringBytes: 256 });
    const episode = typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed) && parsed.dayClaim === 2;
    const raw = episode ? fields(parsed, ['dayClaim', 'cue', 'day'], ['source', 'relation', 'askedFor', 'basis', 'knownByMs'])
      : fields(parsed, ['dayClaim', 'subject', 'relation', 'day', 'source'], ['basis']);
    const day = text(raw.day, 10);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || new Date(day + 'T00:00:00Z').toISOString().slice(0, 10) !== day) return 'INVALID';
    if (episode) {
      const cue = text(raw.cue, 256);
      if (!cue.trim() || (raw.relation !== undefined && !text(raw.relation, 256).trim())) return 'INVALID';
      if (raw.askedFor !== undefined && !text(raw.askedFor, 256).trim()) return 'INVALID';
      return Object.freeze({ dayClaim: 2, cue, day,
        ...(raw.askedFor === undefined ? {} : { askedFor: text(raw.askedFor, 256) }),
        ...(raw.knownByMs === undefined ? {} : { knownByMs: integer(raw.knownByMs, 0) }),
        ...(raw.relation === undefined ? {} : { relation: text(raw.relation, 256) }),
        ...(raw.source === undefined ? {} : { source: oneOf(raw.source, ['heard', 'read', 'said', 'wrote'] as const) }),
        ...(raw.basis === undefined ? {} : { basis: oneOf(raw.basis, ['auto', 'note', 'original'] as const) }) });
    }
    if (raw.dayClaim !== 1) return 'INVALID';
    const subject = text(raw.subject, 256), relation = text(raw.relation, 256);
    if (!subject.trim() || !relation.trim()) return 'INVALID';
    return Object.freeze({ dayClaim: 1, subject, relation, day,
      source: oneOf(raw.source, ['heard', 'read', 'said', 'wrote'] as const),
      ...(raw.basis === undefined ? {} : { basis: oneOf(raw.basis, ['note', 'original'] as const) }) });
  } catch { return 'INVALID'; }
}

/** Confidence concerns the approved publication or a byte-identical quotation at this read.
 * The trace supplies the query's UTC validity interval and subject/relation interpretation.
 * A hearing is an ASR record. Neither source identity nor world truth is inferred here. */
export function decideDayClaim(requestId: string, requestAtMs: number, question: DayRecallQuestion | 'INVALID',
  granted: readonly Memory[], hits: readonly Readonly<SourceRef>[], reader: NativeDayClaimReader,
  navigation?: EpisodeNavigation): DayClaimResult {
  let witness: Witness | null = null, statement: string | null = null, range: DayClaimResult['range'] = null;
  let preLookup: DayClaimPrediction | null = null, episode: EpisodeContext | undefined;
  let attempts: 0 | 1 = 0, completedReads: 0 | 1 = 0;
  function result(reason: DayClaimReason, trace?: MemoryTrace): DayClaimResult {
    const note = reason === 'APPROVED_NOTE', quote = reason === 'EXACT_QUOTE';
    return Object.freeze({ requestId, requestAtMs, question: question === 'INVALID' ? null : question,
      ...(episode === undefined ? {} : { episode }), scope: 'CURRENT_GRANTED_PUBLICATIONS', action: attempts ? 'LOOKUP' : note ? 'ANSWER' : 'RETAIN_UNKNOWN',
      outcome: quote ? 'ATTRIBUTED_QUOTE' : note ? 'ATTRIBUTED_NOTE' : 'UNKNOWN', reason,
      confidence: quote || note ? Object.freeze({ event: quote ? 'CITED_RANGE_CONTAINS_STATEMENT' : 'APPROVED_NOTE_REPORTS_STATEMENT', value: 1 }) : null,
      attribution: trace ? Object.freeze({ basis: quote ? 'CITED_ORIGINAL_WORDS' : 'APPROVED_NOTE',
        noteSemantics: Object.freeze({ semanticKind: trace.semanticKind, polarity: trace.semantics.polarity,
          modality: trace.semantics.modality, qualification: trace.qualification }), worldTruth: 'NOT_VERIFIED' }) : null,
      statement: quote || note ? statement : null, preLookup, witness, range,
      lookup: Object.freeze({ budget: reader.budget, attempts, completedReads }) });
  }
  if (question === 'INVALID') return result('INVALID_QUESTION');
  if (question.dayClaim === 2) {
    const plan = planEpisodeRecall(question, requestAtMs, granted, hits);
    episode = plan.episode;
    if (navigation) {
      const leadOnly = isEpisodeLead(navigation.route);
      episode = Object.freeze({ ...episode, navigation: Object.freeze({ route: navigation.route, ordinaryReason: navigation.ordinaryReason }),
        ...(leadOnly ? { candidateRefs: Object.freeze(hits.map(hit => Object.freeze({ ...hit }))),
          leads: describeEpisodeLeads(question, requestAtMs, granted, hits), timeline: Object.freeze([]), links: Object.freeze([]) } : {}) });
      if (leadOnly) return result('AMBIGUOUS');
    }
    if (plan.reason !== null || plan.target === null) return result(plan.reason ?? 'NO_GRANTED_MATCH');
    return resolve(plan.target, plan.basis);
  }
  // A lower ranked or omitted competitor in this same granted snapshot still prevents a unique answer.
  const candidates: { memory: Memory; trace: MemoryTrace; turn: number; origin: Origin }[] = [];
  for (const memory of granted) {
    const trace = memory.trace;
    if (!trace || memory.recordedAt > requestAtMs || trace.semantics.subject?.text !== question.subject
      || trace.semantics.relation !== question.relation || trace.validFromDay > question.day
      || (trace.validToDay !== null && trace.validToDay < question.day)) continue;
    const origins = memoryTraceRecords(trace);
    if (origins.some(source => source.receivedAtMs > requestAtMs || (source.observedAtMs !== null && source.observedAtMs > requestAtMs))) continue;
    for (const [turn, origin] of origins.entries()) {
      if (origin.percept === question.source && (trace.version === 1 || trace.contributors.some(c => c.spans.some(s => s.turn === turn))))
        candidates.push({ memory, trace, turn, origin });
    }
  }
  if (!candidates.length) return result('NO_GRANTED_MATCH');
  if (candidates.length !== 1) return result('AMBIGUOUS');
  return resolve(candidates[0]!, question.basis ?? 'original');

  function resolve(candidate: ClaimCandidate, basis: 'note' | 'original'): DayClaimResult {
    const { memory, trace, origin } = candidate;
    if (!hits.some(hit => hit.id === memory.id && hit.revision === memory.revision)) return result('NOT_RETRIEVED');
    const ref = Object.freeze({ id: memory.id, revision: memory.revision });
    // A fused trace can have several contributing item IDs. Do not report an invented single attribution.
    const contributors = citedContributors(candidate);
    if (contributors.length !== 1) return result('AMBIGUOUS');
    const contributor = contributors[0]!;
    witness = Object.freeze({ ref, origin: Object.freeze({ ...origin }), itemId: contributor.itemId,
      publishedAtMs: memory.recordedAt, validFromDay: trace.validFromDay, validToDay: trace.validToDay });
    // A hypothesis or negation can be reported by the note and can occur verbatim in its source.
    statement = trace.statement;
    if (basis === 'note') return result('APPROVED_NOTE', trace);
    const statementSha256 = traceTextDigest(statement);
    const spans = citedSpans(candidate);
    const statementUnits = statement.length;
    const matchingRanges = spans.filter(span => span.end - span.start === statementUnits && span.quoteSha256 === statementSha256).length;
    const longerRanges = spans.filter(span => span.end - span.start > statementUnits).length;
    preLookup = Object.freeze({ event: 'CITED_RANGE_CONTAINS_APPROVED_STATEMENT_IF_ORIGINAL_READ',
      probability: estimateDayClaimQuote(spans.length, matchingRanges, longerRanges),
      requestId, asOfMs: requestAtMs, witness, statementUnits, statementSha256, citedRanges: spans.length, matchingRanges, longerRanges });
    if (!reader.budget) return result('NO_LOOKUP_BUDGET');
    attempts = 1;
    let content: string;
    try { content = reader.original(origin, preLookup); }
    catch (error) { return result(error instanceof Error && error.message === 'DAY_MEMORY_ORIGINAL_NOT_AUTHORIZED'
      ? 'ORIGINAL_NOT_AUTHORIZED' : 'SOURCE_UNAVAILABLE'); }
    completedReads = 1;
    if (content.length !== origin.contentUnits || traceTextDigest(content) !== origin.contentSha256) return result('SOURCE_UNAVAILABLE');
    // Authenticate the entire selected UTF-16 span before searching within it. A statement may have
    // surrounding context. A match in an uncited tail or across adjacent spans has no witness.
    for (const span of spans) {
      const cited = content.slice(span.start, span.end);
      if (traceTextDigest(cited) !== span.quoteSha256) continue;
      const offset = cited.indexOf(statement);
      if (offset === -1) continue;
      const start = span.start + offset;
      range = Object.freeze({ unit: 'UTF8_BYTES', startInclusive: Buffer.byteLength(content.slice(0, start)),
        endExclusive: Buffer.byteLength(content.slice(0, start + statement.length)) });
      return result('EXACT_QUOTE', trace);
    }
    return result('NO_EXACT_QUOTE');
  }
}

export function dayClaimGuide(requestAtMs: number) {
  return Object.freeze({ role: 'user' as const, content: JSON.stringify({ purpose: 'day-claim-recall', requestAtMs,
    requestUtcDay: new Date(requestAtMs).toISOString().slice(0, 10),
    instruction: 'To check a dated declaration use this JSON object as your RECALL query string. Use the asked-about UTC validity day, exact subject and relation, and source channel (heard, read, said, or wrote). Default checks the approved statement verbatim in the original. Use basis note for what the approved note records, including a hypothesis. Preserve the source, negation and modality.',
    episodeQuery: { dayClaim: 2, cue: '<partial situation>', day: 'YYYY-MM-DD' },
    perceptOriginal: 'For original words of a current, unformed coarse percept, use {"dayPercept":1,"id":"percept-<its exact cited digest>","basis":"original"}. It uses the same original-read allowance and source permission.',
    episodeUse: 'Use cue for the object or scene and optional askedFor for the requested attribute. day is the effective UTC day. Optional knownByMs asks what had been learned by that earlier time. Optional source and relation narrow the search. Use original for exact words, note for the attributed publication, or auto to choose.',
    query: { dayClaim: 1, subject: '<subject>', relation: '<relation>', day: 'YYYY-MM-DD', source: 'heard' } }) });
}

/** Only the ordinarily recalled and budgeted memory field may contain the statement. */
export function dayClaimContext(receipt: DayClaimResult, cite: (ref: Readonly<SourceRef>) => string) {
  return Object.freeze({ role: 'user' as const, content: JSON.stringify({
    purpose: 'native-day-claim', requestId: receipt.requestId, requestAtMs: receipt.requestAtMs, question: receipt.question,
    action: receipt.action, outcome: receipt.outcome, reason: receipt.reason, confidence: receipt.confidence, lookup: receipt.lookup,
    ...(receipt.episode === undefined ? {} : { knownByMs: receipt.episode.knownByMs,
      ...(receipt.episode.knownByMs < receipt.requestAtMs ? { historicalAnswer: {
        throughMs: receipt.episode.knownByMs, evidence: 'Only the dated evidence in this receipt supports what was known by that time.',
        livePerception: 'Current sensory input describes the present and cannot establish what was known then.' } } : {}),
      ...(receipt.reason === 'UNRECORDED_ATTRIBUTE' ? { attribute: 'The topic was recognized. The available notes do not establish the requested attribute.' } : {}),
      navigation: receipt.episode.navigation, clarificationCandidates: receipt.episode.leads?.map(({ ref, ...lead }) => ({ ...lead, memoryId: cite(ref) })),
      clarify: receipt.episode.leads?.length ? 'Ask if the user means the listed source or date. Any matching bounded memory text is a topic label for clarification only.' : null,
      ...(receipt.episode.conflict ? { conflict: 'Approved accounts disagree. Ask about a listed day, channel, or literal note label if it distinguishes them. A note label only identifies that note; it does not establish a time of day or what another account says. If no distinguishing detail is available, say so.' } : {}),
      timeline: receipt.episode.timeline.map(({ ref, ...entry }) => ({ ...entry, memoryId: cite(ref) })),
      links: receipt.episode.links.map(link => ({ from: cite(link.from), to: cite(link.to), operation: link.operation })),
      timelineUse: 'BEFORE and AFTER are dated notes. Only use their text if present in the bounded memory. Links refer to explicit changes or corrections in one source publication. Keep gaps and unresolved conflicts unknown. Sequence alone does not establish cause.' }),
    attribution: receipt.attribution, citedMemoryId: receipt.statement !== null && receipt.witness ? cite(receipt.witness.ref) : null,
    instruction: 'Only report the statement if its cited memory text is present. Attribute it to the note or to words in the cited original as indicated. Preserve the approved note labels, including hypotheses, negation and uncertainty. The UTC validity interval comes from the note. Neither event verifies world truth. An unknown result supplies no answer.' }) });
}
