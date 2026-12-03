import type { SourceRef } from './contracts.ts';
import type { MemoryTrace, DialogueRecordRef, ToolRecordRef } from './memory-trace.ts';
import { memoryTraceRecords } from './memory-trace.ts';
import { memoryLexicalTerms } from './memory-hybrid-retrieval.ts';
import type { VisualNeuralSample } from './visual-neural-input.ts';
import { captureVisualNeuralSample } from './visual-neural-input.ts';

type Origin = ToolRecordRef | DialogueRecordRef;
type Value = NonNullable<MemoryTrace['semantics']['value']>;
export type IntradayPrecision = 'exact' | 'coarse' | 'gist';
export type IntradaySource = Readonly<{ ref: Readonly<SourceRef>; publishedAtMs: number; trace: MemoryTrace }>;
export type IntradayRehearsal = Readonly<{ ref: Readonly<SourceRef>; atMs: number; precision: IntradayPrecision }>;
export type IntradayOptions = Readonly<{ asOfMs: number; day?: string; selectRefs?: readonly Readonly<SourceRef>[]; rehearsals?: readonly IntradayRehearsal[] }>;
export type IntradayValue = Readonly<{ kind: Value['kind']; precision: 'exact' | 'interval' | 'category';
  text: string | null; unit: string | null; interval?: readonly [number, number] }>;
export type IntradayEvent = Readonly<{ ref: Readonly<SourceRef>; gist: string; tags: readonly string[];
  details: Readonly<{ subject: MemoryTrace['semantics']['subject']; relation: string | null; value: IntradayValue | null;
    polarity: MemoryTrace['semantics']['polarity']; modality: MemoryTrace['semantics']['modality'];
    kind: MemoryTrace['semanticKind']; outcomes: readonly string[] }>;
  origins: readonly Origin[]; receivedDay: string; knownAtMs: number; interference: number; precision: IntradayPrecision;
  qualification: MemoryTrace['qualification']; exactNote: string | null }>;

const DAY_MS = 86_400_000;
const levels = ['exact', 'coarse', 'gist'] as const;
const normalized = (s: string) => s.normalize('NFKC').trim().toLowerCase();
const refKey = (ref: Readonly<SourceRef>) => JSON.stringify([ref.id, ref.revision]);
const utcDay = (ms: number) => new Date(ms).toISOString().slice(0, 10);
const ownerKey = (r: Origin) => JSON.stringify([r.journalId, r.bodyId]);
const recordKey = (r: Origin) => JSON.stringify([r.journalId, r.bodyId, r.session, r.historyIndex, r.sequence]);
const stops = new Set(['the','is','was','a','an','in','on','of','what','where','for','to','the','的','了','是','什么','一','我','在','和','与','です','ます']);
function terms(value: string): string[] {
  return [...memoryLexicalTerms(normalized(value)).keys()].filter(key => !stops.has(key.slice(2)));
}
function observed(source: IntradaySource) {
  const trace = source.trace, all = memoryTraceRecords(trace);
  const origins = trace.version === 1 ? all : all.filter((_, index) =>
    trace.contributors.some(item => item.spans.some(span => span.turn === index)));
  if (!origins.length || !all.every(r => ownerKey(r) === ownerKey(origins[0]!))) return null;
  const start = Math.min(...origins.map(r => r.receivedAtMs)), end = Math.max(...origins.map(r => r.receivedAtMs));
  const knownAtMs = Math.max(source.publishedAtMs, ...all.map(r => Math.max(r.receivedAtMs, r.observedAtMs ?? 0)));
  const {subject, relation, value, polarity, modality} = trace.semantics;
  const topic = subject ? normalized(subject.text) : '', field = relation ? normalized(relation) : '';
  const signature = JSON.stringify([topic, field, value?.kind ?? null, value ? normalized(value.text) : null,
    value?.unit ?? null, polarity, modality, trace.semanticKind, !subject || !relation || !value ? normalized(trace.statement) : null]);
  return { source, origins, owner: ownerKey(origins[0]!), start, end, knownAtMs, topic, field, signature,
    topicTerms: new Set(terms(topic)), ids: new Set(origins.map(recordKey)),
    firstIndex: Math.min(...origins.map(r => r.historyIndex)), lastIndex: Math.max(...origins.map(r => r.historyIndex)) };
}
type Observation = NonNullable<ReturnType<typeof observed>>;

function laterSimilar(older: Observation, newer: Observation): boolean {
  if (older === newer || older.owner !== newer.owner || older.signature === newer.signature
    || older.end > newer.start || older.lastIndex >= newer.firstIndex
    || newer.origins.some(r => older.ids.has(recordKey(r)))) return false;
  // A second item interpreting the same passage, a paraphrase, or a repeated ASR
  // fragment is not a new competing fact. A shared property across unrelated topics alone is insufficient.
  if (!older.field || newer.field !== older.field || !older.topic || !newer.topic) return false;
  const left = older.source.trace.semantics.subject, right = newer.source.trace.semantics.subject;
  if (!left || !right || left.kind === 'pronoun' || right.kind === 'pronoun') return false;
  if (left.kind === 'named' || right.kind === 'named') return left.kind === right.kind && older.topic === newer.topic;
  if (older.topic === newer.topic) return true;
  for (const token of newer.topicTerms) if (older.topicTerms.has(token)) return true;
  return false;
}
function valueView(value: Value | null, precision: IntradayPrecision, relation: string | null): IntradayValue | null {
  if (!value) return null;
  if (precision === 'exact' || (precision === 'coarse' && value.kind === 'boolean'))
    return { kind: value.kind, precision: 'exact', text: value.text, unit: value.unit };
  const category: IntradayValue = { kind: value.kind, precision: 'category', text: null, unit: value.unit };
  if (precision === 'gist' || value.kind !== 'number' || /(?:code|serial|identifier|编号|号码|番号)/iu.test(relation ?? '')
    || !/^[+-]?(?:0|[1-9]\d*)(?:\.\d+)?$/u.test(value.text.trim())) return category;
  const n = Number(value.text);
  // Do not claim an interval for a decimal rounded through a decade or other boundary
  // before binning. Keep category-only precision for non-round-tripping magnitudes.
  const decimal = value.text.trim().replace(/^\+/u,'').replace(/(\.\d*?)0+$/u,'$1').replace(/\.$/u,'').replace(/^-0$/u,'0');
  if (String(n) !== decimal) return category;
  // Bound the accepted magnitude so the returned endpoints are finite, different and outward covering.
  if (!Number.isFinite(n) || Math.abs(n) > Number.MAX_SAFE_INTEGER || (n === 0 && /[1-9]/u.test(value.text))) return category;
  const width = Number.isInteger(n) ? 10 ** Math.max(1, Math.floor(Math.log10(Math.abs(n) || 1)))
    : 10 ** Math.floor(Math.log10(Math.abs(n)));
  const low = Math.floor(n / width) * width, high = low + width;
  if (!Number.isFinite(low) || !Number.isFinite(high) || !(low <= n && n < high)) return category;
  return { ...category, precision: 'interval', interval: [low, high] };
}

/** Pure reconstruction over CURRENTLY authorized trace revisions. Source access, history and original-text checks
 * belong to the caller. Inputs from different journals/bodies never exert interference on one another. */
export function projectIntradayEvents(sources: readonly IntradaySource[], options: IntradayOptions): IntradayEvent[] {
  if (!Number.isSafeInteger(options.asOfMs) || options.asOfMs < 0 || options.asOfMs > 8.64e15)
    throw new Error('INTRADAY_AS_OF');
  const day = options.day ?? utcDay(options.asOfMs), start = Date.parse(day + 'T00:00:00Z');
  if (!/^\d{4}-\d\d-\d\d$/u.test(day) || !Number.isFinite(start) || utcDay(start) !== day) throw new Error('INTRADAY_DAY');
  if (start > options.asOfMs) return [];
  const unique = new Map<string, Observation>();
  for (const source of sources) {
    const row = observed(source);
    if (!row || row.knownAtMs > options.asOfMs || row.start < start || row.start >= start + DAY_MS) continue;
    const key = refKey(source.ref);
    if (unique.has(key)) throw new Error('INTRADAY_DUPLICATE_REVISION');
    unique.set(key, row);
  }
  const rows = [...unique.values()];
  if (new Set(rows.map(row => row.owner)).size > 1) throw new Error('INTRADAY_MIXED_OWNER');
  const wanted = options.selectRefs === undefined ? null : new Set(options.selectRefs.map(refKey));
  return rows.filter(row => !wanted || wanted.has(refKey(row.source.ref))).map(row => {
    const {source, origins} = row, trace = source.trace, s = trace.semantics;
    // Interleaving is causal. One successful retrieval shields the next distinct competing event.
    // Another read at the same precision before any new event cannot stack protection or refine a lost detail.
    const newest = new Map<string, number>();
    for (const other of rows) if (laterSimilar(row, other)) {
      const at = Math.max(other.knownAtMs, row.knownAtMs);
      newest.set(other.signature, Math.min(newest.get(other.signature) ?? Infinity, at));
    }
    const actions: { at: number; recall?: IntradayPrecision }[] = [...newest.values()].map(at => ({ at }));
    for (const r of options.rehearsals ?? []) if (refKey(r.ref) === refKey(source.ref)
      && Number.isSafeInteger(r.atMs) && r.atMs >= row.knownAtMs && r.atMs <= options.asOfMs) actions.push({ at: r.atMs, recall: r.precision });
    actions.sort((a, b) => a.at - b.at || Number(a.recall !== undefined) - Number(b.recall !== undefined));
    let pressure = 0, shield = false;
    const level = () => levels[pressure >= 3 ? 2 : pressure >= 1 ? 1 : 0]!;
    for (const action of actions) {
      if (action.recall !== undefined) { if (action.recall === level()) shield = true; }
      else if (shield) shield = false;
      else pressure++;
    }
    const precision = level(), value = valueView(s.value, precision, s.relation);
    const gist = [s.subject?.text, s.relation].filter(Boolean).join(' · ') || trace.semanticKind;
    return { ref: {...source.ref}, gist, tags: [...new Set([trace.semanticKind, ...origins.map(r => r.percept),
      ...(s.subject ? [s.subject.text] : []), ...(s.relation ? [s.relation] : [])])],
      details: { subject: s.subject, relation: s.relation, value, polarity: s.polarity, modality: s.modality, kind: trace.semanticKind,
        outcomes: [...new Set(origins.flatMap(r => 'outcome' in r ? [r.outcome] : []))] },
      origins, receivedDay: day, knownAtMs: row.knownAtMs, interference: newest.size, precision,
      qualification: trace.qualification, exactNote: precision === 'exact' ? trace.statement : null };
  });
}

/** The exact form is the approved processed note. Only the original-reading capability returns a quotation. */
export function renderIntradayEvent(event: IntradayEvent): string {
  if (event.exactNote !== null) return event.exactNote;
  const d = event.details, v = d.value;
  const value = v?.precision === 'interval' ? '[' + v.interval![0] + ', ' + v.interval![1] + ')'
    : v?.precision === 'exact' ? v.text : null;
  return JSON.stringify({ topic: event.gist, kind: d.kind, polarity: d.polarity, modality: d.modality,
    precision: event.precision, detail: value, type: v?.kind ?? null, unit: v?.unit ?? null,
    ...(d.outcomes.length ? { reportedOutcome: d.outcomes } : {}),
    evidence: 'partial approved note; wording, conditions and unreported detail are unavailable' });
}

/** Verify the detail of the rendered note before recording a successful retrieval at that precision. */
export function deliveredIntradayDetail(event: IntradayEvent): boolean {
  if (event.precision !== 'exact') return event.precision === 'coarse';
  const value = event.details.value, note = event.exactNote;
  if (!value?.text || !note || !event.details.subject || !note.includes(event.details.subject.text)) return false;
  const start = note.indexOf(value.text), end = start + value.text.length;
  if (start < 0 || note.indexOf(value.text,start + 1) >= 0) return false;
  const before = note.slice(0,start), after = note.slice(end);
  if (value.kind === 'number') {
    // A suffix of 37, 0.7, -7 or 2e7 is not a delivered atomic 7.
    if (/[\d+−.-]$|\d[,]$|\d[eE][+-]?$/u.test(before) || /^\d|^[.,]\d|^[eE][+-]?\d/u.test(after)) return false;
    if (value.unit) {
      const unitAt = after.trimStart();
      return unitAt.startsWith(value.unit) && !(/\p{Script=Latin}$/u.test(value.unit)
        && /^\p{Script=Latin}/u.test(unitAt.slice(value.unit.length)));
    }
  }
  if (/^[\p{Script=Latin}\d]/u.test(value.text) && /[\p{Script=Latin}\d]$/u.test(before)
    || /[\p{Script=Latin}\d]$/u.test(value.text) && /^[\p{Script=Latin}\d]/u.test(after)) return false;
  return !value.unit || note.includes(value.unit);
}

/** Lexical cue relevance is a selection score. Stable tie order uses actual known time and the published ref. */
export function rankIntradayEvents(events: readonly IntradayEvent[], cue: string, limit: number): IntradayEvent[] {
  if (!Number.isSafeInteger(limit) || limit < 0) throw new Error('INTRADAY_LIMIT');
  const wanted = new Set(terms(cue));
  if (!wanted.size || !limit) return [];
  return events.map(event => {
    const topic = new Set(terms(event.gist)), surface = new Set(terms(event.exactNote ?? event.gist));
    let score = 0;
    for (const term of wanted) score += topic.has(term) ? 2 : surface.has(term) ? 1 : 0;
    return { event, score };
  }).filter(row => row.score > 0).sort((a,b) => b.score - a.score || b.event.knownAtMs - a.event.knownAtMs
      || refKey(a.event.ref).localeCompare(refKey(b.event.ref))).slice(0, limit).map(row => row.event);
}

/** Only global photometric measurements of an admitted original capture. Keys are rebuilt from the journal,
 * compared within the same extractor/source epoch and never used as an identity or as evidence for an answer. */
export function intradaySceneDistance(a: VisualNeuralSample, b: VisualNeuralSample): number | null {
  const x = captureVisualNeuralSample(a), y = captureVisualNeuralSample(b);
  if (x.sourceEpoch !== y.sourceEpoch || x.sourceVersion !== y.sourceVersion) return null;
  const channels = [0, 2, 4, 5].filter(i => x.known[i] && y.known[i]); // luma, contrast, red/green chromaticity
  if (channels.length !== 4) return null;
  return Math.sqrt(channels.reduce((sum, i) => sum + (x.values[i]! - y.values[i]!) ** 2, 0) / channels.length);
}
