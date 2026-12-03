import type { RunTicket, SourceRef } from './contracts.ts';
import type { DayClaimPrediction, NativeDayClaimReader } from './day-claim-recall.ts';
import type { PerceptualCyclePort } from './perceptual-cycle-port.ts';
import { MemoryStore } from './store.ts';
import { isIntradayJournalOwner, readPerceptualDaySources, readPerceptualMemoryInput } from './perceptual-cycle.ts';
import type { IntradayJournal, PerceptualCycle, PerceptualDaySource } from './perceptual-cycle.ts';
import { captureToolRecordRef, memoryTraceRecords } from './memory-trace.ts';
import type { DialogueRecordRef, MemoryTrace, ToolRecordRef } from './memory-trace.ts';
import type { DialogueMemoryChoice, PerceptualMemoryChoice } from './perceptual-memory-choice.ts';
import type { WorkingStateRole } from './private-working-state.ts';
import { canonical, copyJson, fields, integer, list, oneOf, text } from './wf1-json.ts';

import { intradaySceneDistance, projectIntradayEvents, rankIntradayEvents } from './intraday-buffer.ts';
import type { IntradayEvent } from './intraday-buffer.ts';
import { selectIntradayPercept } from './intraday-percepts.ts';
import type { IntradayPercept } from './intraday-percepts.ts';
import type { NativePerceptualSnapshot } from './perceptual-cycle-port.ts';

type IntradayQuery = Readonly<{ day: string; limit: number; cue?: string; knownByMs?: number }>;
export type NativeIntraday = Readonly<{
  view(refs: readonly Readonly<SourceRef>[], asOfMs: number): IntradayEvent[];
  passive(snapshot: NativePerceptualSnapshot, refs: readonly Readonly<SourceRef>[], asOfMs: number): IntradayEvent | null;
  locate(query: string, asOfMs: number, snapshot?: NativePerceptualSnapshot): IntradayPercept | null;
  quotation(id: string): {event: IntradayPercept; text: string} | null;
  ambient(snapshot: NativePerceptualSnapshot, asOfMs: number): IntradayPercept | null;
  visible(event: IntradayPercept, original?: boolean): boolean;
  used(lookup: string, consumer: string, events: readonly IntradayEvent[]): void;
}>;
const intradayOwners = new WeakMap<NativeIntraday, PerceptualCyclePort['capture']>();
export function isIntradayBufferOwner(port: PerceptualCyclePort | null, buffer: NativeIntraday): boolean {
  return !!port && intradayOwners.get(buffer) === port.capture;
}
const DAY_MS = 86_400_000, native = MemoryStore.prototype;
type Choice = PerceptualMemoryChoice | DialogueMemoryChoice;
type EpisodeSelection = Readonly<{ record: ToolRecordRef; itemId: number; role: WorkingStateRole }>;
export type DayRecallConfig = Readonly<{ authorizeOriginal?(record: ToolRecordRef, prediction?: DayClaimPrediction): boolean; claimLookupBudget?: 0 | 1 }>;
const claimReaders = new WeakMap<PerceptualCyclePort['capture'], NativeDayClaimReader>();
/** The runtime copies the port while preserving its original capture function. */
export function nativeDayClaimReader(port: PerceptualCyclePort | null): NativeDayClaimReader | null {
  return port && claimReaders.get(port.capture) || null;
}
type Cursor = Readonly<{ utcDay: string; asOfMs: number; throughSequence: number; afterSequence: number }>;
type DayClaim = Readonly<{ ref: Readonly<SourceRef>; itemId: number; statement: string; basis: 'observation' | 'inference';
  qualification: MemoryTrace['qualification']; sourceUse: 'CITED_TURN' | 'DIALOGUE_CONTEXT'; publishedAtMs: number }>;
type DayEntry = Readonly<Omit<PerceptualDaySource, 'record'> & { record: ToolRecordRef; claims: readonly DayClaim[] }>;
type DayPage = Readonly<{ utcDay: string; asOfMs: number; throughSequence: number; entries: readonly DayEntry[];
  inspected: number; notPublished: number; noCurrentClaim: number; noEligibleText: number; outsideTraceLimit: number; next: Cursor | null }>;
export type PerceptualDayMemory = Readonly<{
  intraday(query: IntradayQuery): readonly IntradayEvent[];
  percepts(query: IntradayQuery): readonly IntradayPercept[];
  originalPercept(input: Readonly<{id:string}>): Readonly<{record:ToolRecordRef;content:string}>;
  withholdPercept(input: Readonly<{id:string}>): void;
  page(input: Readonly<{ day: string; limit: number; cursor?: Cursor }>): DayPage;
  original(input: Readonly<{ record: ToolRecordRef }>): Readonly<{ record: ToolRecordRef; content: string }>;
  bind(input: EpisodeSelection): Choice;
  bindEpisodes(input: Readonly<{ items: readonly EpisodeSelection[] }>): Choice;
}>;
type DayOwner = Readonly<{ cycle: PerceptualCycle; store: MemoryStore; currentRun(): RunTicket;
  journal?: IntradayJournal; bindIntraday?(buffer: NativeIntraday): void;
  allowWithhold?: boolean; claimLookupBudget?: 0 | 1; authorizeOriginal: DayRecallConfig['authorizeOriginal']; currentChoice(): Choice | undefined;
  bind(trace: MemoryTrace, itemId: number, role: WorkingStateRole): Choice;
  bindEpisodes(items: readonly Readonly<{ trace: MemoryTrace; itemId: number; role: WorkingStateRole }>[]): Choice }>;

function fail(code: string): never { throw new Error('DAY_MEMORY_' + code); }
function dayStart(value: unknown, now: number): number {
  const day = text(value, 10);
  if (day === 'today' || day === 'yesterday') return Math.floor(now / DAY_MS) * DAY_MS - (day === 'yesterday' ? DAY_MS : 0);
  const start = Date.parse(day + 'T00:00:00.000Z');
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || !Number.isSafeInteger(start) || start < 0 || start > now
    || new Date(start).toISOString().slice(0, 10) !== day) fail('UTC_DAY');
  return start;
}
// Passive lookup only holds today's UTC events. A cue that names a different day
// must go through dated recall, even when an unrelated event today shares its words.
function mentionsOtherDay(cue: string, cut: number): boolean {
  if (/\b(?:yesterday|tomorrow|last night)\b|昨天|昨晚|前天|明天|昨日|昨夜|一昨日|明日|明後日/i.test(cue)) return true;
  const dates = cue.match(/\b\d{4}-\d{2}-\d{2}\b/g);
  if (!dates) return false;
  const today = new Date(cut).toISOString().slice(0, 10);
  return dates.some(date => date !== today);
}
function matches(source: ToolRecordRef | DialogueRecordRef, record: ToolRecordRef): boolean {
  if (source.kind === 'percept_record_ref') return canonical(source) === canonical(record);
  const action = 'action' in record ? record.action : record.readAction;
  return source.journalId === record.journalId && source.bodyId === record.bodyId && source.session === record.session
    && source.sequence === record.sequence && source.historyIndex === record.historyIndex && source.percept === record.percept
    && source.action === action && source.contentSha256 === record.contentSha256 && source.contentUnits === record.contentUnits
    && source.receivedAtMs === record.receivedAtMs && source.observedAtMs === record.observedAtMs;
}
function known(record: ToolRecordRef | DialogueRecordRef, cut: number): boolean {
  return record.receivedAtMs <= cut && (record.observedAtMs === null || record.observedAtMs <= cut);
}

/** A local, opt-in view of one journal and the current run's approved trace publications. Never persists a
 * second copy, grants an entire page, or sends original words to the cognitive Host. */
export function createPerceptualDayMemory(owner: DayOwner): PerceptualDayMemory {
  const { store, cycle } = owner;
  function current(run: RunTicket): number {
    if (owner.currentRun() !== run) fail('OWNER_CHANGED');
    return native.retrievalSnapshotForRun.call(store, run, []).asOf;
  }
  function published(run: RunTicket, record: ToolRecordRef, cut: number, asOfMs: number) {
    const claims: { view: DayClaim; trace: MemoryTrace }[] = [];
    const receipt = native.readPerceptualMemoryReceipt.call(store, run, record);
    if (receipt?.currentStatus === 'active' && known(record, cut)) {
      for (const result of receipt.results) {
        if (result.currentStatus !== 'active') continue;
        const memory = native.read.call(store, run, result.ref);
        const trace = memory?.trace;
        if (!memory || !trace || memory.recordedAt > asOfMs || !memory.sourceRefs.some(ref =>
          ref.id === receipt.sourceRef.id && ref.revision === receipt.sourceRef.revision)) continue;
        const sources = memoryTraceRecords(trace), turn = sources.findIndex(source => matches(source, record));
        if (turn < 0 || !sources.every(source => known(source, cut))) continue;
        const cited = trace.version === 1 || trace.contributors.some(item => item.spans.some(span => span.turn === turn));
        claims.push({ trace, view: Object.freeze({ ref: Object.freeze({ ...result.ref }), itemId: result.itemId,
          statement: trace.statement, basis: trace.semanticKind === 'inference' ? 'inference' : 'observation', qualification: trace.qualification,
          sourceUse: cited ? 'CITED_TURN' : 'DIALOGUE_CONTEXT', publishedAtMs: memory.recordedAt }) });
      }
    }
    return { receipt, claims };
  }
  function resolve(run: RunTicket, record: ToolRecordRef) {
    const now = current(run);
    if (!known(record, now)) fail('SOURCE_UNAVAILABLE');
    const selected = readPerceptualMemoryInput(cycle, record.historyIndex);
    if (selected === null || canonical(selected.record) !== canonical(record)) fail('SOURCE_UNAVAILABLE');
    const { claims } = published(run, record, now, now);
    if (claims.length === 0) fail('NO_CURRENT_APPROVED_CLAIM');
    return { selected, claims };
  }
  function original(record: ToolRecordRef, prediction?: DayClaimPrediction) {
    const run = owner.currentRun();
    if (!owner.authorizeOriginal || !resolve(run, record).claims.some(item => item.view.sourceUse === 'CITED_TURN')
      || (prediction === undefined ? owner.authorizeOriginal(record) : owner.authorizeOriginal(record, prediction)) !== true)
      fail('ORIGINAL_NOT_AUTHORIZED');
    // Authorizing a read can run local code. Re-read the record and publication closure after it.
    const checked = resolve(run, record);
    if (!checked.claims.some(item => item.view.sourceUse === 'CITED_TURN')) fail('ORIGINAL_NOT_AUTHORIZED');
    current(run);
    return Object.freeze({ record: checked.selected.record, content: checked.selected.content });
  }
  const journal = owner.journal;
  function events(run: RunTicket, day: string, cut: number, refs?: readonly Readonly<SourceRef>[]) {
    const start = dayStart(day, cut);
    if (!journal || start < 0 || refs?.length === 0) return [];
    const sources = native.intradayTraceSources.call(store, run, journal.journalId, journal.bodyId,
      start, Math.min(cut, start + DAY_MS - 1), cut);
    const projected = projectIntradayEvents(sources, { day: new Date(start).toISOString().slice(0, 10),
      asOfMs: cut, ...(refs ? {selectRefs:refs} : {}), rehearsals: journal.uses(start, cut) });
    current(run);
    return projected;
  }
  function unformed(run: RunTicket, day: string | null, cut: number, id?: string): readonly IntradayPercept[] {
    if (day === null && !id) fail('SOURCE_UNAVAILABLE');
    const start = day === null ? 0 : dayStart(day, cut);
    if (!journal || start < 0) return [];
    return journal.percepts(start, day === null ? cut : Math.min(cut, start + DAY_MS - 1), id).filter(event => {
      if (event.origin.kind === 'visual_result') return true;
      const publication = native.readPerceptualMemoryReceipt.call(store,run,event.origin);
      if (!publication) return true;
      // A currently visible later publication does not erase what the journal legitimately knew
      // before that publication. Any tombstone or empty reviewed outcome suppresses the precursor.
      return publication.currentStatus === 'active' && publication.results.length > 0
        && publication.results.every(result => {
          if (result.currentStatus !== 'active') return false;
          const memory = native.read.call(store,run,result.ref);
          return !!memory && memory.recordedAt > cut;
        });
    });
  }
  function locate(query: string, asOfMs: number, snapshot?: NativePerceptualSnapshot) {
    const words = snapshot && journal?.cue(snapshot)?.words;
    const rows = unformed(owner.currentRun(), 'today', asOfMs).filter(e => !words || e.origin.session !== words.ref.session
      || e.origin.bodyId !== words.ref.body_id || e.origin.sequence !== words.ref.seq);
    return selectIntradayPercept(rows, query);
  }
  function readOriginalPercept(id: string) {
    const run = owner.currentRun(), lookup = () => unformed(run,null,current(run),id)[0];
    const before = lookup();
    if (!before || before.origin.kind !== 'percept_record_ref') fail('SOURCE_UNAVAILABLE');
    if (owner.authorizeOriginal?.(before.origin) !== true) fail('ORIGINAL_NOT_AUTHORIZED');
    // The policy may have formed or revoked the source. Re-read its native locator before fetching any words.
    const event = lookup();
    if (!event || event.origin.kind !== 'percept_record_ref') fail('SOURCE_UNAVAILABLE');
    const pointer = event.origin, selected = readPerceptualMemoryInput(cycle,pointer.historyIndex);
    if (!selected || selected.record.session !== pointer.session || selected.record.sequence !== pointer.sequence
      || selected.record.contentSha256 !== pointer.contentSha256) fail('SOURCE_UNAVAILABLE');
    current(run);
    return {event, selected};
  }
  const buffer: NativeIntraday = Object.freeze({
    view(refs, cut) { return events(owner.currentRun(), 'today', cut, refs); },
    passive(snapshot, refs, cut) {
      if (!journal || !refs.length) return null;
      const cue = journal.cue(snapshot);
      if (!cue || (!cue.words && !cue.frame?.features) || (cue.words && mentionsOtherDay(cue.words.text, cut))) return null;
      const run = owner.currentRun(), available = events(run, 'today', cut, refs);
      const words = cue.words;
      if (words) {
        const other = available.filter(e => !e.origins.some(r => r.session === words.ref.session &&
          r.bodyId === words.ref.body_id && r.sequence === words.ref.seq));
        const hits = rankIntradayEvents(other, words.text, 2);
        if (hits.length === 1) return hits[0]!;
        if (hits.length > 1) return null;
      }
      const live = cue.frame;
      if (!live?.features || !live.frame) return null;
      const matches: {event: IntradayEvent; distance: number}[] = [];
      for (const event of available) {
        let best = Infinity;
        for (const r of event.origins) {
          if (r.kind !== 'percept_record_ref' || !('visualMetadataSha256' in r)) continue;
          const old = journal.visual(r);
          if (!old?.frame || !old.features || old.body_id !== live.body_id || old.session !== live.session
            || old.frame.source !== live.frame.source || old.frame.clock !== live.frame.clock
            || old.frame.width !== live.frame.width || old.frame.height !== live.frame.height
            || old.frame.sampleSeq >= live.frame.sampleSeq) continue;
          const delta = intradaySceneDistance(old.features, live.features);
          if (delta !== null) best = Math.min(best, delta);
        }
        if (best <= 0.10) matches.push({event, distance: best});
      }
      matches.sort((a, b) => a.distance - b.distance);
      current(run);
      return matches.length && (!matches[1] || matches[1].distance - matches[0]!.distance >= 0.03) ? matches[0]!.event : null;
    },
    locate,
    quotation(id) {
      if (owner.claimLookupBudget !== 1 || !owner.authorizeOriginal) return null;
      const {event,selected} = readOriginalPercept(id);
      return {event, text:selected.content};
    },
    ambient(snapshot, asOfMs) {
      const cue = journal?.cue(snapshot)?.words;
      return cue && !mentionsOtherDay(cue.text, asOfMs) ? locate(cue.text, asOfMs, snapshot) : null;
    },
    visible(event, original = false) {
      if (original && (event.origin.kind !== 'percept_record_ref' || owner.authorizeOriginal?.(event.origin) !== true)) return false;
      const run = owner.currentRun(), now = current(run);
      return unformed(run, null, now, event.id).length === 1;
    },
    used(lookup, consumer, selected) {
      const run = owner.currentRun(), now = current(run);
      const live = events(run, 'today', now, selected.map(e => e.ref));
      const seen = selected.filter(e => live.some(other => other.ref.id === e.ref.id &&
        other.ref.revision === e.ref.revision && other.precision === e.precision));
      journal?.consumed(seen.map(e => ({ref: e.ref, precision: e.precision, atMs: now,
        lookup, consumer})));
    },
  });
  if (journal) {
    if (!isIntradayJournalOwner(cycle,journal)) fail('INTRADAY_OWNER');
    intradayOwners.set(buffer,cycle.port.capture);
    owner.bindIntraday?.(buffer);
  }
  const day: PerceptualDayMemory = Object.freeze({
    intraday(input) {
      const data = fields(copyJson(input), ['day','limit'], ['cue','knownByMs']), run = owner.currentRun();
      const now = current(run), cut = data.knownByMs === undefined ? now : integer(data.knownByMs, 0, now);
      const all = events(run, text(data.day, 10), cut), limit = integer(data.limit, 1, 32);
      return data.cue === undefined ? all.sort((a,b) => b.knownAtMs - a.knownAtMs).slice(0, limit)
        : rankIntradayEvents(all, text(data.cue, 256), limit);
    },
    percepts(input) {
      const data = fields(copyJson(input), ['day','limit'], ['cue','knownByMs']), run = owner.currentRun(), now = current(run);
      const limit = integer(data.limit, 1, 32), cut = data.knownByMs === undefined ? now : integer(data.knownByMs, 0, now);
      const all = unformed(run,text(data.day,10),cut);
      const matched = data.cue === undefined ? null : selectIntradayPercept(all,text(data.cue,256));
      return data.cue === undefined ? [...all].reverse().slice(0,limit) : matched ? [matched] : [];
    },
    originalPercept(input) {
      const id = text(fields(copyJson(input), ['id']).id, 96), {selected} = readOriginalPercept(id);
      return {record:selected.record,content:selected.content};
    },
    withholdPercept(input) {
      if (!owner.allowWithhold || !journal) fail('WITHHOLD_NOT_AUTHORIZED');
      const id = text(fields(copyJson(input), ['id']).id, 96), run = owner.currentRun();
      current(run);
      journal.withhold(id, event => event.origin.kind === 'visual_result'
        || native.readPerceptualMemoryReceipt.call(store,run,event.origin) === null);
    },
    page(input) {
      const data = fields(copyJson(input), ['day', 'limit'], ['cursor']), run = owner.currentRun(), now = current(run);
      const start = dayStart(data.day, now), utcDay = new Date(start).toISOString().slice(0, 10), limit = integer(data.limit, 1, 8);
      const cursor = data.cursor === undefined ? null : fields(data.cursor, ['utcDay', 'asOfMs', 'throughSequence', 'afterSequence']);
      if (cursor && cursor.utcDay !== utcDay) fail('CURSOR_DAY');
      const asOfMs = cursor ? integer(cursor.asOfMs, 0, now) : now;
      const cut = Math.min(asOfMs, start + DAY_MS - 1);
      const page = readPerceptualDaySources(cycle, { fromMs: Math.max(0, start), untilMs: Math.max(0, cut + 1),
        afterSequence: cursor ? integer(cursor.afterSequence, 0) : 0,
        throughSequence: cursor ? integer(cursor.throughSequence, 0) : null, limit: limit + 1 });
      const scanned = page.rows.slice(0, limit), entries: DayEntry[] = [];
      let notPublished = 0, noCurrentClaim = 0, noEligibleText = 0, outsideTraceLimit = 0;
      for (const source of scanned) {
        if (source.basis === 'OUTSIDE_TRACE_LIMIT') { outsideTraceLimit++; continue; }
        if (!source.record || !known(source.record, cut)) { noEligibleText++; continue; }
        const { claims, receipt } = published(run, source.record, cut, asOfMs);
        if (!receipt) { notPublished++; continue; }
        if (!claims.length) { noCurrentClaim++; continue; }
        entries.push(Object.freeze({ ...source, record: source.record, claims: Object.freeze(claims.map(item => item.view)) }));
      }
      current(run);
      const throughSequence = page.throughSequence;
      const next = page.rows.length <= limit ? null : Object.freeze({ utcDay, asOfMs, throughSequence, afterSequence: scanned.at(-1)!.sequence });
      return Object.freeze({ utcDay, asOfMs, throughSequence, entries: Object.freeze(entries),
        inspected: scanned.length, notPublished, noCurrentClaim, noEligibleText, outsideTraceLimit, next });
    },
    original(input) {
      return original(captureToolRecordRef(fields(copyJson(input), ['record']).record));
    },
    bindEpisodes(input) {
      const data = fields(copyJson(input), ['items']), run = owner.currentRun(), now = current(run);
      const items = list(data.items, 4, 1).map(value => {
        const item = fields(value, ['record', 'itemId', 'role']), record = captureToolRecordRef(item.record);
        const itemId = integer(item.itemId, 0, 15), role = oneOf(item.role, ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const);
        // Metadata is enough to bind. Do not open an original to identify a publication.
        const entry = published(run, record, now, now).claims.find(c => c.view.itemId === itemId && c.view.sourceUse === 'CITED_TURN');
        if (!entry) fail('ITEM_NOT_APPROVED');
        return { trace: entry.trace, itemId, role, ref: entry.view.ref };
      });
      if (new Set(items.map(i => i.role)).size !== items.length) fail('DUPLICATE_ROLE');
      const previous = owner.currentChoice();
      if (previous && Object.values(previous.slots).filter(Boolean).length === items.length
        && items.every(i => canonical(previous.slots[i.role]) === canonical(i.ref))) return previous;
      current(run);
      return owner.bindEpisodes(items);
    },
    bind(input) {
      const data = fields(copyJson(input), ['record', 'itemId', 'role']), record = captureToolRecordRef(data.record);
      const itemId = integer(data.itemId, 0, 15), role = oneOf(data.role, ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const);
      const run = owner.currentRun(), claim = resolve(run, record).claims.find(item => item.view.itemId === itemId);
      if (!claim) fail('ITEM_NOT_APPROVED');
      // Retain the existing binding and its opaque selections. Its next select/use still checks the actual Host grant.
      const previous = owner.currentChoice(), ref = previous?.slots[role];
      if (previous && previous.refs.length === 1 && Object.values(previous.slots).filter(Boolean).length === 1
        && ref?.id === claim.view.ref.id && ref.revision === claim.view.ref.revision) return previous;
      return owner.bind(claim.trace, itemId, role);
    },
  });
  if (owner.claimLookupBudget !== undefined) {
    if (claimReaders.has(cycle.port.capture)) fail('CLAIM_READER_ALREADY_BOUND');
    claimReaders.set(cycle.port.capture, Object.freeze({ budget: owner.claimLookupBudget, original(source, prediction) {
      if (source.kind === 'percept_record_ref') return original(source, prediction).content;
      const input = readPerceptualMemoryInput(cycle, source.historyIndex);
      if (!input || !matches(source, input.record)) fail('SOURCE_UNAVAILABLE');
      return original(input.record, prediction).content;
    } }));
  }
  return day;
}
