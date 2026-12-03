/** Pure native-trace label construction. The caller supplies observed evidence, never desired outcomes.
 * No I/O, training, clock reads, replay or runtime authority. Numeric-v1 remains unchanged. */
import { recordNativeAffectFact } from '../../src/affect-event-input.ts';
import type { NativeAffectRecord } from '../../src/affect-event-input.ts';
import { checkEffectorCommand, decodeEdgeRecord } from '../../src/edge-percept-contract.ts';
import type { SayCommand, WriteCommand, PlaybackRecord, WriteReceiptRecord } from '../../src/edge-percept-contract.ts';

export type LabelTime =
  | Readonly<{ source: 'core'; recordRef: string; processId: string; tMs: number }>
  | Readonly<{ source: 'edge-mapped'; recordRef: string; processId: string; clock: string;
      coreLowerMs: number | null; coreUpperMs: number | null; anchorRefs: readonly string[] }>;
export type NativeLabel = Readonly<{ y: 0 | 1 | null;
  status: 'known' | 'censored' | 'unexposed' | 'unknown'; targetRef: string | null }>;
export type LabelEvidence = NativeLabel & Readonly<{ reason: string; recordRefs: readonly string[] }>;
export type EvidenceInterval = Readonly<{ recordRef: string; startMs: number; endMs: number }>;
export type NativeN1SceneInput = Readonly<{
  sceneId: string; familyId: string;
  source: Readonly<{ kind: 'controlled-synthetic' | 'native'; recordRef: string }>;
  start: Readonly<{ recordRef: string; processId: string;
    affectSession: Readonly<{ startMs: number; timeBasis: 'CORE_MONOTONIC_MS' }> }>;
  endMs: number;
  records: readonly Readonly<{ recordRef: string; processId: string; affect: NativeAffectRecord }>[];
  commands: readonly Readonly<{ recordRef: string; command: SayCommand | WriteCommand }>[];
  playbacks: readonly Readonly<{ recordRef: string; commandRef: string; start: LabelTime | null }>[];
  attempts: readonly Readonly<{ recordRef: string; commandRef: string;
    kind: 'send-entry' | 'guard-rejected'; at: LabelTime | null }>[];
  /** Original ADMITTED receipts only. CLOSE and dispatch acknowledgements are not receipts. */
  receipts: readonly Readonly<{ recordRef: string; receipt: PlaybackRecord | WriteReceiptRecord; receivedMs: number }>[];
  /** Complete capture coverage in the original Core domain, not merely a planned end or CLOSE. */
  coverage: readonly EvidenceInterval[];
  insertedQuiet: readonly EvidenceInterval[];
}>;
export type NativeHorizonLabels = Readonly<Record<
  'p1_10' | 'p1_30' | 'p1_120' | 'p2_10' | 'p2_30' | 'p2_120' | 'p3_next', LabelEvidence>>;
export type NumericN1Scene = Readonly<{
  sceneId: string; familyId: string; startMs: number; endMs: number;
  events: readonly Readonly<{ recordRef: string; kind: string; tMs: number;
    values?: Readonly<{ turnEnd: number }> }>[];
  points: readonly Readonly<{ asOfMs: number; phase: 'original' | 'inserted_quiet';
    labels: Readonly<Record<'p1' | 'p2' | 'p3' | 'p1_10', NativeLabel>> }>[];
}>;

function requireLabel(value: unknown, code: string): asserts value {
  if (!value) throw new Error('NATIVE_LABEL_' + code);
}
function id(value: unknown): asserts value is string {
  requireLabel(typeof value === 'string' && /^[A-Za-z0-9_.:/-]{1,256}$/.test(value), 'ID');
}
function number(value: unknown, lo = 0, hi = Infinity): asserts value is number {
  requireLabel(typeof value === 'number' && Number.isFinite(value) && value >= lo && value <= hi, 'TIME');
}
function canonical(value: unknown): string {
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  if (value !== null && typeof value === 'object') return '{' + Object.keys(value).sort().map(
    k => JSON.stringify(k) + ':' + canonical((value as Record<string, unknown>)[k])).join(',') + '}';
  return JSON.stringify(value) ?? 'undefined';
}
function unique<T extends { recordRef: string }>(rows: readonly T[], counts: { duplicates: number }): T[] {
  const seen = new Map<string, T>(), result: T[] = [];
  for (const row of rows) {
    id(row.recordRef);
    const prior = seen.get(row.recordRef);
    if (prior !== undefined) {
      requireLabel(canonical(prior) === canonical(row), 'REFERENCE_REBOUND'); counts.duplicates++; continue;
    }
    seen.set(row.recordRef, row); result.push(row);
  }
  return result;
}
function binding(c: { body_id: string; session: string; action: string; nonce: string }): string {
  return canonical([c.body_id, c.session, c.action, c.nonce]);
}
type Prepared = ReturnType<typeof prepare>;
type Candidate = { recordRef: string; commandRef: string; time: LabelTime | null; order: number };
type Range = { lo: number; hi: number; valid: boolean; refs: string[] };
function prepare(input: NativeN1SceneInput) {
  id(input.sceneId); id(input.familyId); id(input.source.recordRef);
  requireLabel(['controlled-synthetic', 'native'].includes(input.source.kind), 'SOURCE');
  id(input.start.recordRef); id(input.start.processId);
  requireLabel(input.start.affectSession.timeBasis === 'CORE_MONOTONIC_MS', 'START_CLOCK');
  const startMs = input.start.affectSession.startMs;
  number(startMs); number(input.endMs, startMs);
  const counts = { duplicates: 0 };
  const commands = new Map<string, NativeN1SceneInput['commands'][number]>();
  const byAction = new Map<string, NativeN1SceneInput['commands'][number]>();
  for (const row of unique(input.commands, counts)) {
    const c = checkEffectorCommand(row.command);
    requireLabel(c.kind === 'say' || c.kind === 'write', 'COMMAND_KIND');
    const key = canonical([c.body_id, c.session, c.action]), prior = byAction.get(key);
    if (prior !== undefined) {
      requireLabel(canonical(prior.command) === canonical(row.command), 'ACTION_REBOUND');
    } else byAction.set(key, row);
    commands.set(row.recordRef, row);
  }
  const commandFor = (ref: string) => {
    id(ref); const row = commands.get(ref); requireLabel(row, 'COMMAND_REFERENCE'); return row;
  };
  const nativeSeen = new Map<string, NativeAffectRecord>();
  const records: NativeN1SceneInput['records'][number][] = [];
  let last = startMs;
  for (const row of unique(input.records, counts)) {
    requireLabel(row.processId === input.start.processId, 'PROCESS');
    const f = row.affect.fact;
    number(f.tMs, startMs, input.endMs);
    id(f.body_id); id(f.session);
    requireLabel(['heard', 'said', 'written', 'dispatch'].includes(f.kind), 'FACT_KIND');
    // Original sendBatch NOT_SENT writes a local outcome with no edge receipt in the same dispatch transaction.
    const localNotSent = (f.kind === 'said' || f.kind === 'written') && f.ref === null;
    requireLabel(f.timeBasis === (f.kind === 'dispatch' || localNotSent
      ? 'CORE_DISPATCH_MONOTONIC_MS' : 'CORE_RECEIVE_MONOTONIC_MS'), 'FACT_CLOCK');
    if (localNotSent) requireLabel(f.kind === 'said'
      ? !f.complete && f.interruptedBy === 'fault' && f.playedUnits === 0
      : f.kind === 'written' && f.state === 'unsent' && f.delivery === null, 'LOCAL_NOT_SENT');
    if (f.actionId !== null) { id(f.actionId); id(f.nonce); }
    else requireLabel(f.nonce === null, 'FACT_BINDING');
    if (f.requestId !== null) id(f.requestId);
    if (f.ref !== null) requireLabel(f.ref.body_id === f.body_id && f.ref.session === f.session
      && Number.isSafeInteger(f.ref.seq) && f.ref.seq >= 1, 'FACT_REFERENCE');
    if (f.kind === 'heard') {
      requireLabel(f.ref !== null && f.actionId === null && ['to_her', 'other', 'unknown'].includes(f.addressed)
        && typeof f.current === 'boolean' && (f.late === null || typeof f.late === 'boolean')
        && (f.segment === null || (Number.isSafeInteger(f.segment) && f.segment >= 0)), 'HEARD_FACT');
    } else {
      requireLabel(f.actionId !== null, 'FACT_BINDING');
      if (f.kind === 'said') requireLabel(typeof f.complete === 'boolean'
        && (f.interruptedBy === null || typeof f.interruptedBy === 'string')
        && Number.isSafeInteger(f.playedUnits) && Number.isSafeInteger(f.totalUnits)
        && f.playedUnits >= 0 && f.totalUnits >= f.playedUnits, 'SAID_FACT');
      if (f.kind === 'written') requireLabel(['sent', 'unsent', 'handed_over'].includes(f.state)
        && [null, 'UNKNOWN', 'CLIENT_REPORTED_RECEIVED'].includes(f.delivery), 'WRITTEN_FACT');
      if (f.kind === 'dispatch') requireLabel(['SAY', 'WRITE'].includes(f.command)
        && ['NOT_SENT', 'HANDED_OVER', 'UNKNOWN'].includes(f.state), 'DISPATCH_FACT');
    }
    if (f.kind !== 'dispatch') {
      number(f.edgeTime.t); id(f.edgeTime.clock);
      if (f.observedCoreWallSeconds !== null) number(f.observedCoreWallSeconds);
    }
    const original = recordNativeAffectFact(f);
    requireLabel(canonical(original) === canonical(row.affect), 'EVENT_PROJECTION');
    const key = canonical([f.kind, f.ref ?? [f.body_id, f.session, f.actionId, f.nonce]]);
    const prior = nativeSeen.get(key);
    if (prior !== undefined) {
      requireLabel(canonical(prior) === canonical(row.affect), 'NATIVE_REFERENCE_REBOUND');
      counts.duplicates++; continue;
    }
    requireLabel(f.tMs >= last, 'EVENT_ORDER'); last = f.tMs;
    nativeSeen.set(key, row.affect); records.push(row);
    if (f.actionId !== null) {
      const c = byAction.get(canonical([f.body_id, f.session, f.actionId]));
      if (c !== undefined) requireLabel(c.command.nonce === f.nonce, 'ACTION_REBOUND');
    }
  }
  function checkTime(t: LabelTime | null): void {
    if (t === null) return;
    id(t.recordRef); id(t.processId);
    if (t.source === 'core') {
      number(t.tMs);
      if (t.processId === input.start.processId) number(t.tMs, startMs, input.endMs);
    }
    else {
      requireLabel(t.source === 'edge-mapped', 'TIME_SOURCE'); id(t.clock);
      for (const ref of t.anchorRefs) id(ref);
      requireLabel((t.coreLowerMs === null) === (t.coreUpperMs === null), 'TIME_INTERVAL');
      if (t.coreLowerMs !== null) {
        number(t.coreLowerMs); number(t.coreUpperMs, t.coreLowerMs);
      }
    }
  }
  const playbackSeen = new Map<string, Candidate>(), attemptSeen = new Map<string, Candidate>();
  function candidates(rows: readonly (NativeN1SceneInput['playbacks'][number] | NativeN1SceneInput['attempts'][number])[], playback: boolean) {
    const result: Candidate[] = [], seen = playback ? playbackSeen : attemptSeen;
    for (const row of unique(rows, counts)) {
      const cmd = commandFor(row.commandRef);
      if (playback) requireLabel(cmd.command.kind === 'say', 'PLAYBACK_COMMAND');
      else {
        requireLabel('kind' in row && ['send-entry', 'guard-rejected'].includes(row.kind), 'ATTEMPT_KIND');
        if ('kind' in row && row.kind === 'guard-rejected') { checkTime(row.at); continue; }
      }
      const time = 'start' in row ? row.start : row.at; checkTime(time);
      const c = { recordRef: row.recordRef, commandRef: row.commandRef, time, order: result.length };
      const key = binding(cmd.command), prior = seen.get(key);
      if (prior !== undefined) {
        requireLabel(canonical(prior.time) === canonical(time), 'EXPOSURE_REBOUND'); counts.duplicates++; continue;
      }
      seen.set(key, c); result.push(c);
    }
    return result;
  }
  const playbacks = candidates(input.playbacks, true), attempts = candidates(input.attempts, false);
  const guards = new Set(input.attempts.filter(r => r.kind === 'guard-rejected').map(r => binding(commandFor(r.commandRef).command)));
  requireLabel(!attempts.some(c => guards.has(binding(commandFor(c.commandRef).command))), 'GUARD_AND_ATTEMPT');
  const receipts: NativeN1SceneInput['receipts'][number][] = [], receiptSeen = new Map<string, string>();
  for (const row of unique(input.receipts, counts)) {
    number(row.receivedMs, startMs, input.endMs);
    const r = decodeEdgeRecord(row.receipt);
    requireLabel(r.kind === 'playback' || r.kind === 'write_receipt', 'RECEIPT_KIND');
    const c = byAction.get(canonical([r.body_id, r.session, r.action]));
    requireLabel(c && c.command.nonce === r.nonce, 'RECEIPT_BINDING');
    requireLabel((c.command.kind === 'say') === (r.kind === 'playback'), 'RECEIPT_COMMAND');
    requireLabel(!guards.has(binding(c.command)), 'GUARD_RECEIPT');
    const key = canonical([r.body_id, r.session, r.seq]), prior = receiptSeen.get(key);
    if (prior !== undefined) {
      requireLabel(prior === canonical(r), 'RECEIPT_REBOUND'); counts.duplicates++; continue;
    }
    receiptSeen.set(key, canonical(r)); receipts.push(row);
  }
  // Validate all original terminal bindings, including those before the first prescribed readout.
  const terminalByAction = new Map<string, string>();
  for (const row of receipts) {
    const r = row.receipt;
    const terminal = r.kind === 'playback'
      ? canonical([r.complete, r.interrupted_by, r.played_units, r.total_units, r.t_start, r.t_end, r.clock])
      : r.state === 'unsent' ? canonical(['unsent', r.why])
      : r.state === 'sent' && r.delivery === 'CLIENT_REPORTED_RECEIVED' ? 'write-received' : null;
    if (terminal === null) continue;
    const key = binding(r), prior = terminalByAction.get(key);
    requireLabel(prior === undefined || prior === terminal, 'TERMINAL_REBOUND');
    terminalByAction.set(key, terminal);
  }
  // An existing command/outcome without the required start witness cannot become a proven non-exposure.
  for (const row of byAction.values()) {
    const key = binding(row.command);
    if (!attemptSeen.has(key) && !guards.has(key)) attempts.push({
      recordRef: row.recordRef, commandRef: row.recordRef, time: null, order: attempts.length });
    if (row.command.kind === 'say' && !playbackSeen.has(key) && receipts.some(r =>
      binding(r.receipt) === key && r.receipt.kind === 'playback' && (r.receipt.complete || r.receipt.played_units > 0)))
      playbacks.push({ recordRef: row.recordRef, commandRef: row.recordRef, time: null, order: playbacks.length });
  }
  function intervals(rows: readonly EvidenceInterval[]) {
    return unique(rows, counts).map(row => {
      number(row.startMs, startMs, input.endMs); number(row.endMs, row.startMs, input.endMs); return row;
    }).sort((a, b) => a.startMs - b.startMs);
  }
  const coverage = intervals(input.coverage), insertedQuiet = intervals(input.insertedQuiet);
  const events = records.flatMap(row => row.affect.event === null ? [] : [{ recordRef: row.recordRef, ...row.affect.event }]);
  const sameTime = new Map<number, number>();
  for (const event of events) {
    const count = (sameTime.get(event.tMs) ?? 0) + 1;
    requireLabel(count <= 256, 'SAME_TIME_EVENT_LIMIT'); sameTime.set(event.tMs, count);
  }
  return { input, startMs, commands, commandFor, records, playbacks, attempts, receipts, coverage, insertedQuiet, events, counts };
}
function range(p: Prepared, c: Candidate): Range {
  const t = c.time, key = binding(p.commandFor(c.commandRef).command);
  const receiptBound = p.receipts.filter(r => binding(r.receipt) === key).sort((a, b) => a.receivedMs - b.receivedMs)[0];
  // A terminal observed before a readout proves this action cannot newly start after that readout.
  const fallback = { lo: p.startMs, hi: receiptBound?.receivedMs ?? p.input.endMs, valid: false,
    refs: [c.recordRef, ...(receiptBound === undefined ? [] : [receiptBound.recordRef])] };
  if (t === null) return fallback;
  const refs = [c.recordRef, t.recordRef, ...(t.source === 'edge-mapped' ? t.anchorRefs : [])];
  if (t.processId !== p.input.start.processId) return { ...fallback, refs };
  if (t.source === 'core') return { lo: t.tMs, hi: t.tMs, valid: true, refs };
  if (!t.anchorRefs.length || t.coreLowerMs === null || t.coreUpperMs === null) return { ...fallback, refs };
  return { lo: t.coreLowerMs, hi: t.coreUpperMs, valid: true, refs };
}
function covered(p: Prepared, from: number, to: number): boolean {
  if (to > p.input.endMs) return false;
  let cursor = from;
  for (const row of p.coverage) {
    if (row.endMs < cursor) continue;
    if (row.startMs > cursor) return false;
    cursor = Math.max(cursor, row.endMs);
    if (cursor >= to) return true;
  }
  return false;
}
function label(status: NativeLabel['status'], reason: string, targetRef: string | null = null,
  refs: readonly string[] = [], y: 0 | 1 | null = null): LabelEvidence {
  return { y, status, targetRef, reason, recordRefs: [...new Set(refs)] };
}
function coverageRefs(p: Prepared, from: number, to: number) {
  return p.coverage.filter(r => r.endMs >= from && r.startMs <= to).map(r => r.recordRef);
}
function addressed(p: Prepared, at: number, horizon: number): LabelEvidence {
  const end = at + horizon;
  const target = p.events.find(e => e.kind === 'addressed' && e.tMs > at && e.tMs <= end);
  if (target !== undefined) return label('known', 'FUTURE_ADDRESSED', target.recordRef, [target.recordRef], 1);
  const refs = coverageRefs(p, at, end);
  if (!covered(p, at, end)) return label('censored', 'INCOMPLETE_OBSERVATION', null, refs);
  return label('known', 'COMPLETE_NO_ADDRESSED', null, refs, 0);
}
function outcome(p: Prepared, candidate: Candidate, kind: 'playback' | 'attempt'): LabelEvidence {
  const c = p.commandFor(candidate.commandRef).command, key = binding(c);
  const refs = [candidate.recordRef, candidate.commandRef, ...range(p, candidate).refs];
  const receipts = p.receipts.filter(row => binding(row.receipt) === key).sort((a, b) => a.receivedMs - b.receivedMs);
  const decisive: { y: 0 | 1 | null; reason: string; ref: string }[] = [];
  for (const row of receipts) {
    const r = row.receipt;
    // An admitted terminal cannot precede its own proved exposure.
    requireLabel(row.receivedMs >= range(p, candidate).lo, 'TERMINAL_BEFORE_START');
    refs.push(row.recordRef);
    if (r.kind === 'playback') {
      decisive.push(r.complete ? { y: 0, reason: 'PLAYBACK_COMPLETE', ref: row.recordRef }
        : r.interrupted_by === 'speech_to_her' ? { y: kind === 'playback' ? 1 : null, reason: 'PARTNER_INTERRUPTION', ref: row.recordRef }
        : r.interrupted_by === 'fault' ? { y: kind === 'attempt' ? 1 : null, reason: 'PLAYBACK_FAULT', ref: row.recordRef }
        : { y: null, reason: 'CANCELLED_OR_VOICE_OFF', ref: row.recordRef });
    } else if (r.state === 'unsent') {
      decisive.push({ y: r.why === 'tool_unavailable' ? 1 : null,
        reason: r.why === 'tool_unavailable' ? 'SEND_EXECUTION_FAILED' : 'CANCELLED_OR_UNCERTAIN_WRITE', ref: row.recordRef });
    } else if (r.state === 'sent' && r.delivery === 'CLIENT_REPORTED_RECEIVED') {
      decisive.push({ y: 0, reason: 'WRITE_RECEIVED', ref: row.recordRef });
    }
  }
  if (decisive.length) {
    const first = decisive[0]!;
    requireLabel(decisive.every(d => d.y === first.y && d.reason === first.reason), 'TERMINAL_REBOUND');
    return label(first.y === null ? 'unknown' : 'known', first.reason, candidate.recordRef, refs, first.y);
  }
  const dispatch = p.records.filter(row => {
    const f = row.affect.fact;
    return f.kind === 'dispatch' && f.body_id === c.body_id && f.session === c.session
      && f.actionId === c.action && f.nonce === c.nonce;
  });
  for (const row of dispatch) requireLabel(row.affect.fact.tMs >= range(p, candidate).lo, 'DISPATCH_BEFORE_START');
  refs.push(...dispatch.map(r => r.recordRef));
  if (kind === 'attempt' && dispatch.some(r => r.affect.fact.kind === 'dispatch' && r.affect.fact.state === 'NOT_SENT'))
    return label('known', 'ENTERED_SEND_NOT_SENT', candidate.recordRef, refs, 1);
  if (receipts.some(r => r.receipt.kind === 'write_receipt' && r.receipt.delivery === 'UNKNOWN')
    || dispatch.some(r => r.affect.fact.kind === 'dispatch' && r.affect.fact.state === 'UNKNOWN'))
    return label('unknown', 'EXPLICIT_UNKNOWN_OUTCOME', candidate.recordRef, refs);
  return label('censored', 'TERMINAL_NOT_OBSERVED', candidate.recordRef, refs);
}
function exposed(p: Prepared, at: number, horizon: number, kind: 'playback' | 'attempt'): LabelEvidence {
  const end = at + horizon;
  const possible = (kind === 'playback' ? p.playbacks : p.attempts).map(c => ({ c, r: range(p, c) }))
    .filter(({ r }) => r.hi > at && r.lo <= end).sort((a, b) => a.r.lo - b.r.lo || a.c.order - b.c.order);
  const first = possible[0];
  if (!first) return covered(p, at, end)
    ? label('unexposed', 'COMPLETE_NO_EXPOSURE', null, coverageRefs(p, at, end))
    : label('censored', 'INCOMPLETE_OBSERVATION', null, coverageRefs(p, at, end));
  const { c, r } = first;
  if (!r.valid) return label('unknown', 'UNPROVED_START_CLOCK', c.recordRef, r.refs);
  if (r.lo <= at || r.hi > end) return label('unknown', 'START_CROSSES_WINDOW', c.recordRef, r.refs);
  // Equal exact starts retain the original recorded order. Overlapping uncertain intervals do not prove first.
  if (possible.slice(1).some(x => x.r.lo <= r.hi && !(x.r.lo === x.r.hi && r.lo === r.hi && x.r.lo === r.lo)))
    return label('unknown', 'FIRST_TARGET_ORDER_UNKNOWN', c.recordRef, possible.flatMap(x => x.r.refs));
  if (!covered(p, at, r.hi))
    return label('unknown', 'FIRST_TARGET_COVERAGE_GAP', c.recordRef, [...r.refs, ...coverageRefs(p, at, r.hi)]);
  return outcome(p, c, kind);
}
function horizons(p: Prepared, asOfMs: number): NativeHorizonLabels {
  number(asOfMs, p.startMs, p.input.endMs);
  return { p1_10: addressed(p, asOfMs, 10_000), p1_30: addressed(p, asOfMs, 30_000),
    p1_120: addressed(p, asOfMs, 120_000),
    p2_10: exposed(p, asOfMs, 10_000, 'playback'), p2_30: exposed(p, asOfMs, 30_000, 'playback'),
    p2_120: exposed(p, asOfMs, 120_000, 'playback'), p3_next: exposed(p, asOfMs, 300_000, 'attempt') };
}
/** The same source parsing/first-target rules for n1 and the proposed n2 horizons. */
export function labelNativeHorizons(input: NativeN1SceneInput, asOfMs: number): NativeHorizonLabels {
  return horizons(prepare(input), asOfMs);
}
function numeric(l: LabelEvidence): NativeLabel { return { y: l.y, status: l.status, targetRef: l.targetRef }; }
export function buildNativeN1Scene(input: NativeN1SceneInput) {
  const p = prepare(input), eventTimes = [...new Set(p.events.map(e => e.tMs))];
  const times = new Set(eventTimes), anchors = [...new Set([p.startMs, ...eventTimes])];
  for (let i = 0; i < anchors.length; i++) {
    const start = anchors[i]!, next = anchors[i + 1] ?? Infinity;
    for (let t = start + 10_000; t < next && t <= input.endMs; t += 10_000) times.add(t);
  }
  const auditPoints = [...times].sort((a, b) => a - b).map(asOfMs => {
    const h = horizons(p, asOfMs);
    return { asOfMs, labels: { p1: h.p1_30, p2: h.p2_30, p3: h.p3_next, p1_10: h.p1_10 } };
  });
  requireLabel(auditPoints.length > 0, 'NO_READOUT_POINTS');
  const scene: NumericN1Scene = { sceneId: input.sceneId, familyId: input.familyId,
    startMs: p.startMs, endMs: input.endMs, events: p.events,
    points: auditPoints.map(point => ({ asOfMs: point.asOfMs,
      phase: !eventTimes.includes(point.asOfMs) && p.insertedQuiet.some(q => point.asOfMs >= q.startMs && point.asOfMs <= q.endMs)
        ? 'inserted_quiet' : 'original',
      labels: { p1: numeric(point.labels.p1), p2: numeric(point.labels.p2),
        p3: numeric(point.labels.p3), p1_10: numeric(point.labels.p1_10) } })) };
  const heads = Object.fromEntries((['p1', 'p2', 'p3', 'p1_10'] as const).map(head => {
    const labels = auditPoints.map(p => p.labels[head]);
    return [head, { known: labels.filter(l => l.status === 'known').length,
      positive: labels.filter(l => l.y === 1).length, negative: labels.filter(l => l.y === 0).length,
      censored: labels.filter(l => l.status === 'censored').length,
      unexposed: labels.filter(l => l.status === 'unexposed').length, unknown: labels.filter(l => l.status === 'unknown').length,
      targets: [...new Set(labels.flatMap(l => l.targetRef === null ? [] : [l.targetRef]))] }];
  }));
  const targets = [...p.playbacks, ...p.attempts].map(target => {
    const c = p.commandFor(target.commandRef).command;
    return { targetRef: target.recordRef, commandRef: target.commandRef, body_id: c.body_id,
      session: c.session, actionId: c.action, nonce: c.nonce };
  });
  const eventSources = p.records.filter(row => row.affect.event !== null).map(row => ({
    recordRef: row.recordRef, tMs: row.affect.fact.tMs, timeBasis: row.affect.fact.timeBasis,
    ref: row.affect.fact.ref, body_id: row.affect.fact.body_id, session: row.affect.fact.session,
    actionId: row.affect.fact.actionId, nonce: row.affect.fact.nonce }));
  return structuredClone({ scene, audit: { source: input.source, processId: input.start.processId, startRef: input.start.recordRef,
    duplicatesRemoved: p.counts.duplicates, heads, targets, eventSources, points: auditPoints } });
}
