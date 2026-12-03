/** S2-3: durable ledgers for her two voluntary effectors (and for reading, her voluntary tool).
 *
 * - Said / unsaid: built from the edge speaker's playback cursor (the device position, not TTS completion), never
 *   from Core's own intent. The cut is snapped back to a grapheme boundary. Until the body reports, a commanded
 *   utterance is in progress; with no report after its time-out (Core time) or a restart it is UNKNOWN and is never
 *   dispatched again (replaces `playedPrefix: 'UNKNOWN'` forever, O-3).
 * - Written / unwritten: built from the chat tool's receipts. Receipts only move forward:
 *   handed_over -> sent(UNKNOWN) -> sent(received); handed_over -> unsent; anything -> nothing after unsent or received.
 * - Reading: request and the edge's read result, including the time it cost.
 * - Every report must echo the nonce of a command Core actually issued; anything else is refused.
 * - Anything that neither proves nor disproves what the body did makes the action UNKNOWN (it no longer blocks
 *   reading), never "not said" or "not sent": a report that echoes the right nonce but is itself unusable, or a send
 *   that threw (the command may have reached the body before the error). UNKNOWN is never resent; a later report
 *   with the command's nonce still settles it. Only a command the effector port proved it never sent (a typed
 *   `not_sent` result) settles as failed.
 *
 * prepare* derives a history entry and ledger row without writing. Core appends both in the same
 * PerceptualJournal transaction. Helper RAM may advance inside that transaction; any failure fences
 * the whole Core instance, so partially advanced RAM is never exposed as success. Core recovery only
 * loads committed rows and does not invoke the reference helper's legacy reconcile operation. */
import type { PlaybackRecord, ReadCommand, ReadResultRecord, RecordRef, SayCommand, SpeechProsody, WriteCommand, WriteReceiptRecord } from './edge-percept-contract.ts';
import type { RecordStore } from './perceptual-journal.ts';
import type { DeliveryEntry, EdgeTime, HistoryEntry, ReadEntry, SaidEntry, Stamp, WroteEntry } from './percept-history.ts';
import { codePoints, fail, graphemeFloor, sliceCodePoints } from './sensory-validation.ts';

export type SaidRow =
  | Readonly<{ row: 'commanded'; action: string; nonce: string; cycle: number; text: string; lang: string | null; prosody?: SpeechProsody; priority?: 'normal' | 'urgent'; at: EdgeTime }>
  | Readonly<{ row: 'played'; action: string; said: string; unsaid: string; played_units: number; total_units: number;
    complete: boolean; interrupted_by: string | null; at: EdgeTime; report: RecordRef | null }>;
export type WrittenRow =
  | Readonly<{ row: 'commanded'; action: string; nonce: string; cycle: number; text: string; at: EdgeTime }>
  | Readonly<{ row: 'receipt'; action: string; state: WriteReceiptRecord['state']; delivery: WriteReceiptRecord['delivery'];
    why: string | null; typing_s: number | null; at: EdgeTime; report: RecordRef | null }>;
export type ReadingRow =
  | Readonly<{ row: 'requested'; action: string; nonce: string; cycle: number; device: 'chat' | 'mail'; item: string; from: number; at: EdgeTime }>
  | Readonly<{ row: 'read'; action: string; device: 'chat' | 'mail'; item: string; from: number; upto: number; total: number;
    complete: boolean; read_s: number; units_read: number; interrupted_by: string | null; at: EdgeTime; report: RecordRef | null }>;
export type LedgerRow =
  | Readonly<{ ledger: 'said'; row: Extract<SaidRow, { row: 'played' }> }>
  | Readonly<{ ledger: 'written'; row: Extract<WrittenRow, { row: 'receipt' }> }>
  | Readonly<{ ledger: 'reading'; row: Extract<ReadingRow, { row: 'read' }> }>;
export type Prepared<E extends HistoryEntry> = Readonly<{ entry: E; row: LedgerRow }>;

export type OutstandingOutput = Readonly<{ kind: 'say' | 'write' | 'read'; action: string; text: string | null;
  device: 'chat' | 'mail' | null; item: string | null; status: 'in_progress' | 'unknown'; since: number }>;
export type ReadProgress = Readonly<{ device: 'chat' | 'mail'; item: string; upto: number; total: number | null }>;

/** Core seconds after which an unanswered command is UNKNOWN (not resent). Core time keeps running when the edge is
 * silent or restarted with a new clock. */
export const OUTSTANDING_TTL = Object.freeze({ say: 120, write: 300, read: 600 });

export type EffectorLedgers = Readonly<{
  commandSay(command: SayCommand, cycle: number, at: EdgeTime): void;
  commandWrite(command: WriteCommand, cycle: number, at: EdgeTime): void;
  commandRead(command: ReadCommand, cycle: number, at: EdgeTime): void;
  preparePlayback(record: PlaybackRecord, stamp: Stamp): Prepared<SaidEntry>;
  prepareReceipt(record: WriteReceiptRecord, stamp: Stamp): Prepared<WroteEntry | DeliveryEntry>;
  prepareRead(record: ReadResultRecord, stamp: Stamp): Prepared<ReadEntry>;
  /** The effector port proved the command never left Core (typed `not_sent`): settle it as failed, she did not speak,
   * write or read. */
  prepareNotSent(action: string, at: EdgeTime, stamp: Stamp): Prepared<SaidEntry | WroteEntry | ReadEntry> | null;
  /** Something carrying the action's nonce neither proved nor disproved what the body did (an unusable report, or a
   * send that threw): the action is UNKNOWN from now on. No history entry, no settling; a later report still settles. */
  markUnknown(action: string, nonce: string): 'say' | 'write' | 'read' | null;
  /** The body left this session (it answered from another one): every output still open there is UNKNOWN from now on.
   * Returns how many. Nothing is resent; a late report with the right nonce still settles them. */
  markSessionUnknown(session: string): number;
  commit(row: LedgerRow): void;
  /** Rows missing after a crash between the history append and the ledger commit, rebuilt from her history. */
  reconcile(entries: readonly HistoryEntry[]): number;
  outstanding(now: number): readonly OutstandingOutput[];
  readProgress(device: 'chat' | 'mail', item: string): ReadProgress | null;
  /** Highest cycle number with a command row (cycle numbering survives a crash before the cycle record). */
  maxCycle(): number;
}>;

type WriteState = Readonly<{ state: WriteReceiptRecord['state']; delivery: WriteReceiptRecord['delivery'] }>;
/** Allowed receipt transitions. Unsent and received are final; nothing goes backwards. */
function receiptAllowed(last: WriteState | null, next: WriteState): boolean {
  if (last === null) return true;
  if (last.state === 'unsent' || (last.state === 'sent' && last.delivery === 'CLIENT_REPORTED_RECEIVED')) return false;
  if (last.state === 'handed_over') return next.state !== 'handed_over';
  return next.state === 'sent' && next.delivery === 'CLIENT_REPORTED_RECEIVED';
}
const refOf = (r: RecordRef): RecordRef => Object.freeze({ body_id: r.body_id, session: r.session, seq: r.seq });
const sameRef = (a: RecordRef | null, b: RecordRef | null) =>
  a !== null && b !== null && a.body_id === b.body_id && a.session === b.session && a.seq === b.seq;

export function createEffectorLedgers(stores: Readonly<{ said: RecordStore<SaidRow>; written: RecordStore<WrittenRow>;
  reading: RecordStore<ReadingRow> }>, timing?: Readonly<{ monotonic(): number }>): EffectorLedgers {
  // Native composition supplies its original monotonic clock. Durable `at` remains
  // a wall/edge stamp; a new process restores UNKNOWN, never an old monotonic deadline.
  const tick = (fallback: number): number => {
    const value = timing === undefined ? fallback : timing.monotonic();
    if (!Number.isFinite(value) || value < 0 || value > Number.MAX_SAFE_INTEGER) fail('CORE_CLOCK');
    return value;
  };
  // `session`: where the command went (RAM only; after a restart every open command is UNKNOWN anyway).
  type Say = { nonce: string; text: string; settled: boolean; recovered: boolean; at: number; started: number; session: string | null };
  type Write = { nonce: string; text: string; last: WriteState | null; recovered: boolean; at: number; started: number; reports: RecordRef[]; session: string | null };
  type Read = { nonce: string; device: 'chat' | 'mail'; item: string; from: number; settled: boolean; recovered: boolean; at: number; started: number;
    session: string | null };
  const say = new Map<string, Say>(), write = new Map<string, Write>(), read = new Map<string, Read>();
  const progress = new Map<string, { upto: number; total: number | null }>();
  let maxCycle = 0;
  // Recovery: rebuild from the durable rows. Commands without a terminal report are UNKNOWN, never re-sent.
  for (const row of stores.said.all()) {
    if (row.row === 'commanded') { say.set(row.action, { nonce: row.nonce, text: row.text, settled: false, recovered: true, at: row.at.t, started: row.at.t, session: null }); maxCycle = Math.max(maxCycle, row.cycle); }
    else { const s = say.get(row.action); if (s) s.settled = true; }
  }
  for (const row of stores.written.all()) {
    if (row.row === 'commanded') { write.set(row.action, { nonce: row.nonce, text: row.text, last: null, recovered: true, at: row.at.t, started: row.at.t, reports: [], session: null }); maxCycle = Math.max(maxCycle, row.cycle); }
    else { const w = write.get(row.action); if (w) { w.last = { state: row.state, delivery: row.delivery }; if (row.report) w.reports.push(row.report); } }
  }
  const applyReadRow = (row: Extract<ReadingRow, { row: 'read' }>) => {
    const r = read.get(row.action); if (r) r.settled = true;
    if (row.interrupted_by === 'fault' && row.units_read === 0) return; // a failed read changes no progress
    const key = row.device + '\u0000' + row.item, p = progress.get(key);
    progress.set(key, { upto: Math.max(p?.upto ?? 0, row.upto), total: row.total });
  };
  for (const row of stores.reading.all()) {
    if (row.row === 'requested') { read.set(row.action, { nonce: row.nonce, device: row.device, item: row.item, from: row.from, settled: false, recovered: true, at: row.at.t, started: row.at.t, session: null }); maxCycle = Math.max(maxCycle, row.cycle); }
    else applyReadRow(row);
  }
  const fresh = (action: string) => { if (say.has(action) || write.has(action) || read.has(action)) fail('ACTION_REUSED'); };
  const checkNonce = (expected: string, got: string) => { if (expected !== got) fail('REPORT_NONCE'); };
  const at = (t: number, clock: string): EdgeTime => Object.freeze({ t, clock });

  /** In-memory state first, then the row: her history already says it, so the state must too even if the append fails. */
  function commit(row: LedgerRow): void {
    switch (row.ledger) {
      case 'said': {
        const s = say.get(row.row.action);
        if (!s || s.settled) fail('LEDGER_STATE');
        s.settled = true; stores.said.append(row.row); return;
      }
      case 'written': {
        const w = write.get(row.row.action);
        const next = { state: row.row.state, delivery: row.row.delivery };
        if (!w || !receiptAllowed(w.last, next)) fail('LEDGER_STATE');
        w.last = next; if (row.row.report) w.reports.push(row.row.report); stores.written.append(row.row); return;
      }
      case 'reading': {
        const r = read.get(row.row.action);
        if (!r || r.settled) fail('LEDGER_STATE');
        applyReadRow(row.row); stores.reading.append(row.row); return;
      }
    }
  }
  function said(action: string, s: Say, played: number, report: RecordRef | null, when: EdgeTime, stamp: Stamp,
    complete: boolean, interrupted_by: string | null): Prepared<SaidEntry> {
    const cut = complete ? codePoints(s.text) : graphemeFloor(s.text, played);
    const saidText = sliceCodePoints(s.text, 0, cut), unsaid = sliceCodePoints(s.text, cut), total = codePoints(s.text);
    return Object.freeze({
      entry: Object.freeze({ entry: 'said', action, report, at: when, received: stamp.received, observed: stamp.observed, modality: 'voice',
        said: saidText, unsaid, played_units: played, total_units: total, complete, interrupted_by }),
      row: Object.freeze({ ledger: 'said', row: Object.freeze({ row: 'played', action, said: saidText, unsaid, played_units: played,
        total_units: total, complete, interrupted_by, at: when, report }) }) });
  }
  return Object.freeze({
    commandSay: (command: SayCommand, cycle: number, when: EdgeTime) => {
      fresh(command.action); const started = tick(when.t);
      stores.said.append({ row: 'commanded', action: command.action, nonce: command.nonce, cycle, text: command.text, lang: command.lang,
        ...(command.prosody === undefined ? {} : { prosody: command.prosody }),
        ...(command.priority === undefined ? {} : { priority: command.priority }), at: when });
      say.set(command.action, { nonce: command.nonce, text: command.text, settled: false, recovered: false, at: when.t, started, session: command.session });
      maxCycle = Math.max(maxCycle, cycle);
    },
    commandWrite: (command: WriteCommand, cycle: number, when: EdgeTime) => {
      fresh(command.action); const started = tick(when.t);
      stores.written.append({ row: 'commanded', action: command.action, nonce: command.nonce, cycle, text: command.text, at: when });
      write.set(command.action, { nonce: command.nonce, text: command.text, last: null, recovered: false, at: when.t, started, reports: [], session: command.session });
      maxCycle = Math.max(maxCycle, cycle);
    },
    commandRead: (command: ReadCommand, cycle: number, when: EdgeTime) => {
      fresh(command.action); const started = tick(when.t);
      if ([...read.values()].some(r => !r.settled && !r.recovered && started - r.started <= OUTSTANDING_TTL.read)) fail('ALREADY_READING');
      stores.reading.append({ row: 'requested', action: command.action, nonce: command.nonce, cycle, device: command.device,
        item: command.item, from: command.from, at: when });
      read.set(command.action, { nonce: command.nonce, device: command.device, item: command.item, from: command.from,
        settled: false, recovered: false, at: when.t, started, session: command.session });
      maxCycle = Math.max(maxCycle, cycle);
    },
    preparePlayback: (record: PlaybackRecord, stamp: Stamp) => {
      const s = say.get(record.action);
      if (!s) fail('UNSOLICITED_PLAYBACK');
      checkNonce(s.nonce, record.nonce);
      if (s.settled) fail('PLAYBACK_ALREADY_SETTLED');
      if (record.total_units !== codePoints(s.text)) fail('PLAYBACK_TOTAL_MISMATCH');
      return said(record.action, s, record.played_units, refOf(record), at(record.t_end, record.clock), stamp, record.complete, record.interrupted_by);
    },
    prepareReceipt: (record: WriteReceiptRecord, stamp: Stamp) => {
      const w = write.get(record.action);
      if (!w) fail('UNSOLICITED_RECEIPT');
      checkNonce(w.nonce, record.nonce);
      const next: WriteState = { state: record.state, delivery: record.delivery };
      if (!receiptAllowed(w.last, next)) fail('RECEIPT_REGRESSION');
      const when = at(record.t, record.clock), report = refOf(record);
      const row: LedgerRow = Object.freeze({ ledger: 'written', row: Object.freeze({ row: 'receipt', action: record.action, state: record.state,
        delivery: record.delivery, why: record.why, typing_s: record.typing_s, at: when, report }) });
      if (w.last !== null) return Object.freeze({ row, entry: Object.freeze({ entry: 'delivery', action: record.action, report, at: when,
        received: stamp.received, observed: stamp.observed, state: record.state, delivery: record.delivery, why: record.why }) });
      return Object.freeze({ row, entry: Object.freeze({ entry: 'wrote', action: record.action, report, at: when, received: stamp.received,
        observed: stamp.observed, modality: 'text', device: 'chat', text: w.text, state: record.state, delivery: record.delivery, why: record.why }) });
    },
    prepareRead: (record: ReadResultRecord, stamp: Stamp) => {
      const r = read.get(record.action);
      if (!r) fail('READ_NOT_REQUESTED');
      checkNonce(r.nonce, record.nonce);
      if (r.settled) fail('READ_ALREADY_SETTLED');
      if (r.device !== record.device || r.item !== record.item || r.from !== record.from) fail('READ_MISMATCH');
      const p = progress.get(record.device + '\u0000' + record.item);
      if (p?.total != null && p.total !== record.total) fail('READ_MISMATCH');
      const when = at(record.t_end, record.clock), report = refOf(record);
      // The reading cost is part of the record: how much was read and how long it took.
      return Object.freeze({
        entry: Object.freeze({ entry: 'read', ref: report, action: record.action, at: when, received: stamp.received, observed: stamp.observed,
          modality: 'text', device: record.device, sender_label: record.sender_label, text: record.text, from: record.from,
          upto: record.upto, total: record.total, complete: record.complete, read_s: record.read_s, interrupted_by: record.interrupted_by }),
        row: Object.freeze({ ledger: 'reading', row: Object.freeze({ row: 'read', action: record.action, device: record.device,
          item: record.item, from: record.from, upto: record.upto, total: record.total, complete: record.complete,
          read_s: record.read_s, units_read: record.upto - record.from, interrupted_by: record.interrupted_by, at: when, report }) }) });
    },
    prepareNotSent: (action: string, when: EdgeTime, stamp: Stamp) => {
      const s = say.get(action), w = write.get(action), r = read.get(action);
      if (s && !s.settled) return said(action, s, 0, null, when, stamp, false, 'fault');
      if (w && w.last === null) return Object.freeze({
        entry: Object.freeze({ entry: 'wrote', action, report: null, at: when, received: stamp.received, observed: stamp.observed, modality: 'text',
          device: 'chat', text: w.text, state: 'unsent', delivery: null, why: 'tool_unavailable' }),
        row: Object.freeze({ ledger: 'written', row: Object.freeze({ row: 'receipt', action, state: 'unsent', delivery: null,
          why: 'tool_unavailable', typing_s: null, at: when, report: null }) }) });
      if (r && !r.settled) {
        const p = progress.get(r.device + '\u0000' + r.item);
        return Object.freeze({
          entry: Object.freeze({ entry: 'read', ref: null, action, at: when, received: stamp.received, observed: stamp.observed, modality: 'text',
            device: r.device, sender_label: null, text: null, from: r.from, upto: r.from, total: p?.total ?? r.from, complete: false,
            read_s: 0, interrupted_by: 'fault' }),
          row: Object.freeze({ ledger: 'reading', row: Object.freeze({ row: 'read', action, device: r.device, item: r.item, from: r.from,
            upto: r.from, total: p?.total ?? r.from, complete: false, read_s: 0, units_read: 0, interrupted_by: 'fault', at: when, report: null }) }) });
      }
      return null;
    },
    markUnknown: (action: string, nonce: string) => {
      // Only something carrying the right nonce can change anything: a forged report cannot cancel her read.
      const s = say.get(action), w = write.get(action), r = read.get(action);
      if (s && !s.settled && s.nonce === nonce) { s.recovered = true; return 'say'; }
      if (w && w.last === null && w.nonce === nonce) { w.recovered = true; return 'write'; }
      if (r && !r.settled && r.nonce === nonce) { r.recovered = true; return 'read'; }
      return null;
    },
    markSessionUnknown: (session: string) => {
      let n = 0;
      for (const s of say.values()) if (!s.settled && !s.recovered && s.session === session) { s.recovered = true; n++; }
      for (const w of write.values()) if (w.last === null && !w.recovered && w.session === session) { w.recovered = true; n++; }
      for (const r of read.values()) if (!r.settled && !r.recovered && r.session === session) { r.recovered = true; n++; }
      return n;
    },
    commit,
    reconcile: (entries: readonly HistoryEntry[]) => {
      let rebuilt = 0;
      for (const e of entries) {
        if (e.entry === 'said') {
          const s = say.get(e.action);
          if (s && !s.settled) { commit({ ledger: 'said', row: { row: 'played', action: e.action, said: e.said, unsaid: e.unsaid,
            played_units: e.played_units, total_units: e.total_units, complete: e.complete, interrupted_by: e.interrupted_by, at: e.at, report: e.report } }); rebuilt++; }
        } else if (e.entry === 'wrote' || e.entry === 'delivery') {
          const w = write.get(e.action);
          if (w && !w.reports.some(r => sameRef(r, e.report)) && !(e.report === null && w.last !== null)
            && receiptAllowed(w.last, { state: e.state, delivery: e.delivery })) {
            commit({ ledger: 'written', row: { row: 'receipt', action: e.action, state: e.state, delivery: e.delivery, why: e.why,
              typing_s: null, at: e.at, report: e.report } }); rebuilt++;
          }
        } else if (e.entry === 'read') {
          const r = read.get(e.action), item = r?.item;
          if (r && !r.settled && item !== undefined) { commit({ ledger: 'reading', row: { row: 'read', action: e.action, device: e.device, item,
            from: e.from, upto: e.upto, total: e.total, complete: e.complete, read_s: e.read_s, units_read: e.upto - e.from,
            interrupted_by: e.interrupted_by, at: e.at, report: e.ref } }); rebuilt++; }
        }
      }
      return rebuilt;
    },
    outstanding: (now: number) => {
      const elapsedNow = tick(now);
      const status = (recovered: boolean, since: number, ttl: number) => recovered || elapsedNow - since > ttl ? 'unknown' as const : 'in_progress' as const;
      return Object.freeze([
        ...[...say].filter(([, s]) => !s.settled).map(([action, s]) => Object.freeze({ kind: 'say' as const, action, text: s.text,
          device: null, item: null, status: status(s.recovered, s.started, OUTSTANDING_TTL.say), since: s.at })),
        ...[...write].filter(([, w]) => w.last === null).map(([action, w]) => Object.freeze({ kind: 'write' as const, action, text: w.text,
          device: null, item: null, status: status(w.recovered, w.started, OUTSTANDING_TTL.write), since: w.at })),
        ...[...read].filter(([, r]) => !r.settled).map(([action, r]) => Object.freeze({ kind: 'read' as const, action, text: null,
          device: r.device, item: r.item, status: status(r.recovered, r.started, OUTSTANDING_TTL.read), since: r.at })),
      ]);
    },
    readProgress: (device: 'chat' | 'mail', item: string) => {
      const p = progress.get(device + '\u0000' + item);
      return p === undefined ? null : Object.freeze({ device, item, upto: p.upto, total: p.total });
    },
    maxCycle: () => maxCycle,
  });
}
