import type { VisualSceneRecord } from './visual-scene-contract.ts';
import type { VisualSemanticRecord } from './visual-semantic-contract.ts';
import type { VisualRecord } from './visual-glance-contract.ts';
/** S2-1 (with S2-2/S2-4 routing): Core's single body-sense ingress. Every record from the edge comes through
 * `receive`, is decoded closed (edge-percept-contract.ts), and goes to exactly one place:
 *
 * | record                                         | goes to                                                     |
 * |------------------------------------------------|-------------------------------------------------------------|
 * | heard, to_her, text, final                     | dialogue history (percept entry); "now" of the next moment  |
 * |                                                | only if proven current (see Time)                           |
 * | heard, to_her, text, partial                   | RAM "hearing" slot only, if proven current, until a record  |
 * |                                                | of the same segment (or one without segments) and at most a |
 * |                                                | few Core seconds                                            |
 * | heard, event_only                              | event log: "someone was talking". No words anywhere.        |
 * | heard with words but not for her (other, or    | the words are dropped; the event log still gets "someone    |
 * | unknown by policy, or to_her below threshold), | was talking" (hearing is forced) when the session is known  |
 * | or a heard record refused for any reason       |                                                             |
 * | heard, self_output                             | event log (heard herself); never as the other party         |
 * | text_arrival                                   | event log + unread cue. No body.                            |
 * | read_result / playback / write_receipt         | only if it echoes the nonce of her own command; then her    |
 * |                                                | history first, the ledger row second (any session)          |
 * | link_echo answering Core's latest probe        | the body link: establishes or rotates the current session   |
 * |                                                | and anchors the body's clocks. Nothing in her history.      |
 *
 * Session: only a link echo that answers Core's own latest probe (a fresh nonce, so it is live and not a backlog)
 * establishes the session Core sends her commands to, or rotates it. Records of any other session (an older one, or
 * one never established) still go to her history and still settle her outputs by nonce, but never make their session
 * current; a session once replaced never becomes current again. After a Core restart there is no current session
 * until the body answers a new probe.
 *
 * Time: Core has two clocks. A monotonic clock (process-local, never stepped) carries every proof: the probe round
 * trip, the anchors and the question "is this now". The wall clock only stamps what is stored, so coarse ages survive
 * a restart. The echo carries the body's reading of each of its clocks; Core knows when it sent the probe and when
 * the echo came back, so the offset between that (session, clock) domain and Core's monotonic time lies within the
 * round trip. Every entry is stamped with Core's receipt time and the earliest time its observation can have
 * happened (anchor, round trip, the record's clock uncertainty and a drift allowance). A heard record is "now" only
 * if this proves it was observed within `lateAfterSeconds` (a partial: within `partialSeconds`) and is not past
 * `valid_until`. Without an anchor, or when the uncertainty does not allow the proof, it goes to her history marked
 * late and triggers no moment: a backlog can never claim that someone is speaking now. Raw edge times of different
 * domains are never compared. A body clock that steps contradicts its anchor: nothing it read up to then can be dated
 * any more. Refused records keep no content: the dev fault log gets the code and a reference made only of values
 * Core already knows. Only this module holds the history writer. */
import { createHash, randomBytes } from 'node:crypto';
import { isProxy } from 'node:util/types';
import type { EdgeBodySummaryRecord, EdgeBodyControlReceipt, BodySummaryTime } from './edge-body-summary.ts';
import type { AffectFeatureRecord } from './affect-feature-input.ts';
import type { AmbientObservationRecord } from './ambient-observation.ts';
import { decodeEdgeRecord, EDGE_IFACE, EDGE_LIMITS } from './edge-percept-contract.ts';
import type { EdgeRecord, EyeRecord, EffectorCommand, HeardRecord, LinkEchoRecord, LinkProbe, RecordRef, TextArrivalRecord, TurnObservation } from './edge-percept-contract.ts';
import type { EffectorLedgers, Prepared } from './effector-ledger.ts';
import type { RecordStore } from './perceptual-journal.ts';
import { createPerceptHistory } from './percept-history.ts';
import type { BodyJournalEntry, EdgeTime, EventEntry, HeardEntry, HistoryEntry, HistoryReader, Stamp } from './percept-history.ts';
import { errorCode, fail, label } from './sensory-validation.ts';

export type BodyBinding = Readonly<{ body_id: string }>;
export type IngressPolicy = Readonly<{
  /** v0.3 says speech not addressed to her is always event_only; for `unknown` it is Core's call. Default: drop words. */
  unknownAddressee: 'event_only' | 'keep_text';
  /** Core may correct the edge (v0.3 §1): below this, a `to_her` estimate is treated as unknown. */
  minAddressedConfidence: number;
  /** A heard record is current only if its anchored time proves it was observed at most this many Core seconds ago
   * (v0.2 §6: anything older is backfill). */
  lateAfterSeconds: number;
  /** A partial hypothesis is "being heard" only while its observation is at most this many Core seconds old. */
  partialSeconds: number;
  /** ASSUMED bound on how fast an edge clock may run against Core's monotonic clock, as a fraction. Widens an anchor by
   * the edge time elapsed since it was taken. 1e-3 leaves room for two unslewed crystal clocks; a clock being slewed
   * hard (NTP/chrony corrections) can exceed it. Not measured on the target machines. */
  maxClockDrift: number;
}>;
export const DEFAULT_INGRESS_POLICY: IngressPolicy = Object.freeze({ unknownAddressee: 'event_only', minAddressedConfidence: 0.5,
  lateAfterSeconds: 30, partialSeconds: 8, maxClockDrift: 1e-3 });
export type IngressResult = Readonly<{ outcome: 'ADMITTED' | 'DUPLICATE' | 'REFUSED'; code: string | null;
  /** What this record means for the cycle loop: a reason to take a moment, or nothing. */
  salient: 'heard' | 'arrival' | 'read' | 'visual' | null;
  /** Opt-in internal observation only. Stdio deliberately does not project this field. */
  trigger?: Readonly<{ kind: 'heard' | 'arrival' | 'visual'; ref: RecordRef }> }>;
// The original admitted result is the authority. Keep its public shape and the edge wire unchanged.
const directedHearing = new WeakMap<IngressResult, 'partial' | NonNullable<IngressResult['trigger']>>();
export function readDirectedHearing(result: IngressResult) { return directedHearing.get(result); }

/** A refused record (code and a reference made only of values Core already knows), or a link event worth a look
 * (CLOCK_STEPPED: which clock line and by about how many seconds). Never content. */
export type DevFault = Readonly<{ marker: 'DEV_BYPASS'; code: string; kind: string; ref: RecordRef | null; clock?: string; step?: number }>;
export type Cue = Readonly<{ handle: string; device: 'chat' | 'mail'; item: string; sender_label: string | null;
  received: number; observed: number | null; size: 'short' | 'medium' | 'long' | null; upto: number; total: number | null }>;
export type HearingSlot = Readonly<{ segment: number; content: string; confidence: number; turn?: TurnObservation }>;
/** Content-free deduplication also covers admitted partials and link echoes across restart. */
export type IngressSeen = Readonly<{ ref: RecordRef; digest: string }>;
/** A Core clock in seconds. The wall clock (default Date.now) stamps what is stored; the monotonic clock (default
 * performance.now) carries every proof of "now". Tests and replays inject fakes. */
export type CoreClock = () => number;

export type SensoryIngress = Readonly<{
  receive(raw: unknown): IngressResult;
  /** A new link probe for the body (when it connects, then as a heartbeat). Only an echo of the latest one counts. */
  probe(): LinkProbe;
  /** The effector port proved the command never left Core (typed `not_sent`): her history says it did not happen.
   * Throws if her history cannot be written; the caller then treats the output as UNKNOWN. */
  notSent(command: EffectorCommand, at: EdgeTime): void;
  /** The send proved nothing (it threw, or answered something else): the output is UNKNOWN, never resent. */
  outputUnknown(command: EffectorCommand): void;
  /** Read-only view of her history and event log. The writer never leaves this module. */
  history: HistoryReader;
  /** RAM working view; durable truth is the history, the event log and the ledgers. */
  hearing(): HearingSlot | null;
  /** Fixed earliest observation + original partial window (or valid_until), never a renewed deadline. */
  hearingDeadline(): number | null;
  /** Session changes and stepped clock domains invalidate captured snapshots; ordinary inputs do not. */
  generation(): number;
  cues(): readonly Cue[];
  cueByHandle(handle: string): Cue | null;
  now(): number;
  currentSession(): string | null;
  /** Passive inspection of admitted identity, not a contiguous delivery watermark. */
  ingressMaxSeq(): number | null;
  /** Same original monotonic anchor and drift bounds; never wall-time conversion. */
  clockBounds(session: string, clock: string, t: number): Readonly<{ lo: number; hi: number }> | null;
  clockBound(session: string, clock: string): boolean;
  /** Conservative inverse of this same live monotonic anchor, for one command expiry only. */
  edgeDeadline(session: string, clock: string, coreSeconds: number): number | null;
}>;

const KNOWN_KINDS = ['observed', 'predicted', 'inferred', 'text_arrival', 'read_result', 'playback', 'write_receipt', 'link_echo',
  'body_vocalization', 'wake_request', 'sensory_status', 'reflex_open', 'affect_features', 'ambient_observation', 'body_summary', 'body_control_receipt', 'scene_snapshot', 'visual_semantic'];
const MIC_KINDS = ['observed', 'predicted', 'inferred'];
const REPORT_KINDS = ['read_result', 'playback', 'write_receipt'];
type Peek = { kind: string; body_id: unknown; session: unknown; seq: unknown; action: unknown; nonce: unknown; sense: unknown;
  self_output: unknown; segment: unknown; t_start: unknown; t_end: unknown; clock: unknown; clock_unc: unknown;
  valid_until: unknown; addressed: unknown };
/** Reference fields read without invoking getters, proxy traps or toJSON. Never content. */
function safePeek(raw: unknown): Peek | null {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw) || isProxy(raw)) return null;
  const get = (key: string): unknown => { const d = Object.getOwnPropertyDescriptor(raw, key); return d && Object.hasOwn(d, 'value') ? d.value : undefined; };
  const kind = get('kind'), addressed = get('addressed');
  let value: unknown;
  if (addressed !== null && typeof addressed === 'object' && !Array.isArray(addressed) && !isProxy(addressed)) {
    const d = Object.getOwnPropertyDescriptor(addressed, 'value'); value = d && Object.hasOwn(d, 'value') ? d.value : undefined;
  }
  return { kind: typeof kind === 'string' && KNOWN_KINDS.includes(kind) ? kind : 'other', body_id: get('body_id'), session: get('session'),
    seq: get('seq'), action: get('action'), nonce: get('nonce'), sense: get('sense'), self_output: get('self_output'), segment: get('segment'),
    t_start: get('t_start'), t_end: get('t_end'), clock: get('clock'), clock_unc: get('clock_unc'), valid_until: get('valid_until'), addressed: value };
}
const refOf = (r: RecordRef): RecordRef => Object.freeze({ body_id: r.body_id, session: r.session, seq: r.seq });
const key = (session: string, n: number | string) => session + '\u0000' + n;
const finiteOr = (value: unknown, fallback: number) => typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : fallback;
const digest = (value: string) => createHash('sha256').update(value).digest('hex').slice(0, 16);
const RECOVERED = '\u0000recovered';
/** Where Core's monotonic time of an edge time lies: offset in [lo, hi], taken at edge time `edge` and monotonic time
 * `at`. After the clock was stepped, edge times up to `since` may belong to an earlier timeline and edge times below
 * `floor` to none: neither can be dated. */
type Anchor = Readonly<{ lo: number; hi: number; edge: number; at: number; since: number; floor: number }>;

export function createSensoryIngress(options: Readonly<{
  body: BodyBinding; stores: Readonly<{ history: RecordStore<HistoryEntry>; events: RecordStore<EventEntry>; seen: RecordStore<IngressSeen> }>;
  ledgers: EffectorLedgers; faults: RecordStore<DevFault>; policy?: Partial<IngressPolicy>; clock?: CoreClock; monotonic?: CoreClock;
  observationVersion?: 'V2';
  /** Trusted original composition only. Both callbacks run in its existing transaction. */
  visual?(record: VisualRecord, stamp: Stamp, ageMs: number | null): 'visual' | null;
  scene?(record: VisualSceneRecord, stamp: Stamp, ageMs: number | null): 'SCENE_DUPLICATE' | null;
  semantic?(record: VisualSemanticRecord, stamp: Stamp): 'SEMANTIC_DUPLICATE' | null;
  features?(record: AffectFeatureRecord, stamp: Stamp, ageMs: number | null, sourceEndAligned: boolean): void;
  /** The original composition validates its artifact binding and stages a journal entry; no live publication here. */
  ambient?(record: AmbientObservationRecord, stamp: Stamp, ageMs: number | null): void;
  eyes?: Readonly<{ receive(record: EyeRecord, stamp: Stamp): void; link(record: LinkEchoRecord, changed: boolean): void }>;
  interoception?: Readonly<{ summary(record: EdgeBodySummaryRecord, stamp: Stamp, timing: BodySummaryTime): BodyJournalEntry;
    receipt(record: EdgeBodyControlReceipt, stamp: Stamp): BodyJournalEntry }>;
}>): SensoryIngress {
  if (options.observationVersion !== undefined && options.observationVersion !== 'V2') fail('INGRESS_POLICY');
  const observeTriggers = options.observationVersion === 'V2';
  const body = Object.freeze({ body_id: label(options.body.body_id) });
  const policy: IngressPolicy = Object.freeze({ ...DEFAULT_INGRESS_POLICY, ...options.policy });
  if (!['event_only', 'keep_text'].includes(policy.unknownAddressee)
    || !Number.isFinite(policy.minAddressedConfidence) || policy.minAddressedConfidence < 0 || policy.minAddressedConfidence > 1
    || !Number.isFinite(policy.lateAfterSeconds) || policy.lateAfterSeconds <= 0
    || !Number.isFinite(policy.partialSeconds) || policy.partialSeconds <= 0
    || !Number.isFinite(policy.maxClockDrift) || policy.maxClockDrift < 0 || policy.maxClockDrift >= 1) fail('INGRESS_POLICY');
  const clock: CoreClock = options.clock ?? (() => Date.now() / 1000);
  const monotonic: CoreClock = options.monotonic ?? (() => performance.now() / 1000);
  const { ledgers } = options;
  const history = createPerceptHistory(options.stores);
  const seen = new Map<string, string>();
  const maxSeq = new Map<string, number>();
  const voices = new Map<string, string>();          // voice_key -> Core voice label
  const finalized = new Set<string>();               // (session, segment) that already ended
  const sessions = new Set<string>();                // sessions Core admitted at least one record from
  const anchors = new Map<string, Anchor>();         // (session, clock) -> anchor from the latest usable link echo
  const retired = new Set<string>();                 // sessions a later echo replaced: never current again
  // Producer identities belong to one original wire session and clock domain. This is
  // an index of existing feature/fault records, not a second measurement ledger.
  const measurementSources = new Map<string, Readonly<{ clock: string; epoch: string; version: string }>>();
  const measurementStepped = new Set<string>();
  // Both indexes are rebuilt from the ORIGINAL events stream. They do not own a second ledger.
  const ambientSources = new Map<string, string>(), ambientSamples = new Map<string, string>();
  const ambientSource = (r: AmbientObservationRecord) => JSON.stringify([r.producerEpoch, r.clock, r.sampleClock, r.inputPath, r.binding]);
  const ambientSample = (r: AmbientObservationRecord) => {
    const { seq: _seq, ...sample } = r; return JSON.stringify(sample);
  };
  const cues = new Map<string, Cue>(), handles = new Map<string, string>();
  let slot: (HearingSlot & { session: string; since: number; until: number }) | null = null;   // since: earliest monotonic time observed
  let nextHandle = 1, generation = 0, current: string | null = null;
  let pending: Readonly<{ nonce: string; sent: number }> | null = null;
  const domain = (session: string, edgeClock: string) => session + '\u0000' + edgeClock;
  /** Monotonic-time bounds of edge time `t` in its own domain, widened by `unc` and drift; null when the domain has no
   * anchor or `t` belongs to the earlier timeline of a stepped clock. */
  function toCore(session: string, edgeClock: string, t: number, unc: number): Readonly<{ lo: number; hi: number }> | null {
    const a = anchors.get(domain(session, edgeClock));
    if (a === undefined) return null;
    const widen = unc + policy.maxClockDrift * Math.abs(t - a.edge);
    // The entire uncertainty interval must belong to the new timeline. Testing only its centre lets a
    // post-step t=111 +/-2 cross the old timeline's since=110.01 and falsely become current.
    if (t - widen <= a.since || t - widen < a.floor) return null;
    return { lo: t + a.lo - widen, hi: t + a.hi + widen };
  }
  function stampFor(session: string, edgeClock: string, t: number, unc = 0): Stamp {
    const received = clock(), now = monotonic(), at = toCore(session, edgeClock, t, unc);
    // Nothing can have been observed after Core received it: an edge time that says so contradicts the anchor. The age
    // is measured on the monotonic clock and only then written as wall time.
    return Object.freeze({ received, observed: at === null || at.lo > now ? null : received - (now - at.lo) });
  }
  /** Proven current: by its anchor, counting every uncertainty, observed at most `within` seconds ago and not past
   * valid_until. Monotonic time only, so a stepped wall clock proves nothing. */
  function isCurrent(session: string, edgeClock: string, t_end: number, unc: number, valid_until: number | null,
    within = policy.lateAfterSeconds): boolean {
    if (session !== current) return false;
    const now = monotonic(), end = toCore(session, edgeClock, t_end, unc);
    if (end === null || end.lo > now || now - end.lo > within) return false;
    if (valid_until === null) return true;
    const until = toCore(session, edgeClock, valid_until, unc);
    return until !== null && now <= until.lo;
  }

  // Rebuild from durable state, so a restart forgets nothing she noticed: unread cues, admitted sequence numbers,
  // voice labels and finished segments. Current sessions and clock anchors are not rebuilt: they need a live echo.
  // History, ledger rows and cuts are atomic in the Core journal. Loading never repairs or replays work.
  for (const event of history.events()) {
    if (event.ref === null) continue;
    seen.set(key(event.ref.session, event.ref.seq), RECOVERED);
    if (event.ref.session !== '(refused)') sessions.add(event.ref.session);
    if (event.event === 'affect_features') for (const [name, group] of Object.entries(event.record.groups)) {
      if (group.measurement !== undefined) measurementSources.set(key(event.record.session, name), Object.freeze({
        clock: event.record.clock, epoch: group.measurement.sourceEpoch, version: group.sourceVersion }));
    }
    if (event.event === 'ambient_observation') {
      ambientSources.set(event.record.session, ambientSource(event.record));
      ambientSamples.set(key(event.record.session, event.record.sampleSeq), ambientSample(event.record));
    }
    if (event.event === 'arrival') addCue(event.device, event.item, event.sender_label, event.received, event.observed, event.size);
    else if ((event.event === 'someone_spoke' || event.event === 'self_echo') && event.segment !== null)
      finalized.add(key(event.ref.session, event.segment));
  }
  for (const row of options.faults.all()) if (row.code === 'CLOCK_STEPPED' && row.ref !== null)
    measurementStepped.add(row.ref.session);
  for (const entry of history.entries()) {
    const ref = entry.entry === 'heard' || entry.entry === 'read' || entry.entry === 'vocalized' ? entry.ref : entry.report;
    if (ref !== null) { seen.set(key(ref.session, ref.seq), RECOVERED); sessions.add(ref.session); }
    if (entry.entry === 'heard') {
      if (entry.voice_key !== null && entry.speaker !== null) voices.set(entry.voice_key, entry.speaker.voice);
      if (entry.segment !== null) finalized.add(key(entry.ref.session, entry.segment));
    }
  }

  for (const row of options.stores.seen.all()) {
    if (row.ref.body_id !== body.body_id) fail('BODY_BINDING');
    seen.set(key(row.ref.session, row.ref.seq), row.digest);
    maxSeq.set(row.ref.session, Math.max(maxSeq.get(row.ref.session) ?? -1, row.ref.seq));
    sessions.add(row.ref.session);
  }
  function remember(ref: RecordRef, value: string): void {
    options.stores.seen.append(Object.freeze({ ref, digest: value }));
    seen.set(key(ref.session, ref.seq), value);
    maxSeq.set(ref.session, Math.max(maxSeq.get(ref.session) ?? -1, ref.seq));
  }

  function addCue(device: 'chat' | 'mail', item: string, sender: string | null, received: number, observed: number | null,
    size: Cue['size']): void {
    const k = device + '\u0000' + item;
    if (handles.has(k)) return;
    const handle = String(nextHandle++), progress = ledgers.readProgress(device, item);
    handles.set(k, handle);
    const cue = Object.freeze({ handle, device, item, sender_label: sender, received, observed, size,
      upto: progress?.upto ?? 0, total: progress?.total ?? null });
    if (cue.total === null || cue.upto < cue.total) cues.set(handle, cue);
  }
  /** Core's voice label for a session track: labels never repeat across sessions or restarts. The key is a digest,
   * so an edge voice label (which might be a name) is never stored. */
  function voiceLabel(voiceKey: string): string {
    let v = voices.get(voiceKey);
    if (v === undefined) {
      const n = new Set(voices.values()).size;
      v = 'voice ' + String.fromCharCode(65 + (n % 26)) + (n >= 26 ? String(Math.floor(n / 26)) : '');
      voices.set(voiceKey, v);
    }
    return v;
  }
  function fault(code: string, peek: Peek | null): void {
    // Only values Core already knows go into the log: the bound body, a session it admitted before, an integer seq.
    const ref = peek === null ? null : Object.freeze({ body_id: peek.body_id === body.body_id ? body.body_id : '(other)',
      session: typeof peek.session === 'string' && sessions.has(peek.session) ? peek.session : '(unrecognised)',
      seq: typeof peek.seq === 'number' && Number.isSafeInteger(peek.seq) ? peek.seq : -1 });
    options.faults.append(Object.freeze({ marker: 'DEV_BYPASS', code, kind: peek?.kind ?? 'other', ref }));
  }
  const refused = (code: string, salient: IngressResult['salient'] = null): IngressResult => Object.freeze({ outcome: 'REFUSED', code, salient });
  function someoneSpoke(ref: RecordRef, t_start: number, t_end: number, edgeClock: string, addressed: 'to_her' | 'other' | 'unknown',
    timely: boolean, segment: number | null, stamp: Stamp) {
    history.note(Object.freeze({ event: 'someone_spoke', ref, t_start, t_end, clock: edgeClock, received: stamp.received,
      observed: stamp.observed, addressed, segment }));
    // Spoken to without words caught ("没听清") is still a reason for a moment if it is happening now: she may ask again.
    return addressed === 'to_her' && timely ? 'heard' as const : null;
  }
  let appended = false;
  function applyPrepared(prepared: Prepared<HistoryEntry>): void {
    history.append(prepared.entry);
    appended = true;
    ledgers.commit(prepared.row); // both appends belong to the same outer journal transaction
  }
  function endSlot(session: string, segment: number | null): void {
    // A record of the same segment ends it; a record without segments says nothing about which utterance ended, so it
    // ends it too. Another segment's record (someone else talking) does not.
    if (slot !== null && slot.session === session && (segment === null || segment === slot.segment)) slot = null;
  }
  function heard(record: HeardRecord): IngressResult['salient'] | 'TEXT_DROPPED' {
    const ref = refOf(record), stamp = stampFor(record.session, record.clock, record.t_end, record.clock_unc);
    const timely = isCurrent(record.session, record.clock, record.t_end, record.clock_unc, record.valid_until);
    const segmentKey = record.segment === null ? null : key(record.session, record.segment);
    if (record.self_output) {
      endSlot(record.session, record.segment);
      history.note(Object.freeze({ event: 'self_echo', ref, t_start: record.t_start, t_end: record.t_end, clock: record.clock,
        received: stamp.received, observed: stamp.observed, segment: record.segment }));
      return null;
    }
    if (record.stage === 'partial') {
      if (finalized.has(segmentKey!)) fail('PARTIAL_AFTER_FINAL');
      if (record.addressed.confidence < policy.minAddressedConfidence) fail('PARTIAL_NOT_TO_HER');
      // "Being heard" is a claim about now: only a partial proven to be at most partialSeconds old is shown, and only
      // until its observation is that old.
      if (!isCurrent(record.session, record.clock, record.t_end, record.clock_unc, record.valid_until, policy.partialSeconds))
        fail('PARTIAL_NOT_CURRENT');
      const since = toCore(record.session, record.clock, record.t_end, record.clock_unc)!.lo;
      const until = record.valid_until === null ? Infinity
        : toCore(record.session, record.clock, record.valid_until, record.clock_unc)!.lo;
      slot = Object.freeze({ segment: record.segment!, content: record.content!, confidence: record.confidence!, session: record.session,
        since, until: Math.min(since + policy.partialSeconds, until), ...(record.turn === undefined ? {} : { turn: record.turn }) });
      return null;
    }
    endSlot(record.session, record.segment);
    if (segmentKey !== null) finalized.add(segmentKey);

    if (record.retain === 'event_only') return someoneSpoke(ref, record.t_start, record.t_end, record.clock, record.addressed.value, timely,
      record.segment, stamp);
    const forHer = record.addressed.value === 'to_her' && record.addressed.confidence >= policy.minAddressedConfidence;
    if (!forHer && !(record.addressed.value === 'unknown' && policy.unknownAddressee === 'keep_text')) {
      someoneSpoke(ref, record.t_start, record.t_end, record.clock, 'unknown', timely, record.segment, stamp);
      return 'TEXT_DROPPED';
    }
    const trackKey = record.track_id !== null ? 'track:' + record.track_id
      : record.speaker_hyp !== null ? 'hyp:' + record.speaker_hyp.label : null;
    const voiceKey = trackKey === null ? null : digest(record.session + '\u0000' + trackKey);
    const entry: HeardEntry = Object.freeze({ entry: 'heard', ref, at: Object.freeze({ t: record.t_end, clock: record.clock }),
      received: stamp.received, observed: stamp.observed, modality: 'voice', device: Object.freeze({ body_id: record.body_id, sense: 'mic' }),
      top: record.content!, confidence: record.confidence!, alternatives: record.alternatives, lang: record.lang,
      speaker: voiceKey === null ? null : Object.freeze({ voice: voiceLabel(voiceKey), confidence: record.speaker_hyp?.confidence ?? null }),
      track_id: record.track_id, voice_key: voiceKey, segment: record.segment,
      addressed: Object.freeze({ value: record.addressed.value as 'to_her' | 'unknown', confidence: record.addressed.confidence }),
      affect_other: record.affect_other, events: record.events, late: !timely, ...(record.turn === undefined ? {} : { turn: record.turn }),
      provenance: Object.freeze({ label_ns: record.label_ns, calib: record.calib, artifact: record.artifact }) });
    history.append(entry);
    return timely ? 'heard' : null;
  }
  function arrival(record: TextArrivalRecord): IngressResult['salient'] {
    const stamp = stampFor(record.session, record.clock, record.t_arrival);
    const event: EventEntry = Object.freeze({ event: 'arrival', ref: refOf(record), at: Object.freeze({ t: record.t_arrival, clock: record.clock }),
      received: stamp.received, observed: stamp.observed, device: record.device, item: record.item, sender_label: record.sender_label, size: record.size });
    history.note(event);
    addCue(record.device, record.item, record.sender_label, stamp.received, stamp.observed, record.size);
    return 'arrival';
  }
  /** The body answered Core's latest probe: the only way a session becomes current, and the clocks' anchor. */
  function link(record: LinkEchoRecord): null {
    const probe = pending, now = monotonic();
    const beforeGeneration = generation;
    if (probe === null || record.nonce !== probe.nonce) fail('LINK_NONCE');
    if (record.session !== current && retired.has(record.session)) fail('SESSION_RETIRED');
    pending = null;   // one echo per probe
    for (const [edgeClock, t] of Object.entries(record.clocks)) {
      // The body read this clock while the probe was out: the monotonic time of that reading lies in [sent, now].
      const k = domain(record.session, edgeClock), next = { lo: probe.sent - t, hi: now - t, edge: t, at: now };
      const prior = anchors.get(k), drift = prior === undefined ? 0 : policy.maxClockDrift * (now - prior.at);
      const consistent = prior !== undefined && next.lo <= prior.hi + drift && next.hi >= prior.lo - drift;
      if (prior === undefined) anchors.set(k, Object.freeze({ ...next, since: -Infinity, floor: -Infinity }));
      else if (!consistent) {
        generation++; slot = null;
        measurementStepped.add(record.session);
        // A reading the old anchor cannot explain: the body's clock was stepped. Readings up to the latest one any
        // earlier timeline can have reached may belong to either, and readings below the earliest one the new timeline
        // can have had since the old anchor belong to neither: none of them is dated again. The rest can only be the
        // new timeline's. A step back by D seconds leaves the clock undatable for about D seconds.
        const oldNow = now - prior.lo + drift;
        anchors.set(k, Object.freeze({ ...next, since: Math.max(prior.since, oldNow), floor: t - (now - prior.at) - drift }));
        options.faults.append(Object.freeze({ marker: 'DEV_BYPASS', code: 'CLOCK_STEPPED', kind: 'link_echo', ref: refOf(record),
          clock: edgeClock, step: Math.round((t - oldNow) * 1000) / 1000 }));
      }
      // Otherwise keep whichever anchor is tighter now (drift widens an old one); what a step made undatable stays so.
      else if (next.hi - next.lo <= prior.hi - prior.lo + 2 * drift) anchors.set(k, Object.freeze({ ...next, since: prior.since, floor: prior.floor }));
    }
    if (record.session !== current) {
      // The body is in another session now: what it was still doing in the old one is UNKNOWN (never resent; a late
      // report with its nonce still settles it), and the old session never comes back.
      if (current !== null) { retired.add(current); ledgers.markSessionUnknown(current); }
      current = record.session; generation++; slot = null;
    }
    if (options.eyes !== undefined) {
      appended = true;
      options.eyes.link(record, generation !== beforeGeneration);
    }
    return null;
  }
  function updateCue(device: 'chat' | 'mail', item: string): void {
    const handle = handles.get(device + '\u0000' + item);
    const cue = handle === undefined ? undefined : cues.get(handle);
    if (handle === undefined || cue === undefined) return;
    const progress = ledgers.readProgress(device, item);
    if (progress !== null && progress.total !== null && progress.upto >= progress.total) cues.delete(handle);
    else if (progress !== null) cues.set(handle, Object.freeze({ ...cue, upto: progress.upto, total: progress.total }));
  }
  function route(record: EdgeRecord): IngressResult['salient'] | 'TEXT_DROPPED' | 'SCENE_DUPLICATE' | 'SEMANTIC_DUPLICATE' {
    switch (record.kind) {
      case 'observed': return heard(record);
      case 'text_arrival': return arrival(record);
      case 'read_result':
        applyPrepared(ledgers.prepareRead(record, stampFor(record.session, record.clock, record.t_end)));
        updateCue(record.device, record.item); // only exposed after the shared journal transaction commits
        return 'read';
      case 'body_vocalization': {
        const started = record.t_start === null ? null : Object.freeze({ t: record.t_start, clock: record.clock });
        const ended = record.t_end === null ? null : Object.freeze({ t: record.t_end, clock: record.clock });
        const stamp = ended === null ? Object.freeze({ received: clock(), observed: null })
          : stampFor(record.session, record.clock, ended.t);
        history.append(Object.freeze({ entry: 'vocalized', ref: refOf(record), clip_id: record.clip_id,
          context: record.context, text: record.text, lang: record.lang, outcome: record.outcome,
          played24: record.played24, queued24: record.queued24,
          at: ended, started, ended, ...stamp, modality: 'voice' }));
        appended = true;
        return null; // No SAY ledger, reply, neural event or new cognitive opportunity.
      }
      case 'playback': applyPrepared(ledgers.preparePlayback(record, stampFor(record.session, record.clock, record.t_end))); return null;
      case 'write_receipt': applyPrepared(ledgers.prepareReceipt(record, stampFor(record.session, record.clock, record.t))); return null;
      case 'link_echo': return link(record);
      case 'body_summary': {
        if (options.interoception === undefined) fail('BODY_SUMMARY_NOT_CONFIGURED');
        if (record.session !== current) fail('BODY_SUMMARY_SESSION');
        const stamp = stampFor(record.session, record.clock, record.t_end);
        const ms = (b: Readonly<{lo:number;hi:number}> | null) => b === null ? null : Object.freeze({lo:b.lo*1000,hi:b.hi*1000});
        const timing = Object.freeze({arrivalMs:monotonic()*1000,
          start:ms(toCore(record.session,record.clock,record.t_start,0)),end:ms(toCore(record.session,record.clock,record.t_end,0))});
        // The callback validates before appending. It must publish no live owner state in this transaction.
        const entry = options.interoception.summary(record,stamp,timing);
        appended = true; history.note(entry);
        return null;
      }
      case 'body_control_receipt': {
        if (options.interoception === undefined) fail('BODY_SUMMARY_NOT_CONFIGURED');
        const entry = options.interoception.receipt(record,stampFor(record.session,record.clock,record.t));
        appended = true; history.note(entry);
        return null;
      }
      case 'affect_features': {
        if (options.features === undefined) fail('AFFECT_FEATURES_NOT_CONFIGURED');
        if (record.session !== current) fail('AFFECT_FEATURE_SESSION');
        const measured = Object.entries(record.groups).filter(([, group]) => group.measurement !== undefined);
        for (const [name, group] of measured) {
          const prior = measurementSources.get(key(record.session, name));
          if (measurementStepped.has(record.session) || (prior !== undefined && (prior.clock !== record.clock
            || prior.epoch !== group.measurement!.sourceEpoch || prior.version !== group.sourceVersion)))
            fail('AFFECT_MEASUREMENT_SESSION');
        }
        let sourceEndAligned = false;
        if (record.sourceRef !== null) {
          const source = record.sourceRef;
          // Refused microphone records may retain a no-words fallback. Only the original
          // admitted digest, also restored from the existing ingress stream, is a source.
          const admittedDigest = seen.get(key(source.session, source.seq));
          if (admittedDigest === undefined || admittedDigest === RECOVERED) fail('AFFECT_FEATURE_SOURCE');
          const matches = (r: RecordRef | null) => r !== null && r.body_id === source.body_id && r.session === source.session && r.seq === source.seq;
          const heard = history.entries().find(e => e.entry === 'heard' && matches(e.ref));
          const speech = heard === undefined ? history.events().find(e => e.event === 'someone_spoke' && matches(e.ref)) : undefined;
          const sourceEnd = heard?.entry === 'heard' ? heard.at : speech?.event === 'someone_spoke' ? { t: speech.t_end, clock: speech.clock } : null;
          if (sourceEnd === null) fail('AFFECT_FEATURE_SOURCE');
          // The original ear rounds its report to milliseconds. Prosody retains the same unrounded stretch end.
          sourceEndAligned = sourceEnd.clock === record.clock && Math.abs(sourceEnd.t - record.t_end)
            <= .0005 + Number.EPSILON * Math.max(sourceEnd.t, record.t_end);
        }
        const stamp = stampFor(record.session, record.clock, record.t_end);
        const bounds = toCore(record.session, record.clock, record.t_end, 0), now = monotonic();
        // Oldest proven sample time gives a conservative age upper bound.
        const ageMs = bounds === null || bounds.lo > now ? null : (now - bounds.lo) * 1000;
        appended = true;
        options.features(record, stamp, ageMs, sourceEndAligned);
        for (const [name, group] of measured) measurementSources.set(key(record.session, name), Object.freeze({
          clock: record.clock, epoch: group.measurement!.sourceEpoch, version: group.sourceVersion }));
        return null; // Features cannot create a second heard event or model opportunity.
      }
      case 'ambient_observation': {
        if (options.ambient === undefined) fail('AMBIENT_NOT_CONFIGURED');
        if (record.session !== current) fail('AMBIENT_SESSION');
        const source = ambientSource(record), priorSource = ambientSources.get(record.session);
        if (measurementStepped.has(record.session) || (priorSource !== undefined && priorSource !== source)) fail('AMBIENT_SOURCE_SESSION');
        const stamp = stampFor(record.session, record.clock, record.t_end);
        const bounds = toCore(record.session, record.clock, record.t_end, 0), now = monotonic();
        const ageMs = bounds === null || bounds.lo > now ? null : (now - bounds.lo) * 1000;
        appended = true;
        options.ambient(record, stamp, ageMs);
        ambientSources.set(record.session, source);
        ambientSamples.set(key(record.session, record.sampleSeq), ambientSample(record));
        return null;
      }
      case 'visual_semantic': {
        if (options.semantic === undefined) fail('VISUAL_SEMANTIC_NOT_CONFIGURED');
        if (record.session !== current) fail('VISUAL_SEMANTIC_SESSION');
        // The owner uses the ORIGINAL capture's time proof, not a new anchor at completion.
        const result = options.semantic(record, { received: clock(), observed: null });
        appended = result !== 'SEMANTIC_DUPLICATE';
        return result;
      }
      case 'scene_snapshot': {
        if (options.scene === undefined) fail('VISUAL_SCENE_NOT_CONFIGURED');
        if (record.session !== current) fail('VISUAL_SCENE_SESSION');
        const time = record.frame ?? record, stamp = stampFor(record.session, time.clock, time.t);
        const bounds = toCore(record.session, time.clock, time.t, 0), now = monotonic();
        const ageMs = bounds === null || bounds.lo > now ? null : (now - bounds.lo) * 1000;
        const result = options.scene(record, stamp, ageMs);
        appended = result !== 'SCENE_DUPLICATE';
        return result;
      }
      case 'look_result': case 'visual_attention': {
        if (options.visual === undefined) fail('VISUAL_NOT_CONFIGURED');
        if (record.session !== current) fail('VISUAL_SESSION');
        const time = record.kind === 'visual_attention' ? record.frame : record.frame ?? record;
        const stamp = stampFor(record.session, time.clock, time.t);
        const bounds = toCore(record.session, time.clock, time.t, 0), now = monotonic();
        const ageMs = bounds === null || bounds.lo > now ? null : (now - bounds.lo) * 1000;
        const result = options.visual(record, stamp, ageMs);
        appended = true;
        return result;
      }
      case 'wake_request': case 'sensory_status': case 'reflex_open': {
        if (options.eyes === undefined) fail('EYES_NOT_CONFIGURED');
        const stamp = stampFor(record.session, record.clock, record.t);
        appended = true;
        options.eyes.receive(record, stamp);
        return null; // never a new cognitive opportunity
      }
    }
  }
  /** Fail closed on words, open on the fact of speech. A report with the right nonce that is itself unusable makes her
   * action UNKNOWN: it neither proves nor disproves what the body did. */
  function afterRefusal(code: string, peek: Peek | null): IngressResult['salient'] {
    if (peek === null || peek.body_id !== body.body_id || typeof peek.session !== 'string') return null;
    const session = peek.session, seq = peek.seq, segment = typeof peek.segment === 'number' && Number.isSafeInteger(peek.segment) ? peek.segment : null;
    if (MIC_KINDS.includes(peek.kind)) {
      endSlot(session, segment);
      // One event per refused record, only for a session Core already admitted (its name is then known, not free text),
      // never for her own echo.
      if (peek.sense === 'mic' && peek.self_output !== true && sessions.has(session) && code !== 'PARTIAL_AFTER_FINAL'
        && code !== 'PARTIAL_NOT_TO_HER' && code !== 'PARTIAL_NOT_CURRENT' && typeof seq === 'number' && Number.isSafeInteger(seq) && seq >= 0
        && !seen.has(key(session, seq))) {
        // No usable clock name: it cannot be dated (another clock's anchor never stands in).
        const edgeClock = ((): string | null => { try { return label(peek.clock, 64); } catch { return null; } })();
        // Its time counts only if every part of it is usable; otherwise nobody knows when it was, and it is no moment.
        const t_end = finiteOr(peek.t_end, -1), t_start = t_end >= 0 ? Math.min(finiteOr(peek.t_start, t_end), t_end) : 0;
        const unc = typeof peek.clock_unc === 'number' && peek.clock_unc >= 0 && peek.clock_unc <= EDGE_LIMITS.maxClockUncertainty ? peek.clock_unc : null;
        const validUntil = peek.valid_until === null ? null : finiteOr(peek.valid_until, -1);
        const dated = edgeClock !== null && t_end >= 0 && unc !== null;
        const timely = dated && validUntil !== -1 && isCurrent(session, edgeClock, t_end, unc, validUntil);
        const stamp = dated ? stampFor(session, edgeClock, t_end, unc) : Object.freeze({ received: clock(), observed: null });
        const addressed = peek.addressed === 'to_her' ? 'to_her' : peek.addressed === 'other' ? 'other' : 'unknown';
        remember(Object.freeze({ body_id: body.body_id, session, seq }), RECOVERED);
        return someoneSpoke(Object.freeze({ body_id: body.body_id, session, seq }), t_start, t_end >= 0 ? t_end : 0,
          edgeClock ?? '(unrecognised)', addressed, timely, segment, stamp);
      }
      return null;
    }
    // A storage failure (INTERNAL) is not the body's fault.
    if (code !== 'INTERNAL' && REPORT_KINDS.includes(peek.kind) && typeof peek.action === 'string' && typeof peek.nonce === 'string') {
      const kind = ledgers.markUnknown(peek.action, peek.nonce);
      if (kind === 'read') return 'read';
    }
    return null;
  }
  return Object.freeze({
    history: Object.freeze({ entries: () => history.entries(), events: () => history.events() }),
    // @boundary in BODY_SENSE sensory-ingress.receive
    receive: (raw: unknown): IngressResult => {
      const peek = safePeek(raw);
      let record: EdgeRecord;
      try { record = decodeEdgeRecord(raw); } catch (error) {
        const code = errorCode(error);
        fault(code, peek);
        return refused(code, afterRefusal(code, peek));
      }
      if (record.body_id !== body.body_id) { fault('BODY_BINDING', peek); return refused('BODY_BINDING'); }
      // Records are idempotent per (session, seq): an identical repeat is a duplicate, a different one a conflict.
      const k = key(record.session, record.seq), encoded = createHash('sha256').update(JSON.stringify(record)).digest('hex'), prior = seen.get(k);
      if (prior !== undefined) {
        if (prior === encoded || prior === RECOVERED) return Object.freeze({ outcome: 'DUPLICATE', code: null, salient: null });
        fault('SEQ_CONFLICT', peek); if (MIC_KINDS.includes(record.kind)) endSlot(record.session, record.kind === 'observed' ? record.segment : null);
        return refused('SEQ_CONFLICT');
      }
      if (record.kind === 'body_vocalization') {
        // One terminal per original body clip, even on a new transport sequence or cold open.
        // The original committed history is the only terminal store.
        const priorClip = history.entries().find(e => e.entry === 'vocalized'
          && e.ref.session === record.session && e.clip_id === record.clip_id);
        if (priorClip?.entry === 'vocalized') {
          if (priorClip.context !== record.context || priorClip.text !== record.text || priorClip.lang !== record.lang
            || priorClip.outcome !== record.outcome || priorClip.played24 !== record.played24 || priorClip.queued24 !== record.queued24
            || (priorClip.started?.t ?? null) !== record.t_start || (priorClip.ended?.t ?? null) !== record.t_end) {
            fault('BODY_VOCALIZATION_CONFLICT', peek); return refused('BODY_VOCALIZATION_CONFLICT');
          }
          remember(refOf(record), encoded);
          return Object.freeze({ outcome: 'DUPLICATE', code: null, salient: null });
        }
      }
      if (record.kind === 'ambient_observation' && options.ambient !== undefined && record.session === current) {
        const priorSample = ambientSamples.get(key(record.session, record.sampleSeq));
        if (priorSample !== undefined) {
          if (priorSample !== ambientSample(record)) { fault('AMBIENT_SAMPLE_CONFLICT', peek); return refused('AMBIENT_SAMPLE_CONFLICT'); }
          // A cached measurement on a new transport seq remains one observation, including after cold recovery.
          remember(refOf(record), encoded);
          return Object.freeze({ outcome: 'DUPLICATE', code: null, salient: null });
        }
      }
      appended = false;
      let routed: IngressResult['salient'] | 'TEXT_DROPPED' | 'SCENE_DUPLICATE' | 'SEMANTIC_DUPLICATE';
      try { routed = route(record); } catch (error) {
        if (appended) throw error; // no partially committed history/ledger pair, even if a caller catches receive
        const code = errorCode(error);
        fault(code, peek);

        return refused(code, afterRefusal(code, peek));
      }
      // Admitting a record never changes where her commands go: only a link echo does (in `link`).
      remember(refOf(record), encoded);
      sessions.add(record.session);
      if (routed === 'SCENE_DUPLICATE' || routed === 'SEMANTIC_DUPLICATE') return Object.freeze({ outcome: 'DUPLICATE', code: null, salient: null });
      if (routed === 'TEXT_DROPPED') { fault('TEXT_DROPPED', peek); return Object.freeze({ outcome: 'ADMITTED', code: 'TEXT_DROPPED', salient: null }); }
      // A partial reached here only after the current-segment and freshness checks in heard().
      // A timely transcript with an unknown addressee can still be salient under keep_text.
      const directed = record.kind === 'observed' && !record.self_output && record.addressed.value === 'to_her'
        && record.addressed.confidence >= policy.minAddressedConfidence ? record : null;
      const trigger = (observeTriggers || directed !== null) && (routed === 'heard' || routed === 'arrival' || routed === 'visual')
        ? Object.freeze({ kind: routed, ref: Object.freeze(refOf(record)) }) : undefined;
      const result = Object.freeze({ outcome: 'ADMITTED' as const, code: null, salient: routed,
        ...(observeTriggers && trigger !== undefined ? { trigger } : {}) });
      if (directed?.stage === 'partial' && directed.turn?.backchannel !== true && directed.turn?.event !== 'ended')
        directedHearing.set(result, 'partial');
      else if (directed !== null && trigger?.kind === 'heard') directedHearing.set(result, trigger);
      return result;
    },
    probe: (): LinkProbe => {
      const nonce = randomBytes(16).toString('hex');
      pending = Object.freeze({ nonce, sent: monotonic() });
      return Object.freeze({ iface: EDGE_IFACE, kind: 'link_probe', body_id: body.body_id, nonce });
    },
    notSent: (command: EffectorCommand, at: EdgeTime) => {
      const now = clock();
      const prepared = ledgers.prepareNotSent(command.action, at, Object.freeze({ received: now, observed: now }));
      if (prepared !== null) applyPrepared(prepared);
    },
    outputUnknown: (command: EffectorCommand) => { ledgers.markUnknown(command.action, command.nonce); },
    hearing: () => slot !== null && slot.session === current && monotonic() <= slot.until
      ? Object.freeze({ segment: slot.segment, content: slot.content, confidence: slot.confidence, ...(slot.turn === undefined ? {} : { turn: slot.turn }) }) : null,
    hearingDeadline: () => slot?.until ?? null,
    generation: () => generation,
    cues: () => Object.freeze([...cues.values()]),
    cueByHandle: (handle: string) => cues.get(handle) ?? null,
    now: () => clock(),
    currentSession: () => current,
    ingressMaxSeq: () => current === null ? null : maxSeq.get(current) ?? null,
    clockBounds: (session: string, edgeClock: string, t: number) => session !== current || !Number.isFinite(t) || t < 0
      ? null : toCore(session, edgeClock, t, 0),
    edgeDeadline: (session: string, edgeClock: string, coreSeconds: number) => {
      const a = anchors.get(domain(session, edgeClock));
      if (session !== current || a === undefined || !Number.isFinite(coreSeconds)) return null;
      const d = policy.maxClockDrift;
      const t = coreSeconds >= a.edge + a.hi ? (coreSeconds - a.hi + d*a.edge)/(1+d)
        : (coreSeconds - a.hi - d*a.edge)/(1-d);
      const bounds = Number.isFinite(t) && t >= 0 ? toCore(session,edgeClock,t,0) : null;
      // Round down one microsecond; never manufacture a midpoint or reset TTL at arrival.
      const safe = t - 1e-6, check = bounds === null || safe < 0 ? null : toCore(session,edgeClock,safe,0);
      return check !== null && check.hi <= coreSeconds ? safe : null;
    },
    clockBound: (session: string, edgeClock: string) => {
      const a = anchors.get(domain(session, edgeClock));
      return session === current && a !== undefined && toCore(session, edgeClock, a.edge, 0) !== null;
    },
  });
}
