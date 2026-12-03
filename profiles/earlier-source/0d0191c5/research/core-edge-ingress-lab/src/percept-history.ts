/** S2-4: her dialogue history and her event log hold percepts, not transport truth.
 *
 * - The other party's speech is stored as she heard it: top hypothesis, confidence, alternatives, device, modality,
 *   voice guess and addressee estimate. A mishearing stays a mishearing.
 * - Text enters only as what she read (with the reading cost), never as a delivered message.
 * - Her own outputs come back from the body: what was actually said (and what stayed unsaid), what was written
 *   and what happened to it. Core never writes "she said X" from its own intent.
 * - Speech not addressed to her never enters the dialogue history; the event log keeps only "someone was talking".
 * - Development truth lives in a separate DEV_BYPASS ledger (dev-truth-ledger.ts) and is never read back here.
 * - Only the sensory ingress holds the writer; the cycle gets the reader (G-1 checks this). Any other holder of
 *   the writer would be a telepathy channel.
 *
 * Replaces the INPUT_TAKEN text utterance of `cognitive-cycle-context.ts` (I-26) and the curation evidence shape
 * `{speakerId, speakerRole, mode, selectedText, occurredAt}` of `learning-dataset-manifest.ts` (F-13). */
import type { Hypothesis, RecordRef } from './edge-percept-contract.ts';
import type { RecordStore } from './jsonl-store.ts';

export type EdgeTime = Readonly<{ t: number; clock: string }>;
/** Core's own time for an entry: when Core admitted it (`received`, Core clock seconds) and the earliest Core time at
 * which the observation can have happened (`observed`), converted from edge time through the anchor of its own
 * (session, clock) domain and widened by every uncertainty (probe round trip, the record's clock uncertainty, drift).
 * `observed` is null when that domain has no anchor or the edge time contradicts it: then nobody knows when it
 * happened. Raw edge times of different domains are never compared. Age in the prompt = now - observed (never
 * understated). */
export type Stamp = Readonly<{ received: number; observed: number | null }>;
export type HeardEntry = Readonly<{
  entry: 'heard'; ref: RecordRef; at: EdgeTime; received: number; observed: number | null; modality: 'voice';
  device: Readonly<{ body_id: string; sense: 'mic' }>;
  top: string; confidence: number; alternatives: readonly Hypothesis[]; lang: string | null;
  /** Core's voice label for this track (a guess about whose voice), never an identity. The edge's own speaker
   * label is not kept: v0.3 gives the edge only a session track, and Core does the mapping. */
  speaker: Readonly<{ voice: string; confidence: number | null }> | null;
  track_id: string | null;
  /** Opaque digest of the session track (or edge voice label) this voice label belongs to; rebuilds the mapping. */
  voice_key: string | null;
  /** Edge segment of this utterance, if the edge used segments (partial hypotheses). */
  segment: number | null;
  addressed: Readonly<{ value: 'to_her' | 'unknown'; confidence: number }>;
  affect_other: Readonly<{ label: string; calibrated: boolean }> | null;
  /** Paralinguistic events heard with the words (laughter, cough...), as labelled by the edge. */
  events: readonly string[];
  /** Not proven current: its domain has no anchor, or (counting the anchor's uncertainty) it may be older than the
   * ingress allows or past `valid_until` (v0.2 §6 backfill). A past or undatable observation, never evidence that
   * someone is speaking now; it goes to history but triggers no moment. */
  late: boolean;
  provenance: Readonly<{ label_ns: string; calib: Readonly<Record<string, string | null>>;
    artifact: Readonly<Record<string, string | readonly string[]>> }>;
}>;
/** A read result, or a read that failed (`text` null, `interrupted_by` 'fault'). `ref` is the body's report. */
export type ReadEntry = Readonly<{
  entry: 'read'; ref: RecordRef | null; action: string; at: EdgeTime; received: number; observed: number | null; modality: 'text'; device: 'chat' | 'mail';
  sender_label: string | null; text: string | null; from: number; upto: number; total: number; complete: boolean;
  read_s: number; interrupted_by: string | null;
}>;
/** What her voice actually did. `report` null: the command provably never left Core (her voice failed). */
export type SaidEntry = Readonly<{
  entry: 'said'; action: string; report: RecordRef | null; at: EdgeTime; received: number; observed: number | null; modality: 'voice'; said: string; unsaid: string;
  played_units: number; total_units: number; complete: boolean; interrupted_by: string | null;
}>;
export type WroteEntry = Readonly<{
  entry: 'wrote'; action: string; report: RecordRef | null; at: EdgeTime; received: number; observed: number | null; modality: 'text'; device: 'chat'; text: string;
  state: 'sent' | 'unsent' | 'handed_over'; delivery: 'UNKNOWN' | 'CLIENT_REPORTED_RECEIVED' | null; why: string | null;
}>;
/** A later receipt for a message she already wrote (handed over -> sent -> received, or handed over -> not sent). */
export type DeliveryEntry = Readonly<{ entry: 'delivery'; action: string; report: RecordRef; at: EdgeTime; received: number; observed: number | null;
  state: 'sent' | 'unsent' | 'handed_over'; delivery: 'UNKNOWN' | 'CLIENT_REPORTED_RECEIVED' | null; why: string | null }>;
export type HistoryEntry = HeardEntry | ReadEntry | SaidEntry | WroteEntry | DeliveryEntry;

export type EventEntry =
  /** No words. `to_her` here means: someone spoke to her but the words were not caught (no text retained). */
  | Readonly<{ event: 'someone_spoke'; ref: RecordRef; t_start: number; t_end: number; clock: string; received: number; observed: number | null;
    addressed: 'to_her' | 'other' | 'unknown'; segment: number | null }>
  | Readonly<{ event: 'arrival'; ref: RecordRef; at: EdgeTime; received: number; observed: number | null; device: 'chat' | 'mail'; item: string;
    sender_label: string | null; size: 'short' | 'medium' | 'long' | null }>
  | Readonly<{ event: 'self_echo'; ref: RecordRef; t_start: number; t_end: number; clock: string; received: number; observed: number | null;
    segment: number | null }>;

export type HistoryReader = Readonly<{ entries(): readonly HistoryEntry[]; events(): readonly EventEntry[] }>;
export type HistoryWriter = Readonly<{ append(entry: HistoryEntry): number; note(event: EventEntry): number }>;
export type PerceptHistory = HistoryReader & HistoryWriter;

export function createPerceptHistory(stores: Readonly<{ history: RecordStore<HistoryEntry>; events: RecordStore<EventEntry> }>): PerceptHistory {
  return Object.freeze({
    append: (entry: HistoryEntry) => { stores.history.append(entry); return stores.history.size(); },
    note: (event: EventEntry) => { stores.events.append(event); return stores.events.size(); },
    entries: () => stores.history.all(),
    events: () => stores.events.all(),
  });
}

/** Evidence for memory formation and post-birth curation (replaces F-13's selectedText). Built only from her
 * percept records: what she heard (with uncertainty), what she read, what she actually said or wrote. */
export type PerceptEvidence = Readonly<{
  source: 'heard' | 'read' | 'own_speech' | 'own_writing';
  modality: 'voice' | 'text'; device: string; at: EdgeTime;
  content: string | null; confidence: number | null; alternatives: readonly Hypothesis[];
  speaker: Readonly<{ voice: string; confidence: number | null }> | null;
  addressed: Readonly<{ value: string; confidence: number }> | null;
  /** Own speech: the part that stayed unsaid. Own writing: delivery state. Reading: whether it was read to the end. */
  outcome: string | null;
}>;

export function perceptEvidence(entry: HistoryEntry): PerceptEvidence | null {
  switch (entry.entry) {
    case 'heard': return Object.freeze({ source: 'heard', modality: 'voice', device: 'mic', at: entry.at,
      content: entry.top, confidence: entry.confidence, alternatives: entry.alternatives, speaker: entry.speaker,
      addressed: entry.addressed, outcome: entry.late ? 'reported_late' : null });
    case 'read': return Object.freeze({ source: 'read', modality: 'text', device: entry.device, at: entry.at,
      content: entry.text, confidence: null, alternatives: Object.freeze([]), speaker: null, addressed: null,
      outcome: entry.complete ? 'read_to_end' : 'read_partly' });
    case 'said': return Object.freeze({ source: 'own_speech', modality: 'voice', device: 'speaker', at: entry.at,
      content: entry.said === '' ? null : entry.said, confidence: null, alternatives: Object.freeze([]), speaker: null, addressed: null,
      outcome: entry.unsaid === '' ? 'said_in_full' : 'unsaid:' + entry.unsaid });
    case 'wrote': return Object.freeze({ source: 'own_writing', modality: 'text', device: 'chat', at: entry.at,
      content: entry.text, confidence: null, alternatives: Object.freeze([]), speaker: null, addressed: null,
      outcome: entry.state + (entry.delivery === null ? '' : ':' + entry.delivery) });
    case 'delivery': return null;
  }
}

/** PERCEPT CANDIDATE (感知候选), not a memory. It is the percept copied word for word, with its certainty and
 * alternatives: the input a memory may later be formed from, never formed from a transport string or dev truth.
 * Formal memory needs the sleep pipeline first (cleaning, compression, annotation and featurisation); none of that is
 * implemented here, and nothing downstream may treat a candidate as a remembered fact. */
export type PerceptCandidate = Readonly<{ kind: 'percept_candidate'; basis: PerceptEvidence['source']; content: string;
  certainty: 'clear' | 'probable' | 'unsure'; alternatives: readonly string[]; evidence: PerceptEvidence }>;
export function perceptCandidate(entry: HistoryEntry): PerceptCandidate | null {
  const evidence = perceptEvidence(entry);
  if (evidence === null || evidence.content === null) return null;
  const c = evidence.confidence;
  return Object.freeze({ kind: 'percept_candidate', basis: evidence.source, content: evidence.content,
    certainty: c === null || c >= 0.9 ? 'clear' : c >= 0.6 ? 'probable' : 'unsure',
    alternatives: Object.freeze(evidence.alternatives.map(a => a.content)), evidence });
}
