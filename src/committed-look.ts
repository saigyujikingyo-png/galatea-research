/** Native Core read capability for the bilateral LOOK cache. The journal owns the observation.
 * The local permission owner independently relates those original bytes to one current source grant. */
import { decodeVisualRecord } from './visual-glance-contract.ts';
import type { VisualResultRecord } from './visual-glance-contract.ts';
import { canonical, hash } from './wf1-json.ts';

export type LookEventRef = Readonly<{ source_id: string; event_id: string; version: number; epoch: number }>;
type EdgeRef = Readonly<{ body_id: string; session: string; seq: number }>;
type Seen = VisualResultRecord & { frame: NonNullable<VisualResultRecord['frame']> };
type Original = Readonly<{ record: Seen; journal_root: string; journal_seq: number;
  occurred_at_ms: number | null; record_sha256: string }>;
export type LookOrigin = Readonly<EdgeRef & { journal_root: string; journal_seq: number; record_sha256: string;
  action: string; nonce: string; source: string; source_epoch: string; sample_seq: number }>;
export type LookGrant = Readonly<{ ref: LookEventRef; request_id: string; consent_revision: number;
  record_sha256: string; lexical_terms: readonly string[] }>;
export type ReadCommittedLook = (ref: unknown, expectedLook: unknown) => Readonly<{ ref: LookEventRef;
  look_sha256: string; journal_root: string; journal_seq: number; occurred_at_ms: number | null;
  lexical_terms: readonly string[] }> | null;
export type CommittedLookPort = Readonly<{
  /** Trusted owner lookup. Only the original is supplied; the remote request cannot grant itself access. */
  grants(origin: LookOrigin): readonly LookGrant[];
  bind(read: ReadCommittedLook): void;
}>;

function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
function count(n: unknown): n is number { return typeof n === 'number' && Number.isSafeInteger(n) && n >= 0; }
function text(s: unknown): s is string { return typeof s === 'string' && s.length > 0; }
function token(s: unknown): s is string { return text(s) && s.length <= 160 && !/[^a-zA-Z0-9_.:@-]/.test(s); }
function ref(value: unknown): value is LookEventRef {
  return object(value) && Object.keys(value).length === 4 && token(value.source_id) && token(value.event_id)
    && count(value.version) && count(value.epoch);
}
function edgeRef(value: unknown): value is EdgeRef {
  return object(value) && text(value.body_id) && text(value.session) && count(value.seq);
}
function edgeKey(r: EdgeRef): string { return hash(JSON.stringify([r.body_id, r.session, r.seq])); }

/** Derived once during the existing verified startup walk, then advanced after original COMMIT. */
export class CommittedLookIndex {
  #sequences = new Map<string, number>();
  #withdrawn = new Set<string>();
  observe(stream: string, sequence: number, value: unknown): void {
    if (!object(value)) return;
    if (stream === 'intraday_percept' && text(value.withdrawn)) this.#withdrawn.add(value.withdrawn);
    if (stream !== 'events' || value.event !== 'visual' || !edgeRef(value.ref)
        || !object(value.record) || value.record.kind !== 'look_result') return;
    const key = edgeKey(value.ref);
    this.#sequences.set(key, this.#sequences.has(key) ? 0 : sequence);
  }
  sequence(locator: EdgeRef): number | undefined { return this.#sequences.get(edgeKey(locator)); }
  available(recordSha: string): boolean { return !this.#withdrawn.has('percept-' + recordSha); }
}

export function originalLook(value: unknown, locator: EdgeRef, journal_root: string, journal_seq: number): Original | null {
  if (!object(value) || value.event !== 'visual' || !edgeRef(value.ref)
      || edgeKey(value.ref) !== edgeKey(locator) || !object(value.record)) return null;
  const record = decodeVisualRecord(value.record);
  if (record.kind !== 'look_result' || record.status !== 'seen' || record.frame === null
      || edgeKey(record) !== edgeKey(locator)) return null;
  const occurred = value.observed === null ? null
    : typeof value.observed === 'number' ? Math.floor(value.observed * 1000) : NaN;
  if (occurred !== null && !count(occurred)) return null;
  return {record: record as Seen, journal_root, journal_seq, occurred_at_ms: occurred, record_sha256: hash(canonical(record))};
}

export function committedLookReader(read: (locator: EdgeRef) => Original | null, commandExists: (r: Seen) => boolean,
  grants: CommittedLookPort['grants']): ReadCommittedLook {
  return (requested, expected) => {
    if (!ref(requested) || !edgeRef(expected)) return null;
    const original = read(expected);
    if (!original || !commandExists(original.record)) return null;
    const {record, journal_root, journal_seq, record_sha256, occurred_at_ms} = original;
    const frame = record.frame;
    const identity = {body_id: record.body_id, session: record.session, seq: record.seq, action: record.action,
      nonce: record.nonce, source: frame.source, source_epoch: frame.sourceEpoch, sample_seq: frame.sampleSeq};
    const active = grants(Object.freeze({...identity, journal_root, journal_seq, record_sha256}));
    if (!Array.isArray(active) || active.length !== 1) return null;
    const grant = active[0];
    if (!grant || !ref(grant.ref) || canonical(grant.ref) !== canonical(requested) || grant.record_sha256 !== record_sha256
        || !text(grant.request_id) || !count(grant.consent_revision) || !Array.isArray(grant.lexical_terms)
        || !grant.lexical_terms.every((t: unknown) => text(t) && t.trim())) return null;
    const eventRef = Object.freeze({...grant.ref});
    const look = canonical({...identity, ref: eventRef, request_id: grant.request_id, consent_revision: grant.consent_revision});
    if (look !== canonical(expected)) return null;
    // Permission resolution may synchronously commit a withdrawal, close the owner, or introduce an ambiguity.
    const terms = Object.freeze([...grant.lexical_terms]);
    const again = read(expected);
    if (!again || again.journal_seq !== journal_seq || again.record_sha256 !== record_sha256) return null;
    return Object.freeze({ref: eventRef, look_sha256: hash(look + '\n'), journal_root, journal_seq,
      occurred_at_ms, lexical_terms: terms});
  };
}
