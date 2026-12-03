/** The edge keeps PCM and spectra. This boundary carries measured synthetic-texture
 * scores, never a claim that a natural sound source or a speaker was identified. */
import type { RecordRef } from './edge-percept-contract.ts';
import { bool, closedArray, closedRecord, fail, finite, integer, label, oneOf, probability } from './sensory-validation.ts';

export const AMBIENT_IFACE = 'edge-perception/0.6' as const;
export const AMBIENT_SOURCE_VERSION = 'ambient-attention/1' as const;
export const AMBIENT_CLASSES = Object.freeze(['motor_texture', 'hiss_texture', 'chirp_texture', 'ring_texture'] as const);
export type AmbientClass = typeof AMBIENT_CLASSES[number];
export type AmbientInputPath = 'raw-mic' | 'apm-clean';
export type AmbientBinding = Readonly<{ modelSha256: string; preprocessSha256: string; classBindingSha256: string;
  classes: readonly AmbientClass[] }>;
/** Only an explicit engineering query exists in this slice; no subjective attention action is implied. */
export type AmbientQuery = Readonly<{ kind: 'engineering'; classId: AmbientClass }> | null;
export type AmbientObservationRecord = Readonly<RecordRef & {
  iface: typeof AMBIENT_IFACE; kind: 'ambient_observation';
  producerEpoch: string; sampleSeq: number; sampleStart: number; sampleEnd: number;
  sampleClock: Readonly<{ domain: string; sampleRate: 16000 }>;
  clock: string; t_start: number; t_end: number; valid: boolean; inputPath: AmbientInputPath;
  binding: AmbientBinding; query: AmbientQuery;
  selfReference: Readonly<{ available: boolean; playing: boolean | null; contamination: 'unknown' }>;
  /** presence[4], active[4], passive[4]. Invalid windows have zero placeholders, not observations of silence. */
  values: readonly number[];
}>;
export type AmbientJournalEntry = Readonly<{ event: 'ambient_observation'; ref: RecordRef;
  record: AmbientObservationRecord; received: number; observed: number | null; arrivalMs: number; ageMs: number | null }>;
export type AmbientNetworkInput = Readonly<{ arrivalMs: number; externalStimulus: false;
  groups: Readonly<{ A12: Readonly<{ values: readonly number[]; mask: readonly boolean[];
    sourceVersion: typeof AMBIENT_SOURCE_VERSION; ageMs: number | null;
    measurement: Readonly<{ sourceEpoch: string; sampleSeq: number }> }> }> }>;

function sha(value: unknown): string {
  if (typeof value !== 'string' || !/^[0-9a-f]{64}$/u.test(value)) fail('AMBIENT_BINDING');
  return value;
}
export function decodeAmbientBinding(value: unknown): AmbientBinding {
  const b = closedRecord(value, ['modelSha256', 'preprocessSha256', 'classBindingSha256', 'classes']);
  const classes = closedArray(b.classes, 4, v => oneOf(v, AMBIENT_CLASSES));
  if (classes.length !== 4 || classes.some((v, i) => v !== AMBIENT_CLASSES[i])) fail('AMBIENT_CLASSES');
  return Object.freeze({ modelSha256: sha(b.modelSha256), preprocessSha256: sha(b.preprocessSha256),
    classBindingSha256: sha(b.classBindingSha256), classes });
}
export function decodeAmbientObservation(value: unknown): AmbientObservationRecord {
  const r = closedRecord(value, ['iface', 'kind', 'body_id', 'session', 'seq', 'producerEpoch', 'sampleSeq',
    'sampleStart', 'sampleEnd', 'sampleClock', 'clock', 't_start', 't_end', 'valid', 'inputPath', 'binding',
    'query', 'selfReference', 'values']);
  if (r.iface !== AMBIENT_IFACE || r.kind !== 'ambient_observation') fail('AMBIENT_VERSION');
  const sampleStart = integer(r.sampleStart), sampleEnd = integer(r.sampleEnd);
  if (sampleEnd - sampleStart !== 4096) fail('AMBIENT_WINDOW');
  const sc = closedRecord(r.sampleClock, ['domain', 'sampleRate']);
  if (sc.sampleRate !== 16000) fail('AMBIENT_SAMPLE_RATE');
  const start = finite(r.t_start, 0, 1e10), end = finite(r.t_end, start, 1e10);
  // Rounding allowance for converting integer sample offsets to large monotonic seconds.
  if (Math.abs((end - start) - 4096 / 16000) > 1e-5) fail('AMBIENT_WINDOW');
  const valid = bool(r.valid), values = closedArray(r.values, 12, v => Math.fround(probability(v)));
  if (values.length !== 12 || (!valid && values.some(v => v !== 0))) fail('AMBIENT_VALUES');
  const self = closedRecord(r.selfReference, ['available', 'playing', 'contamination']);
  const available = bool(self.available), playing = self.playing === null ? null : bool(self.playing);
  if (self.contamination !== 'unknown' || (available ? playing === null : playing !== null)) fail('AMBIENT_SELF_REFERENCE');
  let query: AmbientQuery = null;
  if (r.query !== null) {
    const q = closedRecord(r.query, ['kind', 'classId']);
    if (q.kind !== 'engineering') fail('AMBIENT_QUERY');
    query = Object.freeze({ kind: 'engineering', classId: oneOf(q.classId, AMBIENT_CLASSES) });
  }
  return Object.freeze({ iface: AMBIENT_IFACE, kind: 'ambient_observation', body_id: label(r.body_id),
    session: label(r.session), seq: integer(r.seq), producerEpoch: label(r.producerEpoch), sampleSeq: integer(r.sampleSeq),
    sampleStart, sampleEnd, sampleClock: Object.freeze({ domain: label(sc.domain, 64), sampleRate: 16000 }),
    clock: label(r.clock, 64), t_start: start, t_end: end, valid,
    inputPath: oneOf(r.inputPath, ['raw-mic', 'apm-clean']), binding: decodeAmbientBinding(r.binding), query,
    selfReference: Object.freeze({ available, playing, contamination: 'unknown' }), values });
}
/** Source identity is checked against the loaded artifact by the trusted composition.
 * This pure projection neither authenticates a model nor creates an arrival timestamp.
 * Missing windows remain journal evidence but cannot write a neural state as silence. */
export function projectAmbientObservation(record: AmbientObservationRecord, arrivalMs: number,
  ageMs: number | null): AmbientNetworkInput | null {
  const arrival = finite(arrivalMs, 0, Number.MAX_SAFE_INTEGER);
  const age = ageMs === null ? null : finite(ageMs, 0, Number.MAX_SAFE_INTEGER);
  if (!record.valid) return null;
  return Object.freeze({ arrivalMs: arrival, externalStimulus: false, groups: Object.freeze({ A12: Object.freeze({
    values: record.values, mask: Object.freeze(Array<boolean>(12).fill(true)), sourceVersion: AMBIENT_SOURCE_VERSION,
    ageMs: age, measurement: Object.freeze({ sourceEpoch: record.producerEpoch, sampleSeq: record.sampleSeq }) }) }) });
}
