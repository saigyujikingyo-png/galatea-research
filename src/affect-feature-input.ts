/** Numeric affect features use the original edge ingress/journal, never model text.
 * Sample time is retained in the edge domain; arrival and conservative age are bound by Core. */
import type { RecordRef } from './edge-percept-contract.ts';
import type { LiveNetworkEvent } from './affect-live-network.ts';
import { encodeLiveNetworkEvent } from './affect-live-network.ts';
import type { LiveNetworkN2Event } from './affect-live-network-n2.ts';
import { closedArray, closedRecord, finite, integer, label, bool, fail } from './sensory-validation.ts';

export const NATIVE_N2_SOURCE_VERSION = 'core-native19/1';
export const AFFECT_FEATURE_IFACE = 'edge-perception/0.5' as const;
export const AFFECT_FEATURE_DIMS = Object.freeze({ B12: 12, D6: 6, E64: 64 });
export type AffectFeatureGroup = Readonly<{ values: readonly number[]; mask: readonly boolean[]; sourceVersion: string;
  measurement?: Readonly<{ sourceEpoch: string; sampleSeq: number }> }>;
export type AffectFeatureRecord = Readonly<RecordRef & {
  iface: typeof AFFECT_FEATURE_IFACE; kind: 'affect_features'; t_start: number; t_end: number; clock: string;
  sourceRef: RecordRef | null; groups: Readonly<Partial<Record<keyof typeof AFFECT_FEATURE_DIMS, AffectFeatureGroup>>>;
}>;
const readRef = (value: unknown): RecordRef => {
  const r = closedRecord(value, ['body_id', 'session', 'seq']);
  return Object.freeze({ body_id: label(r.body_id, 128), session: label(r.session, 128), seq: integer(r.seq, 0, Number.MAX_SAFE_INTEGER) });
};
export function decodeAffectFeatures(value: unknown): AffectFeatureRecord {
  const r = closedRecord(value, ['iface', 'kind', 'body_id', 'session', 'seq', 't_start', 't_end', 'clock', 'sourceRef', 'groups']);
  if (r.iface !== AFFECT_FEATURE_IFACE || r.kind !== 'affect_features') fail('AFFECT_FEATURE_VERSION');
  const owner = readRef({ body_id: r.body_id, session: r.session, seq: r.seq });
  const start = finite(r.t_start, 0, 1e10), end = finite(r.t_end, start, 1e10);
  const sourceRef = r.sourceRef === null ? null : readRef(r.sourceRef);
  if (sourceRef !== null && (sourceRef.body_id !== owner.body_id || sourceRef.session !== owner.session || sourceRef.seq >= owner.seq)) fail('AFFECT_FEATURE_REF');
  const raw = closedRecord(r.groups, [], ['B12', 'D6', 'E64']);
  if (Object.keys(raw).length === 0) fail('AFFECT_FEATURE_EMPTY');
  const groups: Partial<Record<keyof typeof AFFECT_FEATURE_DIMS, AffectFeatureGroup>> = {};
  for (const name of Object.keys(raw) as (keyof typeof AFFECT_FEATURE_DIMS)[]) {
    const item = closedRecord(raw[name], ['values', 'mask', 'sourceVersion'], name === 'E64' ? [] : ['measurement']), n = AFFECT_FEATURE_DIMS[name];
    const measurement = item.measurement === undefined ? undefined : (() => {
      const m = closedRecord(item.measurement, ['sourceEpoch', 'sampleSeq']);
      return Object.freeze({ sourceEpoch: label(m.sourceEpoch, 128), sampleSeq: integer(m.sampleSeq, 0, Number.MAX_SAFE_INTEGER) });
    })();
    if (Object.hasOwn(item, 'measurement') && measurement === undefined) fail('AFFECT_MEASUREMENT_ID');
    const mask = closedArray(item.mask, n, bool);
    const values = closedArray(item.values, n, v => { const x = Math.fround(finite(v, -3.4028234663852886e38, 3.4028234663852886e38)); if (!Number.isFinite(x)) fail('AFFECT_FEATURE_NUMBER'); return x; });
    if (mask.length !== n || values.length !== n) fail('AFFECT_FEATURE_DIMENSION');
    groups[name] = Object.freeze({ values: Object.freeze(values.map((x, i) => mask[i] ? x : 0)), mask,
      sourceVersion: label(item.sourceVersion, 256), ...(measurement === undefined ? {} : { measurement }) });
  }
  if (groups.B12 !== undefined && sourceRef === null) fail('AFFECT_FEATURE_REF');
  return Object.freeze({ ...owner, iface: AFFECT_FEATURE_IFACE, kind: 'affect_features', t_start: start, t_end: end,
    clock: label(r.clock, 64), sourceRef, groups: Object.freeze(groups) });
}
/** The canonical n1 normalization is shared; the gap belongs to n2's own arrival stream. */
export function nativeEventForN2(event: LiveNetworkEvent): LiveNetworkN2Event {
  const encoded = encodeLiveNetworkEvent(event, 0);
  if (encoded === null) fail('AFFECT_NATIVE_ENCODING');
  return Object.freeze({ arrivalMs: event.tMs,
    externalStimulus: ['addressed', 'partner_arousal', 'startle', 'interrupted'].includes(event.kind),
    groups: Object.freeze({ native19: Object.freeze({ values: Object.freeze(Array.from(encoded.slice(0, 19), Math.fround)),
      mask: Object.freeze(Array<boolean>(19).fill(true)), ageMs: 0, sourceVersion: NATIVE_N2_SOURCE_VERSION }) }) });
}
export function denseEventForN2(record: AffectFeatureRecord, arrivalMs: number, ageMs: number | null,
  measurementProfile?: 'source-sample-v1'): LiveNetworkN2Event {
  if (measurementProfile !== undefined && measurementProfile !== 'source-sample-v1') fail('AFFECT_MEASUREMENT_PROFILE');
  return Object.freeze({ arrivalMs, externalStimulus: false,
    groups: Object.freeze(Object.fromEntries(Object.entries(record.groups).map(([name, value]) =>
      [name, Object.freeze({ values: value.values, mask: value.mask, sourceVersion: value.sourceVersion,
        ...(measurementProfile === undefined || value.measurement === undefined ? {} : { measurement: value.measurement }), ageMs })]))) });
}
