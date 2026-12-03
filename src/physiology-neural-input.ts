import { bool, closedArray, closedRecord, fail, finite, integer, label } from './sensory-validation.ts';
import type { LiveNetworkN2Event } from './affect-live-network-n2.ts';

/** Raw engineering units from one original owner; scaling belongs to the learned artifact. */
export type PhysiologyNeuralSample = Readonly<{ sourceVersion: 'core-physiology/1'; ownerEpoch: string;
  clockDomain: string; configDigest: string; sampleSeq: number; atMs: number;
  values: readonly number[]; known: readonly boolean[] }>;
export function capturePhysiologyNeuralSample(input: unknown): PhysiologyNeuralSample {
  const r = closedRecord(input, ['sourceVersion', 'ownerEpoch', 'clockDomain', 'configDigest', 'sampleSeq', 'atMs', 'values', 'known']);
  if (r.sourceVersion !== 'core-physiology/1' || typeof r.configDigest !== 'string' || !/^[0-9a-f]{64}$/.test(r.configDigest))
    fail('PHYSIOLOGY_SAMPLE');
  const values = closedArray(r.values, 16, value => finite(value, -1, Number.MAX_SAFE_INTEGER));
  const known = closedArray(r.known, 16, value => bool(value));
  if (values.length !== 16 || known.length !== 16 || values.some((value, i) => !known[i] && value !== 0))
    fail('PHYSIOLOGY_SAMPLE');
  return Object.freeze({ sourceVersion: 'core-physiology/1', ownerEpoch: label(r.ownerEpoch, 256),
    clockDomain: label(r.clockDomain, 256), configDigest: r.configDigest,
    sampleSeq: integer(r.sampleSeq), atMs: finite(r.atMs, 0, Number.MAX_SAFE_INTEGER), values, known });
}
export function physiologyNeuralEvent(sample: PhysiologyNeuralSample, arrivalMs: number): LiveNetworkN2Event {
  finite(arrivalMs, 0, Number.MAX_SAFE_INTEGER);
  if (sample.atMs > arrivalMs) fail('PHYSIOLOGY_CLOCK');
  return Object.freeze({ arrivalMs, externalStimulus: false, groups: Object.freeze({ P16: Object.freeze({
    sourceVersion: sample.sourceVersion, values: sample.values, mask: sample.known, ageMs: arrivalMs - sample.atMs,
    measurement: Object.freeze({ sourceEpoch: sample.ownerEpoch, sampleSeq: sample.sampleSeq }),
  }) }) });
}
