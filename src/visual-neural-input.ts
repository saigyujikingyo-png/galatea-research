import { bool, closedArray, closedRecord, fail, finite, integer, label } from './sensory-validation.ts';
import type { LiveNetworkN2Event } from './affect-live-network-n2.ts';

export const VISUAL_NEURAL_SOURCE_VERSION = 'edge-visual-features/1';
export const VISUAL_NEURAL_PROFILE = 'V12-frame-v1';
export const VISUAL_NEURAL_DIMENSION = 12;
/** Same admitted capture, in this order; no identity, image bytes or inferred emotion. */
export const VISUAL_NEURAL_FIELDS = Object.freeze(['imageLuma', 'relativeLight', 'contrast', 'sharpness',
  'redChromaticity', 'greenChromaticity', 'motionFraction', 'motionX', 'motionY', 'gazeX', 'gazeY', 'fovealArea'] as const);
export type VisualNeuralSample = Readonly<{ sourceVersion: typeof VISUAL_NEURAL_SOURCE_VERSION;
  sourceEpoch: string; sampleSeq: number; values: readonly number[]; known: readonly boolean[] }>;
const CODE = 'VISUAL_NEURAL_INPUT';

/** Frame provenance, extraction/calibration and clock mapping remain the original ingress owner's job.
 * Capture epoch/sequence must never be regenerated for a repeated delivery, crop or query. */
export function captureVisualNeuralSample(input: unknown): VisualNeuralSample {
  const r = closedRecord(input, ['sourceVersion', 'sourceEpoch', 'sampleSeq', 'values', 'known'], [], CODE);
  if (r.sourceVersion !== VISUAL_NEURAL_SOURCE_VERSION) fail(CODE);
  const values = closedArray(r.values, 12, value => finite(value, -1, 1, CODE), CODE);
  const known = closedArray(r.known, 12, value => bool(value, CODE), CODE);
  if (values.length !== 12 || known.length !== 12 || values.some((value, i) =>
    !known[i] ? value !== 0 : (i < 7 || i === 11) && value < 0)) fail(CODE);
  return Object.freeze({ sourceVersion: VISUAL_NEURAL_SOURCE_VERSION,
    sourceEpoch: label(r.sourceEpoch, 128, CODE), sampleSeq: integer(r.sampleSeq, 0, Number.MAX_SAFE_INTEGER, CODE), values, known });
}

/** Pure projection after the original journal COMMIT. Unknown mapped age stays null.
 * A frame observation does not manufacture an external-stimulus/quiet-window reset. */
export function visualObservationForN2(sample: VisualNeuralSample,
  timing: Readonly<{ arrivalMs: number; ageMs: number | null }>): LiveNetworkN2Event {
  const captured = captureVisualNeuralSample(sample), t = closedRecord(timing, ['arrivalMs', 'ageMs'], [], CODE);
  const arrivalMs = finite(t.arrivalMs, 0, Number.MAX_SAFE_INTEGER, CODE);
  const ageMs = t.ageMs === null ? null : finite(t.ageMs, 0, Number.MAX_SAFE_INTEGER, CODE);
  return Object.freeze({ arrivalMs, externalStimulus: false, groups: Object.freeze({ V12: Object.freeze({
    sourceVersion: captured.sourceVersion, values: captured.values, mask: captured.known, ageMs,
    measurement: Object.freeze({ sourceEpoch: captured.sourceEpoch, sampleSeq: captured.sampleSeq }),
  }) }) });
}
