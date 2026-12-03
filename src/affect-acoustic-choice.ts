import { createHash } from 'node:crypto';
import { acousticObservationNetwork } from './affect-acoustic-input.ts';
import type { AcousticObservationRead } from './affect-acoustic-input.ts';
import type { AcousticContourRead } from './affect-acoustic-contour.ts';

/** PR285's trained aligned head on the bounded-chrono 3109 encoder. Its label is the
 * direction of a synthetic physical pitch contour. Mapping that value to ASK is an experimental prior. */
export const ACOUSTIC_CHOICE_HEAD_SHA256 = '2f5fc113dff18aa64fa13e61c0d0a79e342717471141970ca921bad4429a8f92';
const BACKBONE = 'b8e46cea3845868d0791d116983dfd5e156962ed6c9bb72e2bf40bb819343f8b';
const B12 = 'prosody-b/2:636b4991714f3179fb76085173280f9e190cc179e697e493e7edc447e70bd04d:plain';
const D6 = 'm1-d6-oldest/1:accbcf2ad511cffbeb8d48532707e5f1b8eea0bdd24e08952cc34b385efb9fce:plain';

export type AcousticChoiceEvidence = Readonly<{
  headSha256: string; backboneSha256: string; session: string; generation: number;
  sourceEpoch: string; sampleSeq: number; arrivalMs: number; validUntilMs: number;
  valueControl: AcousticObservationRead['valueControl']; logit: number; threshold: number; utility: number;
}>;
type Sample = Readonly<{ evidence: AcousticChoiceEvidence; current(): boolean }>;
export type AcousticChoicePort = Readonly<{ read(): Sample | null }>;
const issued = new WeakSet<Sample>();

/** The original read and its owner's lifetime must still be current when the model returns. */
export function currentAcousticChoice(sample: ReturnType<AcousticChoicePort['read']>): AcousticChoiceEvidence | null {
  try { return sample && issued.has(sample) && sample.current() ? sample.evidence : null; }
  catch { return null; }
}

export function createAcousticChoiceModulator(headBytes: Uint8Array, maxUtility: number, nowMs: () => number) {
  if (!Number.isFinite(maxUtility) || maxUtility < 0 || maxUtility > 1 || typeof nowMs !== 'function')
    throw new Error('ACOUSTIC_CHOICE_CONFIG');
  const bytes = Buffer.from(headBytes);
  if (createHash('sha256').update(bytes).digest('hex') !== ACOUSTIC_CHOICE_HEAD_SHA256) throw new Error('ACOUSTIC_CHOICE_HEAD');
  // The exact artifact pins its feature order, 16 means, scales, coefficients, intercept and calibrated threshold.
  const { mean, std, w, bias, threshold } = JSON.parse(bytes.toString('utf8')).heads.aligned as {
    mean: number[]; std: number[]; w: number[]; bias: number; threshold: number };
  let latest: Sample | null = null;
  let lastB12: { session: string; generation: number; clock: string; arrivalMs: number; epoch: string; seq: number } | null = null;
  return Object.freeze({
    clear() { latest = null; },
    observe(input: AcousticObservationRead, contour: AcousticContourRead | null, current: () => boolean): void {
      const encoder = acousticObservationNetwork(input);
      if (!encoder || input.mode !== 'live' || encoder.sha256 !== BACKBONE || encoder.format !== 'affect-live-n2'
        || encoder.hidden !== 16 || encoder.layers !== 1 || encoder.projection !== 64 || encoder.gainMode !== 'learned'
        || encoder.taskFeedbackProfile !== 'observed-task-v1' || encoder.transitionProfile !== 'rms-bounded-v1' || encoder.writeProfile !== undefined
        || encoder.sourceVersions.B12 !== B12 || encoder.sourceVersions.D6 !== D6) {
        latest = null;
        return;
      }
      // In the training encoder, separate fast measurements can advance the state between
      // utterances. Only a new, measured B12 contour at its own timestamp opens a choice window.
      const b12 = input.samples.find(s => s.group === 'B12' && s.status === 'new');
      if (!b12) return;
      if (lastB12 && (input.arrivalMs < lastB12.arrivalMs || (input.generation === lastB12.generation
        && input.session === lastB12.session && input.clock === lastB12.clock
        && b12.sourceEpoch === lastB12.epoch && b12.sampleSeq <= lastB12.seq))) return;
      lastB12 = { session: input.session, generation: input.generation, clock: input.clock,
        arrivalMs: input.arrivalMs, epoch: b12.sourceEpoch, seq: b12.sampleSeq };
      latest = null;
      if (!contour || !b12.mask[2] || !b12.mask[4] || contour.sourceEpoch !== b12.sourceEpoch
        || contour.sampleSeq !== b12.sampleSeq || input.sourceStartLowerMs === null || !Number.isFinite(input.sourceStartLowerMs)
        || input.sourceStartLowerMs > input.arrivalMs || input.topHidden.length !== 16) return;
      // The frozen encoder study admits measured windows up to 1000 ms old.
      const validUntilMs = Math.min(input.validUntilMs, contour.validUntilMs, input.arrivalMs - input.ageMs + 1000);
      if (!(validUntilMs > input.arrivalMs)) return;
      let logit = 0;
      for (const [i, x] of input.topHidden.entries()) logit += ((x - mean[i]!) / std[i]!) * w[i]!;
      logit += bias;
      if (!Number.isFinite(logit)) return;
      const evidence: AcousticChoiceEvidence = Object.freeze({ headSha256: ACOUSTIC_CHOICE_HEAD_SHA256, backboneSha256: BACKBONE,
        session: input.session, generation: input.generation, sourceEpoch: b12.sourceEpoch, sampleSeq: b12.sampleSeq,
        arrivalMs: input.arrivalMs, validUntilMs, valueControl: input.valueControl, logit, threshold,
        utility: maxUtility * Math.tanh(logit - threshold) });
      const sample: Sample = Object.freeze({ evidence, current() {
        if (latest !== sample) return false;
        try {
          const now = nowMs();
          if (now >= evidence.arrivalMs && now < validUntilMs && current() === true) return latest === sample;
        } catch { /* A lost owner must not become current again. */ }
        if (latest === sample) latest = null;
        return false;
      } });
      issued.add(sample);
      latest = sample;
    },
    read(): Sample | null { return currentAcousticChoice(latest) === null ? null : latest; },
  });
}