/** Run with the frozen manifest and weights documented in ACOUSTIC-PAIRED-READOUT.md. */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { decodeAffectFeatures, denseEventForN2 } from '../../src/affect-feature-input.ts';
import { N2_B12_UNIT_CENTERS } from '../../src/affect-n2-unit-scaling.ts';
import { loadLiveNetworkN2, readLiveNetworkN2, startLiveNetworkN2 } from '../../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Session, LiveNetworkN2Weights } from '../../src/affect-live-network-n2.ts';

const manifestSha = '0858a84992aa42de60e8ff67f2f84df75e71568b2bfd5e87c896c729cc7d4435';
const weightsSha = 'b8e46cea3845868d0791d116983dfd5e156962ed6c9bb72e2bf40bb819343f8b';
const arms = ['aligned', 'zero', 'delayed'] as const;
const pattern = [-1, -1, -1, 1, -1, 1, 1, 1] as const;
const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
type Cue = Readonly<{ b12: readonly number[]; d6: readonly number[] }>;

function cue(direction: number, context: number): Cue {
  const strength = context < 0 ? 0.68 : 0.25 + 0.7 * ((context * 7) % 24) / 23;
  const duration = context < 0 ? 0.56 : 0.30 + 0.025 * ((context * 5) % 24);
  const db = context < 0 ? -28 : -33 + (context % 11);
  const rate = context < 0 ? 4.5 : 3 + 0.25 * (context % 13);
  return {
    b12: [0, 5 * strength, direction * 10 * strength, direction * 4 * strength,
      db, 0, 4, 0, duration, 0.75, 0.1, rate],
    d6: [0.30, 0, (db + 28) / 5, strength, (rate - 4.5) / 1.5, 0],
  };
}

const zeroCue: Cue = { b12: N2_B12_UNIT_CENTERS, d6: [0, 0, 0, 0, 0, 0] };

function step(weights: LiveNetworkN2Weights, state: LiveNetworkN2Session, x: Cue, seq: number, windowSeconds = x.b12[8]!) {
  const at = (seq + 1) * 2000;
  const ref = { body_id: 'synthetic-edge', session: 'synthetic-numeric' };
  const end = (at - 45) / 1000;
  const record = decodeAffectFeatures({
    ...ref, iface: 'edge-perception/0.5', kind: 'affect_features', seq: seq * 2 + 1,
    t_start: end - windowSeconds, t_end: end, clock: 'edge-mono', sourceRef: { ...ref, seq: seq * 2 },
    groups: {
      B12: { sourceVersion: weights.sourceVersions.B12, values: x.b12, mask: Array(12).fill(true),
        measurement: { sourceEpoch: 'synthetic-b', sampleSeq: seq } },
      D6: { sourceVersion: weights.sourceVersions.D6, values: x.d6, mask: Array(6).fill(true),
        measurement: { sourceEpoch: 'synthetic-d', sampleSeq: seq } },
    },
  });
  const input = denseEventForN2(record, at, 45, 'source-sample-v1');
  const next = readLiveNetworkN2(weights, state, at, [input]).session;
  if (next.mode !== 'live' || next.measurementReports?.length !== 2 ||
    next.measurementReports.some(report => report.status !== 'new')) throw new Error('ACOUSTIC_SAMPLE_REJECTED');
  return next;
}

function distance(left: readonly number[], right: readonly number[]) {
  return left.reduce((acc, value, i) => acc + (value - right[i]!) ** 2, 0);
}

function counters() {
  return { scored: 0, correct: 0, ties: 0, risingCorrect: 0, fallingCorrect: 0,
    groups: 0, hiddenSquared: 0, headsSquared: 0, differentHidden: 0, differentHeads: 0 };
}

function run(weights: LiveNetworkN2Weights) {
  const fresh = () => startLiveNetworkN2(weights, 0);
  const down = step(weights, fresh(), cue(-1, -1), 0).hidden.at(-1)!;
  const up = step(weights, fresh(), cue(1, -1), 0).hidden.at(-1)!;
  const result = { aligned: counters(), zero: counters(), delayed: counters() };
  for (let context = 0; context < 24; context++) {
    for (const polarity of [-1, 1] as const) {
      const prime = cue(polarity * pattern.at(-1)!, context);
      const initial = step(weights, fresh(), prime, 0);
      const current = { aligned: initial, delayed: initial, zero: initial };
      let previous = prime;
      for (const [offset, sign] of pattern.entries()) {
        const expected = sign * polarity;
        const input = cue(expected, context);
        const fields = { aligned: input, zero: zeroCue, delayed: previous };
        for (const arm of arms) current[arm] = step(weights, current[arm], fields[arm], offset + 1, input.b12[8]!);
        previous = input;
        const neutral = current.zero;
        for (const arm of arms) {
          const session = current[arm], hidden = session.hidden.at(-1)!, counts = result[arm];
          const predicted = Math.sign(distance(hidden, down) - distance(hidden, up));
          counts.scored++;
          counts.groups += session.measurementReports!.length;
          if (predicted === expected) {
            counts.correct++;
            if (expected > 0) counts.risingCorrect++; else counts.fallingCorrect++;
          }
          if (predicted === 0) counts.ties++;
          const hiddenDiff = distance(hidden, neutral.hidden.at(-1)!);
          const headsDiff = distance(session.predictions, neutral.predictions);
          counts.hiddenSquared += hiddenDiff;
          counts.headsSquared += headsDiff;
          if (hiddenDiff > 0) counts.differentHidden++;
          if (headsDiff > 0) counts.differentHeads++;
        }
      }
    }
  }
  return { contexts: 24, sequences: 48, commonPrimeForwards: 48, sharedAnchorForwards: 2, manifestSha, weightsSha,
    anchorDistance: Math.sqrt(distance(down, up)),
    arms: Object.fromEntries(arms.map(arm => {
      const { hiddenSquared, headsSquared, ...rest } = result[arm];
      return [arm, { ...rest, accuracy: rest.correct / rest.scored,
        hiddenRmsVsZero: Math.sqrt(hiddenSquared / (rest.scored * weights.hidden)),
        headRmsVsZero: Math.sqrt(headsSquared / (rest.scored * 7)) }];
    })),
    correctDifference: { alignedMinusZero: result.aligned.correct - result.zero.correct,
      alignedMinusDelayed: result.aligned.correct - result.delayed.correct },
    target: 'direction-of-synthetic-pitch-contour', trainedInThisRun: false, fieldActionChangesMeasured: false,
  };
}

const [manifestPath, weightsPath] = process.argv.slice(2);
if (process.argv.length !== 4 || !manifestPath || !weightsPath) throw new Error('Expected manifest path and weights path');
const manifest = readFileSync(manifestPath), bytes = readFileSync(weightsPath);
if (sha(manifest) !== manifestSha || sha(bytes) !== weightsSha) throw new Error('ACOUSTIC_ARTIFACT_MISMATCH');
const weights = loadLiveNetworkN2(JSON.parse(manifest.toString('utf8')), bytes, weightsSha);
console.log(JSON.stringify(run(weights), null, 2));
