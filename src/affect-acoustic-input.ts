/** Committed edge-perception/0.5 acoustic measurements. The optional observer has its
 * own N2 session. Its seven forecasts remain separate from decision, voice and physiological readouts. */
import { isLoadedLiveNetworkN2, readLiveNetworkN2, startLiveNetworkN2 } from './affect-live-network-n2.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Observation, LiveNetworkN2Session, LiveNetworkN2Weights } from './affect-live-network-n2.ts';
import { LIVE_N2_INPUT_UNITS } from './affect-n2-unit-scaling.ts';
import type { AffectFeatureJournalEntry } from './percept-history.ts';
import { closedRecord, fail, integer } from './sensory-validation.ts';

const GROUPS = ['B12', 'D6'] as const;
type AcousticGroup = typeof GROUPS[number];
export type AcousticBinding = Readonly<{ sourceVersions: Readonly<Record<AcousticGroup, string>>; maxAgeMs: number }>;
export type AcousticObservationOptions = Readonly<{ weights: LiveNetworkN2Weights; maxAgeMs: number; valueControl?: 'zero-scaled-v1' }>;

export function captureAcousticBinding(versions: unknown, maxAgeMs: unknown): AcousticBinding {
  const sources = closedRecord(versions, GROUPS);
  const { B12, D6 } = sources;
  // Both original DSP producers use the same preprocessing configuration; CPU and OS line endings do not change the pin.
  if (typeof B12 !== 'string' || !/^prosody-b\/2:[a-f0-9]{64}:(plain|[a-f0-9]{64})$/.test(B12)
    || typeof D6 !== 'string' || !/^m1-d6-oldest\/1:[a-f0-9]{64}:(plain|[a-f0-9]{64})$/.test(D6)
    || B12.split(':')[2] !== D6.split(':')[2]) fail('ACOUSTIC_SOURCE_VERSIONS');
  return Object.freeze({ sourceVersions: Object.freeze({ B12, D6 }), maxAgeMs: integer(maxAgeMs, 0, Number.MAX_SAFE_INTEGER, 'ACOUSTIC_MAX_AGE') });
}

export function bindAcousticNetwork(weights: LiveNetworkN2Weights, maxAgeMs: unknown): AcousticBinding {
  if (!isLoadedLiveNetworkN2(weights) || weights.measurementProfile !== 'source-sample-v1' || weights.inputUnits !== LIVE_N2_INPUT_UNITS || weights.e64Binding !== null)
    fail('ACOUSTIC_NETWORK_PROFILE');
  const { B12, D6 } = weights.sourceVersions;
  return captureAcousticBinding({ B12, D6 }, maxAgeMs);
}

/** Filter a committed original. Unknown time, stale windows, all-missing groups and unpinned producers
 * stay in the journal. No inferred zero, speaker field, transcript or E64 slot enters the event. */
export function projectAcousticFeatures(entry: AffectFeatureJournalEntry, binding: AcousticBinding): LiveNetworkN2Event | null {
  if (entry.ageMs === null || !Number.isFinite(entry.ageMs) || entry.ageMs < 0 || entry.ageMs > binding.maxAgeMs) return null;
  const groups: Partial<Record<AcousticGroup, LiveNetworkN2Observation>> = {};
  for (const name of GROUPS) {
    if (name === 'B12' && entry.sourceEndAligned !== true) continue;
    const g = entry.record.groups[name];
    if (g === undefined || g.measurement === undefined || g.sourceVersion !== binding.sourceVersions[name] || !g.mask.some(Boolean)) continue;
    groups[name] = Object.freeze({ ...g, ageMs: entry.ageMs });
  }
  return Object.keys(groups).length === 0 ? null : Object.freeze({ arrivalMs: entry.arrivalMs, externalStimulus: false, groups: Object.freeze(groups) });
}

type AcousticSampleRead = Readonly<{ group: AcousticGroup; sourceVersion: string; sourceEpoch: string; sampleSeq: number;
  status: 'new' | 'duplicate' | 'out_of_window'; values: readonly number[]; mask: readonly boolean[] }>;
export type AcousticObservationRead = Readonly<{ weightsSha256: string; mode: 'live' | 'fallback'; valueControl: 'aligned' | 'zero-scaled-v1';
  session: string; generation: number; clock: string; t_start: number; t_end: number; arrivalMs: number; ageMs: number; validUntilMs: number; sourceStartLowerMs: number | null;
  samples: readonly AcousticSampleRead[]; topHidden: readonly number[]; predictions: readonly number[] }>;

const networks = new WeakMap<AcousticObservationRead, LiveNetworkN2Weights>();
/** Provenance for consumers of the actual post-commit hidden state. A copied engineering log has no authority. */
export function acousticObservationNetwork(read: AcousticObservationRead): LiveNetworkN2Weights | null {
  return networks.get(read) ?? null;
}

export function createAcousticObservation(options: AcousticObservationOptions) {
  const r = closedRecord(options, ['weights', 'maxAgeMs'], ['valueControl']);
  const weights = r.weights as LiveNetworkN2Weights, binding = bindAcousticNetwork(weights, r.maxAgeMs);
  if (Object.hasOwn(r, 'valueControl') && r.valueControl !== 'zero-scaled-v1') fail('ACOUSTIC_VALUE_CONTROL');
  const control = r.valueControl === 'zero-scaled-v1' ? r.valueControl : undefined;
  let state: LiveNetworkN2Session | null = null, first: Readonly<{ session: string; generation: number }> | null = null;
  return (entry: AffectFeatureJournalEntry, generation: number): AcousticObservationRead | null => {
    if (entry.acousticGeneration !== generation || (first !== null && (entry.record.session !== first.session || generation !== first.generation))) return null;
    const event = projectAcousticFeatures(entry, binding);
    if (event === null || state?.mode === 'fallback') return null;
    if (state === null) {
      state = startLiveNetworkN2(weights, entry.arrivalMs);
      first = { session: entry.record.session, generation };
    }
    state = readLiveNetworkN2(weights, state, entry.arrivalMs, [event], control).session;
    const samples: AcousticSampleRead[] = [];
    // The native deduplication window determines whether this physical sample actually advanced the network.
    if (state.mode === 'live') for (const report of state.measurementReports ?? []) {
      if (report.group !== 'B12' && report.group !== 'D6') continue;
      const g = event.groups[report.group]!;
      samples.push(Object.freeze({ group: report.group, sourceVersion: g.sourceVersion, sourceEpoch: report.sourceEpoch,
        sampleSeq: report.sampleSeq, status: report.status, values: g.values, mask: g.mask }));
    }
    const { session, clock, t_start, t_end } = entry.record;
    const read: AcousticObservationRead = Object.freeze({ weightsSha256: weights.sha256, mode: state.mode, valueControl: control ?? 'aligned', session, generation,
      clock, t_start, t_end, sourceStartLowerMs: entry.acousticStartLowerMs ?? null, arrivalMs: entry.arrivalMs, ageMs: entry.ageMs!, validUntilMs: entry.arrivalMs - entry.ageMs! + binding.maxAgeMs,
      samples: Object.freeze(samples), topHidden: state.mode === 'live' ? state.hidden.at(-1)! : Object.freeze([]),
      predictions: state.mode === 'live' ? state.predictions : Object.freeze([]) });
    networks.set(read, weights);
    return read;
  };
}
