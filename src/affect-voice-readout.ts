/** Engineering readout of an already advanced native n2 state. No trained voice
 * head, state advance, text interpretation, action authority or delivery receipt. */
import type { LiveNetworkN2Session } from './affect-live-network-n2.ts';
import { closedRecord, fail } from './sensory-validation.ts';

export const AFFECT_VOICE_VERSION = 'affect-voice-v1' as const;
export type AffectVoiceConfig = Readonly<{ version: typeof AFFECT_VOICE_VERSION; ttlMs: number }>;
export type AffectVoiceValues = Readonly<{
  patience: number; overlap_tolerance: number; backchannel_rate: number;
  backchannel_length: number; backchannel_strength: number;
}>;
export const NEUTRAL_AFFECT_VOICE: AffectVoiceValues = Object.freeze({
  patience: .5, overlap_tolerance: .5, backchannel_rate: .3,
  backchannel_length: .5, backchannel_strength: .5,
});
export type AffectVoiceReadout = Readonly<{
  asOfMs: number; source: 'n2-engineering' | 'neutral'; values: AffectVoiceValues;
}>;
export type VoiceModulationCommand = Readonly<{
  kind: 'voice_modulation'; body_id: string; session: string; generation: number;
  ttl_s: number; values: AffectVoiceValues; source: string;
}>;
export type VoiceModulationDelivery = Readonly<{
  status: 'handed_over' | 'not_sent' | 'unknown';
  code: 'SENT' | 'PORT_UNAVAILABLE' | 'NOT_CURRENT' | 'DUPLICATE' | 'EXPIRED' | 'NOT_SENT' | 'SEND_UNKNOWN';
  generation: number | null; sourceAsOfMs: number | null;
}>;

export function captureAffectVoiceConfig(value: unknown): AffectVoiceConfig | undefined {
  if (value === undefined) return undefined;
  const v = closedRecord(value, ['version', 'ttlMs'], [], 'AFFECT_VOICE_CONFIG');
  if (v.version !== AFFECT_VOICE_VERSION || typeof v.ttlMs !== 'number'
    || !Number.isSafeInteger(v.ttlMs) || v.ttlMs < 1 || v.ttlMs > 60_000) fail('AFFECT_VOICE_CONFIG');
  return Object.freeze({ version: AFFECT_VOICE_VERSION, ttlMs: v.ttlMs });
}

/** atMs is the original state time, never the time this projection was read. */
export function projectAffectVoice(session: Pick<LiveNetworkN2Session, 'atMs' | 'mode' | 'modulation'> | null): AffectVoiceReadout | null {
  if (session === null || !Number.isFinite(session.atMs) || session.atMs < 0) return null;
  if (session.mode === 'fallback') return Object.freeze({ asOfMs: session.atMs, source: 'neutral', values: NEUTRAL_AFFECT_VOICE });
  const { verbosity, restBias } = session.modulation;
  if (session.mode !== 'live' || ![verbosity, restBias].every(v => Number.isFinite(v) && v >= 0 && v <= 1)) return null;
  return Object.freeze({ asOfMs: session.atMs, source: 'n2-engineering', values: Object.freeze({
    ...NEUTRAL_AFFECT_VOICE, backchannel_length: verbosity, backchannel_strength: 1 - restBias,
  }) });
}
