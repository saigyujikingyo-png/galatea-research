/** Registered Edge sources for the research slot projector. Core supplies the session, age bound and grant. */
import { createHash } from 'node:crypto';
import { AFFECT_FEATURE_IFACE, decodeAffectFeatures } from '../../src/affect-feature-input.ts';
import { CHANNELS, createThalamusReceiver, decodeThalamus } from '../../src/thalamus-bus.ts';
import type { Channel } from '../../src/thalamus-bus.ts';

type SourceGroup = { name: string; values: readonly number[]; mask: readonly boolean[]; sourceVersion: string };
type Options = {
  session: string; body: string; featureClock: string; coreClock: string; busDomain: bigint;
  busAdapters: Readonly<Partial<Record<Channel, number>>>;
  nowMs: () => number; maxTransitMs?: number;
};

function digest(value: unknown): string {
  return createHash('sha256').update(JSON.stringify(value)).digest('hex');
}
function millisecondsToNs(value: number): bigint {
  if (!Number.isFinite(value) || value < 0 || !Number.isSafeInteger(Math.trunc(value))) throw Error('invalid Core time');
  // Keep the millisecond integer separate from its fraction; late boot timestamps can exceed 2**53 nanoseconds.
  return BigInt(Math.trunc(value)) * 1000000n + BigInt(Math.floor((value % 1) * 1000000));
}
function projection(session: string, coreClock: string, source: string, identity: unknown, version: unknown, groups: SourceGroup[],
                    atMs: number, ageUpperMs: number | null, ttlMs: number) {
  if (!Number.isFinite(ttlMs) || ttlMs <= 0) throw Error('invalid registered lifetime');
  if (ageUpperMs === null) return null;
  if (!Number.isFinite(ageUpperMs) || ageUpperMs < 0) throw Error('invalid Core age bound');
  if (ageUpperMs >= ttlMs || groups.every(g => g.mask.every(v => !v))) return null;
  const start = millisecondsToNs(atMs);
  const end = start + millisecondsToNs(ttlMs - ageUpperMs);
  if (end <= start) return null;
  const event = digest([session, source, identity]);
  // Use original identities and masks, including unidentified dimensions, in the projector evidence.
  const sourceSha256 = digest([event, version, groups]);
  return { session, coreClock, source, event, sourceSha256, visibleNs: start.toString(), expiresNs: end.toString(), groups };
}

export function createTemporalIngress(options: Options) {
  const {session, body, featureClock, coreClock, busDomain, busAdapters, nowMs, maxTransitMs} = options;
  if (!session || !body || !featureClock || !coreClock) throw Error('missing registered source identity');
  const receiver = createThalamusReceiver('edge', busDomain, busAdapters, nowMs, undefined, maxTransitMs);
  return {
    edge(raw: unknown, ageUpperMs: number | null, ttlMs: number) {
      const p = decodeAffectFeatures(raw);
      if (p.session !== session || p.body_id !== body || p.clock !== featureClock) throw Error('wrong Edge source');
      const groups = Object.entries(p.groups).sort(([a], [b]) => a.localeCompare(b))
        .map(([name, g]) => ({ name, sourceVersion: g.sourceVersion, values: g.values, mask: g.mask,
                               ...(g.measurement ? { measurement:g.measurement } : {}) }));
      return projection(session, coreClock, AFFECT_FEATURE_IFACE, [body,p.seq], [p.t_start,p.t_end,p.clock,p.sourceRef],
                        groups, nowMs(), ageUpperMs, ttlMs);
    },
    thalamus(bytes: Uint8Array, ttlMs: number) {
      const p = decodeThalamus(bytes);
      if (!receiver.receive(bytes) || p.status !== 'fresh') return null;
      const atMs = nowMs();
      // Timestamp before the owner's read: elapsed time until that read can only shorten this grant.
      const latest = receiver.read(p.channel);
      if (latest === null || latest.packet.seq !== p.seq || CHANNELS[p.channel].from !== 'edge') return null;
      const g = {name:p.channel, sourceVersion:String(p.adapter), values:Array.from(p.values),
                 mask:Array.from(p.values, () => true)};
      return projection(session, coreClock, 'THL1/' + p.channel, [String(p.clock_domain),String(p.seq)],
                        [String(p.turn),String(p.revision),p.adapter], [g], atMs, latest.ageUpperBoundMs, ttlMs);
    },
  };
}
