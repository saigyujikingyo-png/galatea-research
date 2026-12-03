import { BodyStateOwner } from './body-state.ts';
import type { BodyChannel, BodyReading } from './body-state.ts';
import type { BodyChoiceBinding } from './body-choice-context.ts';
import type { BodyControl, BodyMode } from './core-body-control.ts';
import type { RecordRef } from './edge-percept-contract.ts';
import { closedRecord, finite, integer, label, closedArray, oneOf, fail } from './sensory-validation.ts';

export const BODY_SUMMARY_IFACE = 'edge-perception/0.4' as const;
export const BODY_SUMMARY_SCHEMA = 'edge-intero/0.2' as const;
export const BODY_SUMMARY_DEFS = 'intero-summary/0.2' as const;
export const BODY_SUMMARY_UNITS = Object.freeze({ thermal_margin_c: 'degC', cpu_load: 'fraction', gpu_load: 'fraction',
  throttled_s: 'seconds', cooling_effort: 'fraction', pump_rpm: 'rpm', memory_available: 'fraction',
  memory_stall: 'fraction', gpu_power_w: 'watts' } as const);
export type BodySummaryChannel = keyof typeof BODY_SUMMARY_UNITS;
export type EdgeBodySummarySource = Readonly<{ sourceId: string; bootId: string; collectorInstance: string;
  defs: typeof BODY_SUMMARY_DEFS }>;
export type EdgeBodySummaryValue = Readonly<{ value: number; n: number; limiting?: string; sources?: readonly string[] }>
  | Readonly<{ unknown: string }>;
export type EdgeBodySummaryRecord = Readonly<RecordRef & {
  iface: typeof BODY_SUMMARY_IFACE; kind: 'body_summary'; clock: string; t_start: number; t_end: number; t_reported: number;
  collector: string; source: EdgeBodySummarySource;
  values: Readonly<Record<BodySummaryChannel, EdgeBodySummaryValue>>; unreadable_limits: readonly string[];
}>;
/** Low/high and time constants are declared engineering normalization/hold rules,
 * not measured health or physiological calibration. A 30 s mean is not a continuous sensor trace. */
export type EdgeBodySummaryConfig = Readonly<{ clock: string; source: EdgeBodySummarySource;
  windowMs: number; maxReportDelayMs: number; channels: readonly BodyChannel[] }>;
export type BodySummaryTime = Readonly<{ arrivalMs: number; start: Readonly<{ lo: number; hi: number }> | null;
  end: Readonly<{ lo: number; hi: number }> | null }>;
export type EdgeBodySummaryRead = Readonly<{ sourceStatus: 'awaiting_summary' | 'observed' | 'clock_unbound' | 'fenced';
  lastRef: RecordRef | null; acceptedSequence: number }>;
export type EdgeBodySummaryBridge = Readonly<{ owner: BodyStateOwner; expected: BodyChoiceBinding;
  channels: readonly BodyChannel[]; clock: () => number;
  validate(record: EdgeBodySummaryRecord): void;
  apply(record: EdgeBodySummaryRecord, time: BodySummaryTime): void;
  fence(): void; read(): EdgeBodySummaryRead }>;
const list = (v: unknown, max: number, code: string) => closedArray(v, max, x => x, code);
const names = Object.keys(BODY_SUMMARY_UNITS) as BodySummaryChannel[];
const scalar = (v: unknown, code = 'BODY_SUMMARY_VALUE') => finite(v, -Number.MAX_VALUE, Number.MAX_VALUE, code);
const time = (v: unknown) => finite(v, 0, 1e10, 'BODY_SUMMARY_TIME');
function source(input: unknown): EdgeBodySummarySource {
  const r = closedRecord(input, ['sourceId', 'bootId', 'collectorInstance', 'defs']);
  if (r.defs !== BODY_SUMMARY_DEFS) fail('BODY_SUMMARY_DEFS');
  return Object.freeze({ sourceId: label(r.sourceId, 128, 'BODY_SUMMARY_SOURCE'), bootId: label(r.bootId, 128, 'BODY_SUMMARY_SOURCE'),
    collectorInstance: label(r.collectorInstance, 128, 'BODY_SUMMARY_SOURCE'), defs: BODY_SUMMARY_DEFS });
}
function reading(input: unknown, name: BodySummaryChannel): EdgeBodySummaryValue {
  const r = closedRecord(input, [], ['value', 'unknown', 'n', 'limiting', 'sources']);
  if (Object.hasOwn(r, 'unknown')) {
    if (Object.keys(r).length !== 1) fail('BODY_SUMMARY_VALUE');
    return Object.freeze({ unknown: label(r.unknown, 128, 'BODY_SUMMARY_VALUE') });
  }
  if (!Object.hasOwn(r, 'value') || !Object.hasOwn(r, 'n')) fail('BODY_SUMMARY_VALUE');
  if (Object.hasOwn(r, 'limiting') && name !== 'thermal_margin_c') fail('BODY_SUMMARY_VALUE');
  if (Object.hasOwn(r, 'sources') && name !== 'throttled_s') fail('BODY_SUMMARY_VALUE');
  const value = scalar(r.value), n = integer(r.n, 1, 1_000_000, 'BODY_SUMMARY_VALUE');
  return Object.freeze({ value, n,
    ...(r.limiting === undefined ? {} : { limiting: oneOf(r.limiting, ['cpu', 'gpu', 'nvme', 'dimm', 'board'] as const, 'BODY_SUMMARY_VALUE') }),
    ...(r.sources === undefined ? {} : { sources: Object.freeze(list(r.sources, 8, 'BODY_SUMMARY_VALUE')
      .map(v => oneOf(v, ['gpu'] as const, 'BODY_SUMMARY_VALUE'))) }) });
}
export function decodeEdgeBodySummary(input: unknown): EdgeBodySummaryRecord {
  const r = closedRecord(input, ['iface', 'kind', 'body_id', 'session', 'seq', 'clock', 't_start', 't_end', 't_reported',
    'collector', 'source', 'values', 'unreadable_limits']);
  if (r.iface !== BODY_SUMMARY_IFACE || r.kind !== 'body_summary') fail('BODY_SUMMARY_VERSION');
  const start = time(r.t_start), end = time(r.t_end), reported = time(r.t_reported);
  if (!(start < end) || reported < end) fail('BODY_SUMMARY_TIME');
  if (r.collector !== BODY_SUMMARY_SCHEMA + '; ' + BODY_SUMMARY_DEFS) fail('BODY_SUMMARY_DEFS');
  const raw = closedRecord(r.values, names), values = Object.create(null) as Record<BodySummaryChannel, EdgeBodySummaryValue>;
  for (const name of names) values[name] = reading(raw[name], name);
  return Object.freeze({ iface: BODY_SUMMARY_IFACE, kind: 'body_summary', body_id: label(r.body_id, 128, 'REF'),
    session: label(r.session, 128, 'REF'), seq: integer(r.seq, 0, Number.MAX_SAFE_INTEGER, 'REF'),
    clock: label(r.clock, 64, 'BODY_SUMMARY_TIME'), t_start: start, t_end: end, t_reported: reported,
    collector: r.collector, source: source(r.source), values: Object.freeze(values),
    unreadable_limits: Object.freeze(list(r.unreadable_limits, 128, 'BODY_SUMMARY_VALUE').map(v => label(v, 128, 'BODY_SUMMARY_VALUE'))) });
}
export function captureEdgeBodySummaryConfig(input: EdgeBodySummaryConfig): EdgeBodySummaryConfig {
  const r = closedRecord(input, ['clock', 'source', 'windowMs', 'maxReportDelayMs', 'channels']);
  const channels = list(r.channels, names.length, 'BODY_SUMMARY_CONFIG').map(value => {
    const c = closedRecord(value, ['id', 'unit', 'calibrationVersion', 'low', 'high', 'fastTauMs', 'slowTauMs', 'maxAgeMs']);
    const id = oneOf(c.id, names, 'BODY_SUMMARY_CONFIG');
    if (c.unit !== BODY_SUMMARY_UNITS[id]) fail('BODY_SUMMARY_UNIT');
    const low = scalar(c.low, 'BODY_SUMMARY_CONFIG'), high = scalar(c.high, 'BODY_SUMMARY_CONFIG');
    const fastTauMs = finite(c.fastTauMs, 1, 86_400_000, 'BODY_SUMMARY_CONFIG');
    const slowTauMs = finite(c.slowTauMs, fastTauMs, 86_400_000, 'BODY_SUMMARY_CONFIG');
    if (!(low < high) || !Number.isFinite(high - low)) fail('BODY_SUMMARY_CONFIG');
    return Object.freeze({ id, unit: BODY_SUMMARY_UNITS[id], calibrationVersion: label(c.calibrationVersion, 128, 'BODY_SUMMARY_CONFIG'),
      low, high, fastTauMs, slowTauMs, maxAgeMs: finite(c.maxAgeMs, 1, 86_400_000, 'BODY_SUMMARY_CONFIG') });
  });
  if (channels.length === 0 || new Set(channels.map(c => c.id)).size !== channels.length) fail('BODY_SUMMARY_CONFIG');
  return Object.freeze({ clock: label(r.clock, 64, 'BODY_SUMMARY_CONFIG'), source: source(r.source),
    windowMs: finite(r.windowMs, 1, 86_400_000, 'BODY_SUMMARY_CONFIG'),
    maxReportDelayMs: finite(r.maxReportDelayMs, 0, 5000, 'BODY_SUMMARY_CONFIG'), channels: Object.freeze(channels) });
}
/** Original owner projection only after the ingress transaction succeeded. Historical
 * journal rows never re-feed this live owner. Binding changes fence it; no healthy reset. */
export function createEdgeBodySummaryBridge(input: Readonly<{ deviceId: string; clockDomain: string;
  clock: () => number; config: EdgeBodySummaryConfig }>): EdgeBodySummaryBridge {
  const config = captureEdgeBodySummaryConfig(input.config), channels = config.channels;
  const owner = new BodyStateOwner({ deviceId: input.deviceId, clockDomain: input.clockDomain, clock: input.clock, channels });
  const publisher = owner.bindSource({ sourceId: config.source.sourceId, bootId: config.source.bootId });
  const snap = owner.snapshot();
  const expected: BodyChoiceBinding = Object.freeze({ ownerEpoch: snap.ownerEpoch, deviceId: snap.deviceId,
    sourceId: snap.source!.sourceId, bootId: snap.source!.bootId, sourceEpoch: snap.source!.epoch, clockDomain: snap.clockDomain });
  let status: EdgeBodySummaryRead['sourceStatus'] = 'awaiting_summary', lastRef: RecordRef | null = null, sequence = 0;
  const validate = (record: EdgeBodySummaryRecord): void => {
    if (record.body_id !== input.deviceId || record.clock !== config.clock
      || Object.keys(config.source).some(k => record.source[k as keyof EdgeBodySummarySource] !== config.source[k as keyof EdgeBodySummarySource])) fail('BODY_SUMMARY_SOURCE');
    if (Math.abs((record.t_end - record.t_start) * 1000 - config.windowMs) > 1e-3
      || (record.t_reported - record.t_end) * 1000 > config.maxReportDelayMs + 1e-6) fail('BODY_SUMMARY_WINDOW');
  };
  const fence = (): void => { status = 'fenced'; owner.close(); };
  return Object.freeze({ owner, expected, channels, clock: input.clock, validate,
    apply(record: EdgeBodySummaryRecord, stamp: BodySummaryTime): void {
      if (status === 'fenced') return;
      try {
        validate(record);
        lastRef = Object.freeze({ body_id: record.body_id, session: record.session, seq: record.seq });
        const end = stamp.end;
        if (end === null || stamp.start === null || end.lo < 0 || end.lo > stamp.arrivalMs) { status = 'clock_unbound'; return; }
        const readings: BodyReading[] = channels.map(c => {
          const value = record.values[c.id as BodySummaryChannel];
          if ('value' in value) return { channelId: c.id, kind: 'value', value: value.value };
          const reason = ['unsupported', 'permission-denied', 'sensor-error'].includes(value.unknown)
            ? value.unknown as 'unsupported' | 'permission-denied' | 'sensor-error' : 'missing';
          return { channelId: c.id, kind: 'unknown', reason };
        });
        publisher.ingestDelayed({ sourceId: config.source.sourceId, bootId: config.source.bootId,
          sequence: sequence + 1, observedAtMs: end.lo, readings });
        sequence++; status = 'observed';
      } catch { fence(); }
    },
    fence,
    read: () => Object.freeze({ sourceStatus: status, lastRef, acceptedSequence: sequence }),
  });
}

/** A body-control receipt proves only that the edge applied or refused a mode gate.
 * It is not a measurement of sleep, health, media activity or training completion. */
export type EdgeBodyControlReceipt = Readonly<RecordRef & { iface: typeof BODY_SUMMARY_IFACE;
  kind: 'body_control_receipt'; action: string; nonce: string; mode: BodyMode;
  state: 'applied' | 'refused'; why: 'expired' | 'source' | 'clock' | 'stopped' | null; t: number; clock: string }>;
export type EdgeBodyControlCommand = Readonly<{ iface: typeof BODY_SUMMARY_IFACE; kind: 'body_control';
  body_id: string; session: string; action: string; nonce: string; clock: string;
  t_issued: number; t_until: number; source: EdgeBodySummarySource; control: BodyControl }>;
const mode = (v: unknown) => oneOf(v, ['AWAKE_TALKING', 'AWAKE_IDLE', 'NORMAL_SLEEP'] as const, 'BODY_CONTROL_MODE');
const nonce = (v: unknown): string => {
  if (typeof v !== 'string' || !/^[0-9a-f]{32}$/u.test(v)) fail('BODY_CONTROL_NONCE');
  return v;
};
export function captureBodyControl(input: unknown): BodyControl {
  const r = closedRecord(input, ['kind', 'requestId', 'linkSession', 'generation', 'sequence', 'binding', 'mode',
    'sourceObservedAtMs', 'sourceExpiresAtMs', 'issuedAtMs', 'expiresAtMs', 'remainingTtlMs', 'values']);
  if (r.kind !== 'CORE_BODY_CONTROL_V1') fail('BODY_CONTROL_KIND');
  const b = closedRecord(r.binding, ['ownerEpoch', 'deviceId', 'sourceId', 'bootId', 'sourceEpoch', 'clockDomain']);
  const binding = Object.freeze(Object.fromEntries(Object.entries(b).map(([k,v]) => [k, label(v, 128, 'BODY_CONTROL_BINDING')]))) as BodyChoiceBinding;
  const v = closedRecord(r.values, ['gain', 'drive', 'gate', 'teaching']);
  const values = Object.freeze(Object.fromEntries(Object.entries(v).map(([k, x]) => [k, x === null ? null :
    Object.freeze(list(x, 16, 'BODY_CONTROL_VALUE').map(s => {
      const a = closedRecord(s, ['channel', 'value']);
      return Object.freeze({ channel: label(a.channel, 128, 'BODY_CONTROL_VALUE'), value: finite(a.value, 0, 1, 'BODY_CONTROL_VALUE') });
    }))]))) as BodyControl['values'];
  const ms = (v: unknown) => finite(v, 0, Number.MAX_SAFE_INTEGER, 'BODY_CONTROL_TIME');
  const sourceObservedAtMs = ms(r.sourceObservedAtMs), sourceExpiresAtMs = ms(r.sourceExpiresAtMs);
  const issuedAtMs = ms(r.issuedAtMs), expiresAtMs = ms(r.expiresAtMs);
  const remainingTtlMs = finite(r.remainingTtlMs, Number.MIN_VALUE, 2000, 'BODY_CONTROL_TIME');
  if (sourceObservedAtMs > issuedAtMs || sourceExpiresAtMs < expiresAtMs || !(issuedAtMs < expiresAtMs)
    || remainingTtlMs > expiresAtMs - issuedAtMs + 1e-6) fail('BODY_CONTROL_TIME');
  return Object.freeze({ kind: 'CORE_BODY_CONTROL_V1', requestId: label(r.requestId, 128, 'REQUEST_ID'),
    linkSession: label(r.linkSession, 128, 'REF'), generation: integer(r.generation, 0, Number.MAX_SAFE_INTEGER),
    sequence: integer(r.sequence, 0, Number.MAX_SAFE_INTEGER), binding, mode: mode(r.mode),
    sourceObservedAtMs, sourceExpiresAtMs, issuedAtMs, expiresAtMs, remainingTtlMs, values });
}
export function checkEdgeBodyControl(input: unknown): EdgeBodyControlCommand {
  const r = closedRecord(input, ['iface','kind','body_id','session','action','nonce','clock','t_issued','t_until','source','control']);
  if (r.iface !== BODY_SUMMARY_IFACE || r.kind !== 'body_control') fail('BODY_CONTROL_VERSION');
  const control = captureBodyControl(r.control), start = time(r.t_issued), end = time(r.t_until);
  if (start >= end || r.session !== control.linkSession || r.body_id !== control.binding.deviceId) fail('BODY_CONTROL_BINDING');
  const src = source(r.source);
  if (src.sourceId !== control.binding.sourceId || src.bootId !== control.binding.bootId) fail('BODY_CONTROL_BINDING');
  return Object.freeze({ iface: BODY_SUMMARY_IFACE, kind: 'body_control', body_id: label(r.body_id,128), session: label(r.session,128),
    action: label(r.action,128), nonce: nonce(r.nonce), clock: label(r.clock,64), t_issued: start, t_until: end, source: src, control });
}
export function decodeEdgeBodyControlReceipt(input: unknown): EdgeBodyControlReceipt {
  const r = closedRecord(input, ['iface','kind','body_id','session','seq','action','nonce','mode','state','why','t','clock']);
  if (r.iface !== BODY_SUMMARY_IFACE || r.kind !== 'body_control_receipt') fail('BODY_CONTROL_VERSION');
  const state = oneOf(r.state,['applied','refused'] as const,'BODY_CONTROL_RECEIPT');
  const why = r.why === null ? null : oneOf(r.why,['expired','source','clock','stopped'] as const,'BODY_CONTROL_RECEIPT');
  if ((state === 'applied') !== (why === null)) fail('BODY_CONTROL_RECEIPT');
  return Object.freeze({iface: BODY_SUMMARY_IFACE,kind:'body_control_receipt',body_id:label(r.body_id,128),session:label(r.session,128),
    seq:integer(r.seq,0,Number.MAX_SAFE_INTEGER),action:label(r.action,128),nonce:nonce(r.nonce),mode:mode(r.mode),state,why,t:time(r.t),clock:label(r.clock,64)});
}
