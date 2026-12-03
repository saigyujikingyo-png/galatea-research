import { randomUUID } from 'node:crypto';
import { closeSync, openSync, readSync, statSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { isProxy } from 'node:util/types';
import { BodyStateOwner, BODY_STATE_LIMITS } from './body-state.ts';
import type { BodyChannel, BodyReading, BodySnapshot } from './body-state.ts';
import { fail } from './validation.ts';

export type LinuxThermalBodyConfig = Readonly<{
  deviceId:string; sourceId:string; zoneIndex:number; expectedType:string; channel:BodyChannel;
}>;
export type LinuxThermalBodyCollector = Readonly<{
  sample():BodySnapshot; advance():void; snapshot():BodySnapshot; close():void;
}>;

// Trusted in-process test seams only. Production paths, byte bounds and the
// owner/publisher cannot be supplied by a serialized configuration or a model.
type ZoneRead = Readonly<{ identity:string; type:string; temperature:string; typeAfter:string }>;
type Dependencies = Readonly<{
  platform?:NodeJS.Platform; arch?:string; clock?:() => number;
  readBootId?:() => string; readZone?:() => ZoneRead;
}>;
const TYPE_BYTES = BODY_STATE_LIMITS.labelBytes + 1;
const SCALAR_BYTES = 64;

function record(value:unknown, required:readonly string[], optional:readonly string[] = [], code = 'LINUX_THERMAL_CONFIG'):Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
      || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail(code);
  const keys = Reflect.ownKeys(value), copy:Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  if (required.some(key => !Object.hasOwn(value, key))) fail(code);
  for (const key of keys) {
    if (typeof key !== 'string' || ![...required, ...optional].includes(key)) fail(code);
    const d = Object.getOwnPropertyDescriptor(value, key)!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) fail(code);
    copy[key] = d.value as unknown;
  }
  return copy;
}
function bodyLabel(value:unknown):string {
  if (typeof value !== 'string' || !value.length || value.length > BODY_STATE_LIMITS.labelBytes
      || /[\ud800-\udfff\u0000]/u.test(value) || Buffer.byteLength(value) > BODY_STATE_LIMITS.labelBytes) fail('BODY_INVALID_INPUT');
  return value;
}
function readText(path:string, limit:number):string {
  const fd = openSync(path, 'r');
  try {
    // Procfs/sysfs size metadata is not a content bound. Read through EOF with
    // one overflow byte; every descriptor is local to this synchronous read.
    const buffer = Buffer.alloc(limit + 1);
    let used = 0;
    while (used < buffer.length) {
      const count = readSync(fd, buffer, used, buffer.length - used, null);
      if (count === 0) return new TextDecoder('utf-8', { fatal:true, ignoreBOM:true }).decode(buffer.subarray(0, used));
      used += count;
    }
    fail('LINUX_THERMAL_SAMPLE_INVALID');
  } finally { closeSync(fd); }
}
function bootId(value:unknown):string {
  if (typeof value !== 'string' || value.length > SCALAR_BYTES
      || !/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\n?$/iu.test(value)) fail('LINUX_THERMAL_SAMPLE_INVALID');
  return value.replace(/\n$/u, '').toLowerCase();
}
function zoneType(value:unknown):string {
  if (typeof value !== 'string' || value.length > TYPE_BYTES
      || !/^[\x20-\x7e]+\n?$/u.test(value)) fail('LINUX_THERMAL_SAMPLE_INVALID');
  const text = value.replace(/\n$/u, '');
  if (text.length > BODY_STATE_LIMITS.labelBytes) fail('LINUX_THERMAL_SAMPLE_INVALID');
  return text;
}
function temperature(value:unknown):number {
  if (typeof value !== 'string' || value.length > SCALAR_BYTES
      || !/^-?(?:0|[1-9][0-9]*)\n?$/u.test(value)) fail('LINUX_THERMAL_SAMPLE_INVALID');
  const milliCelsius = Number(value);
  if (!Number.isSafeInteger(milliCelsius)) fail('LINUX_THERMAL_SAMPLE_INVALID');
  return milliCelsius === 0 ? 0 : milliCelsius / 1000;
}
function errorCode(error:unknown):string | undefined {
  if (error === null || typeof error !== 'object' || isProxy(error)) return;
  const d = Object.getOwnPropertyDescriptor(error, 'code');
  return d && Object.hasOwn(d, 'value') && typeof d.value === 'string' ? d.value as string : undefined;
}
function nativeZoneRead(zoneIndex:number, expectedType:string, observeIdentity:(identity:string) => void):ZoneRead {
  const path = `/sys/class/thermal/thermal_zone${zoneIndex}`;
  const before = statSync(path, { bigint:true });
  if (!before.isDirectory()) fail('LINUX_THERMAL_SAMPLE_INVALID');
  const identity = `${before.dev}:${before.ino}`;
  // Keep an observed instance even when a later scalar read fails. Otherwise
  // a first partial read could silently adopt a replacement on the next call.
  observeIdentity(identity);
  const type = readText(`${path}/type`, TYPE_BYTES);
  if (zoneType(type) !== expectedType) fail('LINUX_THERMAL_SOURCE_CHANGED');
  const value = readText(`${path}/temp`, SCALAR_BYTES);
  const typeAfter = readText(`${path}/type`, TYPE_BYTES);
  if (zoneType(typeAfter) !== expectedType) fail('LINUX_THERMAL_SOURCE_CHANGED');
  const after = statSync(path, { bigint:true });
  if (!after.isDirectory() || identity !== `${after.dev}:${after.ino}`) fail('LINUX_THERMAL_SOURCE_CHANGED');
  return { identity, type, temperature:value, typeAfter };
}

/** One explicitly selected local zone, one private B0 owner. Read-only and
 * host-driven: no timer, discovery, inference admission or hardware control.
 * Local kernel observations are not sensor authentication or causal attribution. */
export function createLinuxThermalBodyCollector(config:LinuxThermalBodyConfig, dependencies:Dependencies = {}):LinuxThermalBodyCollector {
  const c = record(config, ['deviceId','sourceId','zoneIndex','expectedType','channel']);
  const d = record(dependencies, [], ['platform','arch','clock','readBootId','readZone']);
  const deviceId = bodyLabel(c.deviceId), sourceId = bodyLabel(c.sourceId);
  const zoneIndex = c.zoneIndex;
  if (typeof zoneIndex !== 'number' || !Number.isSafeInteger(zoneIndex) || zoneIndex < 0 || zoneIndex > 2_147_483_647
      || typeof c.expectedType !== 'string' || c.expectedType.length < 1 || c.expectedType.length > BODY_STATE_LIMITS.labelBytes
      || /[^\x20-\x7e]/u.test(c.expectedType)) fail('LINUX_THERMAL_CONFIG');
  const expectedType = c.expectedType;
  const channel = Object.freeze(record(c.channel, ['id','unit','calibrationVersion','low','high','fastTauMs','slowTauMs','maxAgeMs'])) as BodyChannel;
  if (channel.unit !== 'degC') fail('LINUX_THERMAL_CONFIG');
  const platform = d.platform === undefined ? process.platform : d.platform;
  const arch = d.arch === undefined ? process.arch : d.arch;
  if (typeof platform !== 'string' || typeof arch !== 'string') fail('LINUX_THERMAL_CONFIG');
  const clock = d.clock === undefined ? () => performance.now() : d.clock;
  const readBoot = d.readBootId === undefined ? () => readText('/proc/sys/kernel/random/boot_id', SCALAR_BYTES) : d.readBootId;
  let identity:string | undefined;
  const observeIdentity = (observed:string):void => {
    if (identity !== undefined && observed !== identity) fail('LINUX_THERMAL_SOURCE_CHANGED');
    identity = observed;
  };
  const readZone = d.readZone === undefined ? () => nativeZoneRead(zoneIndex, expectedType, observeIdentity) : d.readZone;
  if ([clock, readBoot, readZone].some(f => typeof f !== 'function' || isProxy(f))) fail('LINUX_THERMAL_CONFIG');
  if (platform !== 'linux' || arch !== 'arm64') fail('LINUX_THERMAL_UNSUPPORTED_HOST');
  const hostClock = clock as () => unknown, bootReader = readBoot as () => unknown, zoneReader = readZone as () => unknown;
  let highWater:number | undefined, clockFault = false;
  const checkedClock = ():number => {
    if (clockFault) return NaN;
    let value:unknown;
    try { value = hostClock(); } catch { value = NaN; }
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > Number.MAX_SAFE_INTEGER
        || (highWater !== undefined && value < highWater)) { clockFault = true; return NaN; }
    highWater = value; return value;
  };
  const owner = new BodyStateOwner({ deviceId, clockDomain:`linux-thermal:${randomUUID()}`, clock:checkedClock, channels:[channel] });
  let boot:string;
  try { boot = bootId(bootReader()); } catch { owner.close(); fail('LINUX_THERMAL_BOOT_ID'); }
  const publisher = owner.bindSource({ sourceId, bootId:boot });
  let sequence = 0, lastObservation:number | undefined;
  let busy = false, unavailable = false;
  const guard = ():void => {
    if (busy) { unavailable = true; fail('LINUX_THERMAL_REENTRY'); }
    if (unavailable) fail('LINUX_THERMAL_UNAVAILABLE');
  };
  const stillActive = ():void => { if (unavailable) fail('LINUX_THERMAL_UNAVAILABLE'); };
  const exclusive = <T>(operation:() => T):T => {
    guard(); busy = true;
    try {
      const result = operation(); stillActive(); return result;
    } catch (error) {
      const code = errorCode(error);
      if (code === 'BODY_CLOCK' || code === 'LINUX_THERMAL_SOURCE_CHANGED') unavailable = true;
      throw error;
    } finally {
      busy = false;
      // Never close B0 from inside its clock/ingest/advance callback stack.
      if (unavailable) owner.close();
    }
  };
  return Object.freeze({
    sample():BodySnapshot {
      return exclusive(() => {
        const observedAtMs = checkedClock(); stillActive();
        if (clockFault) owner.advance(); // Gives the existing owner its permanent CLOCK_FAULT state.
        if (lastObservation !== undefined && observedAtMs <= lastObservation) fail('LINUX_THERMAL_SAMPLE_ORDER');
        let reading:BodyReading;
        try {
          const before = bootId(bootReader()); stillActive();
          if (before !== boot) fail('LINUX_THERMAL_SOURCE_CHANGED');
          const zone = record(zoneReader(), ['identity','type','temperature','typeAfter'], [], 'LINUX_THERMAL_SAMPLE_INVALID'); stillActive();
          if (typeof zone.identity !== 'string' || zone.identity.length > 128 || !/^[0-9]+:[0-9]+$/u.test(zone.identity)) fail('LINUX_THERMAL_SAMPLE_INVALID');
          observeIdentity(zone.identity);
          if (zoneType(zone.type) !== expectedType || zoneType(zone.typeAfter) !== expectedType) fail('LINUX_THERMAL_SOURCE_CHANGED');
          const after = bootId(bootReader()); stillActive();
          if (after !== boot) fail('LINUX_THERMAL_SOURCE_CHANGED');
          reading = { channelId:channel.id, kind:'value', value:temperature(zone.temperature) };
        } catch (error) {
          stillActive();
          const code = errorCode(error);
          if (code === 'LINUX_THERMAL_SOURCE_CHANGED') fail(code);
          const reason = code === 'ENOENT' || code === 'ENODEV' ? 'missing'
            : code === 'EACCES' || code === 'EPERM' ? 'permission-denied' : 'sensor-error';
          reading = { channelId:channel.id, kind:'unknown', reason };
        }
        // The whole read interval ages this observation. A slow read cannot get
        // a new completion timestamp and thereby refresh an already old value.
        try { publisher.ingest({ sourceId, bootId:boot, sequence:sequence + 1, observedAtMs, readings:[reading] }); }
        catch (error) {
          // Once I/O has happened, inability to publish its value/UNKNOWN must
          // not leave the previous valid sample looking like the latest result.
          unavailable = true; throw error;
        }
        sequence++; lastObservation = observedAtMs;
        return owner.snapshot();
      });
    },
    advance():void { exclusive(() => owner.advance()); },
    snapshot():BodySnapshot {
      if (busy) { unavailable = true; fail('LINUX_THERMAL_REENTRY'); }
      return owner.snapshot();
    },
    close():void { unavailable = true; if (!busy) owner.close(); },
  });
}
