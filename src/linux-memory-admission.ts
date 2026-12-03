import { closeSync, openSync, readSync } from 'node:fs';
import { freemem, totalmem } from 'node:os';
import { performance } from 'node:perf_hooks';
import { types } from 'node:util';
import { CoreError, fail } from './validation.ts';

export const LINUX_MEMORY_ADMISSION_LIMITS = Object.freeze({ sampleBytes:65_536 });
export type LinuxMemoryAdmissionConfig = Readonly<{ minimumAvailableBytes:number; maxSampleAgeMs:number }>;
export type LinuxMemoryObservation = Readonly<{ totalBytes:number; availableBytes:number; readStartedAtMs:number; readCompletedAtMs:number }>;
export type LinuxMemoryAdmissionReason = 'UNSUPPORTED_PLATFORM' | 'READ_FAILED' | 'SAMPLE_TOO_LARGE' | 'INVALID_SAMPLE'
  | 'LOW_MEMORY' | 'STALE_SAMPLE' | 'CLOCK_FAULT' | 'INVALID_CURRENTNESS' | 'CURRENTNESS_FAILED' | 'REENTRY' | 'CLOSED';
export type LinuxMemoryAdmissionSnapshot = Readonly<{
  semantics:'OBSERVATION_ONLY_NOT_PERMISSION_OR_RESERVATION'; state:'ACTIVE' | 'TRIPPED' | 'CLOSED';
  reason:LinuxMemoryAdmissionReason | null; config:LinuxMemoryAdmissionConfig; observation:LinuxMemoryObservation | null;
}>;
export type LinuxMemoryAdmission = Readonly<{
  check(validateCurrent:() => unknown):unknown;
  snapshot():LinuxMemoryAdmissionSnapshot;
  close():void;
}>;
/** Same observation/gate contract; the name does not imply a Linux source on Windows. */
export type LocalMemoryAdmission = LinuxMemoryAdmission;

// Dependencies are trusted in-process seams for synthetic tests, not a remote
// sample/permission interface. Production has no configurable file path.
type Dependencies = Readonly<{ platform?:NodeJS.Platform; readMeminfo?:() => string; clock?:() => number }>;
function record(value:unknown, required:readonly string[], optional:readonly string[] = []):Record<string, unknown> {
  if (typeof value !== 'object' || value === null || types.isProxy(value)
      || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail('MEMORY_ADMISSION_CONFIG');
  const result:Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  const keys = Reflect.ownKeys(value);
  if (required.some(key => !Object.hasOwn(value, key))) fail('MEMORY_ADMISSION_CONFIG');
  for (const key of keys) {
    if (typeof key !== 'string' || ![...required, ...optional].includes(key)) fail('MEMORY_ADMISSION_CONFIG');
    const d = Object.getOwnPropertyDescriptor(value, key)!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) fail('MEMORY_ADMISSION_CONFIG');
    result[key] = d.value as unknown;
  }
  return result;
}
function integer(value:unknown, minimum:number):number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < minimum) fail('MEMORY_ADMISSION_CONFIG');
  return value;
}
function readNativeMeminfo():string {
  const fd = openSync('/proc/meminfo', 'r');
  try {
    // Procfs reports size zero. Read to EOF with one bounded overflow probe,
    // rather than trusting stat or allocating the entire file with readFileSync.
    const buffer = Buffer.alloc(LINUX_MEMORY_ADMISSION_LIMITS.sampleBytes + 1);
    let used = 0;
    while (used < buffer.length) {
      const count = readSync(fd, buffer, used, buffer.length - used, null);
      if (count === 0) return new TextDecoder('utf-8', { fatal:true, ignoreBOM:true }).decode(buffer.subarray(0, used));
      used += count;
    }
    fail('MEMORY_SAMPLE_TOO_LARGE');
  } finally { closeSync(fd); }
}
function parseMeminfo(text:unknown):Readonly<{ totalBytes:number; availableBytes:number }> {
  if (typeof text !== 'string') fail('MEMORY_INVALID_SAMPLE');
  if (text.length > LINUX_MEMORY_ADMISSION_LIMITS.sampleBytes || Buffer.byteLength(text, 'utf8') > LINUX_MEMORY_ADMISSION_LIMITS.sampleBytes)
    fail('MEMORY_SAMPLE_TOO_LARGE');
  if (/[^\x09\x0a\x0d\x20-\x7e]/u.test(text)) fail('MEMORY_INVALID_SAMPLE');
  let totalBytes:number | undefined, availableBytes:number | undefined;
  for (const line of text.split('\n')) {
    if (!/^\s*(?:MemTotal|MemAvailable)\b/u.test(line)) continue;
    const field = /^(MemTotal|MemAvailable):[ \t]+(0|[1-9][0-9]*)[ \t]+kB[ \t]*\r?$/u.exec(line);
    if (!field) fail('MEMORY_INVALID_SAMPLE');
    const bytes = Number(field[2]) * 1024;
    if (!Number.isSafeInteger(bytes)) fail('MEMORY_INVALID_SAMPLE');
    if (field[1] === 'MemTotal') {
      if (totalBytes !== undefined) fail('MEMORY_INVALID_SAMPLE'); totalBytes = bytes;
    } else {
      if (availableBytes !== undefined) fail('MEMORY_INVALID_SAMPLE'); availableBytes = bytes;
    }
  }
  if (totalBytes === undefined || totalBytes <= 0 || availableBytes === undefined || availableBytes > totalBytes) fail('MEMORY_INVALID_SAMPLE');
  return { totalBytes, availableBytes };
}

/** One stable instance per actual worker. No reservations, timers, reset,
 * backend cancellation, retries, process control or physical-reclaim claims. */
export function createLinuxMemoryAdmission(config:LinuxMemoryAdmissionConfig, dependencies:Dependencies = {}):LinuxMemoryAdmission {
  return createAdmission(config, dependencies);
}

/** Actual local OS only. Windows reads native physical memory via Node's OS APIs;
 * it never renders those readings as fake /proc/meminfo or overrides the platform.
 * Linux retains its original MemAvailable source. Other platforms remain unsupported. */
export function createLocalMemoryAdmission(config:LinuxMemoryAdmissionConfig):LocalMemoryAdmission {
  const nativeWindows = process.platform === 'win32' ? () => {
    const totalBytes = totalmem(), availableBytes = freemem();
    return { totalBytes, availableBytes };
  } : undefined;
  return createAdmission(config, {}, nativeWindows);
}

function createAdmission(config:LinuxMemoryAdmissionConfig, dependencies:Dependencies,
  nativeWindows?:() => Readonly<{ totalBytes:number; availableBytes:number }>):LinuxMemoryAdmission {
  const c = record(config, ['minimumAvailableBytes','maxSampleAgeMs']);
  const selected = Object.freeze({ minimumAvailableBytes:integer(c.minimumAvailableBytes, 0), maxSampleAgeMs:integer(c.maxSampleAgeMs, 1) });
  const d = record(dependencies, [], ['platform','readMeminfo','clock']);
  const platform = d.platform === undefined ? process.platform : d.platform;
  if (typeof platform !== 'string') fail('MEMORY_ADMISSION_CONFIG');
  const read = d.readMeminfo === undefined ? readNativeMeminfo : d.readMeminfo;
  const clock = d.clock === undefined ? () => performance.now() : d.clock;
  if (typeof read !== 'function' || types.isProxy(read) || typeof clock !== 'function' || types.isProxy(clock)) fail('MEMORY_ADMISSION_CONFIG');
  let state:LinuxMemoryAdmissionSnapshot['state'] = 'ACTIVE', reason:LinuxMemoryAdmissionReason | null = null;
  let observation:LinuxMemoryObservation | null = null, highWater:number | undefined, busy = false;
  const trip = (why:LinuxMemoryAdmissionReason):false => {
    if (state === 'ACTIVE') { state = 'TRIPPED'; reason = why; }
    return false;
  };
  const active = ():boolean => state === 'ACTIVE';
  const now = ():number | undefined => {
    let value:unknown;
    try { value = clock(); } catch { trip('CLOCK_FAULT'); return; }
    if (!active()) return;
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > Number.MAX_SAFE_INTEGER
        || (highWater !== undefined && value < highWater)) { trip('CLOCK_FAULT'); return; }
    highWater = value; return value;
  };
  return Object.freeze({
    check(validateCurrent:() => unknown):unknown {
      if (!active()) return false;
      if (busy) return trip('REENTRY');
      busy = true;
      try {
        observation = null;
        if (platform !== 'linux' && !(platform === 'win32' && nativeWindows !== undefined)) return trip('UNSUPPORTED_PLATFORM');
        if (typeof validateCurrent !== 'function' || types.isProxy(validateCurrent)) return trip('INVALID_CURRENTNESS');
        const started = now(); if (started === undefined) return false;
        let text:unknown, windowsSample:ReturnType<NonNullable<typeof nativeWindows>> | undefined;
        try { if (nativeWindows) windowsSample = nativeWindows(); else text = read(); } catch (error) {
          return trip(error instanceof CoreError && error.code === 'MEMORY_SAMPLE_TOO_LARGE' ? 'SAMPLE_TOO_LARGE' : 'READ_FAILED');
        }
        if (!active()) return false;
        const completed = now(); if (completed === undefined) return false;
        let memory:ReturnType<typeof parseMeminfo>;
        try {
          if (windowsSample === undefined) memory = parseMeminfo(text);
          else {
            const { totalBytes, availableBytes } = windowsSample;
            if (!Number.isSafeInteger(totalBytes) || totalBytes <= 0 || !Number.isSafeInteger(availableBytes)
              || availableBytes < 0 || availableBytes > totalBytes) fail('MEMORY_INVALID_SAMPLE');
            memory = Object.freeze({ totalBytes, availableBytes });
          }
        } catch (error) {
          return trip(error instanceof CoreError && error.code === 'MEMORY_SAMPLE_TOO_LARGE' ? 'SAMPLE_TOO_LARGE' : 'INVALID_SAMPLE');
        }
        observation = Object.freeze({ ...memory, readStartedAtMs:started, readCompletedAtMs:completed });
        if (completed - started >= selected.maxSampleAgeMs) return trip('STALE_SAMPLE');
        if (memory.availableBytes < selected.minimumAvailableBytes) return trip('LOW_MEMORY');
        let permission:unknown;
        try { permission = validateCurrent(); } catch { return trip('CURRENTNESS_FAILED'); }
        // Denial does not erase an observed time fault. Latch it before passing
        // a nonliteral result back to the gate that owns its rejection observer.
        const checked = now();
        if (checked !== undefined && checked - started >= selected.maxSampleAgeMs) trip('STALE_SAMPLE');
        // The existing Raw/Hybrid gates own observation of denied promises and
        // thenables. Do not turn one into false here and lose its rejection.
        if (permission !== true) return permission;
        return checked !== undefined && active();
      } finally { busy = false; }
    },
    snapshot():LinuxMemoryAdmissionSnapshot {
      return Object.freeze({ semantics:'OBSERVATION_ONLY_NOT_PERMISSION_OR_RESERVATION', state, reason, config:selected, observation });
    },
    close():void { if (state !== 'CLOSED') { state = 'CLOSED'; reason ??= 'CLOSED'; observation = null; } },
  });
}
