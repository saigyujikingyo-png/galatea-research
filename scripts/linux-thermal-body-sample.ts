import { closeSync, constants, fstatSync, openSync, readSync } from 'node:fs';
import { isAbsolute } from 'node:path';
import type { BodySnapshot } from '../src/body-state.ts';
import type { createLinuxThermalBodyCollector } from '../src/linux-thermal-body.ts';
import { CoreError, fail } from '../src/validation.ts';

// Explicit operator entrypoint: node scripts/linux-thermal-body-sample.ts --config <absolute.json>
// One collector, exactly one sample(), then close(). Never called by npm check, a demo,
// an import or a scheduler. The printed BodySnapshot is a historical as-of copy: it
// grants no execution, scheduling or currentness permission.
export const LINUX_THERMAL_SAMPLE_EXIT = Object.freeze({ VALID_AT_AS_OF:0, UNKNOWN:1, REJECTED:2, FAILED:3 } as const);
// outputBytes exceeds the largest single-channel B0 snapshot (six free 128-byte labels
// at maximal JSON escaping, about 5.6 KiB), including the final newline.
export const LINUX_THERMAL_SAMPLE_LIMITS = Object.freeze({ configBytes:4_096, outputBytes:8_192 });

type ExitCode = (typeof LINUX_THERMAL_SAMPLE_EXIT)[keyof typeof LINUX_THERMAL_SAMPLE_EXIT];
type Config = Parameters<typeof createLinuxThermalBodyCollector>[0];
type Collector = ReturnType<typeof createLinuxThermalBodyCollector>;
export type LinuxThermalSampleRun = Readonly<{ exitCode:ExitCode; stdout:string; stderr:string }>;
// Trusted in-process seams for synthetic tests only. No argument, environment variable
// or configuration field can select a platform, sensor path or collector.
export type LinuxThermalSampleDependencies = Readonly<{
  platform?:NodeJS.Platform; arch?:NodeJS.Architecture; createCollector?:typeof createLinuxThermalBodyCollector;
}>;

const CONFIG_KEYS = Object.freeze(['deviceId','sourceId','zoneIndex','expectedType','channel']);
const CHANNEL_KEYS = Object.freeze(['id','unit','calibrationVersion','low','high','fastTauMs','slowTauMs','maxAgeMs']);
const CONFIG_ERRORS = new Set(['THERMAL_CLI_CONFIG_READ','THERMAL_CLI_CONFIG_SIZE','THERMAL_CLI_CONFIG_JSON','THERMAL_CLI_CONFIG_SHAPE']);
const CORE_CAUSES = new Set(['LINUX_THERMAL_CONFIG','LINUX_THERMAL_UNSUPPORTED_HOST','LINUX_THERMAL_BOOT_ID',
  'LINUX_THERMAL_SOURCE_CHANGED','LINUX_THERMAL_SAMPLE_ORDER','LINUX_THERMAL_UNAVAILABLE','LINUX_THERMAL_REENTRY',
  'LINUX_THERMAL_SAMPLE_INVALID','BODY_INVALID_INPUT','BODY_CLOCK','BODY_NUMERIC']);

// Refusals and faults print one fixed JSON line to stderr and nothing to stdout. Only a
// fixed CoreError code may appear as cause: never a message, path, configuration or stack.
function terminal(status:'REJECTED' | 'FAILED', code:string, error?:unknown):LinuxThermalSampleRun {
  const cause = error instanceof CoreError && CORE_CAUSES.has(error.code) ? error.code : null;
  return Object.freeze({ exitCode:LINUX_THERMAL_SAMPLE_EXIT[status], stdout:'', stderr:JSON.stringify({ status, code, cause }) + '\n' });
}
function readConfig(path:string):string {
  let fd:number;
  // O_NONBLOCK keeps a FIFO from blocking open(); only a regular file is then read.
  try { fd = openSync(path, constants.O_RDONLY | (constants.O_NONBLOCK ?? 0)); } catch { fail('THERMAL_CLI_CONFIG_READ'); }
  try {
    if (!fstatSync(fd).isFile()) fail('THERMAL_CLI_CONFIG_READ');
    // Read one byte past the bound instead of trusting stat, which procfs reports as zero.
    const buffer = Buffer.alloc(LINUX_THERMAL_SAMPLE_LIMITS.configBytes + 1);
    let used = 0;
    while (used < buffer.length) {
      const count = readSync(fd, buffer, used, buffer.length - used, null);
      if (count === 0) break;
      used += count;
    }
    if (used > LINUX_THERMAL_SAMPLE_LIMITS.configBytes) fail('THERMAL_CLI_CONFIG_SIZE');
    try { return new TextDecoder('utf-8', { fatal:true, ignoreBOM:true }).decode(buffer.subarray(0, used)); }
    catch { fail('THERMAL_CLI_CONFIG_JSON'); }
  } finally { closeSync(fd); }
}
function closed(value:unknown, keys:readonly string[]):Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) fail('THERMAL_CLI_CONFIG_SHAPE');
  const own = Object.keys(value);
  if (own.length !== keys.length || own.some(key => !keys.includes(key))) fail('THERMAL_CLI_CONFIG_SHAPE');
  return value as Record<string, unknown>;
}
// Closed shape, primitive types and the frozen degC unit only. Value bounds, zone index
// and labels remain the collector's own construction contract.
function parseConfig(text:string):Config {
  let value:unknown;
  // The byte-bounded native JSON parser preserves B0's finite-number domain,
  // including fractional calibrations, large finite bounds and negative zero.
  try { value = JSON.parse(text) as unknown; } catch { fail('THERMAL_CLI_CONFIG_JSON'); }
  const c = closed(value, CONFIG_KEYS), ch = closed(c.channel, CHANNEL_KEYS);
  if (![c.deviceId, c.sourceId, c.expectedType, ch.id, ch.unit, ch.calibrationVersion].every(v => typeof v === 'string')
      || ![c.zoneIndex, ch.low, ch.high, ch.fastTauMs, ch.slowTauMs, ch.maxAgeMs].every(v => typeof v === 'number')
      || ch.unit !== 'degC') fail('THERMAL_CLI_CONFIG_SHAPE');
  // A fresh frozen copy: nothing but the frozen fields can reach the collector.
  return Object.freeze({ deviceId:c.deviceId as string, sourceId:c.sourceId as string, zoneIndex:c.zoneIndex as number,
    expectedType:c.expectedType as string, channel:Object.freeze({ id:ch.id as string, unit:'degC', calibrationVersion:ch.calibrationVersion as string,
      low:ch.low as number, high:ch.high as number, fastTauMs:ch.fastTauMs as number, slowTauMs:ch.slowTauMs as number, maxAgeMs:ch.maxAgeMs as number }) });
}
// Exit 0 needs an ACTIVE owner for this device/source whose only degC channel is
// VALID_AT_AS_OF with a finite temperature; exit 1 is that
// owner's ordinary UNKNOWN. Any other snapshot is a collector contract fault.
function settle(value:unknown, config:Config):LinuxThermalSampleRun {
  const contract = ():LinuxThermalSampleRun => terminal('FAILED', 'THERMAL_CLI_SNAPSHOT_CONTRACT');
  if (value === null || typeof value !== 'object') return contract();
  const snapshot = value as BodySnapshot;
  if (snapshot.prototype !== 'B0_STATE_PROTOTYPE' || snapshot.semantics !== 'AS_OF_ONLY_NOT_CURRENT_PERMISSION' || snapshot.status !== 'ACTIVE'
      || snapshot.deviceId !== config.deviceId || snapshot.source?.sourceId !== config.sourceId
      || !Array.isArray(snapshot.channels) || snapshot.channels.length !== 1) return contract();
  const reading = snapshot.channels[0]!;
  if (reading === null || typeof reading !== 'object' || reading.channel?.id !== config.channel.id || reading.channel.unit !== 'degC') return contract();
  let exitCode:ExitCode;
  if (reading.validity === 'VALID_AT_AS_OF' && Number.isFinite(reading.raw))
    exitCode = LINUX_THERMAL_SAMPLE_EXIT.VALID_AT_AS_OF;
  else if (reading.validity === 'UNKNOWN' && reading.raw === null) exitCode = LINUX_THERMAL_SAMPLE_EXIT.UNKNOWN;
  else return contract();
  const text:unknown = JSON.stringify(snapshot);
  if (typeof text !== 'string' || Buffer.byteLength(text, 'utf8') + 1 > LINUX_THERMAL_SAMPLE_LIMITS.outputBytes)
    return terminal('FAILED', 'THERMAL_CLI_OUTPUT_LIMIT');
  return Object.freeze({ exitCode, stdout:text + '\n', stderr:'' });
}
function sampleOnce(collector:Collector, config:Config):LinuxThermalSampleRun {
  let snapshot:unknown;
  try { snapshot = collector.sample(); } catch (error) { return terminal('FAILED', 'THERMAL_CLI_SAMPLE_FAILED', error); }
  try { return settle(snapshot, config); } catch { return terminal('FAILED', 'THERMAL_CLI_SNAPSHOT_CONTRACT'); }
}

/** Runs one CLI invocation and returns its exit code and exact output; never throws. */
export async function runLinuxThermalBodySample(args:readonly string[], dependencies:LinuxThermalSampleDependencies = {}):Promise<LinuxThermalSampleRun> {
  try {
    if (args.length !== 2 || args[0] !== '--config') return terminal('REJECTED', 'THERMAL_CLI_USAGE');
    const path = args[1]!;
    if (!isAbsolute(path)) return terminal('REJECTED', 'THERMAL_CLI_CONFIG_PATH');
    // Off-target hosts are refused before the configuration is opened or the core is loaded.
    if ((dependencies.platform ?? process.platform) !== 'linux' || (dependencies.arch ?? process.arch) !== 'arm64')
      return terminal('REJECTED', 'THERMAL_CLI_UNSUPPORTED_PLATFORM');
    let config:Config;
    try { config = parseConfig(readConfig(path)); } catch (error) {
      return terminal('REJECTED', error instanceof CoreError && CONFIG_ERRORS.has(error.code) ? error.code : 'THERMAL_CLI_CONFIG_READ');
    }
    let create = dependencies.createCollector;
    if (create === undefined) {
      try { create = (await import('../src/linux-thermal-body.ts')).createLinuxThermalBodyCollector; }
      catch { return terminal('FAILED', 'THERMAL_CLI_COLLECTOR_UNAVAILABLE'); }
      if (typeof create !== 'function') return terminal('FAILED', 'THERMAL_CLI_COLLECTOR_UNAVAILABLE');
    }
    let collector:Collector;
    try { collector = create(config); } catch (error) { return terminal('REJECTED', 'THERMAL_CLI_COLLECTOR_REJECTED', error); }
    let result = terminal('FAILED', 'THERMAL_CLI_INTERNAL');
    try { result = sampleOnce(collector, config); }
    finally {
      try { collector.close(); } catch (error) { result = terminal('FAILED', 'THERMAL_CLI_CLOSE_FAILED', error); }
    }
    return result;
  } catch { return terminal('FAILED', 'THERMAL_CLI_INTERNAL'); }
}

if (import.meta.main) {
  // A closed or failing stream must neither print a stack trace nor keep a success code.
  const broken = ():void => { process.exitCode = LINUX_THERMAL_SAMPLE_EXIT.FAILED; };
  process.stdout.on('error', broken); process.stderr.on('error', broken);
  const result = await runLinuxThermalBodySample(process.argv.slice(2));
  process.exitCode = result.exitCode;
  if (result.stdout) process.stdout.write(result.stdout);
  if (result.stderr) process.stderr.write(result.stderr);
}
