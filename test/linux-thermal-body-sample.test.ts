import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { runLinuxThermalBodySample, LINUX_THERMAL_SAMPLE_LIMITS } from '../scripts/linux-thermal-body-sample.ts';
import type { LinuxThermalSampleDependencies, LinuxThermalSampleRun } from '../scripts/linux-thermal-body-sample.ts';
import { createLinuxThermalBodyCollector } from '../src/linux-thermal-body.ts';
import type { LinuxThermalBodyConfig, LinuxThermalBodyCollector } from '../src/linux-thermal-body.ts';
import type { BodySnapshot } from '../src/body-state.ts';
import { CoreError } from '../src/validation.ts';

// Synthetic fixtures stay outside the repository; no test reads /proc or sysfs.
const directory = mkdtempSync(join(tmpdir(), 'thermal-cli-synthetic-'));
const PRIVATE = 'PRIVATE_FIXTURE_CONTENT_MUST_NOT_ESCAPE';
let fixtureNumber = 0;
const config = ():LinuxThermalBodyConfig => ({ deviceId:'synthetic-device', sourceId:'synthetic-source',
  zoneIndex:7, expectedType:'synthetic-soc', channel:{ id:'temperature', unit:'degC', calibrationVersion:'synthetic-v1',
    low:0, high:100, fastTauMs:10, slowTauMs:100, maxAgeMs:100 } });
function file(value:unknown = config(), raw = false):string {
  const path = join(directory, `synthetic-config-${fixtureNumber++}.json`);
  writeFileSync(path, raw ? value as string | Buffer : JSON.stringify(value));
  return path;
}
const target = { platform:'linux', arch:'arm64' } as const;
type CoreDependencies = NonNullable<Parameters<typeof createLinuxThermalBodyCollector>[1]>;
function real(overrides:CoreDependencies = {}) {
  let now = 0, constructed = 0, sampled = 0, closed = 0, zones = 0;
  let collector:LinuxThermalBodyCollector | undefined;
  const dependencies:LinuxThermalSampleDependencies = { ...target, createCollector:c => {
    constructed++;
    collector = createLinuxThermalBodyCollector(c, { ...target, clock:() => now,
      readBootId:() => '11111111-2222-3333-4444-555555555555',
      readZone:() => { zones++; return { identity:'3:17', type:'synthetic-soc', temperature:'0', typeAfter:'synthetic-soc' }; },
      ...overrides });
    return Object.freeze({ sample:() => { sampled++; return collector!.sample(); }, advance:() => collector!.advance(),
      snapshot:() => collector!.snapshot(), close:() => { closed++; collector!.close(); } });
  } };
  return { dependencies, time:(value:number) => { now = value; },
    counts:() => ({ constructed, sampled, closed, zones }), collector:() => collector! };
}
function fault(result:LinuxThermalSampleRun, exitCode:number, code:string, cause:string | null = null):void {
  assert.equal(result.exitCode, exitCode); assert.equal(result.stdout, '');
  assert.deepEqual(JSON.parse(result.stderr), { status:exitCode === 2 ? 'REJECTED' : 'FAILED', code, cause });
  assert.equal(result.stderr.split('\n').length, 2);
  assert.ok(Buffer.byteLength(result.stderr) < 256);
  assert.ok(!result.stderr.includes(directory)); assert.ok(!result.stderr.includes(PRIVATE));
}
function snapshot(result:LinuxThermalSampleRun):BodySnapshot {
  assert.equal(result.stderr, ''); assert.equal(result.stdout.split('\n').length, 2);
  assert.ok(Buffer.byteLength(result.stdout) <= LINUX_THERMAL_SAMPLE_LIMITS.outputBytes);
  return JSON.parse(result.stdout) as BodySnapshot;
}

test('real core yields 0 C, one sample and one close; emitted snapshot remains an as-of copy', async () => {
  const f = real(), result = await runLinuxThermalBodySample(['--config', file()], f.dependencies);
  assert.equal(result.exitCode, 0);
  const s = snapshot(result);
  assert.equal(s.status, 'ACTIVE'); assert.equal(s.channels[0]!.raw, 0);
  assert.equal(s.channels[0]!.validity, 'VALID_AT_AS_OF');
  assert.equal(s.semantics, 'AS_OF_ONLY_NOT_CURRENT_PERMISSION'); assert.equal(s.sequence, 1);
  assert.equal(s.source!.sourceId, config().sourceId);
  assert.deepEqual(f.counts(), { constructed:1, sampled:1, closed:1, zones:1 });
  assert.equal(f.collector().snapshot().status, 'CLOSED');
  assert.equal(f.collector().snapshot().source, null);
  assert.throws(() => f.collector().sample(), { code:'LINUX_THERMAL_UNAVAILABLE' });
});

test('negative, below-absolute-zero and high out-of-range finite readings retain the core observation', async () => {
  for (const [milli, expected] of [['-1250', -1.25], ['-300000', -300], ['250000', 250]] as const) {
    const f = real({ readZone:() => ({ identity:'3:17', type:'synthetic-soc', temperature:milli, typeAfter:'synthetic-soc' }) });
    const result = await runLinuxThermalBodySample(['--config', file()], f.dependencies);
    assert.equal(result.exitCode, 0); const s = snapshot(result).channels[0]!;
    assert.equal(s.raw, expected); assert.equal(s.outOfRange, true);
    assert.equal(f.counts().closed, 1);
  }
});

test('ordinary missing/denied/sensor errors produce UNKNOWN JSON, nonzero and close', async () => {
  for (const [code, reason] of [['ENOENT','missing'], ['EACCES','permission-denied'], ['EIO','sensor-error']] as const) {
    const f = real({ readZone:() => { throw Object.assign(Error(PRIVATE), { code }); } });
    const result = await runLinuxThermalBodySample(['--config', file()], f.dependencies);
    assert.equal(result.exitCode, 1); const s = snapshot(result).channels[0]!;
    assert.equal(s.validity, 'UNKNOWN'); assert.equal(s.reason, reason); assert.equal(s.raw, null);
    assert.ok(!result.stdout.includes(PRIVATE)); assert.equal(f.counts().closed, 1);
  }
});

test('a slow synthetic read expires in the real core and exits UNKNOWN', async () => {
  const f = real({ readZone:() => { f.time(100); return { identity:'3:17', type:'synthetic-soc', temperature:'42000', typeAfter:'synthetic-soc' }; } });
  const result = await runLinuxThermalBodySample(['--config', file()], f.dependencies);
  assert.equal(result.exitCode, 1); assert.equal(snapshot(result).channels[0]!.reason, 'expired');
  assert.equal(f.counts().closed, 1);
});

test('real source-change/clock faults are fixed diagnostic causes and close', async () => {
  for (const code of ['LINUX_THERMAL_SOURCE_CHANGED','BODY_CLOCK']) {
    const f = real({ readZone:() => {
      if (code === 'BODY_CLOCK') f.time(-1);
      return { identity:'3:17', type:code === 'BODY_CLOCK' ? 'synthetic-soc' : 'changed-type', temperature:'42000', typeAfter:'synthetic-soc' };
    } });
    const result = await runLinuxThermalBodySample(['--config', file()], f.dependencies);
    fault(result, 3, 'THERMAL_CLI_SAMPLE_FAILED', code); assert.equal(f.counts().closed, 1);
  }
});

test('CLI argument refusal never constructs a collector', async () => {
  const f = real(), absolute = file();
  for (const args of [[], ['--help'], ['--config'], ['--config', absolute, '--loop'], ['--sensorPath', absolute]])
    fault(await runLinuxThermalBodySample(args, f.dependencies), 2, 'THERMAL_CLI_USAGE');
  fault(await runLinuxThermalBodySample(['--config', 'relative.json'], f.dependencies), 2, 'THERMAL_CLI_CONFIG_PATH');
  assert.equal(f.counts().constructed, 0);
});

test('unsupported platform/architecture refuses before config read or collector construction', async () => {
  const f = real();
  for (const host of [{ platform:'win32', arch:'arm64' }, { platform:'linux', arch:'x64' }] as const)
    fault(await runLinuxThermalBodySample(['--config', join(directory, 'does-not-exist.json')], { ...f.dependencies, ...host }),
      2, 'THERMAL_CLI_UNSUPPORTED_PLATFORM');
  assert.equal(f.counts().constructed, 0);
});

test('bounded file reader refuses missing/directory/oversize input without leaking paths or config', async () => {
  const f = real();
  for (const path of [join(directory, PRIVATE), directory])
    fault(await runLinuxThermalBodySample(['--config', path], f.dependencies), 2, 'THERMAL_CLI_CONFIG_READ');
  const oversized = file(PRIVATE + 'x'.repeat(LINUX_THERMAL_SAMPLE_LIMITS.configBytes), true);
  fault(await runLinuxThermalBodySample(['--config', oversized], f.dependencies), 2, 'THERMAL_CLI_CONFIG_SIZE');
  const multibyte = file('界'.repeat(1400), true);
  fault(await runLinuxThermalBodySample(['--config', multibyte], f.dependencies), 2, 'THERMAL_CLI_CONFIG_SIZE');
  assert.equal(f.counts().constructed, 0);
});

test('malformed JSON and UTF-8 are rejected before construction', async () => {
  const f = real();
  for (const raw of ['{', PRIVATE, '{} trailing', Buffer.from([0xff, 0xfe])])
    fault(await runLinuxThermalBodySample(['--config', file(raw, true)], f.dependencies), 2, 'THERMAL_CLI_CONFIG_JSON');
  assert.equal(f.counts().constructed, 0);
});

test('a configuration exactly at the byte bound is read completely and accepted', async () => {
  const text = JSON.stringify(config()), f = real();
  const path = file(text + ' '.repeat(LINUX_THERMAL_SAMPLE_LIMITS.configBytes - Buffer.byteLength(text)), true);
  const result = await runLinuxThermalBodySample(['--config', path], f.dependencies);
  assert.equal(result.exitCode, 0); assert.equal(snapshot(result).channels[0]!.raw, 0);
  assert.equal(f.counts().constructed, 1); assert.equal(f.counts().closed, 1);
});

test('closed config/channel shapes and primitive types cannot select production test seams', async () => {
  const c = config(), f = real();
  for (const value of [null, [], {}, { ...c, sourceId:undefined }, { ...c, zoneIndex:'7' },
    { ...c, mockEnv:true }, { ...c, sensorPath:PRIVATE }, { ...c, platform:'linux' },
    { ...c, channel:{ ...c.channel, extra:PRIVATE } }, { ...c, channel:{ ...c.channel, unit:'C' } }])
    fault(await runLinuxThermalBodySample(['--config', file(value)], f.dependencies), 2, 'THERMAL_CLI_CONFIG_SHAPE');
  assert.equal(f.counts().constructed, 0);
});

test('core rejects invalid field bounds and boot identity with fixed causes', async () => {
  for (const [value, cause] of [[{ ...config(), zoneIndex:-1 }, 'LINUX_THERMAL_CONFIG'],
    [{ ...config(), deviceId:'' }, 'BODY_INVALID_INPUT'],
    [{ ...config(), channel:{ ...config().channel, low:100 } }, 'BODY_INVALID_INPUT']] as const) {
    const f = real(); fault(await runLinuxThermalBodySample(['--config', file(value)], f.dependencies),
      2, 'THERMAL_CLI_COLLECTOR_REJECTED', cause);
    assert.equal(f.counts().sampled, 0);
  }
  const f = real({ readBootId:() => { throw Error(PRIVATE); } });
  fault(await runLinuxThermalBodySample(['--config', file()], f.dependencies), 2, 'THERMAL_CLI_COLLECTOR_REJECTED', 'LINUX_THERMAL_BOOT_ID');
  const unsupported = real({ platform:'win32' });
  fault(await runLinuxThermalBodySample(['--config', file()], unsupported.dependencies), 2, 'THERMAL_CLI_COLLECTOR_REJECTED', 'LINUX_THERMAL_UNSUPPORTED_HOST');
});

test('JSON config preserves the B0 finite-number domain including fractions and large calibration bounds', async () => {
  const c = config();
  for (const channel of [{ ...c.channel, low:-0.5, high:99.5, fastTauMs:1.5, slowTauMs:10.25, maxAgeMs:100.5 },
    { ...c.channel, low:-1e20, high:1e20 }]) {
    const f = real(), result = await runLinuxThermalBodySample(['--config', file({ ...c, channel })], f.dependencies);
    assert.equal(result.exitCode, 0); assert.deepEqual(snapshot(result).channels[0]!.channel, channel);
  }
  const f = real(), negativeZero = JSON.stringify(c).replace('"zoneIndex":7', '"zoneIndex":-0').replace('"low":0', '"low":-0');
  const result = await runLinuxThermalBodySample(['--config', file(negativeZero, true)], f.dependencies);
  assert.equal(result.exitCode, 0); assert.equal(snapshot(result).channels[0]!.channel.low, 0);
});

test('unknown constructor/sample/close exceptions and plausible private error codes never escape', async () => {
  for (const error of [Error(PRIVATE), new CoreError(PRIVATE), new CoreError('X'.repeat(2000))]) {
    fault(await runLinuxThermalBodySample(['--config', file()], { ...target, createCollector:() => { throw error; } }),
      2, 'THERMAL_CLI_COLLECTOR_REJECTED');
    let closed = 0;
    const bad:LinuxThermalBodyCollector = { sample:() => { throw error; }, close:() => { closed++; },
      advance:() => assert.fail('no advance'), snapshot:() => assert.fail('no snapshot') };
    fault(await runLinuxThermalBodySample(['--config', file()], { ...target, createCollector:() => bad }),
      3, 'THERMAL_CLI_SAMPLE_FAILED'); assert.equal(closed, 1);
    const f = real(), create = f.dependencies.createCollector!;
    fault(await runLinuxThermalBodySample(['--config', file()], { ...target, createCollector:c => {
      const core = create(c); return { ...core, close:() => { core.close(); throw error; } };
    } }), 3, 'THERMAL_CLI_CLOSE_FAILED');
    assert.equal(f.counts().sampled, 1); assert.equal(f.counts().closed, 1);
  }
});

test('invalid and oversized collector output fails without printing a partial snapshot', async () => {
  const cases:readonly [string, (s:BodySnapshot) => unknown][] = [
    ['THERMAL_CLI_SNAPSHOT_CONTRACT', s => ({ ...s, semantics:'current' })],
    ['THERMAL_CLI_SNAPSHOT_CONTRACT', s => ({ ...s, channels:[] })],
    ['THERMAL_CLI_SNAPSHOT_CONTRACT', s => ({ ...s, channels:[{ ...s.channels[0]!, raw:NaN }] })],
    ['THERMAL_CLI_OUTPUT_LIMIT', s => ({ ...s, ownerEpoch:PRIVATE.repeat(1000) })],
  ];
  for (const [code, mutate] of cases) {
    const f = real(), create = f.dependencies.createCollector!;
    const result = await runLinuxThermalBodySample(['--config', file()], { ...target, createCollector:c => {
      const core = create(c); return { ...core, sample:() => mutate(core.sample()) as BodySnapshot };
    } });
    fault(result, 3, code);
    assert.equal(f.counts().sampled, 1); assert.equal(f.counts().closed, 1);
  }
});

test('maximal escaped valid B0 labels fit the complete JSON-line output bound', async () => {
  const label = '\u0001'.repeat(128), c = config();
  const f = real(), result = await runLinuxThermalBodySample(['--config', file({ ...c, deviceId:label, sourceId:label,
    channel:{ ...c.channel, id:label, calibrationVersion:label } })], f.dependencies);
  assert.equal(result.exitCode, 0); const s = snapshot(result);
  assert.equal(s.deviceId, label); assert.equal(s.channels[0]!.channel.calibrationVersion, label);
  assert.ok(!result.stdout.includes(directory));
});

test('real production process returns fixed usage/path errors and offers no fake-host flag', () => {
  const script = fileURLToPath(new URL('../scripts/linux-thermal-body-sample.ts', import.meta.url));
  for (const [args, code] of [[[], 'THERMAL_CLI_USAGE'], [['--config', 'relative.json'], 'THERMAL_CLI_CONFIG_PATH'],
    [['--config', 'relative.json', '--mockEnv'], 'THERMAL_CLI_USAGE']] as const) {
    const result = spawnSync(process.execPath, [script, ...args], { encoding:'utf8', timeout:10_000, maxBuffer:16_384,
      env:{ ...process.env, THERMAL_MOCK_ENV:'true', THERMAL_PLATFORM:'linux', THERMAL_ARCH:'arm64' } });
    assert.equal(result.error, undefined); assert.equal(result.signal, null); assert.equal(result.status, 2);
    assert.equal(result.stdout, ''); assert.deepEqual(JSON.parse(result.stderr), { status:'REJECTED', code, cause:null });
    assert.ok(!result.stderr.includes(script)); assert.ok(!result.stderr.includes('Error:'));
  }
});
