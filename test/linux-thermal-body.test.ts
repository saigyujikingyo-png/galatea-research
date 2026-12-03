import assert from 'node:assert/strict';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createLinuxThermalBodyCollector } from '../src/linux-thermal-body.ts';
import type { LinuxThermalBodyConfig } from '../src/linux-thermal-body.ts';
import type { BodySnapshot } from '../src/body-state.ts';

const BOOT = '11111111-2222-3333-4444-555555555555';
const OTHER_BOOT = 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee';
const config = ():LinuxThermalBodyConfig => ({ deviceId:'synthetic-spark', sourceId:'synthetic-zone-source', zoneIndex:7,
  expectedType:'synthetic-soc', channel:{ id:'soc-temperature', unit:'degC', calibrationVersion:'synthetic-v1',
    low:0, high:100, fastTauMs:10, slowTauMs:100, maxAgeMs:100 } });
type Dependencies = NonNullable<Parameters<typeof createLinuxThermalBodyCollector>[1]>;
type Zone = ReturnType<NonNullable<Dependencies['readZone']>>;
const zone = ():Zone => ({ identity:'3:17', type:'synthetic-soc\n', temperature:'42000\n', typeAfter:'synthetic-soc\n' });
const valid = (snapshot:BodySnapshot) => {
  const s = snapshot.channels[0]!;
  assert.equal(s.validity, 'VALID_AT_AS_OF');
  if (s.validity !== 'VALID_AT_AS_OF') throw Error('expected valid fixture');
  return s;
};
const unknown = (snapshot:BodySnapshot, reason:string) => {
  const s = snapshot.channels[0]!;
  assert.equal(s.validity, 'UNKNOWN'); assert.equal(s.reason, reason);
  assert.equal(s.raw, null); assert.equal(s.fast, null); assert.equal(s.slow, null); assert.equal(s.normalized, null);
  return s;
};
const error = (code:string) => Object.assign(Error('private synthetic error contents must not escape'), { code });
function fixture(c = config()) {
  let now = 0, boot = BOOT, sample:Zone = zone();
  let clockCalls = 0, bootCalls = 0, zoneCalls = 0;
  let onClock:(() => number) | undefined, onBoot:(() => string) | undefined, onZone:(() => Zone) | undefined;
  const collector = createLinuxThermalBodyCollector(c, {
    platform:'linux', arch:'arm64', clock:() => { clockCalls++; return onClock ? onClock() : now; },
    readBootId:() => { bootCalls++; return onBoot ? onBoot() : `${boot}\n`; },
    readZone:() => { zoneCalls++; return onZone ? onZone() : sample; },
  });
  return { collector, time:(n:number) => { now = n; }, boot:(b:string) => { boot = b; }, zone:(z:Zone) => { sample = z; },
    onClock:(f:(() => number) | undefined) => { onClock = f; }, onBoot:(f:(() => string) | undefined) => { onBoot = f; },
    onZone:(f:(() => Zone) | undefined) => { onZone = f; }, counts:() => ({ clockCalls, bootCalls, zoneCalls }) };
}

test('one selected zone reaches the existing B0 owner with real units, read-start time and explicit source', () => {
  const f = fixture();
  assert.equal(f.collector.snapshot().source!.bootId, BOOT);
  assert.match(f.collector.snapshot().clockDomain, /^linux-thermal:/u);
  unknown(f.collector.snapshot(), 'no-sample');
  f.time(10); f.onZone(() => { f.time(12); return { ...zone(), temperature:'0\n' }; });
  const first = f.collector.sample(), s = valid(first);
  assert.equal(s.raw, 0); assert.equal(s.fast, 0); assert.equal(s.observedAtMs, 10);
  assert.equal(s.receivedAtMs, 12); assert.equal(s.expiresAtMs, 110); assert.equal(first.sequence, 1);
  assert.equal(first.semantics, 'AS_OF_ONLY_NOT_CURRENT_PERMISSION');
  assert.equal(first.source!.sourceId, 'synthetic-zone-source');
  f.time(20); f.onZone(() => { f.time(22); return { ...zone(), temperature:'123456\n' }; });
  const second = valid(f.collector.sample());
  assert.equal(second.raw, 123.456); assert.equal(second.channel.unit, 'degC'); assert.equal(second.outOfRange, true);
  assert.equal(second.normalized!.raw, 1);
  assert.ok(Math.abs(second.fast - 123.456 * -Math.expm1(-2 / 10)) < 1e-12);
  assert.equal(first.channels[0]!.raw, 0, 'old immutable snapshots remain historical');
  assert.deepEqual(f.counts(), { clockCalls:6, bootCalls:5, zoneCalls:2 });
  f.collector.close();
});

test('snapshots perform no I/O or time renewal; advance expires; equal sample times refuse before I/O', () => {
  const f = fixture(); f.time(10); const first = f.collector.sample(), counts = f.counts();
  f.time(500);
  for (let i = 0; i < 20; i++) assert.deepEqual(f.collector.snapshot(), first);
  assert.deepEqual(f.counts(), counts);
  f.time(10); assert.throws(() => f.collector.sample(), { code:'LINUX_THERMAL_SAMPLE_ORDER' });
  assert.equal(f.counts().zoneCalls, counts.zoneCalls); assert.equal(f.counts().bootCalls, counts.bootCalls);
  assert.deepEqual(f.collector.snapshot(), first);
  f.time(110); f.collector.advance(); unknown(f.collector.snapshot(), 'expired');
  f.time(120); f.collector.advance();
  const next = valid(f.collector.sample());
  assert.equal(next.observedAtMs, 120); assert.equal(next.raw, 42); assert.equal(next.fast, 42);
  f.collector.close();
});

test('a slow read consumes its sequence but cannot renew freshness at completion', () => {
  const f = fixture(); f.time(10);
  f.onZone(() => { f.time(110); return zone(); });
  const snapshot = f.collector.sample(), s = unknown(snapshot, 'expired');
  assert.equal(s.observedAtMs, 10); assert.equal(s.receivedAtMs, 110); assert.equal(s.expiresAtMs, 110);
  assert.equal(snapshot.sequence, 1);
  f.time(120); f.onZone(undefined); assert.equal(valid(f.collector.sample()).fast, 42);
  f.collector.close();
});

test('valid then missing, denied or failed reads publishes UNKNOWN and recovery keeps the original binding', () => {
  for (const [code, reason] of [['ENOENT','missing'], ['ENODEV','missing'], ['EACCES','permission-denied'], ['EPERM','permission-denied'], ['EIO','sensor-error']]) {
    const f = fixture(); f.time(1); const before = f.collector.sample();
    f.time(2); f.onZone(() => { throw error(code!); });
    const failed = f.collector.sample(); unknown(failed, reason!);
    assert.equal(failed.sequence, 2); assert.equal(failed.source!.epoch, before.source!.epoch);
    assert.ok(!JSON.stringify(failed).includes('private synthetic'));
    f.time(3); f.onZone(undefined); f.zone({ ...zone(), temperature:'-1250\n' });
    const recovered = f.collector.sample(); assert.equal(valid(recovered).raw, -1.25); assert.equal(valid(recovered).fast, -1.25);
    assert.equal(recovered.source!.epoch, before.source!.epoch); f.collector.close();
  }
});

test('bad scalar/zone data and unreadable boot never preserve an earlier valid numerical reading', () => {
  const malformed = ['', '\n', '01\n', '-01', '+1', '1.5', '1e3', 'NaN', 'Infinity', '1\n\n', '\u0000', '9'.repeat(65), '9007199254740992'];
  for (const temperature of malformed) {
    const f = fixture(); f.time(1); f.collector.sample(); f.time(2); f.zone({ ...zone(), temperature });
    unknown(f.collector.sample(), 'sensor-error'); f.collector.close();
  }
  const f = fixture(); f.time(1); f.collector.sample(); f.time(2);
  let getterCalls = 0;
  f.onZone(() => Object.defineProperty({ ...zone() }, 'temperature', { get() { getterCalls++; return '42000'; }, enumerable:true }) as Zone);
  unknown(f.collector.sample(), 'sensor-error'); assert.equal(getterCalls, 0);
  f.time(3); f.onZone(() => new Proxy(zone(), { ownKeys() { throw Error('must not inspect proxy'); } }));
  unknown(f.collector.sample(), 'sensor-error');
  f.time(4); f.onZone(undefined); f.onBoot(() => { throw error('EACCES'); });
  unknown(f.collector.sample(), 'permission-denied');
  f.time(5); f.onBoot(() => 'malformed-boot'); unknown(f.collector.sample(), 'sensor-error');
  f.time(6); f.onBoot(undefined); f.zone({ ...zone(), type:'bad\u0000type' }); unknown(f.collector.sample(), 'sensor-error');
  f.time(7); f.zone({ ...zone(), identity:'unbounded-or-not-an-inode' }); unknown(f.collector.sample(), 'sensor-error');
  f.collector.close();
});

test('observed boot, type or same-type directory replacement permanently invalidates the source', () => {
  for (const change of ['boot-before','boot-during','type-before','type-after','same-type-new-inode']) {
    const f = fixture(); f.time(1); const before = f.collector.sample(); f.time(2);
    if (change === 'boot-before') f.boot(OTHER_BOOT);
    else if (change === 'boot-during') f.onZone(() => { f.boot(OTHER_BOOT); return zone(); });
    else if (change === 'type-before') f.zone({ ...zone(), type:'different-zone\n' });
    else if (change === 'type-after') f.zone({ ...zone(), typeAfter:'different-zone\n' });
    else f.zone({ ...zone(), identity:'3:18' });
    assert.throws(() => f.collector.sample(), { code:'LINUX_THERMAL_SOURCE_CHANGED' }, change);
    assert.equal(f.collector.snapshot().status, 'CLOSED'); unknown(f.collector.snapshot(), 'closed');
    assert.equal(f.collector.snapshot().source, null);
    f.boot(BOOT); f.zone(zone()); f.onZone(undefined); f.time(3);
    const counts = f.counts(); assert.throws(() => f.collector.sample(), { code:'LINUX_THERMAL_UNAVAILABLE' });
    assert.throws(() => f.collector.advance(), { code:'LINUX_THERMAL_UNAVAILABLE' });
    assert.deepEqual(f.counts(), counts); assert.equal(valid(before).raw, 42);
    f.collector.close(); f.collector.close();
  }
});

test('a missing first zone can be observed later; a previously observed identity is not forgotten after missing', () => {
  const f = fixture(); f.time(1); f.onZone(() => { throw error('ENOENT'); }); unknown(f.collector.sample(), 'missing');
  f.time(2); f.onZone(undefined); valid(f.collector.sample());
  f.time(3); f.onZone(() => { throw error('ENOENT'); }); unknown(f.collector.sample(), 'missing');
  f.time(4); f.onZone(undefined); f.zone({ ...zone(), identity:'3:99' });
  assert.throws(() => f.collector.sample(), { code:'LINUX_THERMAL_SOURCE_CHANGED' });
  unknown(f.collector.snapshot(), 'closed');
});

test('clock failure is permanent before or after I/O and through advance, even if the host clock recovers', () => {
  for (const point of ['before','during','advance','throw']) {
    const f = fixture(); f.time(10); f.collector.sample();
    if (point === 'before') f.time(9);
    else if (point === 'during') { f.time(20); f.onZone(() => { f.time(19); return zone(); }); }
    else if (point === 'advance') f.time(NaN);
    else f.onClock(() => { throw Error('private clock detail'); });
    assert.throws(() => point === 'advance' ? f.collector.advance() : f.collector.sample(), { code:'BODY_CLOCK' });
    assert.equal(f.collector.snapshot().status, 'CLOCK_FAULT'); unknown(f.collector.snapshot(), 'clock-fault');
    f.time(30); f.onClock(undefined); f.onZone(undefined);
    assert.throws(() => f.collector.sample(), { code:'LINUX_THERMAL_UNAVAILABLE' }); f.collector.close();
  }
});

test('failure to legally publish a just-read UNKNOWN terminates instead of leaving the old valid value', () => {
  const c = config(); (c.channel as { maxAgeMs:number }).maxAgeMs = 1;
  const f = fixture(c); f.time(1); valid(f.collector.sample());
  f.time(Number.MAX_SAFE_INTEGER); f.onZone(() => { throw error('ENOENT'); });
  assert.throws(() => f.collector.sample(), { code:'BODY_TIME_RANGE' });
  unknown(f.collector.snapshot(), 'closed');
  assert.throws(() => f.collector.sample(), { code:'LINUX_THERMAL_UNAVAILABLE' });
});

test('caught reentry and close from readers or B0 clock callbacks cannot publish a value or reopen', () => {
  for (const method of ['sample','advance','snapshot'] as const) {
    const f = fixture(); f.time(1); f.collector.sample(); f.time(2);
    f.onZone(() => { assert.throws(() => f.collector[method](), { code:'LINUX_THERMAL_REENTRY' }); return zone(); });
    assert.throws(() => f.collector.sample(), { code:'LINUX_THERMAL_UNAVAILABLE' });
    unknown(f.collector.snapshot(), 'closed');
  }
  const f = fixture(); f.time(1);
  f.onZone(() => { f.collector.close(); return zone(); });
  assert.throws(() => f.collector.sample(), { code:'LINUX_THERMAL_UNAVAILABLE' }); unknown(f.collector.snapshot(), 'closed');
  const g = fixture(); g.time(1); g.collector.sample();
  let calls = 0;
  g.onClock(() => { calls++; if (calls === 2) g.collector.close(); return 2; });
  assert.throws(() => g.collector.sample(), { code:'LINUX_THERMAL_UNAVAILABLE' });
  unknown(g.collector.snapshot(), 'closed'); g.collector.close();
});

test('closed configuration is snapshotted and invalid accessors/proxies are not invoked', () => {
  const c = config(), f = fixture(c);
  (c as { expectedType:string }).expectedType = 'changed'; (c as { sourceId:string }).sourceId = 'changed';
  (c.channel as { maxAgeMs:number }).maxAgeMs = 1;
  f.time(10); assert.equal(valid(f.collector.sample()).expiresAtMs, 110);
  assert.equal(f.collector.snapshot().source!.sourceId, 'synthetic-zone-source');
  assert.ok(Object.isFrozen(f.collector)); assert.ok(Object.isFrozen(f.collector.snapshot().channels[0]!.channel));
  f.collector.close();
  let calls = 0;
  const deps:Dependencies = { platform:'linux', arch:'arm64', clock:() => { calls++; return 0; }, readBootId:() => { calls++; return BOOT; }, readZone:zone };
  const badConfigs:unknown[] = [
    { ...config(), zoneIndex:-1 }, { ...config(), zoneIndex:0.5 }, { ...config(), zoneIndex:2_147_483_648 },
    { ...config(), expectedType:'' }, { ...config(), expectedType:'type\n' }, { ...config(), unexpected:true },
    { ...config(), channel:{ ...config().channel, unit:'millidegC' } },
    Object.defineProperty(config(), 'zoneIndex', { get() { calls++; return 7; }, enumerable:true }),
    new Proxy(config(), { ownKeys() { calls++; return []; } }),
  ];
  for (const bad of badConfigs) assert.throws(() => createLinuxThermalBodyCollector(bad as LinuxThermalBodyConfig, deps), { code:'LINUX_THERMAL_CONFIG' });
  assert.equal(calls, 0);
  assert.throws(() => createLinuxThermalBodyCollector({ ...config(), channel:{ ...config().channel, low:100, high:0 } }, deps), { code:'BODY_INVALID_INPUT' });
  assert.throws(() => createLinuxThermalBodyCollector(config(), { ...deps, readBootId:() => 'bad-boot' }), { code:'LINUX_THERMAL_BOOT_ID' });
  assert.throws(() => createLinuxThermalBodyCollector(config(), { ...deps, readBootId:() => { throw error('EACCES'); } }), { code:'LINUX_THERMAL_BOOT_ID' });
});

test('production accepts only Linux ARM64; every unsupported host refuses before reading or calling the clock', () => {
  let reads = 0;
  for (const [platform, arch] of [['win32','x64'], ['darwin','arm64'], ['linux','x64']] as const) {
    assert.throws(() => createLinuxThermalBodyCollector(config(), { platform:platform as NodeJS.Platform, arch,
      clock:() => { reads++; return 0; }, readBootId:() => { reads++; return BOOT; }, readZone:() => { reads++; return zone(); } }),
    { code:'LINUX_THERMAL_UNSUPPORTED_HOST' });
  }
  assert.equal(reads, 0);
  if (process.platform !== 'linux' || process.arch !== 'arm64')
    assert.throws(() => createLinuxThermalBodyCollector(config()), { code:'LINUX_THERMAL_UNSUPPORTED_HOST' });
});

// Exercise the production fixed-path, stat-before/after and bounded descriptor
// reader on synthetic bytes only. No /proc, sysfs or hardware is accessed.
function nativeReaderFixture(t:TestContext, run:(state:{
  files:Map<string, Buffer>; descriptors:Map<number, { path:string; offset:number }>; paths:string[];
  setInode:(n:bigint) => void; replaceOnNextAfterStat:() => void; failRead:(code:string | undefined) => void;
  maximumRead:() => number;
}) => void):void {
  const base = '/sys/class/thermal/thermal_zone7', boot = '/proc/sys/kernel/random/boot_id';
  const files = new Map([[boot, Buffer.from(`${BOOT}\n`)], [`${base}/type`, Buffer.from('synthetic-soc\n')], [`${base}/temp`, Buffer.from('42500\n')]]);
  const descriptors = new Map<number, { path:string; offset:number }>(), paths:string[] = [];
  let serial = 100, inode = 17n, statCalls = 0, replaceAfter = false, readError:string | undefined, maximumRead = 0;
  const open = t.mock.method(fs, 'openSync', ((path:fs.PathLike, flags:fs.OpenMode) => {
    assert.equal(flags, 'r'); const key = String(path); paths.push(key);
    if (!files.has(key)) throw error('ENOENT');
    const fd = ++serial; descriptors.set(fd, { path:key, offset:0 }); return fd;
  }) as typeof fs.openSync);
  const read = t.mock.method(fs, 'readSync', ((fd:number, buffer:NodeJS.ArrayBufferView, offset:number, length:number, position:number | null) => {
    assert.equal(position, null); maximumRead = Math.max(maximumRead, length);
    const selected = descriptors.get(fd)!; assert.ok(selected);
    if (readError && selected.path.endsWith('/temp')) throw error(readError);
    const bytes = files.get(selected.path)!, count = Math.min(length, 3, bytes.length - selected.offset);
    bytes.copy(Buffer.from(buffer.buffer, buffer.byteOffset, buffer.byteLength), offset, selected.offset, selected.offset + count);
    selected.offset += count; return count;
  }) as typeof fs.readSync);
  const close = t.mock.method(fs, 'closeSync', (fd:number) => { assert.ok(descriptors.delete(fd)); });
  const stat = t.mock.method(fs, 'statSync', ((path:fs.PathLike, options:unknown) => {
    assert.equal(String(path), base); assert.deepEqual(options, { bigint:true }); statCalls++;
    if (replaceAfter && statCalls % 2 === 0) { inode++; replaceAfter = false; }
    return { dev:3n, ino:inode, isDirectory:() => true } as fs.BigIntStats;
  }) as typeof fs.statSync);
  syncBuiltinESMExports();
  try { run({ files, descriptors, paths, setInode:n => { inode = n; }, replaceOnNextAfterStat:() => { replaceAfter = true; },
    failRead:code => { readError = code; }, maximumRead:() => maximumRead }); }
  finally { open.mock.restore(); read.mock.restore(); close.mock.restore(); stat.mock.restore(); syncBuiltinESMExports(); }
}

test('production reader uses only fixed selected paths, bounded reads and always closes scalar descriptors', t => {
  nativeReaderFixture(t, state => {
    let now = 0;
    const collector = createLinuxThermalBodyCollector(config(), { platform:'linux', arch:'arm64', clock:() => now });
    now = 1; assert.equal(valid(collector.sample()).raw, 42.5); assert.equal(state.descriptors.size, 0);
    const temp = '/sys/class/thermal/thermal_zone7/temp';
    now = 2; state.files.set(temp, Buffer.alloc(65, 0x31)); unknown(collector.sample(), 'sensor-error');
    assert.equal(state.descriptors.size, 0); assert.ok(state.maximumRead() <= 130);
    now = 3; state.files.set(temp, Buffer.from([0xff])); unknown(collector.sample(), 'sensor-error');
    assert.equal(state.descriptors.size, 0);
    now = 4; state.failRead('EACCES'); unknown(collector.sample(), 'permission-denied');
    assert.equal(state.descriptors.size, 0);
    state.failRead(undefined); state.files.set(temp, Buffer.from('0\n')); now = 5;
    assert.equal(valid(collector.sample()).raw, 0); assert.equal(state.descriptors.size, 0);
    assert.deepEqual(new Set(state.paths), new Set(['/proc/sys/kernel/random/boot_id', '/sys/class/thermal/thermal_zone7/type', temp]));
    collector.close(); assert.equal(state.descriptors.size, 0);
  });
});

test('production reader rejects replacement during a same-type read and retains a previously observed directory identity', t => {
  for (const during of [true, false]) nativeReaderFixture(t, state => {
    let now = 0;
    const collector = createLinuxThermalBodyCollector(config(), { platform:'linux', arch:'arm64', clock:() => now });
    now = 1; valid(collector.sample()); now = 2;
    if (during) state.replaceOnNextAfterStat(); else state.setInode(99n);
    assert.throws(() => collector.sample(), { code:'LINUX_THERMAL_SOURCE_CHANGED' });
    unknown(collector.snapshot(), 'closed'); assert.equal(state.descriptors.size, 0);
    state.setInode(17n); now = 3;
    assert.throws(() => collector.sample(), { code:'LINUX_THERMAL_UNAVAILABLE' });
  });
});

test('regression: first partial native read keeps the observed directory identity across a later same-type replacement', t => {
  for (const nextReadStillFails of [false, true]) nativeReaderFixture(t, state => {
    let now = 0;
    const collector = createLinuxThermalBodyCollector(config(), { platform:'linux', arch:'arm64', clock:() => now });
    const sourceEpoch = collector.snapshot().source!.epoch;
    state.failRead('EACCES'); now = 1;
    const first = collector.sample(); unknown(first, 'permission-denied');
    assert.equal(first.sequence, 1); assert.equal(first.source!.epoch, sourceEpoch); assert.equal(state.descriptors.size, 0);
    // stat and the first type read succeeded before temperature failed. The
    // observed inode must already be bound, even without one successful frame.
    state.setInode(18n); state.failRead(nextReadStillFails ? 'EACCES' : undefined); now = 2;
    const pathsBefore = state.paths.length;
    assert.throws(() => collector.sample(), { code:'LINUX_THERMAL_SOURCE_CHANGED' });
    unknown(collector.snapshot(), 'closed'); assert.equal(collector.snapshot().source, null);
    assert.deepEqual(state.paths.slice(pathsBefore), ['/proc/sys/kernel/random/boot_id'], 'replacement is refused before another type/temp read');
    assert.equal(state.descriptors.size, 0);
    state.setInode(17n); state.failRead(undefined); now = 3;
    assert.throws(() => collector.sample(), { code:'LINUX_THERMAL_UNAVAILABLE' });
  });
  nativeReaderFixture(t, state => {
    let now = 0;
    const collector = createLinuxThermalBodyCollector(config(), { platform:'linux', arch:'arm64', clock:() => now });
    state.failRead('EACCES'); now = 1;
    const first = collector.sample(); unknown(first, 'permission-denied');
    state.failRead(undefined); now = 2;
    const recovered = collector.sample(); assert.equal(valid(recovered).raw, 42.5);
    assert.equal(recovered.source!.epoch, first.source!.epoch); assert.equal(recovered.sequence, 2);
    assert.equal(state.descriptors.size, 0); collector.close();
  });
});

test('regression: a native type change is terminal before an inaccessible temperature can hide it', t => {
  nativeReaderFixture(t, state => {
    let now = 0;
    const collector = createLinuxThermalBodyCollector(config(), { platform:'linux', arch:'arm64', clock:() => now });
    state.files.set('/sys/class/thermal/thermal_zone7/type', Buffer.from('different-zone\n'));
    state.failRead('EACCES'); now = 1;
    assert.throws(() => collector.sample(), { code:'LINUX_THERMAL_SOURCE_CHANGED' });
    unknown(collector.snapshot(), 'closed'); assert.equal(state.descriptors.size, 0);
    assert.ok(!state.paths.includes('/sys/class/thermal/thermal_zone7/temp'));
  });
});
