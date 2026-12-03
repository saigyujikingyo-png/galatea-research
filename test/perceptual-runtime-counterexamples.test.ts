import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, SayCommand } from '../src/edge-percept-contract.ts';
import { captureToolRecordRef } from '../src/memory-trace.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, captureNativePerceptualLink, readNativePerceptualSpeech, readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';

function fixture(t: TestContext, useSystemWall = false) {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-runtime-'));
  const wall = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000);
  const sent: EffectorCommand[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'synthetic-runtime',
    body: { body_id: 'synthetic-body', label: 'body' }, monotonic: mono.sample,
    ...(useSystemWall ? {} : { clock: wall.sample }), send: command => { sent.push(command); return 'handed_over'; } };
  const owner = createPerceptualCycle(options); t.after(() => owner.close());
  let seq = 0;
  const connect = (target: PerceptualCycle = owner) => {
    const probe = target.probe();
    return target.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'synthetic-body',
      session: 'synthetic-session', seq: ++seq, nonce: probe.nonce, clocks: { 'synthetic-clock': 100 } });
  };
  return { owner, options, wall, mono, sent, connect, next: () => ++seq };
}

test('a captured decision remains valid after its partial ASR display expires', t => {
  const f = fixture(t); assert.equal(f.connect().outcome, 'ADMITTED');
  const result = f.owner.receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: 'synthetic-body',
    session: 'synthetic-session', seq: f.next(), artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 99, t_end: 100, clock: 'synthetic-clock', clock_unc: 0, valid_until: null, stage: 'partial', segment: 1,
    content: '我想问一个问题', confidence: 0.8, alternatives: [], lang: 'zh', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: 0.9 }, retain: 'text', self_output: false, raw_ref: null });
  assert.equal(result.outcome, 'ADMITTED');
  const captured = f.owner.port.capture(); assert(JSON.parse(captured.text).now.hearing);
  f.wall.advanceTo(1009); f.mono.advanceTo(1009);
  assert.equal(JSON.parse(f.owner.port.capture().text).now.hearing, undefined);
  // The Host retains its separate original opportunity deadline and source/route checks.
  assert.equal(captured.current(), true); assert.equal(captured.timeCurrent(), true);
});

test('a wall clock correction does not invalidate monotonic perception or close the instance', () => {
  // systemWall captures Date.now at module evaluation. Install this synthetic clock BEFORE
  // importing the native module in a real child; replacing Date.now afterwards tests nothing.
  const script = `
    import { mkdtempSync } from 'node:fs';
    import { tmpdir } from 'node:os';
    import { join } from 'node:path';
    let wallMs = 1_000_000; Date.now = () => wallMs;
    const { createManualLiveChoiceClock } = await import(${JSON.stringify(new URL('../src/passive-time.ts', import.meta.url).href)});
    const { createPerceptualCycle } = await import(${JSON.stringify(new URL('../src/perceptual-cycle.ts', import.meta.url).href)});
    const { EDGE_IFACE } = await import(${JSON.stringify(new URL('../src/edge-percept-contract.ts', import.meta.url).href)});
    const mono = createManualLiveChoiceClock(1000);
    const owner = createPerceptualCycle({ instanceDirectory: mkdtempSync(join(tmpdir(), 'perceptual-clock-child-')),
      journalId: 'synthetic-clock', body: { body_id: 'synthetic-body', label: 'body' }, monotonic: mono.sample, send: () => 'handed_over' });
    let seq = 0;
    function connect() {
      try { const probe = owner.probe(); return owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'synthetic-body',
        session: 'synthetic-session', seq: ++seq, nonce: probe.nonce, clocks: { 'synthetic-clock': 100 + seq - 1 } }).outcome; }
      catch (error) { return error.code ?? error.message; }
    }
    try { const initial = connect(), captured = owner.port.capture(); mono.advanceTo(1001); wallMs = 999_000;
      console.log(JSON.stringify({ initial, current: captured.current(), timeCurrent: captured.timeCurrent(), next: connect() })); }
    finally { owner.close(); }
  `;
  const result = JSON.parse(execFileSync(process.execPath, ['--input-type=module', '-e', script],
    { encoding: 'utf8', timeout: 15000, maxBuffer: 1024 * 1024 }));
  assert.deepEqual(result, { initial: 'ADMITTED', current: true, timeCurrent: true, next: 'ADMITTED' });
});

test('a forward wall adjustment does not consume the monotonic command timeout', t => {
  const f = fixture(t); assert.equal(f.connect().outcome, 'ADMITTED');
  const first = f.owner.port.commit({ requestId: 'monotonic-output', snapshot: f.owner.port.capture(),
    action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'still in progress' } }, validateBeforeSend: () => true });
  assert.equal(first.commands[0]!.state, 'HANDED_OVER');
  f.wall.advanceTo(2000); f.mono.advanceTo(1001);
  assert.deepEqual(JSON.parse(f.owner.port.capture().text).now.ongoing,
    [{ saying: 'still in progress', status: 'in progress' }]);
  f.mono.advanceTo(1121);
  // Monotonic time still expires the command; no terminal outcome or resend is invented.
  assert.notEqual(JSON.parse(f.owner.port.capture().text).now.ongoing?.[0]?.status, 'in progress');
});

test('routine heartbeat traffic crosses the old cumulative record ceiling and reopens', { timeout: 120000 }, t => {
  const f = fixture(t); assert.equal(f.connect().outcome, 'ADMITTED');
  f.owner.port.commit({ requestId: 'before-capacity', snapshot: f.owner.port.capture(),
    action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'retained nonce' } }, validateBeforeSend: () => true });
  const original = f.sent[0] as SayCommand;
  let stopped: { index: number; code: string | null } | null = null;
  for (let i = 0; i < 8200; i++) {
    const result = f.connect();
    if (result.outcome !== 'ADMITTED') { stopped = { index: i, code: result.code }; break; }
  }
  f.owner.close();
  const reopened = createPerceptualCycle(f.options); t.after(() => reopened.close());
  const next = f.connect(reopened);
  assert.deepEqual({ stopped, afterReopen: next.outcome }, { stopped: null, afterReopen: 'ADMITTED' });
  const duplicate = reopened.port.commit({ requestId: 'before-capacity', snapshot: reopened.port.capture(),
    action: null, validateBeforeSend: () => true });
  assert.equal(duplicate.commands[0]!.state, 'UNKNOWN'); assert.equal(f.sent.length, 1);
  assert.equal(reopened.receive({ iface: EDGE_IFACE, kind: 'playback', body_id: 'synthetic-body',
    session: original.session, seq: f.next(), action: original.action, nonce: original.nonce,
    played_units: original.text.length, total_units: original.text.length, complete: true, interrupted_by: null,
    t_start: 99, t_end: 100, clock: 'synthetic-clock' }).outcome, 'ADMITTED');
  assert.equal(JSON.parse(reopened.port.capture().text).now.your_output[0].you_said, original.text);
  assert.equal(readNativePerceptualSpeech(reopened.port), 'idle'); assert.equal(f.sent.length, 1);
});

test('native passive link and unsettled speech survive trusted port copies, never fabricated ports', t => {
  const f = fixture(t); assert.equal(captureNativePerceptualLink(f.owner.port), null);
  assert.equal(f.connect().outcome, 'ADMITTED');
  const copy = Object.freeze({ ...f.owner.port }), link = captureNativePerceptualLink(copy)!;
  assert.equal(link.bodyId, 'synthetic-body'); assert.equal(link.current(), true);
  assert.equal(readNativePerceptualSpeech(copy), 'idle');
  assert.equal(captureNativePerceptualLink(Object.freeze({ ...copy, capture: () => copy.capture() })), null);
  f.owner.port.commit({ requestId: 'native-speech-status', snapshot: f.owner.port.capture(),
    action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'pending' } }, validateBeforeSend: () => true });
  assert.equal(readNativePerceptualSpeech(copy), 'in_progress');
  f.mono.advanceTo(1121); assert.equal(readNativePerceptualSpeech(copy), 'unknown');
  f.owner.close(); assert.equal(link.current(), false); assert.equal(captureNativePerceptualLink(copy), null);
  assert.equal(readNativePerceptualSpeech(copy), null);
});

test('absolute memory history indices remain valid beyond the old journal lifetime ceiling', t => {
  const f = fixture(t);
  assert.equal(readPerceptualMemoryInput(f.owner, 8192), null); // absent is distinct from an invalid absolute index
  const record = captureToolRecordRef({ kind: 'percept_record_ref', journalId: 'synthetic-runtime',
    bodyId: 'synthetic-body', session: 'synthetic-session', sequence: 9000, historyIndex: 8192,
    percept: 'heard', readAction: null, contentSha256: '0'.repeat(64), contentUnits: 4, receivedAtMs: 1000, observedAtMs: null });
  assert.equal(record.historyIndex, 8192);
  assert.throws(() => readPerceptualMemoryInput(Object.freeze({ ...f.owner }), 8192), /PERCEPTUAL_MEMORY_OWNER_REQUIRED/);
});
