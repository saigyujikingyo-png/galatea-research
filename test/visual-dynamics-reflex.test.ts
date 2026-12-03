import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativeVisualSituation, takeNativeVisualInput } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import type { VisualAct } from '../src/visual-glance-decision.ts';
import { decodeVisualRecord, visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand, VisualFrame, VisualReflexMode } from '../src/visual-glance-contract.ts';

const B = 'synthetic-v0-body', S = 'synthetic-v0-session', C = 'synthetic-camera-clock';
function frame(t = 100, sampleSeq = 1): VisualFrame {
  return { source: 'synthetic', sourceEpoch: 'synthetic-capture', sampleSeq, t, clock: C, width: 640, height: 480 };
}
function wire(extra: Record<string, unknown> = {}): Record<string, unknown> {
  return { iface: 'visual-glance/2', kind: 'visual_attention', body_id: B, session: S, seq: 1, frame: frame(),
    cause: 'light', strength: .8, point: null, selfCaused: null, cameraMotion: false,
    dynamicsVersion: 'visual-dynamics/1', ...extra };
}
function legacy(extra: Record<string, unknown> = {}): Record<string, unknown> {
  const { dynamicsVersion: _version, ...record } = wire();
  return { ...record, selfCaused: false, ...extra };
}

test('V0 schema: legacy light and motion keep their exact decoded JSON shape', () => {
  for (const cause of ['light', 'motion'] as const) {
    const point = cause === 'light' ? null : { x: .7, y: .2 };
    const result = decodeVisualRecord(legacy({ cause, point }));
    const expected = { body_id: B, session: S, seq: 1, iface: 'visual-glance/2', kind: 'visual_attention',
      frame: frame(), cause, strength: .8, point, selfCaused: false, cameraMotion: false };
    assert.equal(JSON.stringify(result), JSON.stringify(expected));
    assert.equal(Object.hasOwn(result, 'dynamicsVersion'), false);
  }
});

test('V0 schema: global and local light retain capture identity and nullable cause without aliases', () => {
  for (const point of [null, { x: .2, y: .7 }]) for (const selfCaused of [null, false, true]) {
    const originalFrame = { ...frame() }, originalPoint = point === null ? null : { ...point };
    const result = decodeVisualRecord(wire({ frame: originalFrame, point: originalPoint, selfCaused }));
    assert.equal(result.kind, 'visual_attention');
    if (result.kind !== 'visual_attention') assert.fail('attention required');
    assert.equal(result.dynamicsVersion, 'visual-dynamics/1'); assert.equal(result.cause, 'light');
    assert.equal(result.selfCaused, selfCaused); assert.deepEqual(result.frame, frame());
    assert.deepEqual(result.point, point); assert(Object.isFrozen(result)); assert(Object.isFrozen(result.frame));
    originalFrame.sampleSeq = 900; if (originalPoint !== null) originalPoint.x = 1;
    assert.equal(result.frame.sampleSeq, 1); assert.equal(result.point?.x ?? null, point?.x ?? null);
    if (result.point !== null) assert(Object.isFrozen(result.point));
  }
});

test('V0 schema: the marker is optional only by omission and cannot relabel motion or result records', () => {
  for (const dynamicsVersion of [undefined, null, false, 'visual-dynamics/2']) {
    assert.throws(() => decodeVisualRecord(wire({ dynamicsVersion })));
  }
  assert.throws(() => decodeVisualRecord(wire({ cause: 'motion', point: { x: .2, y: .7 } })));
  const result = { iface: 'visual-glance/2', kind: 'look_result', body_id: B, session: S, seq: 1,
    action: 'synthetic-look', nonce: '0'.repeat(32), status: 'unavailable', why: 'frame_unavailable',
    t: 100, clock: C, gaze: { x: .5, y: .5, zoom: 1 }, frame: null, crop: null, features: null,
    lightReference: null, imageInput: null };
  assert.equal(decodeVisualRecord(result).kind, 'look_result');
  assert.throws(() => decodeVisualRecord({ ...result, dynamicsVersion: 'visual-dynamics/1' }));
  assert.throws(() => decodeVisualRecord(legacy({ point: { x: .2, y: .7 } })));
  assert.throws(() => decodeVisualRecord(legacy({ selfCaused: null })));
  assert.throws(() => decodeVisualRecord(legacy({ cause: 'motion', point: null })));
});

test('V0 schema: closed numeric, Boolean and own-data boundaries still reject unproven fields', () => {
  for (const extra of [{ strength: NaN }, { strength: 1.01 }, { point: { x: -0.01, y: .2 } },
    { point: { x: .2, y: .3, roi: [] } }, { selfCaused: 0 }, { cameraMotion: null },
    { frame: { ...frame(), sampleSeq: -1 } }, { review_due: true }, { authority: 'synthetic' }]) {
    assert.throws(() => decodeVisualRecord(wire(extra)));
  }
  let calls = 0;
  const getter = wire(); Object.defineProperty(getter, 'dynamicsVersion', { enumerable: true, get() { calls++; return 'visual-dynamics/1'; } });
  assert.throws(() => decodeVisualRecord(getter)); assert.equal(calls, 0);
  assert.throws(() => decodeVisualRecord(new Proxy(wire(), {})));
  assert.throws(() => decodeVisualRecord(Object.assign(Object.create({ dynamicsVersion: 'visual-dynamics/1' }), legacy())));
});

// Header-only JPEG fixtures exercise the original ingress/receipt path, not image understanding.
function jpeg(w = 384, h = 216): string {
  return 'data:image/jpeg;base64,' + Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,
    255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');
}
function native(t: TestContext, mode: VisualReflexMode | null = 'ORIENT_AND_SEE') {
  const directory = mkdtempSync(join(tmpdir(), 'visual-dynamics-')), clock = createManualLiveChoiceClock(100);
  writeFileSync(join(directory, 'INDEX.md'), 'Synthetic native visual attention/once/receipt check. No model or physical media.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const sent: EffectorCommand[] = [];
  let seq = 0, sampleSeq = 0, request = 0, session = S;
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'synthetic-v0-journal',
    body: { body_id: B, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample,
    observationVersion: 'V2', eyes: { clock: C, motion_threshold: { value: .15, source: 'synthetic' } },
    ...(mode === null ? {} : { visualGlance: { version: 'visual-glance/2', reflex: mode } }),
    send(command) { sent.push(command); return 'handed_over'; } };
  let cycle = createPerceptualCycle(options); t.after(() => cycle.close());
  const receive = (record: Record<string, unknown>) => cycle.receive({ body_id: B, session, seq: ++seq, ...record });
  const echo = (nextSession = session) => {
    session = nextSession;
    assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: cycle.probe().nonce,
      clocks: { [C]: clock.sample() } }).outcome, 'ADMITTED');
  };
  const status = (state: 'open' | 'closed' = 'open') => receive({ iface: 'edge-perception/0.4', kind: 'sensory_status',
    sense: 'camera', state, frame_ready: true, action: null, nonce: null, why: null, t: clock.sample(), clock: C });
  const make = (extra: Record<string, unknown> = {}, marked = true) => {
    const captured = frame(clock.sample(), ++sampleSeq);
    return { captured, wire: (marked ? wire : legacy)({ session, seq: ++seq, frame: captured, ...extra }) };
  };
  const act = (action: VisualAct) => cycle.port.commit({ requestId: 'synthetic-act-' + ++request,
    snapshot: cycle.port.capture(), action: { kind: 'visual', action }, selectedOption: 'ACT', validateBeforeSend: () => true });
  const lastVisual = (): VisualCommand => {
    const command = sent.at(-1); assert(command?.kind === 'look' || command?.kind === 'set_gaze'); return command;
  };
  const reply = (command: VisualCommand, captured: VisualFrame | null = null) => {
    const seen = command.kind === 'look' && captured !== null, crop = seen ? visualCrop(captured.width, captured.height, command.gaze) : null;
    return receive({ iface: 'visual-glance/2', kind: 'look_result', action: command.action, nonce: command.nonce,
      status: command.kind === 'set_gaze' ? 'gaze_set' : seen ? 'seen' : 'unavailable',
      why: command.kind === 'look' && !seen ? 'frame_unavailable' : null, t: clock.sample(), clock: C,
      gaze: command.gaze, frame: seen ? captured : null, crop,
      features: seen && crop !== null ? { sourceVersion: 'edge-visual-features/1', sourceEpoch: captured.sourceEpoch,
        sampleSeq: captured.sampleSeq, values: [.8,0,.2,0,.5,.3,.1,-.5,.5,2*command.gaze.x-1,2*command.gaze.y-1,
          crop.width*crop.height/(captured.width*captured.height)],
        known: [true,false,true,false,true,true,true,true,true,true,true,true] } : null,
      lightReference: null, images: seen ? [{ type: 'image_url', image_url: { url: jpeg() } },
        { type: 'image_url', image_url: { url: jpeg(448,448) } }] : null });
  };
  echo(); assert.equal(status().outcome, 'ADMITTED');
  return { get cycle() { return cycle; }, clock, sent, make, act, lastVisual, reply, echo, status,
    cold() { cycle.close(); cycle = createPerceptualCycle(options); },
    records() {
      cycle.close(); const journal = PerceptualJournal.open({ instanceDirectory: directory, journalId: options.journalId, bodyId: B });
      try { return journal.recover().records; } finally { journal.close(); }
    } };
}

test('V0 reflex: global unknown-cause light replaces old narrow gaze and reaches one original image receipt', t => {
  const f = native(t);
  f.act({ action: 'SET_GAZE', gaze: { x: .9, y: .1, zoom: 8 } }); assert.equal(f.reply(f.lastVisual()).outcome, 'ADMITTED');
  const a = f.make(), admitted = f.cycle.receive(a.wire);
  assert.equal(admitted.outcome, 'ADMITTED'); assert.equal(admitted.salient, null);
  const look = f.lastVisual(); assert.equal(look.kind, 'look'); assert.deepEqual(look.gaze, { x: .5, y: .5, zoom: 1 });
  assert.deepEqual(look.event, { session: S, seq: a.wire.seq });
  // Zoom 1 is the widest original square detail; the accompanying coarse image is the panorama.
  assert.deepEqual(visualCrop(640, 480, look.gaze), { x: 80, y: 0, width: 480, height: 480 });
  assert.equal(f.cycle.receive(a.wire).outcome, 'DUPLICATE'); assert.equal(f.sent.length, 2);
  assert.equal(f.reply(look, a.captured).salient, 'visual');
  const first = f.cycle.port.capture(), second = f.cycle.port.capture();
  assert.equal(takeNativeVisualInput(f.cycle.port, first)?.length, 3);
  assert.equal(takeNativeVisualInput(f.cycle.port, second), null);
  const rows = JSON.stringify(f.records()); assert(rows.includes('"selfCaused":null'));
  assert(rows.includes('"dynamicsVersion":"visual-dynamics/1"')); assert.equal(rows.includes('base64'), false);
});

test('V0 reflex: local light uses its measured point while explicit LOOK gaze remains the selected gaze', t => {
  const f = native(t);
  f.act({ action: 'SET_GAZE', gaze: { x: .9, y: .1, zoom: 4 } }); f.reply(f.lastVisual());
  const a = f.make({ point: { x: .2, y: .7 }, selfCaused: false });
  assert.equal(f.cycle.receive(a.wire).outcome, 'ADMITTED');
  const look = f.lastVisual(); assert.deepEqual(look.gaze, { x: .2, y: .7, zoom: 4 });
  assert.deepEqual(look.event, { session: S, seq: a.wire.seq }); f.reply(look, a.captured);
  f.clock.advanceTo(101.1); const explicit = { x: .8, y: .3, zoom: 2 };
  f.act({ action: 'LOOK', gaze: explicit }); assert.deepEqual(f.lastVisual().gaze, explicit); assert.equal(f.lastVisual().event, null);
});

test('V0 reflex: separate eligible global changes avoid legacy double habituation, which stays unchanged for old light', t => {
  for (const marked of [false, true]) {
    const f = native(t);
    for (const at of [100, 101.1, 102.2]) {
      f.clock.advanceTo(at); const a = f.make({}, marked), before = f.sent.length;
      assert.equal(f.cycle.receive(a.wire).outcome, 'ADMITTED');
      if (f.sent.length > before) assert.equal(f.reply(f.lastVisual()).outcome, 'ADMITTED');
    }
    assert.equal(f.sent.length, marked ? 3 : 2);
  }
});

test('V0 reflex: V0 neither consumes nor resets the legacy light habituation state', t => {
  const f = native(t, 'REPORT_ONLY');
  assert.equal(f.cycle.receive(f.make({}, false).wire).salient, 'visual');
  const before = readNativeVisualSituation(f.cycle.port, f.cycle.port.capture()); assert(before);
  f.clock.advanceTo(100.1); assert.equal(f.cycle.receive(f.make().wire).salient, 'visual');
  const after = readNativeVisualSituation(f.cycle.port, f.cycle.port.capture()); assert(after);
  const oldAttention = JSON.parse(before.text).attention, newAttention = JSON.parse(after.text).attention;
  assert.equal(newAttention.cause, oldAttention.cause); assert.equal(newAttention.x, oldAttention.x);
  assert(Math.abs(newAttention.ageMs - 100) < 1e-6);
  f.clock.advanceTo(100.2); assert.equal(f.cycle.receive(f.make({}, false).wire).salient, null);
  f.clock.advanceTo(100.3); assert.equal(f.cycle.receive(f.make({ cause: 'motion', point: { x: .1, y: .9 } }, false).wire).salient, 'visual');
  assert.equal(f.sent.length, 0);
});

test('V0 reflex: off, closed, sleep, self-caused, camera motion and weak changes retain the original guards', t => {
  const off = native(t, null); assert.equal(off.cycle.receive(off.make().wire).outcome, 'REFUSED'); assert.equal(off.sent.length, 0);
  for (const why of ['closed', 'sleep', 'self', 'camera', 'weak']) {
    const f = native(t); if (why === 'closed') f.status('closed');
    if (why === 'sleep') f.cycle.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: true, source: 'synthetic' } });
    const a = f.make({ selfCaused: why === 'self' ? true : null, cameraMotion: why === 'camera', strength: why === 'weak' ? .14 : .8 });
    assert.equal(f.cycle.receive(a.wire).salient, null); assert.equal(f.sent.length, 0, why);
  }
});

test('V0 reflex: pending LOOK, one-second spacing and actual speech keep their original exclusion', t => {
  const f = native(t); f.cycle.receive(f.make().wire); assert.equal(f.sent.length, 1);
  f.clock.advanceTo(101.1); f.cycle.receive(f.make().wire); assert.equal(f.sent.length, 1);
  f.reply(f.lastVisual()); f.cycle.receive(f.make().wire); assert.equal(f.sent.length, 2);
  f.reply(f.lastVisual()); f.clock.advanceTo(101.2); f.cycle.receive(f.make().wire); assert.equal(f.sent.length, 2);
  f.clock.advanceTo(102.2);
  f.cycle.port.commit({ requestId: 'synthetic-speech', snapshot: f.cycle.port.capture(),
    action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'Synthetic ongoing speech.' } }, validateBeforeSend: () => true });
  assert.equal(f.sent.at(-1)?.kind, 'say'); f.cycle.receive(f.make().wire);
  assert.equal(f.sent.filter(x => x.kind === 'look').length, 2);
});

test('V0 reflex: stale, future, unanchored and retired-session captures never direct a new LOOK', t => {
  for (const why of ['stale', 'future', 'clock', 'session']) {
    const f = native(t), a = f.make();
    if (why === 'stale') f.clock.advanceTo(104);
    if (why === 'future') a.wire.frame = { ...a.captured, t: 104 };
    if (why === 'clock') a.wire.frame = { ...a.captured, clock: 'synthetic-unbound-clock' };
    if (why === 'session') { f.echo('synthetic-next-session'); f.status(); }
    assert.equal(f.cycle.receive(a.wire).salient, null); assert.equal(f.sent.length, 0, why);
  }
});

test('V0 reflex: cold reopen cannot replay a committed attention or turn an old image into a fresh input', t => {
  const f = native(t), a = f.make(); f.cycle.receive(a.wire); const look = f.lastVisual();
  assert.equal(f.reply(look, a.captured).outcome, 'ADMITTED'); assert.equal(f.sent.length, 1);
  f.cold(); f.echo(); f.status();
  assert.equal(f.cycle.receive(a.wire).outcome, 'DUPLICATE'); assert.equal(f.sent.length, 1);
  assert.equal(takeNativeVisualInput(f.cycle.port, f.cycle.port.capture()), null);
});

test('V0 reflex: all three configured modes retain the original send and ignition distinction', t => {
  for (const mode of ['REPORT_ONLY', 'ORIENT_ONLY', 'ORIENT_AND_SEE'] as const) {
    const f = native(t, mode), a = f.make(), result = f.cycle.receive(a.wire);
    assert.equal(result.outcome, 'ADMITTED'); assert.equal(result.salient, mode === 'ORIENT_AND_SEE' ? null : 'visual');
    if (mode === 'REPORT_ONLY') assert.equal(f.sent.length, 0);
    else {
      assert.equal(f.lastVisual().kind, mode === 'ORIENT_ONLY' ? 'set_gaze' : 'look');
      assert.equal(f.reply(f.lastVisual(), a.captured).salient, mode === 'ORIENT_ONLY' ? null : 'visual');
    }
  }
});
