import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { EventEntry, EyeJournalEntry } from '../src/percept-history.ts';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { cp1PerceptualAnchorDirectory, createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { BODY_SUMMARY_UNITS } from '../src/edge-body-summary.ts';

test('native Body sleep covers synchronous transport reentry, a late stimulus and an independent eye sleep source', async () => {
  const root = mkdtempSync(join(tmpdir(), 'native-sleep-eyes-')), runDirectory = join(root, 'run');
  mkdirSync(runDirectory); writeFileSync(join(root, 'INDEX.md'), 'Synthetic eye, Body and transport. No media or inference.\n');
  const base = cp1BodyFixtureConfig(root, runDirectory);
  const config: Cp1LocalBindingsConfig = { ...base,
    perception: { ...base.perception, eyes: { clock: 'edge-mono', motion_threshold: { value: .15, source: 'synthetic' } },
      visualGlance: { version: 'visual-glance/2', reflex: 'ORIENT_AND_SEE' } },
    situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: [] },
    http: { ...base.http, imageInputProfile: 'nemotron-look-pair-v2' },
    tokenizer: { ...base.tokenizer, imageTokenization: { endpoint: 'https://synthetic.invalid/tokenize',
      model: base.http.model, maxModelLen: 16384, timeoutMs: 1000 } } };
  let reenter: (() => void) | undefined, seq = 0, frameSeq = 0;
  const commands: EffectorCommand[] = [], inTransport: unknown[] = [];
  const binding = createCp1LocalBindings(config, { send(c) {
    commands.push(c);
    if (c.kind === 'body_control') { const hook = reenter; reenter = undefined; hook?.(); }
    return 'not_sent';
  } });
  const start = performance.now(), at = () => 100 + (performance.now() - start) / 1000;
  const receive = (r: object) => {
    const record = { body_id: 'synthetic-body', session: 'sleep-eyes', seq: ++seq, ...r };
    const result = binding.perception.receive(record);
    if (result.outcome === 'ADMITTED') binding.afterReceive?.(result);
    return result;
  };
  const motion = (t = at()) => receive({ iface: 'visual-glance/2', kind: 'visual_attention', cause: 'light', strength: .85,
    cameraMotion: false, selfCaused: false, point: { x: .68, y: .4 }, dynamicsVersion: 'visual-dynamics/1',
    frame: { source: 'synthetic', sourceEpoch: 'one-camera', sampleSeq: ++frameSeq, t, clock: 'edge-mono', width: 640, height: 480 } });
  const looks = () => commands.filter(c => c.kind === 'look').length;
  try {
    assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: binding.perception.probe().nonce,
      clocks: { 'edge-mono': at() } }).outcome, 'ADMITTED');
    assert.equal(receive({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state: 'open',
      frame_ready: true, action: null, nonce: null, why: null, t: at(), clock: 'edge-mono' }).outcome, 'ADMITTED');
    const values: Record<string, unknown> = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k => [k, { unknown: 'unsupported' }]));
    values.cpu_load = { value: .3, n: 30 };
    assert.equal(receive({ iface: 'edge-perception/0.4', kind: 'body_summary', clock: 'edge-mono', t_start: 70, t_end: 100,
      t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2', source: base.perception.interoception.source,
      values, unreadable_limits: [] }).outcome, 'ADMITTED');
    reenter = () => {
      inTransport.push(binding.host.snapshot().bodyMode, binding.perception.eyes!.read().sleep, motion().outcome);
    };
    const transition = binding.host.enterNormalSleep(); assert.equal(transition.kind, 'SLEEPING');
    assert.equal(reenter, undefined, JSON.stringify(transition)); assert.deepEqual(inTransport, ['NORMAL_SLEEP', { bound: true, asleep: true, source: 'native-body-mode' }, 'ADMITTED']); assert.equal(looks(), 0);
    const whileAsleep = at();
    assert.equal(motion(whileAsleep).outcome, 'ADMITTED'); assert.equal(looks(), 0);
    binding.perception.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: false, source: 'engineering' } });
    assert.equal(motion().outcome, 'ADMITTED'); assert.equal(looks(), 0);
    assert.equal(binding.host.wakeFromSleep().kind, 'AWAKE');
    assert.deepEqual(binding.perception.eyes!.read().sleep, { bound: true, asleep: false, source: 'engineering' });
    assert.equal(motion(whileAsleep).outcome, 'ADMITTED'); assert.equal(looks(), 0);
    await new Promise(resolve => setTimeout(resolve, 40));
    assert.equal(motion().outcome, 'ADMITTED'); assert.equal(looks(), 1);
    binding.perception.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: true, source: 'engineering' } });
    assert.equal(binding.host.enterNormalSleep().kind, 'SLEEPING'); assert.equal(binding.host.wakeFromSleep().kind, 'AWAKE');
    assert.deepEqual(binding.perception.eyes!.read().sleep, { bound: true, asleep: true, source: 'engineering' });
  } finally { await binding.close(); }
});

for (const wake of ['body', 'engineering-last', 'restart-asleep'] as const) {
  test(`a closed eye keeps sleeping wake requests out of attention, including a new process (${wake})`, async () => {
    const dir = mkdtempSync(join(tmpdir(), 'sleep-eye-request-')), runDirectory = join(dir, 'run');
    mkdirSync(runDirectory);
    writeFileSync(join(dir, 'INDEX.md'), 'Synthetic native Body, eye journal and cold reader. No media or inference.\n');
    const base = cp1BodyFixtureConfig(dir, runDirectory);
    const eyes = { clock: 'edge-mono', motion_threshold: { value: .15, source: 'synthetic' } };
    const binding = createCp1LocalBindings({ ...base, perception: { ...base.perception, eyes } },
      { send: () => 'handed_over' });
    const session = 'sleep-request', start = performance.now(), at = () => 100 + (performance.now() - start) / 1000;
    let seq = 0;
    const receive = (record: object) => {
      const result = binding.perception.receive({ body_id: base.perception.body.body_id, session, seq: ++seq, ...record });
      assert.equal(result.outcome, 'ADMITTED');
      binding.afterReceive?.(result);
    };
    const request = (cause: 'brighter' | 'darker') => {
      const t = at();
      receive({ iface: 'edge-perception/0.4', kind: 'wake_request', sense: 'camera', cause,
        magnitude: (cause === 'brighter' ? 3 : -3) * Math.LN2, suddenness: 1, late: false, repeats: null,
        reflex: null, self_caused: false, self_caused_by: null, close_action: null, close_nonce: null,
        t, t_evaluated: t, t_reported: t, clock: eyes.clock });
    };
    const eye = binding.perception.eyes!;
    const engineer = (asleep: boolean) => eye.inject({ kind: 'sleep', value: { bound: true, asleep, source: 'engineering' } });
    const pending = () => eye.read().attention.items.map(i => [i.cause, i.count]);
    const renderedCounts = () => {
      const history = JSON.parse(binding.perception.port.capture().text).now.eyes.history ?? [];
      return history.filter((h: { what: string }) => h.what === 'visual changes during indicated sleep')
        .map((h: { counts: unknown }) => h.counts);
    };
    try {
      receive({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: binding.perception.probe().nonce, clocks: { [eyes.clock]: at() } });
      const values = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k => [k,
        k === 'cpu_load' ? { value: .3, n: 30 } : { unknown: 'unsupported' }]));
      receive({ iface: 'edge-perception/0.4', kind: 'body_summary', clock: eyes.clock, t_start: 70, t_end: 100,
        t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2', source: base.perception.interoception.source,
        values, unreadable_limits: [] });
      eye.command({ requestId: 'close-before-sleep', kind: 'close_eyes' });
      request('darker');
      assert.deepEqual(pending(), [['darker', 1]]);
      assert.equal(binding.host.enterNormalSleep().kind, 'SLEEPING');
      request('brighter');
      if (wake === 'engineering-last') {
        engineer(false); // The native Body is still asleep.
        engineer(true);
      }
      request('brighter');
      assert.deepEqual(eye.read().sleep, { bound: true, asleep: true, source: 'native-body-mode' });
      assert.deepEqual(pending(), [['darker', 1]]);
      assert.deepEqual(renderedCounts(), []);
      if (wake !== 'restart-asleep') {
        assert.equal(binding.host.wakeFromSleep().kind, 'AWAKE');
        if (wake === 'engineering-last') {
          assert.deepEqual(eye.read().sleep, { bound: true, asleep: true, source: 'engineering' });
          assert.deepEqual(renderedCounts(), []);
          engineer(false); engineer(false);
        } else {
          assert.deepEqual(eye.read().sleep, { bound: false, source: 'UNBOUND' });
        }
        assert.deepEqual(pending(), [['darker', 1]]);
        assert.deepEqual(renderedCounts(), [{ brighter: 2, darker: 0, motion: 0 }]);
      }
    } finally { await binding.close(); }

    const instanceDirectory = join(runDirectory, 'journal');
    const anchorDirectory = cp1PerceptualAnchorDirectory(base);
    const options = { instanceDirectory, anchorDirectory, journalId: base.perception.journalId, body: base.perception.body,
      observationVersion: 'V2', eyes };
    const child = spawnSync(process.execPath, ['--input-type=module', '-e', `
      const { createPerceptualCycle } = await import(process.argv[1]);
      const p = createPerceptualCycle({ ...JSON.parse(process.argv[2]), send() { throw Error('COLD_SEND'); } });
      try { const e = p.eyes.read(); console.log(JSON.stringify({ sleep: e.sleep, items: e.attention.items.map(i=>[i.cause,i.count]) })); }
      finally { p.close(); }
    `, new URL('../src/perceptual-cycle.ts', import.meta.url).href, JSON.stringify(options)],
    { encoding: 'utf8', timeout: 15000, windowsHide: true });
    assert.equal(child.status, 0, child.error?.message ?? child.stderr);
    assert.deepEqual(JSON.parse(child.stdout), { sleep: { bound: false, source: 'UNBOUND' }, items: [['darker', 1]] });
    const journal = PerceptualJournal.open({ instanceDirectory, anchorDirectory, journalId: options.journalId, bodyId: options.body.body_id });
    try {
      const rows = journal.recover().records.filter(r => r.stream === 'events').map(r => r.value as EventEntry)
        .filter((r): r is EyeJournalEntry => r.event === 'eye');
      const asleep = rows.filter(r => r.record.kind === 'wake_request' && r.record.cause === 'brighter');
      assert.equal(asleep.length, 2);
      for (const item of asleep) {
        assert.equal(item.nativeBodyAsleep, true); assert.equal(item.pulse, null);
        assert.deepEqual(item.history, []); assert.ok(item.assessment);
      }
      const summaries = rows.flatMap(r => r.history.flatMap(h => h.kind === 'sleep_visual_summary' ? [{ source: r.source, ...h }] : []));
      assert.deepEqual(summaries, wake === 'restart-asleep' ? [] : [{
        source: wake === 'body' ? 'native-body-mode' : 'engineering', kind: 'sleep_visual_summary',
        counts: { brighter: 2, darker: 0, motion: 0 }, total: 2 }]);
    } finally { journal.close(); }
  });
}
