import test from 'node:test';
import assert from 'node:assert/strict';
import { studySpecs, createStudyWorld, chooseStudyMu, STUDY_TIMING, STUDY_PHYSIOLOGY_CONFIG } from './world.ts';
const anchor = 1_000_000;
function fixture(urgent = false) {
  const spec = studySpecs('train', { mode: 'balanced' }).find(s => s.urgent === urgent && s.firstAction === 'SPEAK')!;
  const world = createStudyWorld(spec, { anchorMs: anchor });
  return { spec, world };
}
function tick(world: ReturnType<typeof createStudyWorld>, to: number, fatigue: number | null = .8, observed = true) {
  const out = [];
  while (world.snapshot().atMs < to) {
    const at = Math.min(to, world.snapshot().atMs + STUDY_TIMING.tickMs);
    out.push(...world.advance(at, { fatigueAtStart: fatigue, workObserved: observed, recordRef: `interval-${at}` }));
  }
  return out;
}
function send(world: ReturnType<typeof createStudyWorld>) {
  const s = world.snapshot();
  return world.onSend({ atMs: s.atMs, taskId: s.currentTask!.id, actionId: 'synthetic-action', nonce: 'synthetic-nonce', requestId: 'synthetic-request' });
}
test('fixed train/dev factorial counts and family separation; heldout is not opened', () => {
  const train = studySpecs('train', { mode: 'balanced' }), dev = studySpecs('dev', { mode: 'balanced' });
  assert.equal(train.length, 512); assert.equal(dev.length, 128);
  assert.equal(new Set(train.map(s => s.familyId)).size, 16); assert.equal(new Set(dev.map(s => s.familyId)).size, 4);
  assert.equal(studySpecs('train', { mode: 'own' }).length, 128);
  assert.equal(studySpecs('dev', { mode: 'own' }).length, 32);
  assert.equal(new Set(train.map(s => s.sceneId)).size, train.length);
  assert.ok(dev.every(s => !train.some(t => t.familyId === s.familyId)));
  assert.throws(() => studySpecs('test', { mode: 'balanced' }), /STUDY_TEST_NOT_OPEN/);
});
test('ten-minute observed prefix has no task, outcome or work', () => {
  const { world } = fixture(true);
  assert.equal(world.snapshot().atMs, anchor - 600000);
  assert.deepEqual(tick(world, anchor - 10000), []);
  assert.equal(world.snapshot().currentTask, null);
  const out = tick(world, anchor);
  assert.equal(out.length, 1); assert.equal(out[0]!.kind, 'goal_set');
  assert.deepEqual(world.advance(anchor, { fatigueAtStart: .8, workObserved: true, recordRef: 'same-query' }), []);
});
test('urgent original work completes even at the lowest declared rate', () => {
  const { world } = fixture(true); tick(world, anchor); assert.equal(send(world).accepted, true);
  const out = tick(world, anchor + 60000, 1);
  assert.equal(out.filter(e => e.kind === 'task_terminal')[0]!.status, 'achieved');
  assert.equal(world.summary().completed, false);
  assert.ok(world.snapshot().atMs < world.snapshot().endMs);
});
test('larger recovery task distinguishes high fatigue from restored capacity', () => {
  for (const [fatigue, expected] of [[.8, 'not-achieved'], [.2, 'achieved']] as const) {
    const { world, spec } = fixture(); tick(world, anchor + 22 * 60000, fatigue);
    assert.equal(world.snapshot().currentTask!.workload, spec.workload + 20);
    send(world); const out = tick(world, anchor + 23 * 60000, fatigue);
    assert.equal(out.filter(e => e.kind === 'task_terminal')[0]!.status, expected);
    assert.equal(out.filter(e => e.kind === 'work_finished').length, 1);
  }
});
test('missing fatigue or unobserved work does not manufacture a failed/achieved label', () => {
  for (const [fatigue, observed] of [[null, true], [.2, false]] as const) {
    const { world } = fixture(true); tick(world, anchor); send(world);
    const out = tick(world, anchor + 60000, fatigue, observed);
    assert.equal(out.filter(e => e.kind === 'task_terminal')[0]!.status, 'unknown');
  }
});
test('only actual send starts work; repeated cause and skipped time are rejected', () => {
  const { world } = fixture(true); tick(world, anchor);
  const out = tick(world, anchor + 60000);
  assert.equal(out.filter(e => e.kind === 'work_finished').length, 0);
  const terminal = out.find(e => e.kind === 'task_terminal')!;
  assert.equal(terminal.status, 'not-achieved'); assert.equal(terminal.cause, null);
  const b = fixture(true).world; tick(b, anchor); send(b);
  assert.throws(() => send(b), /STUDY_SEND_DUPLICATE/);
  assert.throws(() => b.advance(anchor + 20000, { fatigueAtStart: .1, workObserved: true, recordRef: 'gap' }), /STUDY_TICK/);
});
test('mu reads task and admitted payload only; REST is not ENTER_SLEEP', () => {
  const candidates = [{ option: 'SPEAK', act: null }, { option: 'ACT', act: 'ENTER_SLEEP' }, { option: 'REST', act: null }, { option: 'SILENT', act: null }] as const;
  assert.equal(chooseStudyMu({ currentTaskAvailable: true, candidates })!.option, 'SPEAK');
  assert.equal(chooseStudyMu({ currentTaskAvailable: false, candidates })!.act, 'ENTER_SLEEP');
  assert.equal(chooseStudyMu({ currentTaskAvailable: false, candidates: [{ option: 'ACT', act: 'READ_MAIL' }, candidates[2], candidates[3]] })!.option, 'SILENT');
  assert.equal(chooseStudyMu({ currentTaskAvailable: false, candidates: [] }), null);
});
test('synthetic engineering parameters are fixed; terminal world is exactly full horizon', () => {
  assert.equal(STUDY_PHYSIOLOGY_CONFIG.wakeTauMs, 16 * 3600000);
  assert.deepEqual(STUDY_PHYSIOLOGY_CONFIG.v2.stages, { lightMs: 300000, deepMs: 600000, replayMs: 300000 });
  const { world } = fixture(); const out = tick(world, anchor + STUDY_TIMING.horizonMs);
  assert.equal(out.filter(e => e.kind === 'task_terminal').length, 3);
  assert.equal(world.summary().completed, true);
  assert.throws(() => tick(world, anchor + STUDY_TIMING.horizonMs + 10000), /STUDY_NUMBER/);
});
