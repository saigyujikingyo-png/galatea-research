import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { collectTaskScene, explorationOption, rawDecision, worldBridge } from './collect.ts';
import type { Spec } from './collect.ts';

test('exploration is independent of history and goal and evaluation leaves supported scores tied', () => {
  const a: Spec = { sceneId: 'synthetic', familyId: 'family', task: 'retention-result', split: 'train',
    muSeed: 211, opportunitiesMs: [20000, 40000, 60000, 80000, 100000, 120000], endMs: 180000,
    initialDesiredOutcome: 1, historyClearanceSign: -1 };
  const b: Spec = { ...a, initialDesiredOutcome: -1, historyClearanceSign: 1 };
  for (let i = 0; i < 6; i++) {
    assert.equal(explorationOption(a, i), explorationOption(b, i));
    assert.deepEqual(rawDecision(a, i, false), rawDecision(b, i, false));
    const { z } = rawDecision(a, i, true);
    assert.equal(z.SPEAK, 0); assert.equal(z.ASK, 0); assert.equal(z.SILENT, 0);
  }
});

test('two finite real Host episodes bind original DSP and task journal evidence without opening test worlds', {
  skip: !(process.env.TASK_FEEDBACK_PYTHON && process.env.TASK_FEEDBACK_EDGE_SOURCE),
}, async t => {
  const output = mkdtempSync(join(tmpdir(), 'task-feedback-collector-'));
  t.diagnostic('RETAINED: ' + output);
  const begin = performance.now(), deadline = () => assert.ok(performance.now() - begin < 45000, 'FIXTURE_DEADLINE');
  const bridge = worldBridge(process.env.TASK_FEEDBACK_PYTHON!, process.env.TASK_FEEDBACK_EDGE_SOURCE!, output, deadline);
  let completed = false;
  try {
    const meta = await bridge.request('meta'); assert.equal(meta.sourceVersions!.T15, 'core-task-feedback/1');
    const { specs } = await bridge.request('list', { split: 'train' }); assert.equal(specs!.length, 96);
    for (const task of ['retention-result', 'revision-result'] as const) {
      const spec = specs!.find(s => s.task === task)!;
      const dir = join(output, task), r = await collectTaskScene(spec, bridge, dir, null, deadline);
      assert.equal(r.native.nativeCalls, 6); assert.equal(r.numeric.decisions.length, 6);
      assert.equal(r.metrics.unknownDecisions, 0); assert.equal(r.metrics.allReturnsKnown, true);
      const raw = JSON.parse(readFileSync(join(dir, 'raw-evidence.json'), 'utf8'));
      assert(raw.taskFeedback.length >= 2);
      for (const row of raw.taskFeedback) {
        assert.equal(row.result.outcome, 'ADMITTED'); assert.equal(row.result.networkInput, 'ELIGIBLE');
        assert.deepEqual(r.numeric.events.find(e => e.recordRef === 'task-' + row.recordRef), { recordRef: 'task-' + row.recordRef, ...row.projection });
        if (row.result.record.feedback.kind === 'task_result') assert.equal(row.result.record.ageMs, null);
      }
      const initial = r.numeric.events[0]!;
      assert(initial.groups.T15); assert.equal(initial.arrivalMs, r.numeric.startMs);
      const history = r.numeric.events.find(e => e.groups.B12 !== undefined)!;
      assert.equal(history.arrivalMs, r.numeric.startMs); assert(history.groups.B12!.measurement);
      const journal = JSON.parse(readFileSync(join(dir, 'journal.json'), 'utf8'));
      for (const row of raw.taskFeedback) {
        const matches = journal.records.filter((j: { stream: string; value: { event?: string; record?: unknown } }) =>
          j.stream === 'events' && j.value.event === 'task_feedback' && JSON.stringify(j.value.record) === JSON.stringify(row.result.record));
        assert.equal(matches.length, 1);
      }
      for (const d of r.numeric.decisions) {
        const point = r.numeric.points[d.pointIndex]!;
        assert(r.numeric.events.slice(0, point.eventCut).every(e => e.arrivalMs <= point.asOfMs));
        const row = journal.records.find((j: { stream: string; value: { requestId?: string } }) => j.stream === 'cycles' && j.value.requestId === d.id);
        assert.deepEqual(row.value.taskGoal, d.goal); assert.equal(row.value.selectedOption, d.option);
      }
      if (task === 'revision-result') assert.equal(raw.taskFeedback.filter((r: { result: { record: { feedback: { kind: string } } } }) =>
        r.result.record.feedback.kind === 'goal_set').length, 2);
    }
    completed = true;
  } finally { await bridge.close(completed); }
  const receipt = JSON.parse(readFileSync(join(output, 'world-process.json'), 'utf8'));
  assert.equal(receipt.code, 0); assert.equal(receipt.signal, null); assert.equal(receipt.reportedPid, receipt.spawnedPid);
  assert.equal(receipt.argv.includes('--open-test'), false);
});
