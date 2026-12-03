import assert from 'node:assert/strict';
import test from 'node:test';
import { AttentionFlow } from './flow.ts';
import { PendingEpisodes } from './resume.ts';
import type { ClaimPointer } from './resume.ts';
import { predict } from './predict.ts';
import { StudyScore } from './score.ts';
import { active, attentionArms } from './types.ts';
import type { FlowExpectation, MemoryInput } from './types.ts';

const first = [1,0,0], second = [0,1,0], unknown = [0,0,1];
function offer(flow: AttentionFlow, n: number, measured: number, support: number[], arrived = measured) {
  return flow.observe({sequence: n, measuredAt: measured, receivedAt: arrived, support});
}
function closeTo(actual: number, expected: number, tolerance = 1e-10) {
  assert(Math.abs(actual - expected) <= tolerance, String(actual) + ' vs ' + expected);
}
function pointer(id: string, revision = 1): ClaimPointer {
  return {ref: {id, revision}, itemId: 0, sourceKey: 'source-' + id};
}

test('orienting and ongoing activity stay continuous; the slower layer preserves even its first derivative at target changes', () => {
  const flow = new AttentionFlow(2);
  offer(flow, 1, 0, first);
  const early = flow.at(200);
  assert(early.orient[0]! > .7 && early.situation[0]! < .1);
  const epsilon = .01, before = flow.at(500 - epsilon), boundary = flow.at(500);
  assert(offer(flow, 2, 500, second));
  assert.deepEqual(boundary, flow.at(500));
  const after = flow.at(500 + epsilon);
  const leftSlope = (boundary.situation[0]! - before.situation[0]!) / epsilon;
  const rightSlope = (after.situation[0]! - boundary.situation[0]!) / epsilon;
  closeTo(leftSlope, rightSlope, 1e-7);
  for (const shares of [after.orient, after.situation]) closeTo(shares.reduce((a,b) => a+b), 1);
});

test('elapsed time controls the transition under a held target, independent of extra observations or presentation frames', () => {
  const sparse = new AttentionFlow(2), dense = new AttentionFlow(2);
  offer(sparse, 1, 0, first);
  for (let t = 0; t <= 800; t += 100) {
    offer(dense, t+1, t, first);
    sparse.at(t+25);
  }
  for (const layer of ['orient','situation'] as const)
    dense.at(1000)[layer].forEach((x,i) => closeTo(x, sparse.at(1000)[layer][i]!));
});

test('a delayed duplicate, an older measurement or an expired reading cannot prolong the observation', () => {
  const a = new AttentionFlow(2), b = new AttentionFlow(2);
  for (const f of [a,b]) { offer(f, 1, 0, first); offer(f, 3, 100, first, 130); }
  assert.equal(offer(a, 3, 100, first, 900), false);
  assert.equal(offer(a, 4, 50, second, 950), false);
  assert.equal(offer(a, 5, 130, second, 1800), false);
  assert.deepEqual(a.at(3200), b.at(3200));
  assert.equal(active(a.at(9000).situation), null);
  const raw = new AttentionFlow(2, 'instant');
  offer(raw, 1, 100, first, 700);
  assert.deepEqual(raw.at(1299).orient, first);
  assert.deepEqual(raw.at(1300).orient, unknown);
});

test('a brief real interruption orients without erasing the task; a persistent replacement crosses both layers', () => {
  const flow = new AttentionFlow(2);
  for (let i = 0; i < 9; i++) offer(flow, i+1, i*500, first);
  offer(flow, 10, 4500, second);
  assert.equal(active(flow.at(5050).orient), 1);
  assert.equal(active(flow.at(5050).situation), 0);
  offer(flow, 11, 5100, first);
  assert.equal(active(flow.at(5500).situation), 0);
  for (let i = 0; i < 6; i++) offer(flow, 12+i, 5700+i*450, second);
  assert.equal(active(flow.at(8200).situation), 1);
});

test('revision and completion name the exact current source even when a delayed competing correction has a higher order', () => {
  const pending = new PendingEpisodes(), a = pointer('lamp'), b = pointer('lamp', 2), c = pointer('lamp', 3);
  const base = {key: 'task', cues: [1,0], at: 10};
  assert(pending.mark({...base, order: 1, pointer: a}, first));
  assert(pending.mark({...base, order: 2, pointer: b, replaces: a}, first));
  assert.equal(pending.mark({...base, order: 3, pointer: c, replaces: a}, second), false);
  assert.equal(pending.mark({...base, order: 3, pointer: c}, second), false);
  assert.equal(pending.close('task', 3, {...b, itemId: 1}), false);
  assert.equal(pending.close('task', 3, {...b, sourceKey: a.sourceKey+'-other'}), false);
  assert.deepEqual(pending.select([1,0], second, 11), b);
  assert(pending.mark({...base, order: 3, pointer: c, replaces: b}, second));
  assert.deepEqual(pending.select([1,0], first, 12), c);
  assert(pending.close('task', 4, c));
  assert.equal(pending.mark({...base, order: 5, pointer: b, replaces: c}, second), false);
  assert.equal(pending.select([1,0], second, 15), null);
  assert(pending.mark({...base, key: 'new-task', order: 1, pointer: b}, first));
});

test('ambiguous and missing cues abstain; tied cue features with genuinely different present context can resolve', () => {
  const memory = new PendingEpisodes(), a = pointer('first'), b = pointer('second');
  memory.mark({key: 'one', order: 1, at: 5, cues: [1,1,0], pointer: a}, first);
  memory.mark({key: 'two', order: 2, at: 45, cues: [1,1,0], pointer: b}, second);
  assert.equal(memory.select([1,1,0], unknown, 90000), null);
  assert.equal(memory.select([0,0,1], second, 90000), null);
  assert.equal(memory.select([1,1,0], second, 90000, 'cue'), null);
  assert.deepEqual(memory.select([1,1,0], second, 90000), b);
  assert.deepEqual(memory.select([1,1,0], second, 90000, 'misaligned'), a);
});

test('a query can only use events that had happened and claims that were actually offered', () => {
  const a = pointer('from-hearing');
  const scene: MemoryInput = {type: 'recall', id: 'cut', topics: 2, at: 3000, query: [1], offered: [a],
    events: [{type: 'mark', input: {key: 'task', at: 50, order: 1, cues: [1], pointer: a}},
      {type: 'close', at: 3001, key: 'task', order: 2, expected: a}]};
  function chosen(input: MemoryInput) {
    const result = predict(input);
    assert.equal(result.type, 'recall');
    return result.arms.context;
  }
  assert.deepEqual(chosen(scene), a);
  assert.equal(chosen({...scene, offered: [{...a, itemId: 99}]}), null);
  assert.equal(chosen({...scene, at: 3001}), null);
});

test('response latency is observable on the second read, counts a miss at its horizon and uses milliseconds', () => {
  const probes = [0,50,200,470,700].map(t => ({t, orient:first, situation:first, quiet:false, interrupt:false}));
  const label: FlowExpectation = {id:'score', type:'focus', family:'audit', probes,
    windows:[{layer:'orient', target:0, start:100, end:590}, {layer:'situation', target:1, start:100, end:590}]};
  const rows = probes.map(() => [[10000,0,0],[10000,0,0]]);
  const arms = Object.fromEntries(attentionArms.map(arm => [arm,rows]));
  const score = new StudyScore();
  score.add(label, {id:label.id, type:'focus', arms});
  const result = score.report().focus.all!.layered as {windows: Record<string,unknown>};
  assert.deepEqual(result.windows.orient, {hits:1, misses:0, cappedMeanMs:370});
  assert.deepEqual(result.windows.situation, {hits:0, misses:1, cappedMeanMs:490});
  assert.throws(() => score.add(label, {id:label.id, type:'focus', arms}), /duplicate/);
});
