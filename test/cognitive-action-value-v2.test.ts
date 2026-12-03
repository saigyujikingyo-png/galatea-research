import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { ACTION_VALUE_V2_CONTINUATION_PROFILE, actionValueV2TensorLayout, loadActionValueV2, readActionValuesV2 } from '../src/cognitive-action-value-v2.ts';
import type { ActionValueV2Context } from '../src/cognitive-action-value-v2.ts';
const goal = { id: 'synthetic-goal', revision: 1, values: [1, .5, .4, .3] as const };
function fixture(collapsed = false, continuation = false) {
  const layout = actionValueV2TensorLayout(2, 1, continuation ? ACTION_VALUE_V2_CONTINUATION_PROFILE : undefined), bytes = Buffer.alloc(layout.reduce((n, r) => n + r.length, 0) * 4);
  const set = (name: string, i: number, v: number) => bytes.writeFloatLE(v, 4 * (layout.find(r => r.name === name)!.offset + i));
  set('hidden.weight', 14, -1); set('hidden.weight', 16, 1); // ACT READ_MAIL versus ENTER_SLEEP.
  set('out.weight', 0, .7); set('out.weight', 1, continuation ? .8 : -.5);
  if (continuation) set('out.weight', 2, 1.2);
  const sha = createHash('sha256').update(bytes).digest('hex'), backboneSha = 'a'.repeat(64);
  const manifest = { format: 'cognitive-action-value-v2', hidden: 2, bottleneck: 1, goalSchema: 'task-goal4-v1',
    candidateProfile: collapsed ? 'act-kind-collapsed-v1' : 'act-kind-v1',
    taskTarget: { kind: 'same-goal-monte-carlo', halfLifeMs: 60000, targetScale: 1 },
    physiologyTarget: { kind: 'continuous-physiology-v1', halfLifeMs: 1200000, horizonMs: 2400000, targetScale: 2 },
    supportedTaskOptions: ['SPEAK', 'ACT'], supportedPhysiologyOptions: ['ACT', 'REST'],
    ...(continuation ? { continuationTaskProfile: ACTION_VALUE_V2_CONTINUATION_PROFILE, supportedContinuationOptions: ['ACT'] } : {}),
    backbone: { format: 'affect-live-n2', physiologyProfile: 'P16-v1', manifestSha256: 'b'.repeat(64), weightsSha256: backboneSha }, weightsSha256: sha };
  return { manifest, bytes, sha, w: loadActionValueV2(manifest, bytes, sha), h: { atMs: 1000, weightsSha256: backboneSha, topHidden: [0, 0] } };
}
test('same hidden and legal ACT subtype distinguish values; null goal retains only physiology', () => {
  const f = fixture(), read = (act: 'READ_MAIL' | 'ENTER_SLEEP', g: typeof goal | null = goal) =>
    readActionValuesV2(f.w, f.h, { goal: g, candidates: [{ option: 'ACT', act }] });
  const sleep = read('ENTER_SLEEP'), mail = read('READ_MAIL');
  assert.ok(sleep.task!.ACT > 0 && sleep.physiology.ACT < 0);
  assert.ok(mail.task!.ACT < 0 && mail.physiology.ACT > 0);
  const absent = read('ENTER_SLEEP', null); assert.equal(absent.task, null);
  assert.equal(absent.physiology.ACT, sleep.physiology.ACT); assert.equal(absent.combined.ACT, absent.physiology.ACT);
  assert.equal(sleep.physiology.SPEAK, 0); assert.equal(sleep.combined.REST, 0);
  assert.deepEqual(f.h.topHidden, [0, 0]); assert.equal(f.h.atMs, 1000);
});
test('collapsed ACT keeps identical tensors and cannot identify subtype', () => {
  const f = fixture(true); assert.deepEqual(f.bytes, fixture().bytes);
  const read = (act: 'READ_MAIL' | 'ENTER_SLEEP') => readActionValuesV2(f.w, f.h, { goal, candidates: [{ option: 'ACT', act }] });
  assert.deepEqual(read('READ_MAIL'), read('ENTER_SLEEP'));
});
test('closed loader and candidate contracts reject forged weights, missing payload kind and wrong backbone', () => {
  const f = fixture(), context: ActionValueV2Context = { goal, candidates: [{ option: 'ACT', act: 'ENTER_SLEEP' }] };
  assert.throws(() => readActionValuesV2({ ...f.w }, f.h, context));
  assert.throws(() => readActionValuesV2(f.w, { ...f.h, weightsSha256: 'c'.repeat(64) }, context));
  assert.throws(() => readActionValuesV2(f.w, f.h, { goal, candidates: [{ option: 'ACT', act: null }] }));
  assert.throws(() => readActionValuesV2(f.w, f.h, { goal, candidates: [{ option: 'REST', act: 'ENTER_SLEEP' }] }));
  assert.throws(() => readActionValuesV2(f.w, f.h, { goal, candidates: [...context.candidates, ...context.candidates] }));
  assert.throws(() => loadActionValueV2({ ...f.manifest, physiologyTarget: { ...f.manifest.physiologyTarget, targetScale: 1 } }, f.bytes, f.sha));
  assert.throws(() => loadActionValueV2({ ...f.manifest, backbone: { ...f.manifest.backbone, physiologyProfile: null } }, f.bytes, f.sha));
  const bytes = Buffer.from(f.bytes); bytes.writeFloatLE(NaN, 0);
  const sha = createHash('sha256').update(bytes).digest('hex');
  assert.throws(() => loadActionValueV2({ ...f.manifest, weightsSha256: sha }, bytes, sha));
});

test('explicit future-goal head stays valid with null goal; sum clips only after all three components', () => {
  const f = fixture(false, true), context: ActionValueV2Context = { goal, candidates: [{ option: 'ACT', act: 'ENTER_SLEEP' }] };
  const full = readActionValuesV2(f.w, f.h, context), free = readActionValuesV2(f.w, f.h, { ...context, goal: null });
  assert.ok(full.continuation!.ACT > 0 && full.task!.ACT + full.physiology.ACT + full.continuation!.ACT > 1);
  assert.equal(full.combined.ACT, 1); assert.equal(free.task, null);
  assert.equal(free.continuation!.ACT, full.continuation!.ACT); assert.equal(free.physiology.ACT, full.physiology.ACT);
  assert.equal(free.combined.ACT, Math.min(1, free.continuation!.ACT + free.physiology.ACT));
  assert.equal(full.continuation!.REST, 0); assert.deepEqual(f.h.topHidden, [0, 0]);
  const legacy = fixture(); assert.equal(Object.hasOwn(readActionValuesV2(legacy.w, legacy.h, context), 'continuation'), false);
  assert.equal(Object.hasOwn(legacy.w.manifest, 'continuationTaskProfile'), false);
  assert.equal(actionValueV2TensorLayout(16, 16, ACTION_VALUE_V2_CONTINUATION_PROFILE).at(-1)!.offset
    + actionValueV2TensorLayout(16, 16, ACTION_VALUE_V2_CONTINUATION_PROFILE).at(-1)!.length
    - actionValueV2TensorLayout(16, 16).at(-1)!.offset - actionValueV2TensorLayout(16, 16).at(-1)!.length, 17);
});
test('third head requires the explicit profile, exact support and matching tensor length', () => {
  const full = fixture(false, true), legacy = fixture();
  for (const profile of [null, undefined, 'future-goals-unbounded']) {
    assert.throws(() => loadActionValueV2({ ...full.manifest, continuationTaskProfile: profile }, full.bytes, full.sha));
  }
  assert.throws(() => loadActionValueV2({ ...legacy.manifest, weightsSha256: full.sha }, full.bytes, full.sha));
  assert.throws(() => loadActionValueV2({ ...full.manifest, weightsSha256: legacy.sha }, legacy.bytes, legacy.sha));
  assert.throws(() => loadActionValueV2({ ...full.manifest, supportedContinuationOptions: [] }, full.bytes, full.sha));
  let reads = 0;
  const getter = { ...full.manifest, get continuationTaskProfile() { reads++; return ACTION_VALUE_V2_CONTINUATION_PROFILE; } };
  assert.throws(() => loadActionValueV2(getter, full.bytes, full.sha)); assert.equal(reads, 0);
});
