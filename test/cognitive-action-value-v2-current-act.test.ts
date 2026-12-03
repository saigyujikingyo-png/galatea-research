import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { ACTION_VALUE_V2_AVAILABLE_ACT_PROFILE, ACTION_VALUE_V2_CONTINUATION_PROFILE,
  actionValueV2TensorLayout, loadActionValueV2, readActionValuesV2 } from '../src/cognitive-action-value-v2.ts';
import type { ActionValueV2Candidate, ActionValueV2Context, ActionValueV2Manifest } from '../src/cognitive-action-value-v2.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
const goal = { id: 'current-visible-goal', revision: 1, values: [1, .5, .4, .3] as const };
const profile = ACTION_VALUE_V2_AVAILABLE_ACT_PROFILE;
function fixture(candidateProfile: ActionValueV2Manifest['candidateProfile'] = profile, continuation = true) {
  const layout = actionValueV2TensorLayout(2, 1, continuation ? ACTION_VALUE_V2_CONTINUATION_PROFILE : undefined);
  const bytes = Buffer.alloc(layout.reduce((n, row) => n + row.length, 0) * 4);
  const set = (name: string, i: number, value: number) => bytes.writeFloatLE(value, 4 * (layout.find(row => row.name === name)!.offset + i));
  set('hidden.weight', 9, .25); // SPEAK remains distinct through option7.
  set('hidden.weight', 14, -1); set('hidden.weight', 15, .5); set('hidden.weight', 16, 1);
  set('out.weight', 0, .5); set('out.weight', 1, -.25); if (continuation) set('out.weight', 2, .75);
  const sha = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format: 'cognitive-action-value-v2', hidden: 2, bottleneck: 1, goalSchema: 'task-goal4-v1', candidateProfile,
    taskTarget: { kind: 'same-goal-monte-carlo', halfLifeMs: 60000, targetScale: 1 },
    physiologyTarget: { kind: 'continuous-physiology-v1', halfLifeMs: 1200000, horizonMs: 2400000, targetScale: 2 },
    supportedTaskOptions: [...DECISION_OPTIONS], supportedPhysiologyOptions: [...DECISION_OPTIONS],
    ...(continuation ? { continuationTaskProfile: ACTION_VALUE_V2_CONTINUATION_PROFILE, supportedContinuationOptions: [...DECISION_OPTIONS] } : {}),
    backbone: { format: 'affect-live-n2', physiologyProfile: 'P16-v1', manifestSha256: 'b'.repeat(64), weightsSha256: 'a'.repeat(64) }, weightsSha256: sha };
  return { bytes, manifest, sha, w: loadActionValueV2(manifest, bytes, sha),
    h: { atMs: 1000, weightsSha256: 'a'.repeat(64), topHidden: [0, 0] } };
}
function context(act: ActionValueV2Candidate['act'], currentGoal: typeof goal | null = goal): ActionValueV2Context {
  return { goal: currentGoal, candidates: [{ option: 'SPEAK', act: null },
    ...(act === null ? [] : [{ option: 'ACT' as const, act }]), { option: 'REST', act: null }] };
}

test('available ACT changes non-ACT values from the complete current set, preserving option7', () => {
  const f = fixture(), sleep = readActionValuesV2(f.w, f.h, context('ENTER_SLEEP'));
  const mail = readActionValuesV2(f.w, f.h, context('READ_MAIL'));
  assert.equal(sleep.task!.SPEAK, Math.tanh(.5 * Math.tanh(1.25)));
  assert.equal(mail.task!.SPEAK, Math.tanh(.5 * Math.tanh(-.75)));
  assert.notEqual(sleep.task!.SPEAK, sleep.task!.ACT);
  assert.equal(sleep.continuation!.REST, Math.tanh(.75 * Math.tanh(1)));
  const free = readActionValuesV2(f.w, f.h, context('ENTER_SLEEP', null));
  assert.equal(free.task, null); assert.deepEqual(free.physiology, sleep.physiology);
  assert.deepEqual(free.continuation, sleep.continuation);
  assert.equal(free.combined.SPEAK, free.physiology.SPEAK + free.continuation!.SPEAK);
});

test('candidate ordering is irrelevant and absence of ACT gives three zeros', () => {
  const f = fixture(), c = context('RETAIN_OTHER'), before = JSON.stringify(c);
  const first = readActionValuesV2(f.w, f.h, c);
  assert.deepEqual(readActionValuesV2(f.w, f.h, { ...c, candidates: [...c.candidates].reverse() }), first);
  assert.equal(JSON.stringify(c), before); assert.deepEqual(f.h.topHidden, [0, 0]);
  const none = readActionValuesV2(f.w, f.h, context(null));
  assert.equal(none.task!.SPEAK, Math.tanh(.5 * Math.tanh(.25)));
  assert.equal(none.combined.REST, 0); assert.equal(none.combined.ACT, 0);
  assert.deepEqual(readActionValuesV2(f.w, f.h, { goal: null, candidates: [] }).combined,
    Object.fromEntries(DECISION_OPTIONS.map(option => [option, 0])));
});

test('the entire current set is rejected before any value arithmetic, including a bad final row', () => {
  const f = fixture(), speak = { option: 'SPEAK', act: null };
  const invalid: unknown[] = [
    [speak, { option: 'ACT', act: null }], [speak, { option: 'ACT', act: 'FUTURE_SLEEP' }],
    [speak, { option: 'REST', act: 'ENTER_SLEEP' }], [speak, { option: 'ACT', act: 'READ_MAIL', future: true }],
    [speak, { option: 'ACT', act: 'READ_MAIL' }, { option: 'ACT', act: 'ENTER_SLEEP' }],
    [speak, speak], [speak, { option: 'OTHER', act: null }], [speak, new Proxy({ option: 'ACT', act: 'READ_MAIL' }, {})],
  ];
  let accessorReads = 0;
  invalid.push([speak, { option: 'ACT', get act() { accessorReads++; return 'ENTER_SLEEP'; } }]);
  const original = Math.tanh; let arithmeticReads = 0;
  Math.tanh = x => { arithmeticReads++; return original(x); };
  try {
    for (const candidates of invalid) assert.throws(() => readActionValuesV2(f.w, f.h,
      { goal, candidates } as ActionValueV2Context), /ACTION_VALUE_V2_INPUT/);
  } finally { Math.tanh = original; }
  assert.equal(arithmeticReads, 0); assert.equal(accessorReads, 0);
});

test('both legacy profiles keep their exact scalar arithmetic, layout, native bytes and output shape', () => {
  for (const continuation of [false, true]) for (const legacy of ['act-kind-v1', 'act-kind-collapsed-v1'] as const) {
    const f = fixture(legacy, continuation), current = fixture(profile, continuation);
    assert.deepEqual(f.bytes, current.bytes); assert.equal(f.sha, current.sha);
    assert.deepEqual({ ...current.manifest, candidateProfile: legacy }, f.manifest);
    for (const kind of ['READ_MAIL', 'RETAIN_OTHER', 'ENTER_SLEEP'] as const) {
      const r = readActionValuesV2(f.w, f.h, context(kind));
      assert.equal(r.task!.SPEAK, Math.tanh(.5 * Math.tanh(.25)));
      assert.equal(r.physiology.SPEAK, Math.tanh(-.25 * Math.tanh(.25)));
      const a = legacy === 'act-kind-collapsed-v1' ? 0 : kind === 'READ_MAIL' ? -1 : kind === 'RETAIN_OTHER' ? .5 : 1;
      assert.equal(r.task!.ACT, Math.tanh(.5 * Math.tanh(a)));
      assert.equal(Object.hasOwn(r, 'continuation'), continuation);
      if (continuation) assert.equal(r.continuation!.ACT, Math.tanh(.75 * Math.tanh(a)));
    }
  }
  const layout = actionValueV2TensorLayout(16, 16, ACTION_VALUE_V2_CONTINUATION_PROFILE);
  assert.equal(layout.reduce((sum, row) => sum + row.length, 0), 563);
});

test('only the explicit new profile is admitted; no new manifest field or backbone permission', () => {
  const f = fixture(); assert.equal(f.w.manifest.candidateProfile, profile);
  for (const candidateProfile of [null, undefined, 'available-act-kind-v2'])
    assert.throws(() => loadActionValueV2({ ...f.manifest, candidateProfile }, f.bytes, f.sha));
  assert.throws(() => loadActionValueV2({ ...f.manifest, futureAct: 'ENTER_SLEEP' }, f.bytes, f.sha));
  assert.throws(() => readActionValuesV2(f.w, { ...f.h, weightsSha256: 'c'.repeat(64) }, context('ENTER_SLEEP')));
});