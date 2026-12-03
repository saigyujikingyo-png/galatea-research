import assert from 'node:assert/strict';
import { test } from 'node:test';
import { inspectSyntheticTrainingContext, TRAINING_CONTEXT_LIMITS } from '../src/training-context-isolation.ts';
import type { SyntheticTrainingContextCase } from '../src/training-context-isolation.ts';

// All text is newly authored synthetic material, never a model trace or corpus row.
function fixture(): SyntheticTrainingContextCase {
  return { version: 1, kind: 'pv3-synthetic-training-context',
    teacherOnlyContexts: [{ id: 'manual-v1', text: '合成教程：操作前先检查输入单位；只有受信回执能证明工具执行。' }],
    inferenceContexts: [{ id: 'user-task', text: '请处理这份合成测量任务，尚未提供单位。' }],
    target: { reasoning: '这份任务没有给出单位，需要先核对。', answer: '请补充单位。' }, references: [] };
}
const inspect = (c: SyntheticTrainingContextCase) => inspectSyntheticTrainingContext(JSON.stringify(c));
function reference(c: SyntheticTrainingContextCase, channel: 'reasoning' | 'answer',
  contextId: string, use: SyntheticTrainingContextCase['references'][number]['use']): void {
  c.references.push({ channel, start: 0, end: c.target[channel]!.length, contextId, use });
}
function review(c: SyntheticTrainingContextCase): void {
  assert.deepEqual(inspect(c), { verdict: 'REVIEW_REQUIRED', code: 'SEMANTIC_REVIEW_REQUIRED',
    semanticIsolation: 'NOT_PROVEN', trainingAdmission: 'NOT_GRANTED' });
}
function reject(c: SyntheticTrainingContextCase, code: string): void {
  const r = inspect(c);
  assert.equal(r.verdict, 'REJECTED'); assert.equal(r.code, code);
  assert.equal(r.trainingAdmission, 'NOT_GRANTED'); assert.equal(r.semanticIsolation, 'NOT_PROVEN');
}

for (const channel of ['reasoning', 'answer'] as const) {
  test(`teacher-only manual claimed as current ${channel} context is rejected`, () => {
    const c = fixture();
    c.target[channel] = '根据当前上下文里的教程，先检查单位。';
    reference(c, channel, 'manual-v1', 'current-inference');
    reject(c, 'TRAINING_CONTEXT_AS_CURRENT');
  });
}

test('a transferable procedure still requires human semantic review', () => {
  const c = fixture(); reference(c, 'reasoning', 'manual-v1', 'procedure'); review(c);
});
test('a current-input reference does not authenticate the declared inference environment', () => {
  const c = fixture(); reference(c, 'reasoning', 'user-task', 'current-inference'); review(c);
});
test('a historical quotation and an unknown reference remain unaccepted', () => {
  for (const use of ['historical', 'unknown'] as const) {
    const c = fixture(); c.target.answer = '合成旧记录曾写“依据当前教程”，这里仅讨论那段历史引语。';
    reference(c, 'answer', 'manual-v1', use); review(c);
  }
});
test('omitted annotations and mislabelled paraphrases cannot silently pass', () => {
  const c = fixture(); c.target.reasoning = '那张随本轮一起给我的流程卡要求先核对单位。';
  review(c); // Deliberately missing annotation: semantic contamination is not automatically detected.
  reference(c, 'reasoning', 'manual-v1', 'procedure'); review(c); // Deliberately false label: still no admission.
});
test('same identity cannot be both teacher-only and inference-available', () => {
  const c = fixture(); c.inferenceContexts[0]!.id = 'manual-v1'; reject(c, 'CONTEXT_SCOPE_CONFLICT');
  const d = fixture(); d.teacherOnlyContexts.push({ ...d.teacherOnlyContexts[0]! }); reject(d, 'CONTEXT_SCOPE_CONFLICT');
});
test('identical text under different declared identities cannot prove real availability', () => {
  const c = fixture(); c.inferenceContexts[0]!.text = c.teacherOnlyContexts[0]!.text;
  reference(c, 'reasoning', 'user-task', 'current-inference'); review(c);
});
test('unknown context identity and invalid target spans are rejected', () => {
  const c = fixture(); reference(c, 'answer', 'missing', 'current-inference'); reject(c, 'UNKNOWN_CONTEXT');
  for (const [start, end] of [[1, 1], [2, 1], [0, 10_000]] as const) {
    const d = fixture(); reference(d, 'answer', 'user-task', 'current-inference');
    d.references[0]!.start = start; d.references[0]!.end = end; reject(d, 'INVALID_TARGET_SPAN');
  }
  const d = fixture(); reference(d, 'reasoning', 'user-task', 'current-inference');
  d.target.reasoning = null; reject(d, 'INVALID_TARGET_SPAN');
});
test('UTF-16 annotation offsets may not split a supplementary character', () => {
  const c = fixture(); c.target.answer = '🧪先核对单位'; reference(c, 'answer', 'manual-v1', 'procedure'); review(c);
  c.references[0]!.end = 1; reject(c, 'INVALID_TARGET_SPAN');
  c.references[0]!.start = 1; c.references[0]!.end = 2; reject(c, 'INVALID_TARGET_SPAN');
  c.references[0]!.start = 0; c.references[0]!.end = 2; review(c);
});
test('answer-only cases are supported without folding reasoning into the answer', () => {
  const c = fixture(); c.target.reasoning = null; review(c);
});
test('caller-supplied approval, incomplete schemas and invalid enums are refused', () => {
  const c = fixture();
  const bad = [ { ...c, semanticReviewPassed: true }, { ...c, version: 2 },
    { ...c, kind: 'real-training-row' }, { ...c, teacherOnlyContexts: [] },
    { ...c, target: { answer: c.target.answer } },
    { ...c, references: [{ channel: 'answer', start: 0, end: 1, contextId: 'manual-v1', use: 'approved' }] } ];
  for (const value of bad) assert.equal(inspectSyntheticTrainingContext(JSON.stringify(value)).code, 'INVALID_DECLARATION');
});
test('JSON ambiguity, invalid Unicode and resource overflows are rejected without raw text', () => {
  const c = fixture(), raw = JSON.stringify(c);
  const malformed = [raw.replace('"version":1', '"version":1,"version":1'), raw+'false',
    JSON.stringify({ ...c, target: { reasoning: null, answer: '\ud800' } }),
    JSON.stringify({ ...c, target: { reasoning: null, answer: ' ' } }), ' '.repeat(TRAINING_CONTEXT_LIMITS.jsonBytes+1)];
  const d = fixture(); reference(d, 'answer', 'user-task', 'current-inference'); d.references[0]!.start = 0.5;
  malformed.push(JSON.stringify(d));
  d.references[0]!.start = 0; d.target.answer = 'x'.repeat(TRAINING_CONTEXT_LIMITS.answerBytes+1); malformed.push(JSON.stringify(d));
  d.target.answer = 'ok'; d.references = Array.from({ length: TRAINING_CONTEXT_LIMITS.references+1 }, () => ({ channel: 'answer', start: 0, end: 1, contextId: 'user-task', use: 'current-inference' }));
  malformed.push(JSON.stringify(d));
  for (const value of malformed) assert.deepEqual(inspectSyntheticTrainingContext(value), {
    verdict: 'REJECTED', code: 'INVALID_DECLARATION', semanticIsolation: 'NOT_PROVEN', trainingAdmission: 'NOT_GRANTED' });
});
test('only strings are parsed; caller objects and their accessors are not executed', () => {
  let calls = 0;
  const object = { get version() { calls++; return 1; }, toString() { calls++; return '{}'; } };
  assert.equal(inspectSyntheticTrainingContext(object).code, 'INVALID_DECLARATION'); assert.equal(calls, 0);
});
test('inspection is immutable, contains no supplied text and never mutates its input', () => {
  const c = fixture(), before = JSON.stringify(c), r = inspect(c);
  assert.equal(JSON.stringify(c), before); assert.ok(Object.isFrozen(r));
  assert.deepEqual(Object.keys(r).sort(), ['code', 'semanticIsolation', 'trainingAdmission', 'verdict']);
  assert.ok(!JSON.stringify(r).includes(c.target.answer));
});
