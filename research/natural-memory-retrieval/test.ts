import assert from 'node:assert/strict';
import test from 'node:test';
import { selectNaturalMemory, NATURAL_MEMORY_RULE } from './scorer.ts';
import type { NaturalMemoryInput } from './scorer.ts';

// Artificial unit vectors prove mechanics only. These are not E5 quality results or fit/cal data.
const vector = (cosine: number) => Array.from({ length: 384 }, (_, i) => i === 0 ? cosine : i === 1 ? Math.sqrt(1 - cosine * cosine) : 0);
function input(question = '演出几点开场？', statement = '演出定于19:20开幕。'): NaturalMemoryInput {
  return { model: { id: NATURAL_MEMORY_RULE.modelId, revision: NATURAL_MEMORY_RULE.modelRevision },
    query: { text: question, embedding: vector(1), limit: 1, asOfMs: 2 * 86_400_000 },
    candidates: [statement, '阿棠练习了新的曲子。', '剧场有一架钢琴。', '观众可从南门入场。'].map((text, i) => ({
      ref: { id: 'example-' + i, revision: 1 }, text, language: 'mixed', embedding: vector(.96 - .1 * i),
      metadata: { recordedAtMs: 86_400_000, importance: null, sourceReliability: null }, validity: null })) };
}
test('same original text and five vectors: paraphrased time evidence, no fitted confidence claim', () => {
  const x = input('音乐节目几点开场？'); const original = JSON.stringify(x); const r = selectNaturalMemory(x);
  assert.equal(r.status, 'selected'); assert.deepEqual(r.selectedRef, { id: 'example-0', revision: 1 });
  assert.equal(r.requestedSlot, 'time'); assert.equal(r.evidence?.text, '19:20');
  assert.ok(r.evidence); assert.equal(r.evidence.text, x.candidates[0]!.text.slice(r.evidence.start, r.evidence.end));
  assert.equal(r.rule.calibrated, false); assert.equal(r.ranked.length, 4); assert.equal(r.providedVectors, 5);
  assert.equal(r.additionalEmbeddings, 0); assert.equal(JSON.stringify(x), original);
});
test('missing answer slot does not promote an unrelated lower-ranked fact with that slot', () => {
  const x = input('音乐节几点开始？', '音乐节明天举行。');
  const modified = { ...x, candidates: x.candidates.map((c, i) => i === 1 ? { ...c, text: '修车铺在08:30开门。' } : c) };
  const r = selectNaturalMemory(modified); assert.equal(r.reason, 'answer-slot-not-observed'); assert.equal(r.selectedRef, null);
  assert.equal(r.ranked[0]!.ref.id, 'example-0');
});
test('date and clock-time are distinct; ambiguous when may use either explicit field', () => {
  assert.equal(selectNaturalMemory(input('音乐节哪天举行？', '音乐节明天举行。')).status, 'selected');
  assert.equal(selectNaturalMemory(input('When does the festival take place?', 'The festival takes place on Sunday.')).status, 'selected');
  assert.equal(selectNaturalMemory(input('At what time does the festival start?', 'The festival is on Sunday.')).status, 'abstained');
});
test('explicit identifier and quoted subject cannot be supplied by high dense similarity', () => {
  assert.equal(selectNaturalMemory(input('Where is device F8?', 'Device F3 is under the workbench.')).reason, 'explicit-constraint-missing');
  assert.equal(selectNaturalMemory(input('“星河号”在哪里？', '晨光号在码头东侧。')).reason, 'explicit-constraint-missing');
  assert.equal(selectNaturalMemory(input('Where is device F8?', 'Device F8 is under the workbench.')).status, 'selected');
});
test('explicit color conflict and color-word boundaries', () => {
  assert.equal(selectNaturalMemory(input('白色纸鹤在哪里？', '黑色纸鹤在窗台上。')).reason, 'explicit-constraint-missing');
  assert.equal(selectNaturalMemory(input('What color is the sculpture?', 'The sculpture is made by a blacksmith.')).reason, 'answer-slot-not-observed');
  assert.equal(selectNaturalMemory(input('What color is the sculpture?', 'The sculpture is silver.')).status, 'selected');
});
test('location does not treat a date or clock adverbial as place evidence', () => {
  assert.equal(selectNaturalMemory(input('Where is the opening ceremony?', 'The ceremony starts at 11:40.')).reason, 'answer-slot-not-observed');
  assert.equal(selectNaturalMemory(input('展览在哪里？', '展览在明天开幕。')).reason, 'answer-slot-not-observed');
  assert.equal(selectNaturalMemory(input('展览在哪里？', '展览在市民艺术馆。')).status, 'selected');
});
test('quantity types preserve actual units and literal original evidence', () => {
  for (const [q, s, slot] of [
    ['剧目有多长时间？', '剧目持续两小时。', 'duration'],
    ['这块石料多重？', '石料重三公斤。', 'weight'],
    ['门票多少钱？', '门票价格为十八元。', 'price'],
    ['布景需要几盏灯？', '布景需要四盏灯。', 'count'],
    ['How many seats are available?', 'There are six seats available.', 'count'],
  ] as const) {
    const r = selectNaturalMemory(input(q, s)); assert.equal(r.requestedSlot, slot); assert.equal(r.status, 'selected', q);
    assert.equal(r.evidence!.text, s.slice(r.evidence!.start, r.evidence!.end));
  }
  assert.equal(selectNaturalMemory(input('How many people performed?', 'The performance took two hours.')).reason, 'answer-slot-not-observed');
});
test('reason, negated question and unsupported fact assertions abstain rather than infer', () => {
  for (const q of ['为什么停演？', 'Where is the instrument not stored?', 'The show is excellent.'])
    assert.equal(selectNaturalMemory(input(q)).reason, 'unsupported-question');
});
test('uncertain or negative source is not promoted to positive evidence', () => {
  for (const s of ['演出可能在19:20开始。', '演出不是19:20开始。', 'The concert might start at 7 pm.'])
    assert.equal(selectNaturalMemory(input('演出几点开始？', s)).reason, 'uncertain-or-negative-statement');
});
test('same score ambiguity abstains independent of candidate order', () => {
  const x = input(); const tied = x.candidates.map((c, i) => i === 1 ? { ...c, embedding: x.candidates[0]!.embedding, text: '演出定于20:30开幕。' } : c);
  assert.equal(selectNaturalMemory({ ...x, candidates: tied }).reason, 'ambiguous-top');
  assert.equal(selectNaturalMemory({ ...x, candidates: [...tied].reverse() }).status, 'abstained');
});
test('unique winner is invariant under all fixed cyclic candidate permutations', () => {
  const x = input();
  for (let k = 0; k < 4; k++) assert.deepEqual(selectNaturalMemory({ ...x, candidates: [...x.candidates.slice(k), ...x.candidates.slice(0, k)] }).selectedRef,
    { id: 'example-0', revision: 1 });
});
test('unknown validity is explicit; known expired or future interval vetoes without refreshing time', () => {
  const x = input(); assert.equal(selectNaturalMemory(x).knownValidity, 'unknown');
  for (const validity of [{ fromDay: 0, throughDay: 1 }, { fromDay: 3, throughDay: null }]) {
    const r = selectNaturalMemory({ ...x, candidates: x.candidates.map((c, i) => i === 0 ? { ...c, validity } : c) });
    assert.equal(r.reason, 'known-outside-validity'); assert.equal(r.selectedRef, null);
  }
});
test('an explicit original query conflict stays separate from unknown and observed zero', () => {
  const x = input();
  for (const conflictSupport of [null, 0, 1]) {
    const r = selectNaturalMemory({ ...x, query: { ...x.query, signals: [{ ref: x.candidates[0]!.ref,
      conceptAssociation: null, conflictSupport, multimodalScore: null, coverage: null, disagreement: null }] } });
    assert.equal(r.status, conflictSupport === 1 ? 'abstained' : 'selected');
  }
});
test('bad count, model, vector, text and original future record fail the original input contract', () => {
  const x = input();
  assert.throws(() => selectNaturalMemory({ ...x, candidates: x.candidates.slice(1) }), /FOUR_CANDIDATE/);
  assert.throws(() => selectNaturalMemory({ ...x, query: { ...x.query, limit: 2 } }), /SINGLE_SELECTION/);
  assert.throws(() => selectNaturalMemory({ ...x, model: { ...x.model, revision: 'other' } }), /MODEL_BINDING/);
  assert.throws(() => selectNaturalMemory({ ...x, query: { ...x.query, embedding: [1] } }));
  assert.throws(() => selectNaturalMemory({ ...x, query: { ...x.query, text: '问'.repeat(257) } }));
  assert.throws(() => selectNaturalMemory({ ...x, candidates: x.candidates.map((c, i) => i === 0 ? { ...c, metadata: { ...c.metadata, recordedAtMs: x.query.asOfMs + 1 } } : c) }), /FUTURE_RECORD/);
});
