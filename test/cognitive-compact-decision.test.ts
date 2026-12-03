import assert from 'node:assert/strict';
import test from 'node:test';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { COGNITIVE_DECISION_V5, COGNITIVE_DECISION_V5_RESPONSE_FORMAT, decodeDecisionV5WithDiagnostic } from '../src/cognitive-effector-decision.ts';
import { COGNITIVE_DECISION_V6, COGNITIVE_DECISION_V6_VISUAL, compactDecisionResponseFormat, decodeCompactDecisionV6 } from '../src/cognitive-compact-decision.ts';
import { COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT, decodeVisualDecisionV5 } from '../src/visual-glance-decision.ts';
import { RAW_TEXT_HTTP_LIMITS } from '../src/raw-text-http.ts';

const z = [-4, -.125, 4, 0, 2, -2, 1];
const wire = (payloads: unknown = {}, scores: unknown = z) => JSON.stringify({ version: 6, z: scores, payloads });
const old = (payloads: unknown = {}) => JSON.stringify({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map((key, index) => [key, z[index]])), payloads });

test('V6 preserves every original payload and exact score-to-option mapping', () => {
  for (const payloads of [
    {}, { THINK: { note: 'Synthetic thought.' } }, { RECALL: { query: '合成记忆' } },
    { SPEAK: { mode: 'SAY', say: '合成の声', lang: 'ja', prosody: { rate: .2, energy: -.2 }, priority: 'urgent' } },
    { SPEAK: { mode: 'WRITE', write: 'Synthetic\u0000writing' } },
    { SPEAK: { mode: 'BOTH', say: 'Spoken.', write: 'Written.' } },
    { ASK: { mode: 'SAY', say: 'Which?', purpose: 'clarify_input' } },
    { ACT: { action: 'READ', item: 'item-1' } },
    { ACT: { action: 'RETAIN_COMMITMENT', selectedId: 'activity-1' } },
  ]) {
    const expected = decodeDecisionV5WithDiagnostic(old(payloads));
    assert(expected.decision);
    const actual = decodeCompactDecisionV6(wire(payloads));
    assert.deepEqual(actual.decision, expected.decision);
    assert.equal(actual.visualAction, null);
    assert(Object.isFrozen(actual.decision)); assert(Object.isFrozen(actual.decision.z));
    assert(Object.isFrozen(actual.decision.payloads));
  }
});

test('V6 visual actions reuse original visual capture and cannot enter ordinary grammar', () => {
  for (const action of [{ action: 'LOOK' }, { action: 'LOOK', gaze: { x: 0, y: 1, zoom: 8 } },
    { action: 'SET_GAZE', gaze: { x: .5, y: .5, zoom: 1 } }, { action: 'OPEN_EYES' }, { action: 'CLOSE_EYES' }]) {
    assert.deepEqual(decodeCompactDecisionV6(wire({ ACT: action }), true), decodeVisualDecisionV5(old({ ACT: action })));
    assert.equal(decodeCompactDecisionV6(wire({ ACT: action })).decision, null);
  }
  assert.equal(decodeCompactDecisionV6(wire({ ACT: { action: 'LOOK', gaze: { x: 2, y: 0, zoom: 1 } } }), true).decision, null);
});

test('wire versions are explicit in both directions and scores are exactly seven bounded numbers', () => {
  assert.equal(decodeCompactDecisionV6(old()).diagnostic.reason, 'VERSION');
  assert.equal(decodeDecisionV5WithDiagnostic(wire()).decision, null);
  for (const scores of [[], z.slice(1), [...z, 0], {}, null, ['0', ...z.slice(1)], [null, ...z.slice(1)],
    [4.01, ...z.slice(1)], [-4.01, ...z.slice(1)], [{}, ...z.slice(1)]]) {
    assert.equal(decodeCompactDecisionV6(wire({}, scores)).diagnostic.reason, 'SCORES');
  }
  assert.equal(decodeCompactDecisionV6('{"version":6,"z":[1e400,0,0,0,0,0,0],"payloads":{}}').decision, null);
  assert.equal(decodeCompactDecisionV6(wire({ REST: null })).decision, null);
  assert.equal(decodeCompactDecisionV6(wire({ SPEAK: { mode: 'WRITE', write: 'x', say: 'y' } })).decision, null);
});

test('normalization cannot hide duplicate keys, overwritten subtrees or malformed original bytes', () => {
  const samples = [
    '{"version":6,"version":6,"z":[0,0,0,0,0,0,0],"payloads":{}}',
    '{"version":6,"z":[0,0,0,0,0,0,0],"z":[1,0,0,0,0,0,0],"payloads":{}}',
    '{"version":6,"z":[0,0,0,0,0,0,0],"payloads":{"SPEAK":{"mode":"SAY","say":"x","s\\u0061y":"y"}}}',
    '{"version":6,"z":[0,0,0,0,0,0,0],"payloads":{"SPEAK":{"mode":"SAY","say":"x"},"SPEAK":{"mode":"SAY","say":"y"}}}',
  ];
  for (const raw of samples) {
    const result = decodeCompactDecisionV6(raw, true);
    assert.equal(result.decision, null); assert.equal(result.diagnostic.reason, 'DUPLICATE_FIELD');
  }
  for (const raw of [null, 6, {}, '', 'null', '[]', wire() + wire(), wire().slice(0, -1),
    wire().replace('"payloads":{}', '"payloads":{},"extra":0'), ' '.repeat(RAW_TEXT_HTTP_LIMITS.finalBytes) + wire(),
    wire({ SPEAK: { mode: 'SAY', say: '\ud800' } })]) assert.equal(decodeCompactDecisionV6(raw).decision, null);
});

test('V6 changes only the version and score schema, retaining ordinary and visual payload schemas', () => {
  for (const visual of [false, true]) {
    const base = visual ? COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT : COGNITIVE_DECISION_V5_RESPONSE_FORMAT;
    const format = compactDecisionResponseFormat(visual);
    const fields = format.json_schema.schema.properties as Record<string, any>;
    assert.deepEqual(JSON.parse(JSON.stringify(fields.z)), { type: 'array', minItems: 7, maxItems: 7, items: { type: 'number', minimum: -4, maximum: 4 } });
    assert.equal(fields.version.const, 6);
    assert.deepEqual(fields.payloads, (base.json_schema.schema.properties as Record<string, unknown>).payloads);
    assert(Object.isFrozen(format)); assert(Object.isFrozen(fields.z));
  }
  assert(COGNITIVE_DECISION_V5.includes('"version":5'));
  assert(COGNITIVE_DECISION_V6.includes('"version":6,"z":[0,0,0,0,0,0,0]'));
  assert(COGNITIVE_DECISION_V6.includes(DECISION_OPTIONS.join(', ')));
  assert(COGNITIVE_DECISION_V6_VISUAL.includes('SET_GAZE'));
});
