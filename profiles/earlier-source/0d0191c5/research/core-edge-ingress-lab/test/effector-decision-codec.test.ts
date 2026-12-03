import assert from 'node:assert/strict';
import { test } from 'node:test';
import { COGNITIVE_DECISION_V5, decodeDecisionV5, selectDecision } from '../src/effector-decision-codec.ts';
import { checkPrompt } from '../src/prompt-check.ts';
import { both, readItem, say, silent, write } from './fixtures.ts';

const z = { THINK: 0, RECALL: 0, SPEAK: 2, ASK: 0, ACT: 0, REST: 0, SILENT: 0 };
const raw = (payloads: unknown, version = 5) => JSON.stringify({ version, z, payloads });

test('S2-3: SPEAK carries a mode; SAY, WRITE and BOTH each decode with exactly their fields', () => {
  assert.deepEqual(decodeDecisionV5(say('你好'))?.payloads.SPEAK, { mode: 'SAY', say: '你好' });
  assert.deepEqual(decodeDecisionV5(write('收到'))?.payloads.SPEAK, { mode: 'WRITE', write: '收到' });
  assert.deepEqual(decodeDecisionV5(both('我看完了。', '信我读完了。'))?.payloads.SPEAK, { mode: 'BOTH', say: '我看完了。', write: '信我读完了。' });
  assert.ok(decodeDecisionV5(raw({ ASK: { mode: 'SAY', say: '你是说三点吗？', purpose: 'clarify_input' } })));
  assert.ok(decodeDecisionV5(readItem('2')));
  assert.deepEqual(decodeDecisionV5(raw({ SPEAK: { mode: 'SAY', say: 'おかえり。', lang: 'ja' } }))?.payloads.SPEAK, { mode: 'SAY', say: 'おかえり。', lang: 'ja' });
  assert.deepEqual(decodeDecisionV5(raw({ ACT: { action: 'RETAIN_COMMITMENT', selectedId: 'commitment-' + 'x'.repeat(100) } }))?.payloads.ACT,
    { action: 'RETAIN_COMMITMENT', selectedId: 'commitment-' + 'x'.repeat(100) }, 'V4 selectedId, 128 bytes');
});

test('S2-3: mismatched or ambiguous output payloads are not accepted', () => {
  assert.equal(decodeDecisionV5(raw({ SPEAK: { mode: 'SAY', say: 'a', write: 'b' } })), null);
  assert.equal(decodeDecisionV5(raw({ SPEAK: { mode: 'BOTH', say: 'a' } })), null);
  assert.equal(decodeDecisionV5(raw({ SPEAK: { mode: 'SING', say: 'a' } })), null);
  assert.equal(decodeDecisionV5(raw({ SPEAK: { text: 'a' } })), null, 'the V4 single-text SPEAK is gone');
  assert.equal(decodeDecisionV5(raw({ SPEAK: { mode: 'SAY', say: '   ' } })), null);
  assert.equal(decodeDecisionV5(raw({ ACT: { action: 'READ_MAIL', item: '1' } })), null);
  assert.equal(decodeDecisionV5(raw({ ACT: { action: 'READ', selectedId: '1' } })), null);
  assert.equal(decodeDecisionV5(raw({ SPEAK: { mode: 'WRITE', write: 'x', lang: 'zh' } })), null, 'writing has no spoken language');
  assert.equal(decodeDecisionV5(raw({ SPEAK: { mode: 'SAY', say: 'x', lang: 'Chinese please' } })), null);
  assert.equal(decodeDecisionV5(raw({ SPEAK: { mode: 'WRITE', write: 'a'.repeat(4097) } })), null, 'Core chat limit: 4096 units');
  assert.equal(decodeDecisionV5(raw({}, 4)), null);
  assert.equal(decodeDecisionV5(raw({ OTHER: {} })), null);
  assert.equal(decodeDecisionV5(JSON.stringify({ version: 5, z: { ...z, SPEAK: 5 }, payloads: {} })), null);
  // Duplicate keys are refused, not merged by JSON.parse.
  assert.equal(decodeDecisionV5('{"version":5,"z":{"THINK":0,"RECALL":0,"SPEAK":0,"ASK":0,"ACT":0,"REST":0,"SILENT":0,"SILENT":1},"payloads":{}}'), null);
});

test('selection: highest score among present payloads; quiet wins ties; an unoffered item is never redirected', () => {
  assert.equal(selectDecision(decodeDecisionV5(silent()), new Set()).kind, 'quiet');
  const s = selectDecision(decodeDecisionV5(both('说', '写')), new Set());
  assert.ok(s.kind === 'output' && s.utterance.mode === 'BOTH');
  assert.deepEqual(selectDecision(decodeDecisionV5(readItem('3')), new Set(['1', '2'])), { kind: 'refused', code: 'ITEM_NOT_OFFERED' });
  assert.deepEqual(selectDecision(decodeDecisionV5(readItem('2')), new Set(['1', '2'])), { kind: 'read', option: 'ACT', item: '2' });
  assert.deepEqual(selectDecision(null, new Set()), { kind: 'refused', code: 'INVALID_DECISION' });
  const tie = JSON.stringify({ version: 5, z: { THINK: 0, RECALL: 0, SPEAK: 1, ASK: 0, ACT: 0, REST: 0, SILENT: 1 }, payloads: { SPEAK: { mode: 'SAY', say: 'x' } } });
  assert.equal(selectDecision(decodeDecisionV5(tie), new Set()).kind, 'quiet');
});

test('G-2: the V5 action format itself carries no channel, host, transport or assistant sentence', () => {
  assert.deepEqual(checkPrompt([{ role: 'system', content: COGNITIVE_DECISION_V5 }]), []);
});
