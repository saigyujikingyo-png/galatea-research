import assert from 'node:assert/strict';
import { test } from 'node:test';
import { checkEffectorCommand, decodeEdgeRecord, EDGE_IFACE } from '../src/edge-percept-contract.ts';
import { errorCode } from '../src/sensory-validation.ts';
import { arrival, BODY, eventOnly, heard, nextNonce, playback, readResult, receipt, SESSION } from './fixtures.ts';

const code = (input: unknown): string => { try { decodeEdgeRecord(input); return 'OK'; } catch (e) { return errorCode(e); } };
const cmd = (action: string) => ({ action, nonce: nextNonce() });

test('S2-1: a heard to_her final decodes into a fresh frozen copy with every percept field', () => {
  const input = heard();
  const record = decodeEdgeRecord(input);
  assert.equal(record.kind, 'observed');
  assert.ok(Object.isFrozen(record));
  if (record.kind !== 'observed') return;
  assert.equal(record.stage, 'final');
  assert.equal(record.content, '今天下午三点开会。');
  assert.deepEqual(record.alternatives, [{ content: '今天下午四点开会。', confidence: 0.15 }]);
  assert.deepEqual(record.speaker_hyp, { label: 'v1', confidence: 0.91 });
  (input.alternatives as unknown[]).length = 0;
  assert.equal(record.alternatives.length, 1, 'later mutation of the input does not reach the decoded copy');
});

test('S2-1: hearing is forced but closed: malformed and forbidden shapes are refused with stable codes', () => {
  assert.equal(code({ ...heard(), extra: 1 }), 'SHAPE');
  assert.equal(code({ ...heard(), iface: 'edge-perception/0.2' }), 'IFACE_VERSION');
  assert.equal(code(heard({ sense: 'text_channel' })), 'TEXT_IS_NOT_A_SENSE');
  assert.equal(code(heard({ kind: 'predicted' })), 'UNSUPPORTED_EPISTEMIC_KIND');
  assert.equal(code(heard({ confidence: 1.2 })), 'CONFIDENCE');
  assert.equal(code(heard({ t_start: 12, t_end: 11 })), 'TIME');
  assert.equal(code(heard({ content: null, confidence: null })), 'TEXT_RECORD_WITHOUT_CONTENT');
  assert.equal(code(heard({ stage: 'partial' })), 'PARTIAL_WITHOUT_SEGMENT');
  assert.equal(code(heard({ stage: 'partial', segment: 3, addressed: { value: 'unknown', confidence: 0.5 } })), 'PARTIAL_NOT_TO_HER');
  assert.equal(code(heard({ track_id: 'v1​' })), 'LABEL', 'zero-width characters are refused in labels');
  const getter = heard(); Object.defineProperty(getter, 'content', { get: () => 'x', enumerable: true });
  assert.equal(code(getter), 'SHAPE');
  let trapped = false;
  assert.equal(code(new Proxy(heard(), { getOwnPropertyDescriptor: () => { trapped = true; return undefined; } })), 'SHAPE');
  assert.equal(trapped, false, 'no proxy trap runs before the refusal');
});

test('S2-1 / v0.3 §1: speech not addressed to her carries no words, in any field', () => {
  assert.equal(code(eventOnly()), 'OK');
  assert.equal(code(eventOnly({ content: '他们在说机场' })), 'EVENT_ONLY_CARRIES_TEXT');
  assert.equal(code(eventOnly({ alternatives: [{ content: '机场', confidence: 0.4 }] })), 'EVENT_ONLY_CARRIES_TEXT');
  assert.equal(code(heard({ addressed: { value: 'other', confidence: 0.9 } })), 'THIRD_PARTY_TEXT');
});

test('v0.3 §2: a text arrival is a cue without a body; a sender label cannot carry a preview', () => {
  assert.equal(code(arrival()), 'OK');
  for (const key of ['text', 'content', 'body', 'preview', 'snippet', 'subject'])
    assert.equal(code({ ...arrival(), [key]: '正文' }), 'ARRIVAL_CARRIES_BODY', key);
  assert.equal(code(arrival({ sender_label: '妈妈：今晚八点老地方见' })), 'SENDER_LABEL');
  assert.equal(code(arrival({ sender_label: 'Mom | see you at 8' })), 'SENDER_LABEL');
  assert.equal(code(arrival({ sender_label: '一个很长很长很长很长很长很长的发件人名字' })), 'SENDER_LABEL', 'more than 32 bytes');
  assert.equal(code(arrival({ sender_label: '小林‮' })), 'SENDER_LABEL', 'bidi controls are refused');
});

test('reading results are consistent ranges with a real reading cost; an empty message reads as nothing', () => {
  const command = { ...cmd('read-1'), device: 'chat', item: 'msg-a', from: 0 };
  assert.equal(code(readResult(command, '你好，周末一起去公园吧。', 12)), 'OK');
  assert.equal(code(readResult(command, '你好，周末一起去公园吧。', 6)), 'OK');
  assert.equal(code(readResult(command, '你好，周末一起去公园吧。', 6, { interrupted_by: null })), 'INTERRUPTED_BY');
  assert.equal(code(readResult(command, '你好，周末一起去公园吧。', 6, { upto: 7 })), 'READ_RANGE');
  assert.equal(code(readResult(command, '你好，周末一起去公园吧。', 12, { read_s: 0.01 })), 'READ_TOO_FAST');
  assert.equal(code(readResult(command, '', 0, { total: 0, complete: true, interrupted_by: null })), 'OK');
  assert.equal(code(readResult(command, '你好', 2, { nonce: 'not-a-nonce' })), 'NONCE');
});

test('effector reports and commands are closed too, and every report carries a nonce', () => {
  const c = cmd('say-1');
  assert.equal(code(playback(c, 5, 6)), 'PLAYBACK');
  assert.equal(code(playback(c, 5, 3, { complete: true })), 'PLAYBACK');
  const missing = playback(c, 5, 5); delete missing.nonce;
  assert.equal(code(missing), 'SHAPE');
  assert.equal(code(receipt(c, 'unsent', 'UNKNOWN', 'stopped')), 'RECEIPT');
  assert.equal(code(receipt(c, 'sent', null)), 'RECEIPT');
  assert.equal(code(receipt(c, 'handed_over', 'UNKNOWN')), 'OK');
  const base = { iface: EDGE_IFACE, body_id: BODY.body_id, session: SESSION, action: 'say-1', nonce: nextNonce() } as const;
  assert.throws(() => checkEffectorCommand({ ...base, kind: 'say', text: '长'.repeat(400), lang: null }), /SAY_TEXT/u);
  assert.throws(() => checkEffectorCommand({ ...base, kind: 'write', device: 'chat', text: 'a'.repeat(4097) }), /WRITE_TEXT/u);
  assert.throws(() => checkEffectorCommand({ ...base, nonce: 'x', kind: 'say', text: '你好', lang: null }), /NONCE/u);
});
