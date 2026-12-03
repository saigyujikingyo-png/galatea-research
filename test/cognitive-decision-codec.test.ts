import assert from 'node:assert/strict';
import { test } from 'node:test';
import { COGNITIVE_DECISION_V4, copyDecisionV4, decodeDecisionV4, DECISION_OPTIONS, DECISION_PROTOCOL } from '../src/cognitive-decision-codec.ts';
import { CHAT_HTTP_LIMITS } from '../src/chat-http-service.ts';
import { RAW_TEXT_HTTP_LIMITS } from '../src/raw-text-http.ts';

// Original synthetic developer fixtures only. No formal dev/sealed examples or native executors.
const z = Object.fromEntries(DECISION_OPTIONS.map(option => [option, 0]));
const wire = (payloads: unknown = {}, scores: unknown = z) => JSON.stringify({ version: 4, z: scores, payloads });

test('V4 carries all seven bounded scores and preserves zh/en/ja bounded payloads', () => {
  const payloads = { THINK: { note: '合成笔记：核对已选事项。' }, RECALL: { query: '明日の予定は？' },
    SPEAK: { text: 'A synthetic public sentence.' }, ASK: { text: 'どの予定ですか？', purpose: 'clarify_input' },
    ACT: { action: 'READ_MAIL', selectedId: 'synthetic-mail-1' } };
  const decoded = decodeDecisionV4(wire(payloads, { ...z, THINK: -4, ACT: 4 }));
  assert(decoded);
  assert.deepEqual(decoded, { version: 4, z: { ...z, THINK: -4, ACT: 4 }, payloads });
  assert(Object.isFrozen(decoded)); assert(Object.isFrozen(decoded.z)); assert(Object.isFrozen(decoded.payloads));
  for (const p of Object.values(decoded.payloads)) assert(Object.isFrozen(p));
  assert.notEqual(copyDecisionV4(decoded), decoded);
  assert.match(COGNITIVE_DECISION_V4, /hidden reasoning/);
  assert.match(COGNITIVE_DECISION_V4, /no recall limit/);
  assert.equal(DECISION_PROTOCOL, 'COGNITIVE_DECISION_V4');
});

test('absent whole payloads remain unavailable but present partial or malformed entries reject the whole wire', () => {
  assert.deepEqual(decodeDecisionV4(wire()), { version: 4, z, payloads: {} });
  for (const payloads of [null, [], { THINK: {} }, { RECALL: {} }, { SPEAK: {} },
    { ASK: { text: 'synthetic' } }, { ASK: { purpose: 'clarify_input' } },
    { ACT: { action: 'READ_MAIL' } }, { ACT: { selectedId: 'synthetic' } },
    { THINK: null }, { RECALL: false }, { SPEAK: 'synthetic' }, { ASK: [] },
    { REST: {} }, { SILENT: null }, { ACT: { action: 'SHELL', selectedId: 'synthetic' } },
    { ACT: { action: 'READ_MAIL', selectedId: 'synthetic', args: [] } },
    { RECALL: { query: 'synthetic', limit: 4 } }, { THINK: { note: 'synthetic', rationale: 'extra' } }])
    assert.equal(decodeDecisionV4(wire(payloads)), null);
  for (const purpose of ['clarify_input', 'resolve_conflict', 'clarify_commitment'])
    assert(decodeDecisionV4(wire({ ASK: { text: 'Synthetic question?', purpose } })));
  for (const purpose of ['', 'engagement', 'request_action', 1, null, {}, []])
    assert.equal(decodeDecisionV4(wire({ ASK: { text: 'synthetic', purpose } })), null);
});

test('notes and queries enforce exact Unicode byte/unit bounds without expanding recall grants', () => {
  assert(decodeDecisionV4(wire({ THINK: { note: '界'.repeat(341) + 'a' } })));
  assert.equal(decodeDecisionV4(wire({ THINK: { note: '界'.repeat(341) + 'ab' } })), null);
  assert(decodeDecisionV4(wire({ RECALL: { query: '界'.repeat(256) } })));
  assert.equal(decodeDecisionV4(wire({ RECALL: { query: 'a'.repeat(257) } })), null);
  assert(decodeDecisionV4(wire({ RECALL: { query: '🙂'.repeat(128) } })));
  for (const body of ['', ' \n\t ', '\0', 'a\0b', '\ud800', '\udfff', 0, true, {}, []]) {
    assert.equal(decodeDecisionV4(wire({ THINK: { note: body } })), null);
    assert.equal(decodeDecisionV4(wire({ RECALL: { query: body } })), null);
  }
  assert(decodeDecisionV4(wire({ THINK: { note: 'two\nlines' } })));
});

test('public text keeps the existing live text rule and ACT accepts only bounded opaque selections', () => {
  for (const option of ['SPEAK', 'ASK']) {
    const payload = (text: unknown) => ({ [option]: option === 'ASK' ? { text, purpose: 'resolve_conflict' } : { text } });
    assert(decodeDecisionV4(wire(payload('界'.repeat(CHAT_HTTP_LIMITS.textUnits)))));
    assert.equal(decodeDecisionV4(wire(payload('a'.repeat(CHAT_HTTP_LIMITS.textUnits + 1)))), null);
    // liveText permits an escaped NUL; execution gates remain the original Host's responsibility.
    assert(decodeDecisionV4(wire(payload('a\0b'))));
    for (const text of ['', ' \n ', '\ud800', 1, null, []]) assert.equal(decodeDecisionV4(wire(payload(text))), null);
  }
  for (const action of ['READ_MAIL', 'RETAIN_COMMITMENT']) {
    assert(decodeDecisionV4(wire({ ACT: { action, selectedId: 'x'.repeat(128) } })));
    for (const selectedId of ['', ' ', 'x'.repeat(129), '界'.repeat(43), 'a\nb', 'a\0b', '\ud800', 1, {}])
      assert.equal(decodeDecisionV4(wire({ ACT: { action, selectedId } })), null);
  }
});

test('logits reject missing, extra, invalid and out-of-bound values without coercion or clamping', () => {
  for (const score of [-4.001, 4.001, null, true, '0', {}, [], NaN, Infinity])
    assert.equal(decodeDecisionV4(wire({}, { ...z, SPEAK: score })), null);
  for (const option of DECISION_OPTIONS) {
    const missing = { ...z }; delete missing[option];
    assert.equal(decodeDecisionV4(wire({}, missing)), null);
  }
  assert.equal(decodeDecisionV4(wire({}, { ...z, ENTER: 0 })), null);
  assert.equal(decodeDecisionV4(wire().replace('"THINK":0', '"THINK":1e309')), null);
  assert(decodeDecisionV4(wire().replace('"THINK":0', '"THINK":-0')));
});

test('duplicate and escaped duplicate keys cannot disappear at any V4 nesting level', () => {
  const valid = wire({ ASK: { text: 'synthetic', purpose: 'clarify_input' } });
  const invalid = [valid.replace('"version":4', '"version":4,"version":4'),
    valid.replace('"THINK":0', '"THINK":0,"THINK":0'),
    valid.replace('"THINK":0', '"THINK":0,"TH\\u0049NK":0'),
    valid.replace('"text":"synthetic"', '"text":"first","text":"synthetic"'),
    valid.replace('"text":"synthetic"', '"text":"synthetic","te\\u0078t":"alias"'),
    valid.replace('"payloads":{', '"payloads":{},"payloads":{'),
    valid.replace('"ASK":{', '"ASK":{"text":"other","purpose":"clarify_input"},"ASK":{')];
  for (const raw of invalid) assert.equal(decodeDecisionV4(raw), null, raw);
  assert(decodeDecisionV4(valid.replace('"THINK":0', '"TH\\u0049NK":0')));
  const text = '"z":{"THINK":4}, escaped slash \\ and colon: data';
  assert.equal(decodeDecisionV4(wire({ SPEAK: { text } }))?.payloads.SPEAK?.text, text);
});

test('whole-wire byte cap also applies to direct copies and aggregate individually valid payloads', () => {
  const short = wire(), limit = RAW_TEXT_HTTP_LIMITS.finalBytes;
  assert(decodeDecisionV4(short + ' '.repeat(limit - short.length)));
  assert.equal(decodeDecisionV4(short + ' '.repeat(limit + 1 - short.length)), null);
  const oversized = { version: 4, z, payloads: { SPEAK: { text: '界'.repeat(3000) },
    ASK: { text: '界'.repeat(3000), purpose: 'clarify_input' } } };
  assert.equal(copyDecisionV4(oversized), null);
  assert.equal(decodeDecisionV4(JSON.stringify(oversized)), null);
  for (const raw of ['', '[]', 'null', '{}', '```json\n' + short + '\n```', short + short,
    short.replace('"version":4', '"version":3'), short.replace('"version":4', '"version":"4"'),
    short.replace('"payloads":{}', '"payloads":{},"rationale":"extra"')]) assert.equal(decodeDecisionV4(raw), null);
});

test('foreign direct values are rejected without getter, coercion or proxy effects', () => {
  let touched = 0;
  const touch = (): never => { touched++; throw new Error('FOREIGN_READ'); };
  const hostile = new Proxy({}, { get: touch, ownKeys: touch, getPrototypeOf: touch });
  for (const raw of [hostile, { toString: touch }, 1, undefined, new String(wire())]) assert.equal(decodeDecisionV4(raw), null);
  assert.equal(copyDecisionV4(hostile), null);
  assert.equal(copyDecisionV4({ version: 4, get z() { return touch(); }, payloads: {} }), null);
  assert.equal(copyDecisionV4({ version: 4, z, payloads: { THINK: { get note() { return touch(); } } } }), null);
  assert.equal(copyDecisionV4({ version: 4, z, payloads: {}, toJSON: touch }), null);
  assert.equal(touched, 0);
});
