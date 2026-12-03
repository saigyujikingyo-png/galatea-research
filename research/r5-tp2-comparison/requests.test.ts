import test from 'node:test';
import assert from 'node:assert/strict';
import { buildRequestFixture, decodeCoreResult, decodeJsonl } from './requests.ts';
import type { WireVersion } from './requests.ts';
import { COGNITIVE_DECISION_V5, COGNITIVE_DECISION_V5_RESPONSE_FORMAT,
  decodeDecisionV5WithDiagnostic } from '../../src/cognitive-effector-decision.ts';
import { COGNITIVE_DECISION_V6, compactDecisionResponseFormat,
  decodeCompactDecisionV6 } from '../../src/cognitive-compact-decision.ts';
import { DECISION_OPTIONS } from '../../src/cognitive-decision-codec.ts';
import { RAW_TEXT_HTTP_LIMITS } from '../../src/raw-text-http.ts';

const Z = [-1, -2, 2, 0, -3, -1, -2];
const PAYLOADS = { THINK: { note: 'Synthetic private possibility.' },
  SPEAK: { mode: 'SAY', say: 'Synthetic reply.', lang: 'en-GB' } };
function raw(wire: WireVersion, payloads: unknown = PAYLOADS, z: readonly number[] = Z): string {
  return JSON.stringify({ version: wire,
    z: wire === 5 ? Object.fromEntries(DECISION_OPTIONS.map((name, i) => [name, z[i]])) : z, payloads });
}
function text(value: unknown): string {
  assert.ok(typeof value === 'string', 'The fixed fixture must remain text-only.');
  return value;
}

test('fixture is deterministic with sixteen explicit synthetic cases and no sampling recipe or labels', () => {
  const fixture = buildRequestFixture();
  assert.equal(JSON.stringify(fixture), JSON.stringify(buildRequestFixture()));
  assert.equal(fixture.schema, 'r5-tp2-requests/1');
  assert.equal(fixture.source, 'synthetic-research-fixture');
  assert.deepEqual(fixture.cases.map(c => c.id), Array.from({ length: 16 }, (_, i) => `case-${i.toString().padStart(2, '0')}`));
  assert.deepEqual(fixture.composition, { promptLayout: 'stable-prefix', counter: 'UTF8_BYTE_DOUBLE_NOT_TOKENS',
    nativeHostAccepted: false, requiresActualTokenizerPreflight: true, omissions: 0 });
  const contexts = new Set<string>();
  for (const c of fixture.cases) {
    assert.equal(c.source, 'synthetic-authored-situation/1');
    assert.deepEqual(Object.keys(c).sort(), ['id', 'source', 'v5', 'v6']);
    for (const variant of [c.v5, c.v6]) {
      assert.deepEqual(Object.keys(variant).sort(), ['messages', 'response_format']);
      assert.equal(variant.messages.length, 4);
      assert.ok(variant.messages.every(m => typeof m.content === 'string'));
      assert.deepEqual(variant.messages.map(m => m.role), ['system', 'system', 'user', 'system']);
    }
    const data = JSON.parse(text(c.v5.messages[2]?.content));
    assert.equal(data.purpose, 'bounded-cognitive-cycle-context');
    assert.equal(data.currentInput.id, c.id);
    assert.deepEqual(data.currentInput.citations, [`synthetic-source-${c.id}`]);
    assert.equal(data.think, null); assert.equal(data.body, null);
    assert.deepEqual(data.memory, []); assert.deepEqual(data.history, []);
    assert.deepEqual(data.openItems, []);
    assert.match(data.identity.english, /wholly synthetic conversation fixture/u);
    assert.ok(typeof data.currentInput.text === 'string'); contexts.add(data.currentInput.text);
  }
  assert.equal(contexts.size, 16);
});

test('paired requests change only original V5/V6 protocol and schema, retaining actual stable layout', () => {
  for (const c of buildRequestFixture().cases) {
    assert.equal(c.v5.messages[0]?.content, COGNITIVE_DECISION_V5);
    assert.equal(c.v6.messages[0]?.content, COGNITIVE_DECISION_V6);
    assert.deepEqual(c.v5.messages.slice(1), c.v6.messages.slice(1));
    assert.strictEqual(c.v5.response_format, COGNITIVE_DECISION_V5_RESPONSE_FORMAT);
    assert.strictEqual(c.v6.response_format, compactDecisionResponseFormat(false));
    assert.notEqual(JSON.stringify(c.v5.response_format), JSON.stringify(c.v6.response_format));
    assert.match(text(c.v5.messages[1]?.content), /How to read what you perceive/u);
    assert.match(text(c.v5.messages[3]?.content), /Synthetic fixture body/u);
  }
});

test('real original decoders produce the same fixed score order and bounded payload metadata', () => {
  for (const wire of [5, 6] as const) {
    const source = raw(wire), decoded = decodeCoreResult(source, wire);
    const original = wire === 5 ? decodeDecisionV5WithDiagnostic(source) : decodeCompactDecisionV6(source, false);
    assert.notEqual(original.decision, null);
    assert.equal(decoded.valid, true); assert.deepEqual(decoded.diagnostic, original.diagnostic);
    assert.deepEqual(decoded.z, Z); assert.deepEqual(decoded.payloadKeys, ['THINK', 'SPEAK']);
    assert.deepEqual(decoded.SPEAK, { mode: 'SAY', lang: 'en-GB' });
    assert.ok(!JSON.stringify(decoded).includes(PAYLOADS.THINK.note));
    assert.ok(!JSON.stringify(decoded).includes(PAYLOADS.SPEAK.say));
  }
});

test('JSON-parseable duplicate keys remain original Core rejection, including nested payload keys', () => {
  for (const wire of [5, 6] as const) {
    const source = raw(wire);
    for (const bad of [source.replace(`"version":${wire}`, `"version":${wire},"version":${wire}`),
      source.replace('"say":"Synthetic reply."', '"say":"Synthetic reply.","say":"Overwritten synthetic reply."')]) {
      assert.doesNotThrow(() => JSON.parse(bad));
      const decoded = decodeCoreResult(bad, wire);
      assert.equal(decoded.valid, false); assert.equal(decoded.diagnostic.reason, 'DUPLICATE_FIELD');
      assert.equal(decoded.z, null); assert.deepEqual(decoded.payloadKeys, []); assert.equal(decoded.SPEAK, null);
    }
  }
});

test('range, truncation, mixed version, extra object and raw limit use the real decoder', () => {
  for (const wire of [5, 6] as const) {
    const source = raw(wire), tooHigh = [...Z]; tooHigh[0] = 4.01;
    const badInputs = [raw(wire, PAYLOADS, tooHigh), source.slice(0, -1), raw(wire === 5 ? 6 : 5),
      source + source, ' '.repeat(RAW_TEXT_HTTP_LIMITS.finalBytes + 1)];
    for (const bad of badInputs) {
      const decoded = decodeCoreResult(bad, wire);
      const original = wire === 5 ? decodeDecisionV5WithDiagnostic(bad) : decodeCompactDecisionV6(bad, false);
      assert.equal(decoded.valid, false); assert.equal(original.decision, null);
      assert.deepEqual(decoded.diagnostic, original.diagnostic); assert.equal(decoded.z, null);
    }
  }
});

test('passing a parsed object cannot be misreported as a successful Core decode', () => {
  for (const wire of [5, 6] as const) {
    const decoded = decodeCoreResult(JSON.parse(raw(wire)), wire);
    assert.equal(decoded.valid, false); assert.equal(decoded.diagnostic.stage, 'WIRE');
    assert.equal(decoded.diagnostic.reason, 'NOT_STRING'); assert.equal(decoded.z, null);
  }
});

test('SPEAK mode and language are copied only when present and legal, without text-based guesses', () => {
  for (const wire of [5, 6] as const) {
    assert.deepEqual(decodeCoreResult(raw(wire, { SPEAK: { mode: 'WRITE', write: 'Synthetic written reply.' } }), wire).SPEAK,
      { mode: 'WRITE', lang: null });
    assert.deepEqual(decodeCoreResult(raw(wire, { SPEAK: { mode: 'SAY', say: '中文合成回应。' } }), wire).SPEAK,
      { mode: 'SAY', lang: null });
    assert.deepEqual(decodeCoreResult(raw(wire, { SPEAK: { mode: 'BOTH', say: 'Synthetic speech.', write: 'Synthetic text.', lang: 'en' } }), wire).SPEAK,
      { mode: 'BOTH', lang: 'en' });
    assert.equal(decodeCoreResult(raw(wire, { SPEAK: { mode: 'WRITE', write: 'Synthetic.', lang: 'en' } }), wire).valid, false);
    assert.equal(decodeCoreResult(raw(wire, {}), wire).SPEAK, null);
  }
});

test('JSONL retains bad lines and original raw strings, and counts input failure separately', () => {
  const source = raw(6);
  const lines = [JSON.stringify({ case: 'case-00', raw: source }) + '\r', '{bad',
    JSON.stringify({ case: 'case-01' }), JSON.stringify({ raw: JSON.parse(source) }), '',
    JSON.stringify({ raw: source.slice(0, -1) })];
  const decoded = decodeJsonl(lines.join('\n') + '\n', 6);
  assert.deepEqual(decoded.rows.map(row => row.rawLine), lines);
  assert.deepEqual(decoded.rows.map(row => row.line), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(decoded.counts, { rows: 6, valid: 1, coreInvalid: 2, inputInvalid: 3 });
  assert.equal(decoded.rows[0]?.core?.valid, true);
  assert.equal(decoded.rows[3]?.core?.diagnostic.reason, 'NOT_STRING');
  assert.equal(JSON.parse(decoded.rows[0]?.rawLine ?? '').raw, source);
  assert.deepEqual(decodeJsonl('', 5).counts, { rows: 0, valid: 0, coreInvalid: 0, inputInvalid: 0 });
  assert.equal(decodeJsonl('\n', 6).counts.inputInvalid, 1);
});
