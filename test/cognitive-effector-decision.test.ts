import assert from 'node:assert/strict';
import { test } from 'node:test';
import { CHAT_HTTP_LIMITS } from '../src/chat-http-service.ts';
import { copyDecisionV4, DECISION_OPTIONS, DECISION_WIRE_LIMITS } from '../src/cognitive-decision-codec.ts';
import type { AskPurpose, DecisionOption, DecisionVector } from '../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY, MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask, DecisionModulation, SelectDecisionInput } from '../src/cognitive-decision-policy.ts';
import { COGNITIVE_DECISION_V5, COGNITIVE_DECISION_V5_RESPONSE_FORMAT, EFFECTOR_DECISION_PROTOCOL, copyDecisionV5, decodeDecisionV5,
  decodeDecisionV5WithDiagnostic,
  projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5, EffectorUtterance } from '../src/cognitive-effector-decision.ts';
import { liveText, parseChoiceFinal } from '../src/live-choice-wire.ts';
import { RAW_TEXT_HTTP_LIMITS } from '../src/raw-text-http.ts';

// New synthetic developer fixtures only. Written for Root's later serial validation; NOT_RUN by the author.
const zeros = Object.fromEntries(DECISION_OPTIONS.map(option => [option, 0])) as Record<DecisionOption, number>;
const input = (payloads: unknown = {}, z: unknown = zeros) => ({ version: 5, z, payloads });
const wire = (payloads: unknown = {}, z: unknown = zeros) => JSON.stringify(input(payloads, z));
const purposes: readonly AskPurpose[] = ['clarify_input', 'resolve_conflict', 'clarify_commitment'];
const modes: readonly EffectorUtterance[] = [
  { mode: 'SAY', say: '合成の声。' },
  { mode: 'WRITE', write: 'Synthetic writing.' },
  { mode: 'BOTH', say: 'Spoken synthetic text.', write: '独立的合成文字。' },
];
const bytes = (value: unknown) => Buffer.byteLength(JSON.stringify(value), 'utf8');

function accepted(payloads: unknown = {}, z: unknown = zeros): DecisionV5 {
  const copied = copyDecisionV5(input(payloads, z)), decoded = decodeDecisionV5(wire(payloads, z));
  assert(copied); assert(decoded); assert.deepEqual(copied, decoded);
  return decoded;
}
// Use only with JSON-preserved fields: undefined and foreign callbacks get separate direct tests.
function rejected(payloads: unknown, z: unknown = zeros): void {
  assert.equal(copyDecisionV5(input(payloads, z)), null);
  assert.equal(decodeDecisionV5(wire(payloads, z)), null);
}
function frozenTree(value: unknown): void {
  if (value === null || typeof value !== 'object') return;
  assert(Object.isFrozen(value));
  for (const child of Object.values(value)) frozenTree(child);
}

const mask = (...enabled: DecisionOption[]): DecisionMask =>
  Object.fromEntries(DECISION_OPTIONS.map(option => [option, enabled.includes(option)])) as DecisionMask;
const neutral: DecisionModulation = { explorationTemperature: 0.5, proactiveThreshold: 0.5,
  restBias: 0.5, verbosity: 0.5, riskAversion: 0.5 };
const contexts: readonly Omit<SelectDecisionInput, 'decision'>[] = [
  { seed: 42, mask: mask(...DECISION_OPTIONS), modulation: neutral, initiative: false, parameters: MODEL_ONLY_DECISION_POLICY },
  { seed: 0, mask: mask('SPEAK', 'ASK'), modulation: { explorationTemperature: 1, proactiveThreshold: 0,
    restBias: 0.8, verbosity: 0.2, riskAversion: 1 }, initiative: true, parameters: FIXED_DECISION_POLICY },
  { seed: 0xffffffff, mask: mask('ACT', 'THINK', 'RECALL'), modulation: { ...neutral, explorationTemperature: 0 },
    initiative: false, parameters: FIXED_DECISION_POLICY, opportunityUtilities: { ...zeros, ACT: 1, THINK: -1 } },
  { seed: 17, mask: mask('REST', 'SILENT'), modulation: neutral, initiative: true, parameters: MODEL_ONLY_DECISION_POLICY },
  { seed: 91, mask: mask(), modulation: neutral, initiative: false, parameters: FIXED_DECISION_POLICY },
];

test('V5 response schema closes the root, seven scores and each optional payload shape', () => {
  const object = (value: unknown): Record<string, unknown> => {
    assert(value !== null && typeof value === 'object' && !Array.isArray(value));
    return value as Record<string, unknown>;
  };
  const format = COGNITIVE_DECISION_V5_RESPONSE_FORMAT, root = format.json_schema.schema;
  assert.equal(format.type, 'json_schema'); assert.equal(format.json_schema.strict, true); frozenTree(format);
  assert.equal(root.additionalProperties, false); assert.deepEqual(root.required, ['version', 'z', 'payloads']);
  const fields = object(root.properties), z = object(fields.z), payloads = object(fields.payloads);
  assert.equal(object(fields.version).const, 5);
  assert.equal(z.additionalProperties, false); assert.deepEqual(z.required, DECISION_OPTIONS);
  assert.deepEqual(Object.keys(object(z.properties)), DECISION_OPTIONS);
  for (const score of Object.values(object(z.properties)))
    assert.deepEqual({ ...object(score) }, { type: 'number', minimum: -DECISION_WIRE_LIMITS.logit, maximum: DECISION_WIRE_LIMITS.logit });
  assert.equal(payloads.additionalProperties, false); assert.deepEqual(payloads.required, []);
  const p = object(payloads.properties);
  assert.deepEqual(Object.keys(p), ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT']);
  assert.deepEqual(object(p.THINK).required, ['note']); assert.deepEqual(object(p.RECALL).required, ['query']);
  for (const option of ['SPEAK', 'ASK', 'ACT']) {
    const branches = object(p[option]).oneOf; assert(Array.isArray(branches));
    assert.equal(branches.length, option === 'ACT' ? 2 : 3);
    for (const branch of branches) {
      const b = object(branch), properties = object(b.properties);
      assert.equal(b.additionalProperties, false);
      if (option === 'ACT') {
        const action = object(properties.action).const;
        assert.deepEqual(b.required, ['action', action === 'READ' ? 'item' : 'selectedId']);
      } else {
        const mode = object(properties.mode).const;
        assert(['SAY', 'WRITE', 'BOTH'].includes(String(mode)));
        assert.deepEqual(b.required, ['mode', ...(mode === 'WRITE' ? [] : ['say']),
          ...(mode === 'SAY' ? [] : ['write']), ...(option === 'ASK' ? ['purpose'] : [])]);
        if (option === 'ASK') assert.deepEqual(object(properties.purpose).enum, purposes);
        if (mode === 'WRITE') assert(!Object.hasOwn(properties, 'say') && !Object.hasOwn(properties, 'prosody'));
      }
    }
  }
});

test('V5 wire failures expose fixed categories without text or arbitrary member names', () => {
  const prefix = '{"version":5,"z":' + JSON.stringify(zeros);
  const cases = [
    [prefix + ',"payloads":{"THINK":{"note":"synthetic-private-value"}},"payloads":{}}', 'WIRE', 'DUPLICATE_FIELD', 'payloads'],
    [prefix + ',"payloads":{},"\\u0070ayloads":{}}', 'WIRE', 'DUPLICATE_FIELD', 'payloads'],
    [JSON.stringify({ ...input(), think: null }), 'SCHEMA', 'ROOT_FIELDS', 'root'],
    [wire() + '\n' + wire(), 'WIRE', 'MULTIPLE_OBJECTS', 'root'],
    [prefix + ',"payloads":{},"synthetic-private-key":1,"synthetic-private-key":2}', 'WIRE', 'DUPLICATE_FIELD', 'other'],
    [' \n ', 'WIRE', 'EMPTY', 'root'], ['{', 'WIRE', 'JSON_SYNTAX', 'root'],
    ['null', 'SCHEMA', 'ROOT_FIELDS', 'root'], ['\u00a0null', 'WIRE', 'JSON_SYNTAX', 'root'],
    [JSON.stringify({ ...input(), version: 4 }), 'SCHEMA', 'VERSION', 'version'],
    [wire({}, { ...zeros, THINK: 5 }), 'SCHEMA', 'SCORES', 'z'],
    [wire({ THINK: {} }), 'SCHEMA', 'PAYLOAD', 'THINK'],
  ] as const;
  for (const [raw, stage, reason, field] of cases) {
    const result = decodeDecisionV5WithDiagnostic(raw);
    assert.equal(result.decision, null); assert.equal(decodeDecisionV5(raw), null);
    assert.deepEqual(result.diagnostic, { stage, reason, field }); frozenTree(result);
    assert(!JSON.stringify(result.diagnostic).includes('synthetic-private'));
  }
  // Absence is legal: the original policy removes this candidate, not the wire parser.
  const omitted = decodeDecisionV5WithDiagnostic(wire({}, { ...zeros, THINK: 4 }));
  assert(omitted.decision); assert.deepEqual(omitted.diagnostic, { stage: 'SCHEMA', reason: 'VALID', field: null });
  assert.equal(Object.hasOwn(omitted.decision.payloads, 'THINK'), false);
});

test('all three utterance modes and all ASK purposes retain their exact fields', () => {
  for (const u of modes) for (const purpose of purposes) {
    const payloads = { THINK: { note: 'Synthetic private note.' }, RECALL: { query: '合成查询' },
      SPEAK: u, ASK: { ...u, purpose }, ACT: { action: 'READ', item: 'item-1' } };
    const d = accepted(payloads, { ...zeros, THINK: -4, SILENT: 4 });
    assert.deepEqual(d.payloads, payloads);
    frozenTree(d);
    const copied = copyDecisionV5(d);
    assert(copied); assert.notEqual(copied, d); assert.notEqual(copied.z, d.z);
    assert.notEqual(copied.payloads.SPEAK, d.payloads.SPEAK);
    for (const key of ['lang', 'prosody', 'priority']) {
      assert.equal(Object.hasOwn(d.payloads.SPEAK!, key), false);
      assert.equal(Object.hasOwn(d.payloads.ASK!, key), false);
    }
  }
  assert.equal(EFFECTOR_DECISION_PROTOCOL, 'COGNITIVE_DECISION_V5');
  assert.match(COGNITIVE_DECISION_V5, /WRITE means writing only, never default speaking/);
  assert.match(COGNITIVE_DECISION_V5, /normalized voice intent/);
  assert.doesNotMatch(COGNITIVE_DECISION_V5, /\b(?:Host|transport|HTTP|launcher|projection)\b/iu);
});

test('speech metadata distinguishes absence, explicit normal and urgent without defaults', () => {
  for (const u of modes.filter(u => u.mode !== 'WRITE')) {
    for (const priority of ['normal', 'urgent'] as const) {
      const speech = { ...u, priority, lang: 'zh-Hant-TW' };
      const d = accepted({ SPEAK: speech, ASK: { ...speech, purpose: 'resolve_conflict' } });
      assert.deepEqual(d.payloads.SPEAK, speech);
      assert.deepEqual(d.payloads.ASK, { ...speech, purpose: 'resolve_conflict' });
      assert.equal(Object.hasOwn(d.payloads.SPEAK!, 'prosody'), false);
    }
  }
  for (const key of ['lang', 'prosody', 'priority']) for (const value of [undefined, null]) {
    for (const u of modes.filter(u => u.mode !== 'WRITE')) {
      assert.equal(copyDecisionV5(input({ SPEAK: { ...u, [key]: value } })), null);
      assert.equal(copyDecisionV5(input({ ASK: { ...u, purpose: 'clarify_input', [key]: value } })), null);
    }
  }
  for (const priority of ['', 'URGENT', 'high', 1, true, {}, []])
    rejected({ SPEAK: { mode: 'SAY', say: 'synthetic', priority } });
});

test('every nonempty prosody subset accepts finite endpoints and preserves only supplied members', () => {
  const keys = ['rate', 'pitch', 'energy'] as const;
  for (let subset = 1; subset < 8; subset++) for (const n of [-1, 0, 1]) {
    const prosody = Object.fromEntries(keys.filter((_, index) => subset & (1 << index)).map(key => [key, n]));
    for (const u of modes.filter(u => u.mode !== 'WRITE')) {
      const d = accepted({ SPEAK: { ...u, prosody }, ASK: { ...u, prosody, purpose: 'clarify_commitment' } });
      assert(d.payloads.SPEAK?.mode !== 'WRITE' && d.payloads.SPEAK !== undefined);
      assert(d.payloads.ASK?.mode !== 'WRITE' && d.payloads.ASK !== undefined);
      assert.deepEqual(d.payloads.SPEAK.prosody, prosody);
      assert.deepEqual(d.payloads.ASK.prosody, prosody);
      assert.notEqual(d.payloads.SPEAK.prosody, d.payloads.ASK.prosody);
      frozenTree(d);
    }
  }
  const mixed = accepted({ SPEAK: { mode: 'SAY', say: 'synthetic', prosody: { rate: -1, pitch: 0.25, energy: 1 } } });
  assert.deepEqual(mixed.payloads.SPEAK, { mode: 'SAY', say: 'synthetic', prosody: { rate: -1, pitch: 0.25, energy: 1 } });
  for (const key of keys) for (const n of [-1.001, 1.001, NaN, Infinity, -Infinity, '0', true, null, undefined, {}, []]) {
    assert.equal(copyDecisionV5(input({ SPEAK: { mode: 'SAY', say: 'synthetic', prosody: { [key]: n } } })), null);
  }
  for (const prosody of [{}, [], [0], { rate: 0, gain: 1 }, { rate: 0, pitch: 0, energy: 0, extra: 0 }, 0, 'normal'])
    rejected({ SPEAK: { mode: 'SAY', say: 'synthetic', prosody } });
});

test('WRITE rejects every voice field, including explicit undefined, and other modes reject wrong text fields', () => {
  for (const [key, value] of [['lang', 'en'], ['prosody', { rate: 0 }], ['priority', 'normal'], ['say', 'no voice']] as const)
    for (const supplied of [value, undefined, null]) {
      assert.equal(copyDecisionV5(input({ SPEAK: { mode: 'WRITE', write: 'synthetic', [key]: supplied } })), null);
      assert.equal(copyDecisionV5(input({ ASK: { mode: 'WRITE', write: 'synthetic', purpose: 'clarify_input', [key]: supplied } })), null);
      if (supplied !== undefined) rejected({ SPEAK: { mode: 'WRITE', write: 'synthetic', [key]: supplied } });
    }
  for (const u of [{ mode: 'SAY' }, { mode: 'WRITE' }, { mode: 'BOTH', say: 'synthetic' },
    { mode: 'BOTH', write: 'synthetic' }, { mode: 'SAY', say: 'synthetic', write: 'extra' },
    { mode: 'say', say: 'synthetic' }, { mode: 'SAY', text: 'old format' }, { utterance: modes[0] },
    { ...modes[0], purpose: 'clarify_input' }, { ...modes[0], extra: true }]) rejected({ SPEAK: u });
  assert.equal(copyDecisionV5(input({ SPEAK: { mode: 'SAY', say: 'synthetic', write: undefined } })), null);
  for (const purpose of ['', 'engagement', 'request_action', 1, false, null, {}, []])
    for (const u of modes) rejected({ ASK: { ...u, purpose } });
  for (const u of modes) {
    rejected({ ASK: u });
    assert.equal(copyDecisionV5(input({ ASK: { ...u, purpose: undefined } })), null);
  }
});

test('language matches the reference grammar and 16-character cap without normalization', () => {
  for (const lang of ['en', 'eng', 'ja-JP', 'zh-Hant-TW', 'en-ABCDEFGH-1234']) {
    const d = accepted({ SPEAK: { mode: 'SAY', say: 'synthetic', lang } });
    assert(d.payloads.SPEAK?.mode === 'SAY'); assert.equal(d.payloads.SPEAK.lang, lang);
  }
  for (const lang of ['', 'e', 'engl', 'EN', 'en-a', 'en_XX', 'en--US', 'en-123456789',
    'en-ABCDEFGH-12345', ' en', 'en ', '中文', 1, null, {}, []])
    rejected({ SPEAK: { mode: 'BOTH', say: 'synthetic', write: 'synthetic', lang } });
});

test('absent payloads stay absent, while explicit undefined/null and quiet payload entries reject', () => {
  assert.deepEqual(accepted(), input());
  for (const option of ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT']) {
    assert.equal(copyDecisionV5(input({ [option]: undefined })), null);
    rejected({ [option]: null }); rejected({ [option]: {} });
  }
  for (const option of ['REST', 'SILENT', 'ENTER']) {
    rejected({ [option]: null }); rejected({ [option]: {} });
    assert.equal(copyDecisionV5(input({ [option]: undefined })), null);
  }
  for (const payloads of [null, [], true, 0, '']) rejected(payloads);
});

test('root schema and defensive unknown wire inputs are closed without coercion', () => {
  for (const value of [{ version: 5, z: zeros, payloads: undefined }, { version: 5, z: zeros },
    { version: 5, payloads: {} }, { version: 5, z: zeros, payloads: {}, extra: 0 },
    { version: 4, z: zeros, payloads: {} }, { version: '5', z: zeros, payloads: {} },
    null, undefined, [], 0, false, '', new String(wire())]) assert.equal(copyDecisionV5(value), null);
  for (const value of [null, undefined, input(), 1, true, [], new String(wire())]) assert.equal(decodeDecisionV5(value), null);
  for (const raw of ['', 'null', '[]', '{}', 'false', '5', '```json\n' + wire() + '\n```', wire() + wire(),
    wire() + 'junk', '/* comment */' + wire(), wire().replace('"version":5', '"version":6'),
    wire().replace('"version":5', '"version":"5"')]) assert.equal(decodeDecisionV5(raw), null);
});

test('all seven scores use original finite [-4,4] validation and canonical zero', () => {
  assert.equal(DECISION_WIRE_LIMITS.logit, 4);
  for (const option of DECISION_OPTIONS) {
    for (const score of [-4, 4, 0.125]) assert.equal(accepted({}, { ...zeros, [option]: score }).z[option], score);
    for (const score of [-4.001, 4.001, NaN, Infinity, -Infinity, true, '0', null, {}, []])
      rejected({}, { ...zeros, [option]: score });
    const missing: Record<string, number> = { ...zeros }; delete missing[option]; rejected({}, missing);
    assert.equal(copyDecisionV5(input({}, { ...zeros, [option]: undefined })), null);
    assert.equal(copyDecisionV5(input({}, { ...zeros, [option]: 0n })), null);
  }
  rejected({}, { ...zeros, ENTER: 0 });
  rejected({}, []);
  assert.equal(decodeDecisionV5(wire().replace('"THINK":0', '"THINK":1e309')), null);
  const d = accepted({}, { ...zeros, THINK: -0 }); assert.equal(Object.is(d.z.THINK, -0), false);
});

test('THINK, RECALL and SAY enforce original note/query and separate speech Unicode limits', () => {
  for (const note of ['x'.repeat(1024), '界'.repeat(341) + 'a', '🙂'.repeat(256)]) accepted({ THINK: { note } });
  for (const note of ['x'.repeat(1025), '界'.repeat(341) + 'ab', '🙂'.repeat(256) + 'a']) rejected({ THINK: { note } });
  for (const query of ['x'.repeat(256), '界'.repeat(256), '🙂'.repeat(128)]) accepted({ RECALL: { query } });
  for (const query of ['x'.repeat(257), '界'.repeat(257), '🙂'.repeat(128) + 'a', '🙂'.repeat(129)]) rejected({ RECALL: { query } });
  for (const say of ['x'.repeat(1024), '界'.repeat(341) + 'a', '🙂'.repeat(256)])
    accepted({ SPEAK: { mode: 'SAY', say }, ASK: { mode: 'BOTH', say, write: 'independent', purpose: 'clarify_input' } });
  for (const say of ['x'.repeat(1025), '界'.repeat(341) + 'ab', '🙂'.repeat(256) + 'a']) {
    rejected({ SPEAK: { mode: 'SAY', say } });
    rejected({ ASK: { mode: 'BOTH', say, write: 'independent', purpose: 'clarify_input' } });
  }
  for (const text of ['', ' \n\t ', '\0', 'a\0b', '\ud800', '\udfff', 'a\ud800b', 0, true, null, {}, []]) {
    rejected({ THINK: { note: text } }); rejected({ RECALL: { query: text } });
    rejected({ SPEAK: { mode: 'SAY', say: text } });
  }
  accepted({ THINK: { note: 'two\nlines' }, RECALL: { query: 'a\tb' }, SPEAK: { mode: 'SAY', say: 'a\nb' } });
  rejected({ THINK: { note: 'synthetic', rationale: 'extra' } });
  rejected({ RECALL: { query: 'synthetic', limit: 10 } });
});

test('WRITE retains original liveText Unicode and escaped-NUL semantics in both public options', () => {
  assert.equal(CHAT_HTTP_LIMITS.textUnits, 4096); assert.equal(CHAT_HTTP_LIMITS.textBytes, 16384);
  for (const write of ['x'.repeat(4096), '界'.repeat(4096), '🙂'.repeat(2048), '\0', 'a\0b', 'a\nb']) {
    assert(liveText(write));
    for (const option of ['SPEAK', 'ASK']) for (const mode of ['WRITE', 'BOTH']) {
      const u = mode === 'WRITE' ? { mode, write } : { mode, say: 'synthetic', write };
      const payload = option === 'ASK' ? { ...u, purpose: 'resolve_conflict' } : u;
      const d = accepted({ [option]: payload });
      assert.deepEqual(d.payloads[option as 'SPEAK' | 'ASK'], payload);
    }
  }
  for (const write of ['x'.repeat(4097), '界'.repeat(4097), '🙂'.repeat(2048) + 'a', '', ' \t\n ', '\ud800', '\udfff', 1, null, []]) {
    assert.equal(liveText(write), false);
    rejected({ SPEAK: { mode: 'WRITE', write } });
    rejected({ ASK: { mode: 'BOTH', say: 'synthetic', write, purpose: 'resolve_conflict' } });
  }
  const raw = wire({ SPEAK: { mode: 'WRITE', write: 'a\0b' } });
  assert(raw.includes('\\u0000'));
  assert.equal(decodeDecisionV5(raw.replace('\\u0000', '\0')), null);
  assert.equal(decodeDecisionV5(wire({ SPEAK: { mode: 'SAY', say: 'synthetic' } }).replace('synthetic', '\ud800')), null);
});

test('READ and RETAIN identifiers enforce independent byte bounds and all C0/C1 controls', () => {
  for (const item of ['x'.repeat(16), '界'.repeat(5) + 'a', '🙂'.repeat(4), ' x '])
    assert.deepEqual(accepted({ ACT: { action: 'READ', item } }).payloads.ACT, { action: 'READ', item });
  for (const item of ['', ' ', 'x'.repeat(17), '界'.repeat(6), '🙂'.repeat(4) + 'a', '\ud800', 1, null, {}])
    rejected({ ACT: { action: 'READ', item } });
  for (const selectedId of ['x'.repeat(128), '界'.repeat(42) + 'ab', '🙂'.repeat(32), ' id '])
    accepted({ ACT: { action: 'RETAIN_COMMITMENT', selectedId } });
  for (const selectedId of ['', ' ', 'x'.repeat(129), '界'.repeat(43), '🙂'.repeat(32) + 'a', '\udfff', 1, null, []])
    rejected({ ACT: { action: 'RETAIN_COMMITMENT', selectedId } });
  for (let code = 0; code <= 0x9f; code++) if (code < 0x20 || code >= 0x7f) {
    const id = 'a' + String.fromCharCode(code) + 'b';
    rejected({ ACT: { action: 'READ', item: id } });
    rejected({ ACT: { action: 'RETAIN_COMMITMENT', selectedId: id } });
  }
  for (const act of [{ action: 'READ_MAIL', selectedId: 'id' }, { action: 'READ', selectedId: 'id' },
    { action: 'READ', item: 'id', selectedId: 'id' }, { action: 'RETAIN_COMMITMENT', item: 'id' },
    { action: 'RETAIN_COMMITMENT', selectedId: 'id', item: 'id' }, { action: 'SHELL', item: 'id' },
    { action: 'READ' }, { action: 'RETAIN_COMMITMENT' }, { action: 'READ', item: 'id', args: [] }]) rejected({ ACT: act });
  assert.equal(copyDecisionV5(input({ ACT: { action: 'READ', item: 'id', selectedId: undefined } })), null);
  assert.equal(copyDecisionV5(input({ ACT: { action: 'RETAIN_COMMITMENT', selectedId: 'id', item: undefined } })), null);
});

test('language tokens reject trailing, leading and embedded line terminators with the unchanged reference grammar', () => {
  // The reference uses /u without /m: $ already requires end of input. This is regression coverage, not a behavior change.
  for (const terminator of ['\n', '\r', '\r\n', '\u2028', '\u2029']) {
    for (const lang of ['en' + terminator, terminator + 'en', 'en' + terminator + '-US', 'e' + terminator + 'n']) {
      for (const u of modes.filter(u => u.mode !== 'WRITE')) {
        rejected({ SPEAK: { ...u, lang } });
        rejected({ ASK: { ...u, lang, purpose: 'clarify_input' } });
      }
    }
  }
  for (const lang of ['en', 'en-US', 'zh-Hant-TW', 'en-ABCDEFGH-1234'])
    accepted({ SPEAK: { mode: 'SAY', say: 'synthetic', lang } });
});

test('foreign objects, getters, proxies and descriptor tricks reject at every object level without callbacks', () => {
  let touched = 0;
  const touch = (): never => { touched++; throw new Error('FOREIGN_CALLBACK'); };
  const traps: ProxyHandler<object> = { get: touch, ownKeys: touch, getPrototypeOf: touch,
    getOwnPropertyDescriptor: touch, has: touch };
  const sites: { name: string; value: Record<string, unknown>; wrap: (value: unknown) => unknown }[] = [
    { name: 'root', value: input(), wrap: value => value },
    { name: 'z', value: zeros, wrap: value => input({}, value) },
    { name: 'payloads', value: { THINK: { note: 'synthetic' } }, wrap: value => input(value) },
    { name: 'THINK', value: { note: 'synthetic' }, wrap: value => input({ THINK: value }) },
    { name: 'RECALL', value: { query: 'synthetic' }, wrap: value => input({ RECALL: value }) },
    { name: 'SPEAK', value: { mode: 'BOTH', say: 'spoken', write: 'written', lang: 'en', prosody: { rate: 0 }, priority: 'normal' },
      wrap: value => input({ SPEAK: value }) },
    { name: 'ASK', value: { mode: 'SAY', say: 'question', purpose: 'clarify_input', lang: 'en', prosody: { pitch: 1 }, priority: 'urgent' },
      wrap: value => input({ ASK: value }) },
    { name: 'READ', value: { action: 'READ', item: 'item-1' }, wrap: value => input({ ACT: value }) },
    { name: 'RETAIN', value: { action: 'RETAIN_COMMITMENT', selectedId: 'commitment-1' }, wrap: value => input({ ACT: value }) },
    { name: 'SPEAK prosody', value: { rate: -1, pitch: 0, energy: 1 },
      wrap: value => input({ SPEAK: { mode: 'SAY', say: 'spoken', prosody: value } }) },
    { name: 'ASK prosody', value: { rate: -1, pitch: 0, energy: 1 },
      wrap: value => input({ ASK: { mode: 'BOTH', say: 'question', write: 'written', prosody: value, purpose: 'resolve_conflict' } }) },
  ];
  const refuse = (value: unknown, label: string) => {
    assert.equal(copyDecisionV5(value), null, label);
    assert.throws(() => projectDecisionV5(value as DecisionV5), { message: 'COGNITIVE_DECISION_V5_INVALID' }, label);
  };
  for (const site of sites) {
    const proxy = new Proxy(site.value, traps), revoked = Proxy.revocable(site.value, traps);
    revoked.revoke();
    for (const bad of [proxy, revoked.proxy, Object.create(proxy), Object.create(site.value),
      Object.assign([], site.value), { ...site.value, [Symbol('extra')]: 0 }, { ...site.value, toJSON: touch },
      Object.defineProperty({ ...site.value }, 'hidden', { value: 0, enumerable: false })]) refuse(site.wrap(bad), site.name);
    for (const key of Object.keys(site.value)) {
      refuse(site.wrap(Object.defineProperty({ ...site.value }, key, { get: touch, enumerable: true })), site.name + '.' + key);
      refuse(site.wrap(Object.defineProperty({ ...site.value }, key, { set: touch, enumerable: true })), site.name + '.' + key);
      refuse(site.wrap(Object.defineProperty({ ...site.value }, key, { value: site.value[key], enumerable: false })), site.name + '.' + key);
    }
    // Plain own-data null-prototype records are intentionally allowed, and copied into detached frozen output.
    const copied = copyDecisionV5(site.wrap(Object.assign(Object.create(null), site.value)));
    assert(copied, site.name); frozenTree(copied);
  }
  const coercion = { toString: touch, valueOf: touch, toJSON: touch, [Symbol.toPrimitive]: touch };
  const proxy = new Proxy({}, traps);
  for (const bad of [coercion, proxy]) {
    assert.equal(decodeDecisionV5(bad), null);
    for (const value of [input({}, { ...zeros, THINK: bad }), input({ THINK: { note: bad } }),
      input({ RECALL: { query: bad } }), input({ SPEAK: { mode: bad, say: 'spoken' } }),
      input({ SPEAK: { mode: 'SAY', say: bad } }), input({ SPEAK: { mode: 'WRITE', write: bad } }),
      input({ SPEAK: { mode: 'SAY', say: 'spoken', lang: bad } }),
      input({ SPEAK: { mode: 'SAY', say: 'spoken', priority: bad } }),
      input({ SPEAK: { mode: 'SAY', say: 'spoken', prosody: { rate: bad } } }),
      input({ ASK: { mode: 'SAY', say: 'question', purpose: bad } }),
      input({ ACT: { action: 'READ', item: bad } }), input({ ACT: { action: 'RETAIN_COMMITMENT', selectedId: bad } })])
      refuse(value, 'scalar coercion');
  }
  assert.equal(touched, 0);
});

test('duplicate members and escaped aliases reject at every depth, including nested prosody', () => {
  const valid = wire({ THINK: { note: 'private' }, RECALL: { query: 'query' },
    SPEAK: { mode: 'BOTH', say: 'spoken', write: 'written', lang: 'en', priority: 'normal', prosody: { rate: 0, pitch: -1 } },
    ASK: { mode: 'SAY', say: 'question', purpose: 'clarify_input', prosody: { energy: 1 } },
    ACT: { action: 'READ', item: 'item-1' } });
  const edits: readonly (readonly [string, string])[] = [
    ['"version":5', '"version":5,"version":5'],
    ['"version":5', '"version":5,"ver\\u0073ion":5'],
    ['"THINK":0', '"THINK":0,"TH\\u0049NK":0'],
    ['"z":{', '"z":{},"z":{'],
    ['"payloads":{', '"payloads":{},"pay\\u006coads":{'],
    ['"SPEAK":{', '"SPEAK":{"mode":"SAY","say":"discarded"},"SP\\u0045AK":{'],
    ['"note":"private"', '"note":"old","no\\u0074e":"private"'],
    ['"query":"query"', '"query":"old","qu\\u0065ry":"query"'],
    ['"mode":"BOTH"', '"mode":"WRITE","mo\\u0064e":"BOTH"'],
    ['"say":"spoken"', '"say":"discarded","sa\\u0079":"spoken"'],
    ['"write":"written"', '"write":"discarded","wri\\u0074e":"written"'],
    ['"lang":"en"', '"lang":"ja","la\\u006eg":"en"'],
    ['"priority":"normal"', '"priority":"urgent","priorit\\u0079":"normal"'],
    ['"prosody":{"rate":0', '"prosody":{"rate":1},"pro\\u0073ody":{"rate":0'],
    ['"rate":0', '"rate":-1,"r\\u0061te":0'],
    ['"pitch":-1', '"pitch":0,"pit\\u0063h":-1'],
    ['"energy":1', '"energy":0,"energ\\u0079":1'],
    ['"purpose":"clarify_input"', '"purpose":"resolve_conflict","pur\\u0070ose":"clarify_input"'],
    ['"action":"READ"', '"action":"READ","act\\u0069on":"READ"'],
    ['"item":"item-1"', '"item":"other","it\\u0065m":"item-1"'],
  ];
  for (const [from, to] of edits) {
    assert(valid.includes(from), from);
    assert.equal(decodeDecisionV5(valid.replace(from, to)), null, from);
  }
  const retain = wire({ ACT: { action: 'RETAIN_COMMITMENT', selectedId: 'id' } });
  assert.equal(decodeDecisionV5(retain.replace('"selectedId":"id"', '"selectedId":"old","selected\\u0049d":"id"')), null);
  assert.equal(decodeDecisionV5(valid.replace('"rate":0', '"rate":1e309')), null);
  const escaped = valid.replace('"version"', '"ver\\u0073ion"').replace('"THINK":0', '"TH\\u0049NK":0')
    .replace('"SPEAK"', '"SP\\u0045AK"').replaceAll('"prosody"', '"pro\\u0073ody"')
    .replace('"rate":0', '"r\\u0061te":0').replace('"energy":1', '"energ\\u0079":1');
  assert.deepEqual(decodeDecisionV5(escaped), decodeDecisionV5(valid));
  assert(decodeDecisionV5(escaped));
  const text = '"rate":1, escaped slash \\ and literal \\u003a: all data';
  assert.deepEqual(accepted({ SPEAK: { mode: 'BOTH', say: text, write: text, prosody: { rate: 0 } } }).payloads.SPEAK,
    { mode: 'BOTH', say: text, write: text, prosody: { rate: 0 } });
});

test('raw byte cap includes whitespace, Unicode and escape spellings', () => {
  const limit = RAW_TEXT_HTTP_LIMITS.finalBytes; assert.equal(limit, 16384);
  for (const raw of [wire(), wire({ SPEAK: { mode: 'SAY', say: '界🙂' } })]) {
    const padding = limit - Buffer.byteLength(raw, 'utf8');
    assert(decodeDecisionV5(raw + ' '.repeat(padding)));
    assert.equal(decodeDecisionV5(raw + ' '.repeat(padding + 1)), null);
  }
  const escapedText = '\\u0061'.repeat(1024);
  const raw = wire({ SPEAK: { mode: 'SAY', say: 'PLACEHOLDER' } }).replace('PLACEHOLDER', escapedText);
  const d = decodeDecisionV5(raw); assert(d);
  assert.deepEqual(d.payloads.SPEAK, { mode: 'SAY', say: 'a'.repeat(1024) });
  const padding = limit - Buffer.byteLength(raw, 'utf8');
  assert(decodeDecisionV5(raw + ' '.repeat(padding)));
  assert.equal(decodeDecisionV5(raw + ' '.repeat(padding + 1)), null);
});

test('canonical aggregate cap is enforced on direct input and compact raw numbers as well as full BOTH texts', () => {
  const limit = RAW_TEXT_HTTP_LIMITS.finalBytes;
  const payloads = { SPEAK: { mode: 'WRITE', write: '界'.repeat(3000) },
    ASK: { mode: 'WRITE', write: '界'.repeat(2000), purpose: 'clarify_input' } };
  const z = { ...zeros, THINK: 0.000001 };
  const padding = limit - bytes(input(payloads, z));
  assert(padding > 0);
  payloads.ASK.write += 'a'.repeat(padding);
  assert(liveText(payloads.SPEAK.write)); assert(liveText(payloads.ASK.write));
  assert.equal(bytes(input(payloads, z)), limit);
  const exact = accepted(payloads, z);
  assert(projectDecisionV5(exact));
  payloads.ASK.write += 'a';
  assert(liveText(payloads.ASK.write)); assert.equal(bytes(input(payloads, z)), limit + 1);
  rejected(payloads, z);
  const compact = wire(payloads, z).replace('"THINK":0.000001', '"THINK":1e-6');
  assert(Buffer.byteLength(compact, 'utf8') <= limit);
  assert(parseChoiceFinal(compact)); // Raw is legal and small; the fresh canonical copy is too large.
  assert.equal(decodeDecisionV5(compact), null);

  const both = { SPEAK: { mode: 'BOTH', say: 's'.repeat(1024), write: '界'.repeat(2600) },
    ASK: { mode: 'BOTH', say: 'a'.repeat(1024), write: '界'.repeat(2600), purpose: 'resolve_conflict' } };
  assert(liveText(both.SPEAK.write)); assert(liveText(both.ASK.write));
  assert(copyDecisionV4({ version: 4, z: zeros, payloads: { SPEAK: { text: both.SPEAK.say },
    ASK: { text: both.ASK.say, purpose: both.ASK.purpose } } }));
  assert(bytes(input(both)) > limit);
  rejected(both); // The smaller policy projection cannot hide the independent written texts from the V5 cap.
});

test('projection maps each mode and action to V4 while leaving full V5 detached, unchanged and frozen', () => {
  const pairs: readonly { u: EffectorUtterance; text: string }[] = [
    { u: { mode: 'SAY', say: 'spoken', lang: 'en', prosody: { rate: -1 }, priority: 'normal' }, text: 'spoken' },
    { u: { mode: 'WRITE', write: 'written\0text' }, text: 'written\0text' },
    { u: { mode: 'BOTH', say: 'spoken', write: 'DIFFERENT WRITING', lang: 'en', prosody: { pitch: 1, energy: -1 }, priority: 'urgent' }, text: 'spoken' },
  ];
  for (const speak of pairs) for (const ask of pairs) for (const purpose of purposes) {
    for (const action of [
      { v5: { action: 'READ', item: 'item-1' }, v4: { action: 'READ_MAIL', selectedId: 'item-1' } },
      { v5: { action: 'RETAIN_COMMITMENT', selectedId: 'commitment-1' }, v4: { action: 'RETAIN_COMMITMENT', selectedId: 'commitment-1' } },
    ]) {
      const payloads = { THINK: { note: 'note' }, RECALL: { query: 'query' }, SPEAK: speak.u,
        ASK: { ...ask.u, purpose }, ACT: action.v5 };
      const z: DecisionVector = { THINK: -0.5, RECALL: 0.25, SPEAK: 1.5, ASK: 0.75, ACT: 1, REST: -1, SILENT: 0 };
      const d = accepted(payloads, z), before = JSON.stringify(d), projected = projectDecisionV5(d);
      const expected = copyDecisionV4({ version: 4, z, payloads: { THINK: payloads.THINK, RECALL: payloads.RECALL,
        SPEAK: { text: speak.text }, ASK: { text: ask.text, purpose }, ACT: action.v4 } });
      assert(expected); assert.deepEqual(projected, expected);
      assert.equal(JSON.stringify(d), before); assert.deepEqual(d.payloads, payloads);
      assert.notEqual(projected.z, d.z); assert.notEqual(projected.payloads.THINK, d.payloads.THINK);
      frozenTree(d); frozenTree(projected);
      // Run the actual original policy on both inputs; no selector, argmax or sampling logic is copied here.
      for (const context of contexts)
        assert.deepEqual(selectDecision({ ...context, decision: projected }), selectDecision({ ...context, decision: expected }));
    }
  }
});

test('projection revalidates direct input, does not freeze or mutate its caller, and uses one fixed failure', () => {
  const source = input({ SPEAK: { mode: 'BOTH', say: 'spoken', write: 'written', prosody: { rate: 0 } } });
  const before = JSON.stringify(source), projected = projectDecisionV5(source as DecisionV5);
  assert.equal(JSON.stringify(source), before); assert.equal(Object.isFrozen(source), false);
  frozenTree(projected);
  for (const forged of [null, undefined, input({ SPEAK: { mode: 'WRITE', write: 'written', priority: 'urgent' } }),
    input({ SPEAK: { mode: 'SAY', say: 'spoken', prosody: {} } }), input({}, { ...zeros, THINK: 5 })])
    assert.throws(() => projectDecisionV5(forged as DecisionV5), { message: 'COGNITIVE_DECISION_V5_INVALID' });
});

test('full V5 metadata and independent BOTH writing are never consulted by the original V4 policy', () => {
  const bare = accepted({ SPEAK: { mode: 'BOTH', say: 'same speech', write: 'first writing' },
    ASK: { mode: 'SAY', say: 'same question', purpose: 'clarify_input' } });
  const voiced = accepted({ SPEAK: { mode: 'BOTH', say: 'same speech', write: 'different independent writing',
    lang: 'en-US', priority: 'urgent', prosody: { rate: -1, pitch: 1, energy: 0.25 } },
    ASK: { mode: 'SAY', say: 'same question', purpose: 'clarify_input', lang: 'en', priority: 'normal', prosody: { pitch: -1 } } });
  assert.notDeepEqual(bare, voiced);
  const bareProjection = projectDecisionV5(bare), voicedProjection = projectDecisionV5(voiced);
  assert.deepEqual(bareProjection, voicedProjection);
  for (const context of contexts)
    assert.deepEqual(selectDecision({ ...context, decision: bareProjection }), selectDecision({ ...context, decision: voicedProjection }));
  // One policy selection, followed by lookup in the original V5. Projected text is not an effect payload.
  const selected = selectDecision({ decision: voicedProjection, seed: 42, mask: mask('SPEAK'), modulation: neutral, initiative: false });
  assert(selected.status === 'SELECTED' && selected.selected.option === 'SPEAK');
  const original = voiced.payloads[selected.selected.option];
  assert(original?.mode === 'BOTH');
  assert.equal(original.write, 'different independent writing');
  assert.equal(original.say, 'same speech'); assert.equal(original.priority, 'urgent');
  assert.deepEqual(original.prosody, { rate: -1, pitch: 1, energy: 0.25 });
  assert.deepEqual(selected.selected.payload, { text: 'same speech' });
  frozenTree(voiced);
});

test('projection preserves missing payload eligibility and original null semantics for REST and SILENT', () => {
  const projected = projectDecisionV5(accepted()); assert.deepEqual(projected.payloads, {});
  for (const option of ['REST', 'SILENT'] as const) {
    const selection = selectDecision({ decision: projected, seed: 0, mask: mask(option), modulation: neutral, initiative: false });
    assert(selection.status === 'SELECTED'); assert.deepEqual(selection.selected, { option, payload: null });
  }
  const selection = selectDecision({ decision: projected, seed: 0, mask: mask('THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT'),
    modulation: neutral, initiative: false });
  assert.equal(selection.status, 'NO_SELECTION'); assert.equal(selection.selected, null);
  assert.deepEqual(selection.effectiveMask, mask());
});
