import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { isAbsolute } from 'node:path';
import test from 'node:test';
import { createFirstClauseDecoder, firstClauseResponseFormat } from '../src/cognitive-first-clause.ts';
import type { FirstClauseFrame } from '../src/cognitive-first-clause.ts';

// Independent expected outcomes, not assertions about the schema's implementation shape.
// Only synthetic text is embedded here. Python consumes the exact exported schemas/corpus.
// Legal objects follow the existing schema's property order for native grammar engines.
// Tail order is independently tested both ways; these cases do not require arbitrary key order.
type Case = Readonly<{ id: string; visual: boolean; raw: string; expected: boolean }>;
type Shared = Omit<Case, 'visual'>;
const sha = (raw: string | Uint8Array) => createHash('sha256').update(raw).digest('hex');
const speak = { mode: 'SAY', say: 'First clause.', lang: 'en', prosody: { rate: 0 }, priority: 'normal' };
const ask = { mode: 'SAY', say: 'Which one?', purpose: 'clarify_input' };
const speakTail = { option: 'SPEAK', text: ' Second clause.' };
const askTail = { option: 'ASK', text: ' Please choose.' };
const both = { SPEAK: speak, ASK: ask };
const whole = (payloads: Record<string, unknown>, tails: readonly Record<string, unknown>[] = []) =>
  JSON.stringify({ stream_version: 1, head: { version: 6, z: [0,0,0,0,0,0,0], payloads }, tails });
const shared: Shared[] = [
  { id: 'empty-head-empty-tails', raw: whole({}), expected: true },
  { id: 'speak-no-tail', raw: whole({ SPEAK: speak }), expected: true },
  { id: 'ask-no-tail', raw: whole({ ASK: ask }), expected: true },
  { id: 'two-candidates-no-tail', raw: whole(both), expected: true },
  { id: 'speak-tail', raw: whole({ SPEAK: speak }, [speakTail]), expected: true },
  { id: 'ask-tail', raw: whole({ ASK: ask }, [askTail]), expected: true },
  { id: 'speak-ask-tails', raw: whole(both, [speakTail, askTail]), expected: true },
  { id: 'ask-speak-tails', raw: whole(both, [askTail, speakTail]), expected: true },
  { id: 'two-candidates-only-speak-tail', raw: whole(both, [speakTail]), expected: true },
  { id: 'two-candidates-only-ask-tail', raw: whole(both, [askTail]), expected: true },
  { id: 'unrelated-head-payloads', raw: whole({ THINK: { note: 'Synthetic note.' },
    RECALL: { query: 'Synthetic query.' }, SPEAK: speak, ACT: { action: 'READ', item: 'item-1' } }, [speakTail]), expected: true },
  { id: 'missing-ask-head', raw: whole({}, [askTail]), expected: false },
  { id: 'other-option-does-not-authorize-tail', raw: whole({ SPEAK: speak }, [askTail]), expected: false },
  { id: 'duplicate-speak-different-text', raw: whole({ SPEAK: speak }, [speakTail,
    { option: 'SPEAK', text: ' A distinct third clause.' }]), expected: false },
  { id: 'duplicate-ask-different-text', raw: whole({ ASK: ask }, [askTail,
    { option: 'ASK', text: ' A different question.' }]), expected: false },
  { id: 'three-tails', raw: whole(both, [speakTail, askTail, speakTail]), expected: false },
];
for (const option of ['SPEAK', 'ASK'] as const) {
  for (const mode of ['WRITE', 'BOTH'] as const) {
    const payload = { mode, ...(mode === 'BOTH' ? { say: 'Complete speech.' } : {}), write: 'Complete written text.',
      ...(option === 'ASK' ? { purpose: 'clarify_input' } : {}) };
    shared.push({ id: `${option.toLowerCase()}-${mode.toLowerCase()}-no-tail`, raw: whole({ [option]: payload }), expected: true });
    shared.push({ id: `${option.toLowerCase()}-${mode.toLowerCase()}-with-tail`,
      raw: whole({ [option]: payload }, [{ option, text: ' Illegal continuation.' }]), expected: false });
    const other = option === 'SPEAK' ? 'ASK' : 'SPEAK';
    shared.push({ id: `${other.toLowerCase()}-say-tail-alongside-${option.toLowerCase()}-${mode.toLowerCase()}`,
      raw: whole(option === 'SPEAK' ? { SPEAK: payload, ASK: ask } : { SPEAK: speak, ASK: payload },
        [other === 'SPEAK' ? speakTail : askTail]), expected: true });
  }
}
// Exact complete synthetic outputs underlying the three observed native failures.
// Their data are fixtures; no old requests, service, or captured private conversation are used.
const observed: Shared[] = [
  { id: 'observed-03-empty-head-speak-tail', expected: false,
    raw: '{"stream_version":1,"head":{"version":6,"z":[0,0,0,0,0,0,0],"payloads":{}},"tails":[{"option":"SPEAK","text":"今天喝温水。"}]}' },
  { id: 'observed-09-empty-head-speak-tail', expected: false,
    raw: '{"stream_version":1,"head":{"version":6,"z":[0,0,0,0,0,0,0],"payloads":{}},"tails":[{"option":"SPEAK","text":"我想听一个故事。"}] }' },
  { id: 'observed-11-duplicate-speak-tail', expected: false,
    raw: '{"stream_version":1,"head":{"version":6,"z":[0,0,0,0,0,0,0],"payloads":{"SPEAK":{"mode":"SAY","say":"我选咖啡。","lang":"cmn","prosody":{"rate":0}},"ASK":{ "mode":"SAY", "say": "我选咖啡。", "purpose": "clarify_input" }}},"tails":[{"option":"SPEAK","text":"我选咖啡。"},{"option":"SPEAK","text":"我选咖啡。"}] }' },
];
const corpus: Case[] = [false, true].flatMap(visual => [...shared, ...observed].map(row => ({
  ...row, visual, id: `${visual ? 'visual' : 'ordinary'}/${row.id}`,
})));
for (const [id, action] of [
  ['look', { action: 'LOOK', gaze: { x: .25, y: .75, zoom: 2 } }],
  ['open-eyes', { action: 'OPEN_EYES' }],
] as const) {
  for (const visual of [false, true]) corpus.push({ id: `${visual ? 'visual' : 'ordinary'}/act-${id}`,
    visual, raw: whole({ SPEAK: speak, ACT: action }, [speakTail]), expected: visual });
}

for (const visual of [false, true]) {
  test(`first-clause independent ${visual ? 'visual' : 'ordinary'} corpus agrees with the original decoder`, () => {
    for (const row of corpus.filter(item => item.visual === visual)) {
      for (const pieces of [[row.raw], [...row.raw]]) {
        const frames: FirstClauseFrame[] = [];
        const decoder = createFirstClauseDecoder({ visual, onFrame: frame => { frames.push(frame); } });
        const finish = () => { for (const piece of pieces) decoder.push(piece); return decoder.finish(row.raw); };
        if (!row.expected) { assert.throws(finish, /COGNITIVE_FIRST_CLAUSE_INVALID/u, row.id); continue; }
        const headRaw = finish();
        const parsed = JSON.parse(row.raw) as { head: unknown; tails: { option: string; text: string }[] };
        assert.deepEqual(JSON.parse(headRaw), parsed.head, row.id);
        assert.equal(frames.filter(frame => frame.kind === 'head').length, 1, row.id);
        assert.deepEqual(frames.filter(frame => frame.kind === 'tail').map(({ option, text }) => ({ option, text })),
          parsed.tails, row.id);
      }
    }
  });
}

test('independent corpus preserves observed bytes and exports actual schema for external validators', t => {
  assert.equal(new Set(corpus.map(row => row.id)).size, corpus.length);
  assert.deepEqual(observed.map(row => sha(row.raw)), [
    '0c6fd8139c0630a4bf1d588fa56d9213836a989960ca7c443e82e79aeb47cb03',
    '834c76f7d4475a3712672221cb0a7651b2160f637db4bc41c5ba5d215435c037',
    'f87db407b18ea56a46ff89c2eeb1dfe9f4d11f30592f8b03a09d29c448dad830',
  ]);
  const output = process.env.FIRST_CLAUSE_SCHEMA_CORPUS;
  if (output === undefined) return; // No native/schema acceptance is claimed by the Node-only tests.
  assert(isAbsolute(output), 'FIRST_CLAUSE_SCHEMA_CORPUS must name a fresh absolute output file');
  const sources = ['src/cognitive-first-clause.ts', 'src/cognitive-compact-decision.ts',
    'src/cognitive-effector-decision.ts', 'src/visual-glance-decision.ts', 'src/raw-text-http.ts',
    'test/cognitive-first-clause-schema.test.ts'];
  const artifact = { kind: 'first-clause-schema-corpus-v1', version: 1,
    schemas: { ordinary: firstClauseResponseFormat(false).json_schema.schema,
      visual: firstClauseResponseFormat(true).json_schema.schema },
    sourcePins: Object.fromEntries(sources.map(path => [path, sha(readFileSync(new URL(`../${path}`, import.meta.url)))])),
    cases: corpus };
  const raw = JSON.stringify(artifact, null, 2) + '\n';
  writeFileSync(output, raw, { encoding: 'utf8', flag: 'wx' });
  t.diagnostic(`FIRST_CLAUSE_SCHEMA_CORPUS ${JSON.stringify({ bytes: Buffer.byteLength(raw), sha256: sha(raw), cases: corpus.length })}`);
});
