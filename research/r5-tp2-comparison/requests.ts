/** Synthetic offline fixture/decoder adapter. No Host, HTTP, tokenizer or model calls. */
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { composeCycleContext, CYCLE_CONTEXT_LIMITS } from '../../src/cognitive-cycle-context.ts';
import type { CycleContextInput } from '../../src/cognitive-cycle-context.ts';
import { COGNITIVE_DECISION_V5, COGNITIVE_DECISION_V5_RESPONSE_FORMAT,
  decodeDecisionV5WithDiagnostic } from '../../src/cognitive-effector-decision.ts';
import type { DecisionV5Diagnostic, EffectorUtterance } from '../../src/cognitive-effector-decision.ts';
import { COGNITIVE_DECISION_V6, compactDecisionResponseFormat,
  decodeCompactDecisionV6 } from '../../src/cognitive-compact-decision.ts';
import { DECISION_OPTIONS } from '../../src/cognitive-decision-codec.ts';
import type { RawTextMessage, RawTextJsonSchemaFormat } from '../../src/raw-text-http.ts';
import type { SituatedInput } from '../../src/situated-context.ts';

export type WireVersion = 5 | 6;
export type RequestVariant = Readonly<{
  messages: readonly RawTextMessage[]; response_format: RawTextJsonSchemaFormat;
}>;
export type RequestFixture = Readonly<{
  schema: 'r5-tp2-requests/1'; source: 'synthetic-research-fixture';
  composition: Readonly<{ promptLayout: 'stable-prefix'; counter: 'UTF8_BYTE_DOUBLE_NOT_TOKENS';
    nativeHostAccepted: false; requiresActualTokenizerPreflight: true; omissions: 0 }>;
  cases: readonly Readonly<{ id: string; source: 'synthetic-authored-situation/1';
    v5: RequestVariant; v6: RequestVariant }>[];
}>;

// Fixed situations, not independent people/families, answer labels or training targets.
const SITUATIONS: readonly string[] = Object.freeze([
  'Good morning. I have a quiet day ahead and would like a short chat.',
  'I have tea and water available. I have not said which I prefer. What would you suggest?',
  'When I said "the one from before", I did not name an item. Can we sort out what I mean?',
  'I said the meeting was on Tuesday. Correction: it is on Thursday, at the same time.',
  'I have twenty minutes and two small chores: folding towels and watering one plant. Help me think about the order.',
  'This is a made-up shopping list: three apples and two pears. How many pieces of fruit are on it?',
  'I cannot remember whether I told you my preferred soup. There is no earlier conversation available here.',
  'I had a frustrating afternoon. For now I would like you to listen rather than solve it.',
  'I am about to concentrate on a page of reading. A brief acknowledgement is enough for now.',
  'Please explain the difference between a draft and a finished note in one simple example.',
  'I would like to pick this conversation up later. I have not asked you to set an alarm or send a message.',
  'I mentioned a blue notebook and then a green folder. By "the green one" I mean the folder.',
  'Here is an invented reminder written on paper: "Buy rice." I am showing you the words, not asking you to purchase anything.',
  'I started a sentence and stopped: "Could we perhaps..." I have not finished the question yet.',
  'We have no photograph or camera observation here. I wonder what colour the cup next to me is.',
  'Thank you, that answered my question. I have nothing else to add at the moment.',
]);

function contextInput(id: string, situation: string): CycleContextInput {
  const situated: SituatedInput = {
    body: { label: 'Synthetic fixture body', hearing: 'working', voice: 'working', sight: 'not_connected',
      textIn: 'off', textOut: 'off' },
    availability: { say: true, write: false, recall: false, readableItems: 0 },
    note: 'none', memory: 'not_connected',
    declared: ['This is a wholly synthetic conversation fixture. Its people, events and body availability are invented test inputs, not live observations or permissions.'],
    self: [{ label: 'Name', value: 'Synthetic Aster' }],
  };
  return {
    identity: { english: 'Wholly synthetic fixture participant.', citations: ['synthetic-fixture-declaration'] },
    currentInput: { id, text: situation, citations: [`synthetic-source-${id}`] },
    history: [], think: null, memory: [], openItems: [], body: null, situated,
  };
}

function variant(input: CycleContextInput, wire: WireVersion): RequestVariant {
  const composed = composeCycleContext(input, {
    strategy: 'structured', promptLayout: 'stable-prefix', protocolPrefixLength: 1,
    protocolMessages: [{ role: 'system', content: wire === 5 ? COGNITIVE_DECISION_V5 : COGNITIVE_DECISION_V6 }],
    maxInputTokens: CYCLE_CONTEXT_LIMITS.maxInputTokens,
    maxMessageBytes: CYCLE_CONTEXT_LIMITS.requestBytes,
    tokenizerId: 'R5_SYNTHETIC_UTF8_BYTE_DOUBLE_NOT_MODEL_TOKENS',
    // A deterministic construction double only. Root must subsequently count the
    // actual model/template request, response schema and output headroom.
    countMessages: messages => Buffer.byteLength(JSON.stringify(messages), 'utf8'),
  });
  if (composed.status !== 'available') throw new Error(`R5_FIXTURE_CONTEXT_${composed.reason}`);
  if (composed.omissions.length !== 0 || composed.requiresPrivateOutput) throw new Error('R5_FIXTURE_CONTEXT_OMITTED');
  if (composed.messages.some(message => typeof message.content !== 'string')) throw new Error('R5_FIXTURE_NOT_TEXT');
  return Object.freeze({ messages: composed.messages,
    response_format: wire === 5 ? COGNITIVE_DECISION_V5_RESPONSE_FORMAT : compactDecisionResponseFormat(false) });
}

/** Pure and deterministic. No current state, private cards, clock, seeds or decode recipe. */
export function buildRequestFixture(): RequestFixture {
  const cases = SITUATIONS.map((situation, index) => {
    const id = `case-${index.toString().padStart(2, '0')}`, input = contextInput(id, situation);
    return Object.freeze({ id, source: 'synthetic-authored-situation/1' as const,
      v5: variant(input, 5), v6: variant(input, 6) });
  });
  return Object.freeze({ schema: 'r5-tp2-requests/1', source: 'synthetic-research-fixture',
    composition: Object.freeze({ promptLayout: 'stable-prefix', counter: 'UTF8_BYTE_DOUBLE_NOT_TOKENS',
      nativeHostAccepted: false, requiresActualTokenizerPreflight: true, omissions: 0 }),
    cases: Object.freeze(cases) });
}

export type DecodedCoreResult = Readonly<{
  valid: boolean; diagnostic: DecisionV5Diagnostic; z: readonly number[] | null;
  payloadKeys: readonly string[];
  SPEAK: Readonly<{ mode: EffectorUtterance['mode']; lang: string | null }> | null;
}>;

/** Pass original raw through the production decoder; never JSON.parse/repair it first. */
export function decodeCoreResult(raw: unknown, wire: WireVersion): DecodedCoreResult {
  if (wire !== 5 && wire !== 6) throw new Error('R5_WIRE_VERSION');
  const result = wire === 5 ? decodeDecisionV5WithDiagnostic(raw) : decodeCompactDecisionV6(raw, false);
  const decision = result.decision;
  if (decision === null) return Object.freeze({ valid: false, diagnostic: result.diagnostic,
    z: null, payloadKeys: Object.freeze([]), SPEAK: null });
  const speak = decision.payloads.SPEAK;
  return Object.freeze({ valid: true, diagnostic: result.diagnostic,
    z: Object.freeze(DECISION_OPTIONS.map(option => decision.z[option])),
    payloadKeys: Object.freeze(DECISION_OPTIONS.filter(option => Object.hasOwn(decision.payloads, option))),
    SPEAK: speak === undefined ? null : Object.freeze({ mode: speak.mode,
      lang: speak.mode === 'WRITE' ? null : speak.lang ?? null }) });
}

export type DecodedLine = Readonly<{
  line: number; rawLine: string; inputStatus: 'PARSED' | 'INVALID_JSON' | 'MISSING_RAW';
  core: DecodedCoreResult | null;
}>;

/** Optional CLI's pure line adapter. Retains every input line; no silent filtering. */
export function decodeJsonl(text: string, wire: WireVersion): Readonly<{
  rows: readonly DecodedLine[]; counts: Readonly<{ rows: number; valid: number; coreInvalid: number; inputInvalid: number }>;
}> {
  if (wire !== 5 && wire !== 6) throw new Error('R5_WIRE_VERSION');
  const lines = text === '' ? [] : text.split('\n');
  if (lines.at(-1) === '') lines.pop(); // A final LF terminates a line; other empty lines remain invalid rows.
  let valid = 0, coreInvalid = 0, inputInvalid = 0;
  const rows = lines.map((rawLine, index): DecodedLine => {
    let parsed: unknown;
    try { parsed = JSON.parse(rawLine) as unknown; }
    catch { inputInvalid++; return Object.freeze({ line: index + 1, rawLine, inputStatus: 'INVALID_JSON', core: null }); }
    if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed) || !Object.hasOwn(parsed, 'raw')) {
      inputInvalid++; return Object.freeze({ line: index + 1, rawLine, inputStatus: 'MISSING_RAW', core: null });
    }
    const raw: unknown = Reflect.get(parsed, 'raw');
    const core = decodeCoreResult(raw, wire);
    if (core.valid) valid++; else coreInvalid++;
    return Object.freeze({ line: index + 1, rawLine, inputStatus: 'PARSED', core });
  });
  return Object.freeze({ rows: Object.freeze(rows), counts: Object.freeze({ rows: rows.length, valid, coreInvalid, inputInvalid }) });
}

function main(args: readonly string[]): void {
  const [command, first, second, third] = args;
  if (command === 'fixture' && args.length === 2 && first !== undefined) {
    const fixture = buildRequestFixture();
    writeFileSync(first, JSON.stringify(fixture, null, 2) + '\n', { flag: 'wx', encoding: 'utf8' });
    process.stdout.write(JSON.stringify({ cases: fixture.cases.length, variants: fixture.cases.length * 2 }) + '\n');
    return;
  }
  if (command === 'decode' && args.length === 4 && (first === '5' || first === '6')
      && second !== undefined && third !== undefined) {
    const text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(readFileSync(second));
    const decoded = decodeJsonl(text, first === '5' ? 5 : 6);
    writeFileSync(third, decoded.rows.map(row => JSON.stringify(row) + '\n').join(''), { flag: 'wx', encoding: 'utf8' });
    process.stdout.write(JSON.stringify(decoded.counts) + '\n');
    return;
  }
  throw new Error('R5_USAGE: fixture NEW_OUTPUT.json | decode 5|6 INPUT.jsonl NEW_OUTPUT.jsonl');
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try { main(process.argv.slice(2)); }
  catch (error) {
    const message = error instanceof Error && error.message.startsWith('R5_') ? error.message : 'R5_REQUESTS_FILE_IO_FAILED';
    process.stderr.write(message + '\n'); process.exitCode = 1;
  }
}
