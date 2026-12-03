/** Opt-in independently committed complete frames, not action-first sampling. */
import { COGNITIVE_DECISION_V6, COGNITIVE_DECISION_V6_VISUAL,
  compactDecisionResponseFormat, decodeCompactDecisionV6 } from './cognitive-compact-decision.ts';
import { decodeDecisionV5WithDiagnostic } from './cognitive-effector-decision.ts';
import type { DecisionV5 } from './cognitive-effector-decision.ts';
import { parseChoiceFinal, wellFormed } from './live-choice-wire.ts';
import { captureRawTextJsonSchemaFormat, RAW_TEXT_HTTP_LIMITS } from './raw-text-http.ts';
import type { RawTextJsonObject } from './raw-text-http.ts';

export type FloorFunction = 'answer' | 'thinking';
export type FirstClauseFrame = Readonly<{ kind: 'head'; raw: string; floorFunctions?: Readonly<Partial<Record<'SPEAK' | 'ASK', FloorFunction>>> }>
  | Readonly<{ kind: 'tail'; option: 'SPEAK' | 'ASK'; text: string; floorFunction?: 'answer' }>;
const invalid = (): never => { throw new Error('COGNITIVE_FIRST_CLAUSE_INVALID'); };
const ws = (c: string | undefined) => c !== undefined && /[ \t\r\n]/u.test(c);

export function firstClauseProtocol(visual = false, functionalFloor = false): string {
  const original = visual ? COGNITIVE_DECISION_V6_VISUAL : COGNITIVE_DECISION_V6;
  const emptyExample = '{"version":6,"z":[0,0,0,0,0,0,0],"payloads":{}}.';
  return original.replace('Choose what to do now. Return exactly one JSON object ',
    'Choose what to do now. The head field must be a complete decision object ')
    .replace(emptyExample, 'with version 6, the seven-score array z and the payloads object.')
    + '\nReturn one outer JSON object with exactly these fields in order: stream_version (1), head (the complete decision), tails (an array). '
    + 'Score positions are z[0]=THINK, z[1]=RECALL, z[2]=SPEAK, z[3]=ASK, z[4]=ACT, z[5]=REST, z[6]=SILENT. '
    + 'Higher scores express stronger preference for that option. All seven scores equal to zero express equal model preferences, not selection of an option whose payload happens to be present. '
    + 'Express your current preferences at their matching positions and provide each intended candidate in head.payloads; Core selects using its original policy. '
    + 'For the spoken part of SPEAK or ASK, put the first useful spoken thought in head.payloads[option].say. Use everyday phrasing; a short fragment can stand alone. Expand when wanted. '
    + 'In Chinese, prefer 2–6 characters for an opening that makes sense on its own. Keep negation with what it changes, numbers with their units, and names intact. Use a longer opening whenever meaning requires it. '
    + 'A routine glance or a quiet pause can pass in SILENT. Speak up when you have something worth sharing or asking. '
    + 'tails may contain at most one {"option":"SPEAK"|"ASK","text":"..."} per head SAY candidate. '
    + 'A tail continues its candidate; do not repeat the first clause. If head.payloads[option].say already completes the intended utterance, leave that candidate without a tail. '
    + 'Core delivers only the selected candidate. You do not receive that selection in this request. '
    + 'Each head.payloads[option].say plus its tail is at most 1024 UTF-8 bytes, with no NUL and well-formed Unicode. '
    + 'Include any joining space or punctuation in the tail; Core will not rewrite words. '
    + 'Voice fields come from the same candidate in head.payloads. WRITE/BOTH and other payloads remain complete in head and have no tails. '
    + `The entire outer JSON including escapes fits ${RAW_TEXT_HTTP_LIMITS.finalBytes} UTF-8 bytes. `
    + 'A complete head or tail may already be delivered; never revise an earlier frame. No duplicate or extra fields.'
    + (functionalFloor ? '\nDuring partial hearing, express your own current preference with the seven scores. You may want to answer, prefer to think privately, or stay silent. '
      + 'A listening_stance in the final context is your tentative earlier preference. Reconsider it freely given the actual words and current state. '
      + 'For a pure SAY head you may mark floor_function as "answer" for a substantive answer or question, or "thinking" if you choose a natural spoken lead while considering the answer. '
      + 'Answer directly when ready. A thinking lead uses your own wording and may precede substantive content in its original tail. An actual substantive tail may label itself with floor_function "answer". Omit this label on further thinking. Private THINK and SILENT remain available.' : '');
}
export function firstClauseResponseFormat(visual = false, functionalFloor = false) {
  const original = compactDecisionResponseFormat(visual).json_schema.schema;
  let head = original;
  if (functionalFloor) {
    // Only the pure spoken variants can describe the function of their own first clause.
    const properties = original.properties as RawTextJsonObject, payloads = properties.payloads as RawTextJsonObject;
    const options = payloads.properties as RawTextJsonObject;
    const spoken = Object.fromEntries((['SPEAK', 'ASK'] as const).map(option => {
      const entry = options[option] as RawTextJsonObject;
      return [option, { ...entry, oneOf: (entry.oneOf as readonly RawTextJsonObject[]).map(mode => {
        const fields = mode.properties as RawTextJsonObject;
        return (fields.mode as RawTextJsonObject).const === 'SAY' ? { ...mode, properties: {
          ...fields, floor_function: { type: 'string', enum: ['answer', 'thinking'] },
        } } : mode;
      }) }];
    }));
    head = { ...original, properties: { ...properties, payloads: { ...payloads, properties: { ...options, ...spoken } } } };
  }
  const headProperties = head.properties as RawTextJsonObject;
  const payloads = headProperties.payloads as RawTextJsonObject;
  const payloadProperties = payloads.properties as RawTextJsonObject;
  const orders: readonly (readonly ('SPEAK' | 'ASK')[])[] = [
    [], ['SPEAK'], ['ASK'], ['SPEAK', 'ASK'], ['ASK', 'SPEAK'],
  ];
  // These five complete alternatives encode the decoder's head/tail relationship
  // without relying on conditional or intersecting schemas in the grammar engine.
  const schema: RawTextJsonObject = { anyOf: orders.map(options => {
    const requiredSay = Object.fromEntries(options.map(option => {
      const modes = (payloadProperties[option] as RawTextJsonObject).oneOf as readonly RawTextJsonObject[];
      const say = modes.find(mode => ((mode.properties as RawTextJsonObject).mode as RawTextJsonObject).const === 'SAY');
      if (say === undefined) throw new Error('COGNITIVE_FIRST_CLAUSE_SCHEMA');
      return [option, say];
    }));
    const boundHead = options.length === 0 ? head : { ...head, properties: { ...headProperties,
      payloads: { ...payloads, required: [...(payloads.required as readonly string[]), ...options],
        properties: { ...payloadProperties, ...requiredSay } },
    } };
    return { type: 'object', additionalProperties: false,
      required: ['stream_version', 'head', 'tails'], properties: {
        stream_version: { type: 'integer', const: 1 }, head: boundHead,
        tails: { type: 'array', minItems: options.length, maxItems: options.length, items: false,
          ...(options.length === 0 ? {} : { prefixItems: options.map(option => ({
            type: 'object', additionalProperties: false, required: ['option', 'text'], properties: {
              option: { type: 'string', const: option },
              text: { type: 'string', minLength: 1, maxLength: 1024, pattern: '^[^\\u0000]*$' },
              ...(functionalFloor && {floor_function: {type: 'string', const: 'answer'}}),
            },
          })) }),
        },
      },
    };
  }) };
  return captureRawTextJsonSchemaFormat({ type: 'json_schema', json_schema: {
    name: visual ? 'galatea_first_clause_v1_visual' : 'galatea_first_clause_v1', strict: true, schema } });
}

/** Balanced boundaries locate candidates only; the original wire checker still validates every complete value. */
function valueEnd(text: string, start: number): number | null {
  const first = text[start];
  if (first === undefined) return null;
  if (first === '"') {
    for (let i = start + 1; i < text.length; i++) {
      if (text[i] === '\\') i++;
      else if (text[i] === '"') return i + 1;
    }
    return null;
  }
  if (first === '{' || first === '[') {
    const stack: string[] = [first];
    let quoted = false;
    for (let i = start + 1; i < text.length; i++) {
      const c = text[i]!;
      if (quoted) { if (c === '\\') i++; else if (c === '"') quoted = false; continue; }
      if (c === '"') quoted = true;
      else if (c === '{' || c === '[') stack.push(c);
      else if (c === '}' || c === ']') {
        if (stack.pop() !== (c === '}' ? '{' : '[')) invalid();
        if (stack.length === 0) return i + 1;
      }
    }
    return null;
  }
  for (let i = start; i < text.length; i++) if (ws(text[i]) || /[,}\]]/u.test(text[i]!)) return i;
  return null;
}
function parsedValue(raw: string): unknown {
  // This call supplies wire checks only; our independent closed frame shape follows below.
  if (decodeDecisionV5WithDiagnostic(raw).diagnostic.stage === 'WIRE') invalid();
  return parseChoiceFinal(raw);
}
function tailValue(raw: string, functionalFloor: boolean): Extract<FirstClauseFrame, { kind: 'tail' }> {
  const value = parsedValue(raw);
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return invalid();
  const r = value as Record<string, unknown>;
  const marked = functionalFloor && Object.hasOwn(r, 'floor_function') && r.floor_function === 'answer';
  if (Object.keys(r).length !== (marked ? 3 : 2) || !Object.hasOwn(r, 'option') || !Object.hasOwn(r, 'text')
    || (r.option !== 'SPEAK' && r.option !== 'ASK') || typeof r.text !== 'string' || !r.text.trim()
    || r.text.includes('\0') || !wellFormed(r.text) || Buffer.byteLength(r.text, 'utf8') > 1024) return invalid();
  return Object.freeze({ kind: 'tail', option: r.option, text: r.text, ...(marked && {floorFunction: 'answer' as const}) });
}

/** One bounded request only. Observers are synchronous; their failure poisons this decoder, never rewinds emitted effects. */
export function createFirstClauseDecoder(input: Readonly<{ visual?: boolean; functionalFloor?: boolean; onFrame(frame: FirstClauseFrame): void }>) {
  let text = '', at = 0, state: 'root' | 'key' | 'colon' | 'value' | 'after' | 'tail' | 'tailAfter' | 'done' = 'root';
  let key = '', allowEnd = true, version = false, headRaw: string | null = null, head: DecisionV5 | null = null;
  let floorFunctions: Extract<FirstClauseFrame, {kind: 'head'}>['floorFunctions'];
  let emittedHead = false, feeding = false, failed = false;
  const keys = new Set<string>(), tails: Extract<FirstClauseFrame, { kind: 'tail' }>[] = [], emittedTails = new Set<string>();
  const emit = () => {
    if (!version || headRaw === null || head === null) return;
    if (!emittedHead) { emittedHead = true; input.onFrame(Object.freeze({ kind: 'head', raw: headRaw, ...(floorFunctions && {floorFunctions}) })); if (failed) invalid(); }
    for (const tail of tails) if (!emittedTails.has(tail.option)) {
      const utterance = head.payloads[tail.option];
      if (utterance?.mode !== 'SAY' || Buffer.byteLength(utterance.say + tail.text, 'utf8') > 1024) invalid();
      emittedTails.add(tail.option); input.onFrame(tail); if (failed) invalid();
    }
  };
  const parse = () => {
    while (true) {
      while (ws(text[at])) at++;
      const c = text[at];
      if (c === undefined) return;
      if (state === 'done') invalid();
      if (state === 'root') { if (c !== '{') invalid(); at++; state = 'key'; continue; }
      if (state === 'key') {
        if (c === '}') {
          if (!allowEnd || keys.size !== 3 || !version || headRaw === null) invalid();
          at++; state = 'done'; continue;
        }
        if (c !== '"') invalid();
        const end = valueEnd(text, at); if (end === null) return;
        const value = parsedValue(text.slice(at, end));
        if (typeof value !== 'string' || !['stream_version', 'head', 'tails'].includes(value) || keys.has(value)) invalid();
        key = value as string; keys.add(key); at = end; state = 'colon'; continue;
      }
      if (state === 'colon') { if (c !== ':') invalid(); at++; state = 'value'; continue; }
      if (state === 'value') {
        if (key === 'tails') { if (c !== '[') invalid(); at++; allowEnd = true; state = 'tail'; continue; }
        const end = valueEnd(text, at); if (end === null) return;
        const raw = text.slice(at, end);
        if (key === 'stream_version') { if (parsedValue(raw) !== 1) invalid(); version = true; }
        else {
          let decisionRaw = raw;
          if (input.functionalFloor) {
            // Check exact original bytes, including duplicate keys, before removing only the two opt-in annotations.
            const value = parsedValue(raw) as { payloads?: Partial<Record<'SPEAK' | 'ASK', { mode?: unknown; floor_function?: unknown }>> } | null;
            const functions: Partial<Record<'SPEAK' | 'ASK', FloorFunction>> = {};
            for (const option of ['SPEAK', 'ASK'] as const) {
              const candidate = value?.payloads?.[option];
              if (!candidate || !Object.hasOwn(candidate, 'floor_function')) continue;
              const marker = candidate.floor_function;
              if (candidate.mode !== 'SAY' || (marker !== 'answer' && marker !== 'thinking')) return invalid();
              functions[option] = marker; delete candidate.floor_function;
            }
            if (Object.keys(functions).length) {
              floorFunctions = Object.freeze(functions); decisionRaw = JSON.stringify(value);
            }
          }
          const decoded = decodeCompactDecisionV6(decisionRaw, input.visual === true);
          if (decoded.decision === null) invalid();
          headRaw = decisionRaw; head = decoded.decision;
        }
        at = end; state = 'after'; emit(); continue;
      }
      if (state === 'tail') {
        if (c === ']') { if (!allowEnd) invalid(); at++; state = 'after'; continue; }
        const end = valueEnd(text, at); if (end === null) return;
        const tail = tailValue(text.slice(at, end), input.functionalFloor === true);
        if (tails.some(item => item.option === tail.option) || tails.length >= 2) invalid();
        tails.push(tail); at = end; state = 'tailAfter'; emit(); continue;
      }
      if (state === 'tailAfter') {
        if (c === ']') { at++; state = 'after'; continue; }
        if (c !== ',') invalid(); at++; allowEnd = false; state = 'tail'; continue;
      }
      if (state === 'after') {
        if (c === '}') { if (keys.size !== 3 || !version || headRaw === null) invalid(); at++; state = 'done'; continue; }
        if (c !== ',') invalid(); at++; allowEnd = false; state = 'key';
      }
    }
  };
  return Object.freeze({
    push(delta: string): void {
      if (failed || feeding || typeof delta !== 'string') { failed = true; invalid(); }
      feeding = true;
      try {
        text += delta;
        if (Buffer.byteLength(text, 'utf8') > RAW_TEXT_HTTP_LIMITS.finalBytes) invalid();
        parse();
      } catch (error) { failed = true; throw error; }
      finally { feeding = false; }
    },
    finish(final: string): string {
      if (failed || feeding || state !== 'done' || final !== text || !emittedHead || headRaw === null) return invalid();
      parsedValue(text); // Whole wire validation does not undo already committed valid frames.
      return headRaw;
    },
  });
}
