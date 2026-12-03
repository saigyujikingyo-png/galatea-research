/** Pure V5 candidate codec. No action selection, authority grant, text delivery or PCM generation. */
import { isProxy } from 'node:util/types';
import { CHAT_HTTP_LIMITS } from './chat-http-service.ts';
import { copyDecisionV4, DECISION_OPTIONS, DECISION_WIRE_LIMITS } from './cognitive-decision-codec.ts';
import type { AskPurpose, DecisionOption, DecisionPayloads, DecisionV4, DecisionVector } from './cognitive-decision-codec.ts';
import { liveText, parseChoiceFinal, wellFormed } from './live-choice-wire.ts';
import { captureRawTextJsonSchemaFormat, RAW_TEXT_HTTP_LIMITS } from './raw-text-http.ts';
import type { RawTextJsonObject, RawTextJsonSchemaFormat } from './raw-text-http.ts';

/** Normalized voice intent, never Hz, physical speaking rate or PCM. No implicit defaults. */
export type EffectorProsody = Readonly<{ rate?: number; pitch?: number; energy?: number }>;
export type EffectorUtterance =
  | Readonly<{ mode: 'SAY'; say: string; lang?: string; prosody?: EffectorProsody; priority?: 'normal' | 'urgent' }>
  | Readonly<{ mode: 'WRITE'; write: string }>
  | Readonly<{ mode: 'BOTH'; say: string; write: string; lang?: string; prosody?: EffectorProsody; priority?: 'normal' | 'urgent' }>;

type PayloadOption = Exclude<DecisionOption, 'REST' | 'SILENT'>;
// THINK/RECALL and the null semantics of REST/SILENT stay exactly V4's; quiet options have no entry.
type EffectorPayloads = Omit<DecisionPayloads, 'SPEAK' | 'ASK' | 'ACT'> & {
  SPEAK: EffectorUtterance;
  ASK: EffectorUtterance & Readonly<{ purpose: AskPurpose }>;
  ACT: Readonly<{ action: 'READ'; item: string }> | Readonly<{ action: 'RETAIN_COMMITMENT'; selectedId: string }>;
};
export type DecisionV5 = Readonly<{
  version: 5;
  z: DecisionVector;
  payloads: Readonly<Partial<Pick<EffectorPayloads, PayloadOption>>>;
}>;

export const EFFECTOR_DECISION_PROTOCOL = 'COGNITIVE_DECISION_V5';
/** Static action grammar only. WRITE never implies speaking. */
export const COGNITIVE_DECISION_V5 = 'Choose what to do now. Return exactly one JSON object '
  + '{"version":5,"z":{"THINK":0,"RECALL":0,"SPEAK":0,"ASK":0,"ACT":0,"REST":0,"SILENT":0},"payloads":{}}. '
  + `Each of the seven scores must appear exactly once as a finite number in [-${DECISION_WIRE_LIMITS.logit},${DECISION_WIRE_LIMITS.logit}] expressing preference. `
  + 'Optional payload entries: THINK {"note":"..."}, RECALL {"query":"..."}, '
  + 'SPEAK {"mode":"SAY","say":"..."} for speech, {"mode":"WRITE","write":"..."} for writing, '
  + 'or {"mode":"BOTH","say":"...","write":"..."} for independent spoken and written texts. WRITE means writing only, never default speaking. '
  + 'ASK uses the same modes and adds "purpose":"clarify_input"|"resolve_conflict"|"clarify_commitment". '
  + 'SAY and BOTH may add "lang", "prosody" and "priority"; WRITE allows none of these. '
  + 'lang must match /^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$/u and be at most 16 characters, with no normalization. '
  + 'prosody is a nonempty object containing only rate, pitch and/or energy, each a finite number in [-1,1]. '
  + 'These are normalized voice intent, not Hz, physical speaking rate or PCM. priority is "normal" or "urgent". '
  + 'Omitted voice fields stay unspecified; there are no defaults. '
  + 'ACT is {"action":"READ","item":"..."} to name one item to read, or {"action":"RETAIN_COMMITMENT","selectedId":"..."}. '
  + 'Omit unavailable payload entries. REST and SILENT have no payload entries. '
  + 'REST and SILENT end this cycle without output, a state change or a scheduled wake; REST does not enter sleep. '
  + 'If you choose to sleep, use ACT with action RETAIN_COMMITMENT and selectedId equal to the id of an available sleep plan in pending. '
  + 'Choose whether to sleep, not a sleep stage; the configured internal sleep process controls stages and waking. '
  + 'A non-quiet candidate you intend to execute needs its corresponding payload; without it that option is unavailable. '
  + 'THINK is a short note for a later opportunity, not a prerequisite before every answer. '
  + 'All texts must be nonblank and well-formed Unicode. '
  + `THINK note has no NUL and at most ${DECISION_WIRE_LIMITS.noteBytes} UTF-8 bytes. `
  + `RECALL query has no NUL and at most ${DECISION_WIRE_LIMITS.queryUnits} UTF-16 units and ${DECISION_WIRE_LIMITS.queryBytes} UTF-8 bytes. `
  + 'Spoken say has no NUL and at most 1024 UTF-8 bytes. '
  + `Written write is at most ${CHAT_HTTP_LIMITS.textUnits} UTF-16 units and ${CHAT_HTTP_LIMITS.textBytes} UTF-8 bytes; an escaped NUL is permitted. `
  + 'Identifiers must be nonblank, well-formed and free of C0/C1 control characters: READ item at most 16 UTF-8 bytes; '
  + `RETAIN_COMMITMENT selectedId at most ${DECISION_WIRE_LIMITS.selectedIdUnits} UTF-16 units and ${DECISION_WIRE_LIMITS.selectedIdBytes} UTF-8 bytes. `
  + 'Use only the fields for the chosen mode and action. No duplicate or extra fields or explicit null values. '
  + `The entire JSON object including escapes must fit in ${RAW_TEXT_HTTP_LIMITS.finalBytes} UTF-8 bytes.`;

const PAYLOAD_OPTIONS = DECISION_OPTIONS.filter((option): option is PayloadOption => option !== 'REST' && option !== 'SILENT');
const PROSODY_KEYS = ['rate', 'pitch', 'energy'] as const;
const UTTERANCE_FIELDS = ['say', 'write', 'lang', 'prosody', 'priority'] as const;
// Grammar reference: 0d0191c50326fc9a291effb63314a78e5dbbb926, edge-percept-contract.ts (LANG).
const LANG = /^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$/u;
const SAY_BYTES = 1024, ITEM_BYTES = 16;
const INVALID_PROJECTION = 'COGNITIVE_DECISION_V5_INVALID';

function schemaObject(properties: RawTextJsonObject, required: readonly string[]): RawTextJsonObject {
  return { type: 'object', properties, required, additionalProperties: false };
}
const schemaText = (maxLength: number, noNul = true): RawTextJsonObject => ({
  type: 'string', minLength: 1, maxLength, ...(noNul ? { pattern: '^[^\\u0000]*$' } : {}),
});
const schemaVoice: RawTextJsonObject = {
  lang: { type: 'string', maxLength: 16, pattern: LANG.source },
  prosody: { ...schemaObject(Object.fromEntries(PROSODY_KEYS.map(key => [key,
    { type: 'number', minimum: -1, maximum: 1 }])), []), minProperties: 1 },
  priority: { type: 'string', enum: ['normal', 'urgent'] },
};
function schemaUtterance(mode: EffectorUtterance['mode'], ask: boolean): RawTextJsonObject {
  return schemaObject({
    mode: { type: 'string', const: mode },
    ...(mode === 'WRITE' ? {} : { say: schemaText(SAY_BYTES), ...schemaVoice }),
    ...(mode === 'SAY' ? {} : { write: schemaText(CHAT_HTTP_LIMITS.textUnits, false) }),
    ...(ask ? { purpose: { type: 'string', enum: ['clarify_input', 'resolve_conflict', 'clarify_commitment'] } } : {}),
  }, ['mode', ...(mode === 'WRITE' ? [] : ['say']), ...(mode === 'SAY' ? [] : ['write']), ...(ask ? ['purpose'] : [])]);
}
/** Standard per-call response_format, not a new authority or proof of backend support.
 * JSON Schema character limits do not express the codec's exact UTF-16/UTF-8,
 * nonblank and well-formed-text rules. The original codec still checks all of them. */
export const COGNITIVE_DECISION_V5_RESPONSE_FORMAT: RawTextJsonSchemaFormat = captureRawTextJsonSchemaFormat({
  type: 'json_schema', json_schema: { name: 'galatea_cognitive_decision_v5', strict: true,
    schema: schemaObject({
      version: { type: 'integer', const: 5 },
      z: schemaObject(Object.fromEntries(DECISION_OPTIONS.map(option => [option,
        { type: 'number', minimum: -DECISION_WIRE_LIMITS.logit, maximum: DECISION_WIRE_LIMITS.logit }])), DECISION_OPTIONS),
      payloads: schemaObject({
        THINK: schemaObject({ note: schemaText(DECISION_WIRE_LIMITS.noteBytes) }, ['note']),
        RECALL: schemaObject({ query: schemaText(DECISION_WIRE_LIMITS.queryUnits) }, ['query']),
        SPEAK: { oneOf: ['SAY', 'WRITE', 'BOTH'].map(mode => schemaUtterance(mode as EffectorUtterance['mode'], false)) },
        ASK: { oneOf: ['SAY', 'WRITE', 'BOTH'].map(mode => schemaUtterance(mode as EffectorUtterance['mode'], true)) },
        ACT: { oneOf: [
          schemaObject({ action: { type: 'string', const: 'READ' },
            item: { ...schemaText(ITEM_BYTES), pattern: '^[^\\u0000-\\u001f\\u007f-\\u009f]*$' } }, ['action', 'item']),
          schemaObject({ action: { type: 'string', const: 'RETAIN_COMMITMENT' },
            selectedId: { ...schemaText(DECISION_WIRE_LIMITS.selectedIdUnits),
              pattern: '^[^\\u0000-\\u001f\\u007f-\\u009f]*$' } }, ['action', 'selectedId']),
        ] },
      }, []),
    }, ['version', 'z', 'payloads']),
  },
});

const DIAGNOSTIC_FIELDS = Object.freeze(['root', 'version', 'z', 'payloads', 'options', 'other',
  ...DECISION_OPTIONS, 'note', 'query', 'mode', ...UTTERANCE_FIELDS, 'purpose', 'action', 'item', 'selectedId',
  ...PROSODY_KEYS] as const);
export type DecisionV5Diagnostic = Readonly<{
  stage: 'WIRE' | 'SCHEMA' | 'POLICY';
  reason: 'VALID' | 'NOT_STRING' | 'EMPTY' | 'RAW_LIMIT' | 'INVALID_UNICODE' | 'JSON_SYNTAX'
    | 'MULTIPLE_OBJECTS' | 'DUPLICATE_FIELD' | 'ROOT_FIELDS' | 'VERSION' | 'SCORES'
    | 'PAYLOAD_FIELDS' | 'PAYLOAD' | 'CANONICAL_LIMIT' | 'NO_ELIGIBLE_OPTION';
  field: typeof DIAGNOSTIC_FIELDS[number] | null;
}>;
export type DecisionV5DecodeResult = Readonly<{ decision: DecisionV5 | null; diagnostic: DecisionV5Diagnostic }>;
function diagnosed(decision: DecisionV5 | null, stage: DecisionV5Diagnostic['stage'],
  reason: DecisionV5Diagnostic['reason'], field: DecisionV5Diagnostic['field']): DecisionV5DecodeResult {
  return Object.freeze({ decision, diagnostic: Object.freeze({ stage, reason, field }) });
}

/** Closed own enumerable data, with proxies rejected before reflection and without caller property reads. */
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> | null {
  if (value === null || typeof value !== 'object' || isProxy(value)) return null;
  const prototype: unknown = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) return null;
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  if (keys.length < required.length || keys.length > required.length + optional.length) return null;
  const copy = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    if (typeof key !== 'string' || (!required.includes(key) && !optional.includes(key))) return null;
    const descriptor = descriptors[key]!;
    if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) return null;
    copy[key] = descriptor.value;
  }
  return required.every(key => Object.hasOwn(copy, key)) ? copy : null;
}

function smallText(value: unknown, bytes: number): value is string {
  return typeof value === 'string' && value.length <= bytes && value.trim() !== '' && !value.includes('\0')
    && wellFormed(value) && Buffer.byteLength(value, 'utf8') <= bytes;
}

function prosody(value: unknown): EffectorProsody | null {
  const r = record(value, [], PROSODY_KEYS);
  if (r === null || Object.keys(r).length === 0) return null;
  const copy: { rate?: number; pitch?: number; energy?: number } = {};
  for (const key of PROSODY_KEYS) {
    if (!Object.hasOwn(r, key)) continue;
    const n = r[key];
    if (typeof n !== 'number' || !Number.isFinite(n) || n < -1 || n > 1) return null;
    copy[key] = n;
  }
  return Object.freeze(copy);
}

/** Only accepts the local descriptor snapshot, never a caller-owned record. Purpose is validated by V4. */
function utterance(r: Record<string, unknown>): EffectorUtterance | null {
  if (r.mode === 'WRITE') {
    if (!liveText(r.write) || ['say', 'lang', 'prosody', 'priority'].some(key => Object.hasOwn(r, key))) return null;
    return Object.freeze({ mode: 'WRITE', write: r.write });
  }
  if ((r.mode !== 'SAY' && r.mode !== 'BOTH') || !smallText(r.say, SAY_BYTES)) return null;
  if (r.mode === 'SAY' ? Object.hasOwn(r, 'write') : !liveText(r.write)) return null;
  const voice: { lang?: string; prosody?: EffectorProsody; priority?: 'normal' | 'urgent' } = {};
  if (Object.hasOwn(r, 'lang')) {
    if (typeof r.lang !== 'string' || r.lang.length > 16 || !LANG.test(r.lang)) return null;
    voice.lang = r.lang;
  }
  if (Object.hasOwn(r, 'prosody')) {
    const p = prosody(r.prosody);
    if (p === null) return null;
    voice.prosody = p;
  }
  if (Object.hasOwn(r, 'priority')) {
    if (r.priority !== 'normal' && r.priority !== 'urgent') return null;
    voice.priority = r.priority;
  }
  return r.mode === 'SAY' ? Object.freeze({ mode: 'SAY', say: r.say, ...voice })
    : Object.freeze({ mode: 'BOTH', say: r.say, write: r.write as string, ...voice });
}

function policyText(value: EffectorUtterance): string { return value.mode === 'WRITE' ? value.write : value.say; }

/** Revalidates unknown in-process input and returns a detached, deeply frozen syntax copy. */
export function copyDecisionV5(value: unknown): DecisionV5 | null {
  const root = record(value, ['version', 'z', 'payloads']);
  if (root === null || root.version !== 5) return null;
  const supplied = record(root.payloads, [], PAYLOAD_OPTIONS);
  if (supplied === null) return null;
  const commonPayloads: Record<string, unknown> = {};
  const payloads: Partial<Pick<EffectorPayloads, PayloadOption>> = {};
  let ask: EffectorUtterance | undefined;
  for (const option of PAYLOAD_OPTIONS) {
    if (!Object.hasOwn(supplied, option)) continue;
    switch (option) {
      case 'THINK': case 'RECALL': commonPayloads[option] = supplied[option]; break;
      case 'SPEAK': case 'ASK': {
        const p = record(supplied[option], option === 'ASK' ? ['mode', 'purpose'] : ['mode'], UTTERANCE_FIELDS);
        if (p === null) return null;
        const u = utterance(p);
        if (u === null) return null;
        if (option === 'SPEAK') {
          payloads.SPEAK = u;
          commonPayloads.SPEAK = { text: policyText(u) };
        } else {
          ask = u;
          commonPayloads.ASK = { text: policyText(u), purpose: p.purpose };
        }
        break;
      }
      case 'ACT': {
        const p = record(supplied.ACT, ['action'], ['item', 'selectedId']);
        if (p === null) return null;
        if (p.action === 'READ') {
          if (Object.hasOwn(p, 'selectedId') || !smallText(p.item, ITEM_BYTES) || /[\u0000-\u001f\u007f-\u009f]/u.test(p.item)) return null;
          payloads.ACT = Object.freeze({ action: 'READ', item: p.item });
          commonPayloads.ACT = { action: 'READ_MAIL', selectedId: p.item };
        } else if (p.action === 'RETAIN_COMMITMENT' && !Object.hasOwn(p, 'item')) {
          commonPayloads.ACT = { action: 'RETAIN_COMMITMENT', selectedId: p.selectedId };
        } else return null;
        break;
      }
    }
  }
  // The original codec owns all score, THINK, RECALL, ASK-purpose and retained-id validation.
  // V4 guards the original z/THINK/RECALL objects itself; other common fields are our snapshots or fresh values.
  const common = copyDecisionV4({ version: 4, z: root.z, payloads: commonPayloads });
  if (common === null) return null;
  if (common.payloads.THINK !== undefined) payloads.THINK = common.payloads.THINK;
  if (common.payloads.RECALL !== undefined) payloads.RECALL = common.payloads.RECALL;
  if (ask !== undefined) payloads.ASK = Object.freeze({ ...ask, purpose: common.payloads.ASK!.purpose });
  if (common.payloads.ACT?.action === 'RETAIN_COMMITMENT')
    payloads.ACT = Object.freeze({ action: 'RETAIN_COMMITMENT', selectedId: common.payloads.ACT.selectedId });
  const copied: DecisionV5 = Object.freeze({ version: 5, z: common.z, payloads: Object.freeze(payloads) });
  // Serialize only our fresh fully validated copies, never an unknown input or its toJSON hook.
  return Buffer.byteLength(JSON.stringify(copied), 'utf8') <= RAW_TEXT_HTTP_LIMITS.finalBytes ? copied : null;
}

/** Count every object member, including nested prosody; colons and escapes inside strings are data. */
function fieldCount(raw: string): number {
  let quoted = false, count = 0;
  for (let index = 0; index < raw.length; index++) {
    if (quoted && raw[index] === '\\') index++;
    else if (raw[index] === '"') quoted = !quoted;
    else if (!quoted && raw[index] === ':') count++;
  }
  return count;
}

/** Only inspect member spelling after the original JSON parser succeeded. This
 * does not parse values or admit wire input. Arbitrary names never leave this scan. */
function duplicatedField(raw: string): DecisionV5Diagnostic['field'] {
  const objects: Set<string>[] = [];
  for (let index = 0; index < raw.length; index++) {
    if (raw[index] === '{') objects.push(new Set());
    else if (raw[index] === '}') objects.pop();
    else if (raw[index] === '"') {
      const start = index++;
      while (index < raw.length && raw[index] !== '"') { if (raw[index] === '\\') index++; index++; }
      let next = index + 1;
      while (next < raw.length && /[ \t\r\n]/u.test(raw[next]!)) next++;
      if (raw[next] !== ':' || objects.length === 0) continue;
      const key = parseChoiceFinal(raw.slice(start, index + 1));
      if (typeof key !== 'string') continue;
      const members = objects.at(-1)!;
      if (members.has(key)) return DIAGNOSTIC_FIELDS.find(field => field === key) ?? 'other';
      members.add(key);
    }
  }
  return null;
}
/** Diagnoses two complete concatenated root objects using the original parser on
 * both pieces. A balanced-brace scan alone never establishes JSON validity. */
function twoObjects(raw: string): boolean {
  const text = raw.trim();
  if (!text.startsWith('{')) return false;
  let depth = 0, quoted = false;
  for (let index = 0; index < text.length; index++) {
    const char = text[index];
    if (quoted && char === '\\') { index++; continue; }
    if (char === '"') { quoted = !quoted; continue; }
    if (quoted) continue;
    if (char === '{') depth++;
    else if (char === '}' && --depth === 0) {
      const tail = text.slice(index + 1).trim();
      if (!tail.startsWith('{')) return false;
      const first = parseChoiceFinal(text.slice(0, index + 1)), second = parseChoiceFinal(tail);
      return first !== null && typeof first === 'object' && !Array.isArray(first)
        && second !== null && typeof second === 'object' && !Array.isArray(second);
    }
  }
  return false;
}
function schemaFailure(value: unknown): DecisionV5DecodeResult {
  const root = record(value, ['version', 'z', 'payloads']);
  if (root === null) return diagnosed(null, 'SCHEMA', 'ROOT_FIELDS', 'root');
  if (root.version !== 5) return diagnosed(null, 'SCHEMA', 'VERSION', 'version');
  if (copyDecisionV4({ version: 4, z: root.z, payloads: {} }) === null) return diagnosed(null, 'SCHEMA', 'SCORES', 'z');
  const payloads = record(root.payloads, [], PAYLOAD_OPTIONS);
  if (payloads === null) return diagnosed(null, 'SCHEMA', 'PAYLOAD_FIELDS', 'payloads');
  // Ask the unchanged codec which known payload fails, without storing its text.
  for (const option of PAYLOAD_OPTIONS) if (Object.hasOwn(payloads, option)
    && copyDecisionV5({ version: 5, z: root.z, payloads: { [option]: payloads[option] } }) === null)
    return diagnosed(null, 'SCHEMA', 'PAYLOAD', option);
  return diagnosed(null, 'SCHEMA', 'CANONICAL_LIMIT', 'root');
}
/** Fixed metadata only. No repair, alternate extraction, quoted input or retry. */
export function decodeDecisionV5WithDiagnostic(raw: unknown): DecisionV5DecodeResult {
  if (typeof raw !== 'string') return diagnosed(null, 'WIRE', 'NOT_STRING', 'root');
  if (raw.length > RAW_TEXT_HTTP_LIMITS.finalBytes || Buffer.byteLength(raw, 'utf8') > RAW_TEXT_HTTP_LIMITS.finalBytes)
    return diagnosed(null, 'WIRE', 'RAW_LIMIT', 'root');
  if (!wellFormed(raw)) return diagnosed(null, 'WIRE', 'INVALID_UNICODE', 'root');
  if (!raw.trim()) return diagnosed(null, 'WIRE', 'EMPTY', 'root');
  const parsed = parseChoiceFinal(raw);
  if (parsed === null && !/^[ \t\r\n]*null[ \t\r\n]*$/u.test(raw))
    return diagnosed(null, 'WIRE', twoObjects(raw) ? 'MULTIPLE_OBJECTS' : 'JSON_SYNTAX', 'root');
  const duplicate = duplicatedField(raw);
  if (duplicate !== null) return diagnosed(null, 'WIRE', 'DUPLICATE_FIELD', duplicate);
  const copied = copyDecisionV5(parsed);
  if (copied === null) return schemaFailure(parsed);
  // The closed schema has bounded depth; canonical serialization counts all surviving members.
  // Any duplicate, including an escaped alias or an overwritten subtree, adds raw members.
  return fieldCount(raw) === fieldCount(JSON.stringify(copied)) ? diagnosed(copied, 'SCHEMA', 'VALID', null)
    : diagnosed(null, 'WIRE', 'DUPLICATE_FIELD', 'other');
}
/** The original nullable codec contract and strict acceptance remain unchanged. */
export function decodeDecisionV5(raw: unknown): DecisionV5 | null {
  return decodeDecisionV5WithDiagnostic(raw).decision;
}

/**
 * Internal input for the original V4 policy ONLY; projected text is NEVER actual effect output.
 * Consumers select once with the original policy, then retrieve the original V5 payload by the
 * selected option for effects. BOTH keeps independent say/write and all voice metadata in V5.
 * This function revalidates even typed input without caller callbacks. A forged invalid input
 * throws Error('COGNITIVE_DECISION_V5_INVALID') because the specified return type is non-null.
 */
export function projectDecisionV5(decision: DecisionV5): DecisionV4 {
  const copied = copyDecisionV5(decision);
  if (copied === null) throw new Error(INVALID_PROJECTION);
  const payloads: Partial<Pick<DecisionPayloads, PayloadOption>> = {};
  const p = copied.payloads;
  if (p.THINK !== undefined) payloads.THINK = p.THINK;
  if (p.RECALL !== undefined) payloads.RECALL = p.RECALL;
  if (p.SPEAK !== undefined) payloads.SPEAK = { text: policyText(p.SPEAK) };
  if (p.ASK !== undefined) payloads.ASK = { text: policyText(p.ASK), purpose: p.ASK.purpose };
  if (p.ACT !== undefined) payloads.ACT = p.ACT.action === 'READ'
    ? { action: 'READ_MAIL', selectedId: p.ACT.item } : p.ACT;
  const projected = copyDecisionV4({ version: 4, z: copied.z, payloads });
  if (projected === null) throw new Error(INVALID_PROJECTION);
  return projected;
}
