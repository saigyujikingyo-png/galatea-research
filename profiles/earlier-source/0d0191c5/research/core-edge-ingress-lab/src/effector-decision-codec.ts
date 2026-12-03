/** S2-3: decision grammar V5 = Core's COGNITIVE_DECISION_V4 (cognitive-decision-codec.ts) with an output mode.
 *
 * Changes from V4, nothing else:
 * - SPEAK and ASK carry a mode: SAY (spoken by her voice), WRITE (typed in the chat tool) or BOTH, and BOTH carries
 *   two independent texts. Whether she makes a sound is her choice in this payload; no caller voices her writing.
 *   SAY and BOTH may name the language of the spoken text (`lang`), so the edge voice does not have to guess.
 * - ACT READ replaces READ_MAIL and names one unread item offered in this moment (`item`), so she, not an operator,
 *   picks what to read. RETAIN_COMMITMENT keeps V4's `selectedId`.
 * - The instruction text describes the action format only (G-2): no channel, host or transport sentences.
 * Selection here is a deterministic argmax for the lab (LAB_POLICY_NOT_CORE): Core keeps its own policy/modulation. */
import { isProxy } from 'node:util/types';
import { EDGE_LIMITS, LANG } from './edge-percept-contract.ts';
import { wellFormed } from './sensory-validation.ts';

export const DECISION_OPTIONS_V5 = Object.freeze(['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT'] as const);
export type DecisionOptionV5 = typeof DECISION_OPTIONS_V5[number];
export type OutputMode = 'SAY' | 'WRITE' | 'BOTH';
export type Utterance =
  | Readonly<{ mode: 'SAY'; say: string; lang?: string }>
  | Readonly<{ mode: 'WRITE'; write: string }>
  | Readonly<{ mode: 'BOTH'; say: string; write: string; lang?: string }>;
export type AskPurpose = 'clarify_input' | 'resolve_conflict' | 'clarify_commitment';
export type DecisionPayloadsV5 = {
  THINK: Readonly<{ note: string }>;
  RECALL: Readonly<{ query: string }>;
  SPEAK: Utterance;
  ASK: Utterance & Readonly<{ purpose: AskPurpose }>;
  ACT: Readonly<{ action: 'READ'; item: string }> | Readonly<{ action: 'RETAIN_COMMITMENT'; selectedId: string }>;
};
type PayloadOption = keyof DecisionPayloadsV5;
export type DecisionV5 = Readonly<{ version: 5; z: Readonly<Record<DecisionOptionV5, number>>;
  payloads: Readonly<Partial<DecisionPayloadsV5>> }>;

export const DECISION_V5_LIMITS = Object.freeze({ logit: 4, noteBytes: 1024, queryBytes: 1024, itemBytes: 16, selectedIdBytes: 128,
  sayBytes: EDGE_LIMITS.sayBytes, writeBytes: EDGE_LIMITS.writeBytes, writeUnits: EDGE_LIMITS.writeUnits, finalBytes: 65536 });

export const COGNITIVE_DECISION_V5 = 'Choose what to do now. Return exactly one JSON object '
  + '{"version":5,"z":{"THINK":0,"RECALL":0,"SPEAK":0,"ASK":0,"ACT":0,"REST":0,"SILENT":0},"payloads":{}} '
  + 'where each score is a number in [-4,4] for how much you prefer that option. Payload entries: '
  + 'THINK {"note":"..."} a private note; RECALL {"query":"..."}; '
  + 'SPEAK {"mode":"SAY","say":"..."} said aloud, {"mode":"WRITE","write":"..."} typed in the chat tool, '
  + 'or {"mode":"BOTH","say":"...","write":"..."} each one separately; SAY and BOTH may add "lang":"zh"|"ja"|"en" for the spoken words; '
  + 'ASK the same as SPEAK plus "purpose":"clarify_input"|"resolve_conflict"|"clarify_commitment"; '
  + 'ACT {"action":"READ","item":"..."} to read one unread item, or {"action":"RETAIN_COMMITMENT","selectedId":"..."}. '
  + 'Leave out the payloads you do not use; REST and SILENT have none.';

function record(value: unknown, keys: readonly string[]): Record<string, unknown> | null {
  if (value === null || typeof value !== 'object' || Array.isArray(value) || isProxy(value)) return null;
  const prototype: unknown = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) return null;
  const descriptors = Object.getOwnPropertyDescriptors(value), names = Reflect.ownKeys(descriptors);
  if (names.length !== keys.length || names.some(k => typeof k !== 'string' || !keys.includes(k))) return null;
  const copy = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    const d = descriptors[key];
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) return null;
    copy[key] = d.value;
  }
  return copy;
}
const ownKeys = (value: unknown): readonly string[] | null =>
  value !== null && typeof value === 'object' && !Array.isArray(value) && !isProxy(value)
    ? Reflect.ownKeys(value).filter((k): k is string => typeof k === 'string') : null;
function smallText(value: unknown, bytes: number, units = bytes): value is string {
  return typeof value === 'string' && value.trim() !== '' && !value.includes('\0') && wellFormed(value)
    && value.length <= units && Buffer.byteLength(value, 'utf8') <= bytes;
}
function utterance(value: unknown, extra: readonly string[]): (Utterance & Record<string, unknown>) | null {
  const keys = ownKeys(value);
  if (keys === null) return null;
  // Read `mode` through its descriptor: no getter runs before the closed copy.
  const descriptor = Object.getOwnPropertyDescriptor(value, 'mode');
  const mode: unknown = descriptor && Object.hasOwn(descriptor, 'value') ? descriptor.value : undefined;
  const base = mode === 'SAY' ? ['mode', 'say'] : mode === 'WRITE' ? ['mode', 'write'] : mode === 'BOTH' ? ['mode', 'say', 'write'] : null;
  if (base === null) return null;
  const fields = mode !== 'WRITE' && keys.includes('lang') ? [...base, 'lang'] : base;
  const r = record(value, [...fields, ...extra]);
  if (r === null) return null;
  if ('say' in r && !smallText(r.say, DECISION_V5_LIMITS.sayBytes)) return null;
  if ('write' in r && !smallText(r.write, DECISION_V5_LIMITS.writeBytes, DECISION_V5_LIMITS.writeUnits)) return null;
  if ('lang' in r && (typeof r.lang !== 'string' || r.lang.length > 16 || !LANG.test(r.lang))) return null;
  return Object.freeze({ ...r }) as Utterance & Record<string, unknown>;
}

export function copyDecisionV5(value: unknown): DecisionV5 | null {
  const root = record(value, ['version', 'z', 'payloads']);
  if (root === null || root.version !== 5) return null;
  const scores = record(root.z, DECISION_OPTIONS_V5);
  const supplied = ownKeys(root.payloads);
  if (scores === null || supplied === null || supplied.some(k => !(['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT'] as const).includes(k as PayloadOption)))
    return null;
  const given = record(root.payloads, supplied);
  if (given === null) return null;
  const z = {} as Record<DecisionOptionV5, number>;
  for (const option of DECISION_OPTIONS_V5) {
    const score = scores[option];
    if (typeof score !== 'number' || !Number.isFinite(score) || Math.abs(score) > DECISION_V5_LIMITS.logit) return null;
    z[option] = score === 0 ? 0 : score;
  }
  const payloads: Partial<DecisionPayloadsV5> = {};
  for (const option of supplied as PayloadOption[]) {
    const v = given[option];
    switch (option) {
      case 'THINK': { const p = record(v, ['note']); if (p === null || !smallText(p.note, DECISION_V5_LIMITS.noteBytes)) return null;
        payloads.THINK = Object.freeze({ note: p.note }); break; }
      case 'RECALL': { const p = record(v, ['query']); if (p === null || !smallText(p.query, DECISION_V5_LIMITS.queryBytes)) return null;
        payloads.RECALL = Object.freeze({ query: p.query }); break; }
      case 'SPEAK': { const p = utterance(v, []); if (p === null) return null; payloads.SPEAK = p; break; }
      case 'ASK': {
        const p = utterance(v, ['purpose']);
        if (p === null || !['clarify_input', 'resolve_conflict', 'clarify_commitment'].includes(p.purpose as string)) return null;
        payloads.ASK = p as DecisionPayloadsV5['ASK']; break;
      }
      case 'ACT': {
        const read = record(v, ['action', 'item']), retain = read === null ? record(v, ['action', 'selectedId']) : null;
        const control = /[\u0000-\u001f\u007f-\u009f]/u;
        if (read !== null && read.action === 'READ' && smallText(read.item, DECISION_V5_LIMITS.itemBytes) && !control.test(read.item))
          payloads.ACT = Object.freeze({ action: 'READ', item: read.item });
        else if (retain !== null && retain.action === 'RETAIN_COMMITMENT' && smallText(retain.selectedId, DECISION_V5_LIMITS.selectedIdBytes)
          && !control.test(retain.selectedId)) payloads.ACT = Object.freeze({ action: 'RETAIN_COMMITMENT', selectedId: retain.selectedId });
        else return null;
        break;
      }
    }
  }
  return Object.freeze({ version: 5, z: Object.freeze(z), payloads: Object.freeze(payloads) });
}

/** Members outside strings; with V4's rule this refuses duplicate keys that JSON.parse would silently merge. */
function fieldCount(raw: string): number {
  let quoted = false, count = 0;
  for (let i = 0; i < raw.length; i++) {
    if (quoted && raw[i] === '\\') i++;
    else if (raw[i] === '"') quoted = !quoted;
    else if (!quoted && raw[i] === ':') count++;
  }
  return count;
}
export function decodeDecisionV5(raw: unknown): DecisionV5 | null {
  if (typeof raw !== 'string' || Buffer.byteLength(raw, 'utf8') > DECISION_V5_LIMITS.finalBytes || !wellFormed(raw)) return null;
  let parsed: unknown;
  try { parsed = JSON.parse(raw); } catch { return null; }
  const copied = copyDecisionV5(parsed);
  if (copied === null) return null;
  const payloads = Object.values(copied.payloads);
  const expected = 10 + payloads.length + payloads.reduce((sum, p) => sum + Object.keys(p).length, 0);
  return fieldCount(raw) === expected ? copied : null;
}

export type SelectedAction =
  | Readonly<{ kind: 'quiet'; option: 'REST' | 'SILENT' }>
  | Readonly<{ kind: 'output'; option: 'SPEAK' | 'ASK'; utterance: Utterance; purpose: AskPurpose | null }>
  | Readonly<{ kind: 'read'; option: 'ACT'; item: string }>
  | Readonly<{ kind: 'not_in_lab'; option: 'THINK' | 'RECALL' | 'ACT' }>
  | Readonly<{ kind: 'refused'; code: 'INVALID_DECISION' | 'ITEM_NOT_OFFERED' }>;

const TIE_ORDER: readonly DecisionOptionV5[] = ['SILENT', 'REST', 'SPEAK', 'ASK', 'ACT', 'THINK', 'RECALL'];
/** LAB_POLICY_NOT_CORE: highest score among options whose payload is present; quiet wins ties. A READ for an
 * item that was not offered does nothing; it is never redirected to another item. */
export function selectDecision(decision: DecisionV5 | null, offeredItems: ReadonlySet<string>): SelectedAction {
  if (decision === null) return Object.freeze({ kind: 'refused', code: 'INVALID_DECISION' });
  const available = TIE_ORDER.filter(o => o === 'REST' || o === 'SILENT' || decision.payloads[o as PayloadOption] !== undefined);
  let best: DecisionOptionV5 = available[0]!;
  for (const option of available) if (decision.z[option] > decision.z[best]) best = option;
  switch (best) {
    case 'REST': case 'SILENT': return Object.freeze({ kind: 'quiet', option: best });
    case 'SPEAK': return Object.freeze({ kind: 'output', option: 'SPEAK', utterance: decision.payloads.SPEAK!, purpose: null });
    case 'ASK': { const { purpose, ...u } = decision.payloads.ASK!;
      return Object.freeze({ kind: 'output', option: 'ASK', utterance: Object.freeze(u) as Utterance, purpose }); }
    case 'ACT': {
      const act = decision.payloads.ACT!;
      if (act.action !== 'READ') return Object.freeze({ kind: 'not_in_lab', option: 'ACT' });
      return offeredItems.has(act.item) ? Object.freeze({ kind: 'read', option: 'ACT', item: act.item })
        : Object.freeze({ kind: 'refused', code: 'ITEM_NOT_OFFERED' });
    }
    case 'THINK': case 'RECALL': return Object.freeze({ kind: 'not_in_lab', option: best });
  }
}
