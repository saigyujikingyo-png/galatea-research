import { DECISION_OPTIONS, DECISION_WIRE_LIMITS } from './cognitive-decision-codec.ts';
import type { DecisionOption, DecisionVector } from './cognitive-decision-codec.ts';
import type { DecisionV5, EffectorUtterance } from './cognitive-effector-decision.ts';
import type { FloorFunction } from './cognitive-first-clause.ts';
import type { PlaybackRecord, SayCommand } from './edge-percept-contract.ts';
import type { RawTextCallEffort, RawTextMessage } from './raw-text-http.ts';
import { wellFormed } from './live-choice-wire.ts';

export const SPOKEN_INSTRUCTION = 'Speak conversationally in the language of the person addressing you. Begin directly with the words you intend to say. Keep names, numbers, negation and corrections intact.';
export type SidecarChoice = Readonly<{ kind: 'recall' | 'read'; value: string }>;
export type LatentFrame =
  | Readonly<{ kind: 'readout'; values: readonly number[] }>
  | Readonly<{ kind: 'sidecar'; proposal: SidecarChoice | null }>
  | Readonly<{ kind: 'clause'; text: string; floorFunction?: FloorFunction }>
  | Readonly<{ kind: 'tail'; text: string; floorFunction?: 'answer' }>;
export type LatentSpeechSource = Readonly<{
  generate(request: Readonly<{ requestId: string; messages: readonly RawTextMessage[]; signal: AbortSignal;
    /** Added before the target decides whether to invoke its vocabulary projection. */
    controlBias?: readonly number[];
    /** The original call's selected output cap and thinking mode, when present. */
    effort?: RawTextCallEffort;
    validateBeforeSend(): unknown }>, receive: (frame: LatentFrame) => void): Promise<string>;
}>;

type LatentClause = Extract<LatentFrame,{kind:'clause'}>;
export type FirstSayPlayback = Readonly<Pick<PlaybackRecord,'body_id'|'session'|'seq'|'action'|'nonce'|'played_units'|'total_units'|'complete'>>;
type ClauseHandover = Readonly<{requestId:string; observe:(command:SayCommand,readPlayback:()=>FirstSayPlayback|null)=>void}>;
const clauseHandovers=new WeakMap<LatentClause,ClauseHandover>();
const utteranceHandovers=new WeakMap<EffectorUtterance,ClauseHandover>();

/** Local metadata follows one newly delivered clause and its exact decoded
 * utterance. The ordinary Host may hold that utterance until directed HEARD. */
export function withLatentClauseHandover(frame:LatentClause,requestId:string,observe:ClauseHandover['observe']):LatentClause {
  const clause=Object.freeze({kind:'clause' as const,text:frame.text,
    ...(frame.floorFunction!==undefined && {floorFunction:frame.floorFunction})});
  clauseHandovers.set(clause,{requestId,observe});
  return clause;
}

export function takeLatentFirstSayHandover(utterance:EffectorUtterance,requestId:string):ClauseHandover['observe']|null {
  const handover=utteranceHandovers.get(utterance);
  if (!handover || handover.requestId!==requestId) return null;
  utteranceHandovers.delete(utterance);
  return handover.observe;
}

type DecisionFrame = Readonly<{ kind: 'latent'; decision: DecisionV5; floorFunction?: FloorFunction }>;
export type SpokenFrame = DecisionFrame | Readonly<{kind: 'tail'; option: 'SPEAK'; text: string; floorFunction?: 'answer'}>;
export type LatentIntent = 'speak' | 'wait' | 'silent';
const invalid = (): never => { throw new Error('LATENT_SPEECH_INVALID'); };

function winner(values: readonly number[], offset: number): number {
  let best = 0;
  for (let n = 1; n < 3; n++) if (values[offset+n]! > values[offset+best]!) best = n;
  return best;
}

function speechText(text: string, first: boolean): string {
  if (typeof text !== 'string' || !wellFormed(text) || !text.trim()
    || Buffer.byteLength(text) > 1024 || /[{}<>\[\]\u0000-\u001F\u007F]/u.test(text)
    || (first && !/^[\p{L}\p{N}]/u.test(text))) invalid();
  return text;
}

/** Decoding is complete on receipt of the first independently speakable lexical span.
 * The numeric control row, lexical stream and sidecar are produced by different heads.
 * Only the original Core selector can turn a proposal into an effector command. */
export function createLatentSpeechDecoder(onFrame: (frame: SpokenFrame) => void, functionalFloor = false) {
  let row: readonly number[] | undefined, route: 'speak'|'wait'|'silent'|'recall'|'read' | undefined;
  let lexical = '', published = false, tailed = false, terminal = false, failed = false;
  const publish = (value?: string, floorFunction?: FloorFunction, clause?:LatentClause) => {
    if (!row || published) return invalid();
    published = true;
    const limit = DECISION_WIRE_LIMITS.logit;
    const score = (x: number) => Math.min(limit, Math.max(-limit, x));
    const z = Object.fromEntries(DECISION_OPTIONS.map(k => [k, -limit])) as Record<DecisionOption,number>;
    // WAIT retains the floor for the interlocutor. It must never select physiological REST.
    z.SILENT = score(Math.max(row[1]!,row[2]!));
    const payloads: Partial<{SPEAK: EffectorUtterance; RECALL: {query:string}; ACT: {action:'READ';item:string}}> = {};
    if (route === 'speak' && value !== undefined) {
      z.SPEAK = score(row[0]!);
      payloads.SPEAK = {mode:'SAY', say:value, prosody:{pitch: Math.tanh(row[4]!),rate: Math.tanh(row[5]!),energy:Math.tanh(row[6]!)}};
      const handover=clause && clauseHandovers.get(clause);
      if (clause && handover) {
        clauseHandovers.delete(clause);
        utteranceHandovers.set(payloads.SPEAK,handover);
      }
    } else if (route === 'recall' && value !== undefined) {
      z.RECALL = score(row[8]!); payloads.RECALL = {query:value};
    } else if (route === 'read' && value !== undefined) {
      z.ACT = score(row[9]!); payloads.ACT = {action:'READ',item:value};
    }
    onFrame({kind:'latent',...(functionalFloor && floorFunction && {floorFunction}),
      decision:Object.freeze({version:5 as const,z:Object.freeze(z) as DecisionVector,
      payloads:Object.freeze(payloads)})});
  };
  function accept(frame: LatentFrame) {
    if (terminal || failed || !frame) return invalid();
    if (frame.kind === 'readout') {
      if (row || frame.values.length !== 10) return invalid();
      row = Object.freeze(Array.from(frame.values));
      if (row.some(x=>!Number.isFinite(x))) return invalid();
      const stance = winner(row,0), tool = winner(row,7);
      route = stance === 1 ? 'wait' : stance === 2 ? 'silent' : tool === 1 ? 'recall' : tool === 2 ? 'read' : 'speak';
      if (route === 'wait' || route === 'silent') publish();
      return;
    }
    if (!row) return invalid();
    if (frame.kind === 'sidecar') {
      if (published || (route !== 'read' && route !== 'recall')) return invalid();
      const p=frame.proposal;
      if (p === null) { publish(); return; }
      if (p.kind !== route || typeof p.value !== 'string' || !p.value.trim() || !wellFormed(p.value)
        || /[\u0000-\u001F]/u.test(p.value) || Buffer.byteLength(p.value)>256) return invalid();
      publish(p.value); return;
    }
    if (route !== 'speak') return invalid();
    if (frame.kind === 'clause' && !published) {
      const role = frame.floorFunction;
      if (role !== undefined && role !== 'thinking' && role !== 'answer') return invalid();
      lexical = speechText(frame.text, true);
      publish(lexical, role, frame);
      return;
    }
    if (frame.kind !== 'tail' || !published || tailed) return invalid();
    if (frame.floorFunction !== undefined && frame.floorFunction !== 'answer') return invalid();
    const text = speechText(frame.text, false);
    if (Buffer.byteLength(lexical + text)>1024) return invalid();
    tailed = true; lexical += text;
    onFrame({kind:'tail',option:'SPEAK',text,
      ...(functionalFloor && frame.floorFunction && {floorFunction:frame.floorFunction})});
  }
  return Object.freeze({
    push(frame: LatentFrame) {
      try { accept(frame); } catch (e) { failed=true; throw e; }
    },
    finish(actual: string) {
      if (terminal || failed || !published || actual !== lexical) return invalid();
      terminal=true; return lexical;
    },
  });
}
