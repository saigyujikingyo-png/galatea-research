import { createFirstClauseDecoder } from './cognitive-first-clause.ts';
import type { FloorFunction } from './cognitive-first-clause.ts';
import { DECISION_OPTIONS } from './cognitive-decision-codec.ts';
import { decodeCompactDecisionV6 } from './cognitive-compact-decision.ts';
import type { SayCommand } from './edge-percept-contract.ts';

export const FIRST_REPLY_PREPARATION_IFACE = 'first-reply-preparation/1' as const;
type Scope = Readonly<{ iface: typeof FIRST_REPLY_PREPARATION_IFACE; body_id: string; session: string;
  job_id: number; speech_on: number; t_observed: number; proposal: string }>;
export type FirstReplyVoice = Pick<SayCommand, 'text' | 'lang' | 'prosody' | 'priority'>;
export type ListeningStance = 'willing' | 'defer' | 'silent';
export type FirstReplyPreparationMessage =
  | (Scope & Readonly<{ kind: 'first_reply_stance'; stance: ListeningStance; floor_function?: FloorFunction; expected_heard_sha256?: string }>)
  | (Scope & FirstReplyVoice & Readonly<{ kind: 'prepare_first_reply'; expected_heard_sha256?: string;
      referent?: Readonly<{ sourceEpoch: string; trackId: string }> }>)
  | (Scope & Readonly<{ kind: 'bind_first_reply'; action: string; nonce: string }>)
  | (Scope & Readonly<{ kind: 'drop_first_reply' }>);

/** A token-limited draft can finish just after its complete head. The foreground owns selection. */
export function readDraftFirstReply(content: string, visual: boolean): FirstReplyVoice | null {
  let voice: FirstReplyVoice | null = null;
  const decoder = createFirstClauseDecoder({ visual, onFrame(frame) {
    if (frame.kind !== 'head') return;
    const decoded = decodeCompactDecisionV6(frame.raw, visual);
    if (!decoded.decision || decoded.visualAction) return;
    const { SPEAK, ASK } = decoded.decision.payloads;
    const spoken = [SPEAK, ASK].filter(value => value !== undefined && value.mode !== 'WRITE');
    const only = spoken[0];
    if (spoken.length !== 1 || only?.mode !== 'SAY') return;
    voice = Object.freeze({ text: only.say, lang: only.lang ?? null,
      ...(only.prosody === undefined ? {} : { prosody: only.prosody }),
      ...(only.priority === undefined ? {} : { priority: only.priority }) });
  } });
  try { decoder.push(content); return voice; } catch { return null; }
}

/** Tentative model preference, independent of audio availability and of the later policy draw. */
export function readListeningHead(content: string, visual: boolean): Readonly<{
  stance: ListeningStance; floorFunction?: FloorFunction; voice?: FirstReplyVoice;
}> | null {
  let result: ReturnType<typeof readListeningHead> = null;
  const decoder = createFirstClauseDecoder({ visual, functionalFloor: true, onFrame(frame) {
    if (frame.kind !== 'head') return;
    const { decision, visualAction } = decodeCompactDecisionV6(frame.raw, visual);
    if (!decision || visualAction) return;
    const best = Math.max(...Object.values(decision.z));
    const winners = DECISION_OPTIONS.filter(option => decision.z[option] === best);
    if (winners.length !== 1) return;
    const winner = winners[0];
    if (winner === 'SILENT') result = Object.freeze({ stance: 'silent' });
    if (winner === 'THINK' && decision.payloads.THINK) result = Object.freeze({ stance: 'defer' });
    if (winner !== 'SPEAK' && winner !== 'ASK') return;
    const utterance = decision.payloads[winner];
    if (!utterance) { result = Object.freeze({ stance: 'willing' }); return; }
    if (utterance.mode !== 'SAY') return;
    const floorFunction = frame.floorFunctions?.[winner];
    result = Object.freeze({ stance: 'willing', ...(floorFunction && {floorFunction}), voice: Object.freeze({
      text: utterance.say, lang: utterance.lang ?? null, ...(utterance.prosody && {prosody: utterance.prosody}),
      ...(utterance.priority && {priority: utterance.priority}),
    }) });
  } });
  try { decoder.push(content); return result; } catch { return null; }
}

export function matchesFirstReply(voice: FirstReplyVoice, command: SayCommand): boolean {
  return voice.text === command.text && voice.lang === command.lang && voice.priority === command.priority
    && (voice.prosody === undefined) === (command.prosody === undefined)
    && (['rate', 'pitch', 'energy'] as const).every(key => voice.prosody?.[key] === command.prosody?.[key]);
}
