/** S2-2 + S2-3: the default cycle is "cue, then she reads". One moment:
 *
 *   view of her senses/tools/history  ->  prompt  ->  her model  ->  decision V5  ->  body effector commands
 *
 * - Arrivals only ever reach the prompt as unread cues (device, sender label, coarse time). The body of a message
 *   reaches her only through her own ACT READ, which the edge answers with a read_result after real reading time,
 *   possibly interrupted (sensory-ingress.ts routes it). There is no API through which anyone else picks the item,
 *   and the items she may pick are exactly the ones her prompt showed.
 * - SAY, WRITE and BOTH become separate effector commands with their own texts and their own nonces.
 * - Durable order: ledger rows (commanded) -> cycle record -> the commands leave the body boundary. A crash after the
 *   ledger rows leaves those outputs UNKNOWN; nothing is ever sent twice.
 * - What a send proves: the effector port answers with a typed result. `not_sent` (the port proved the command never
 *   left Core) settles it as failed and she learns it (her voice did not come out, the message did not go). A throw,
 *   or any other answer, proves nothing: the body may already have the command and only the acknowledgement was lost.
 *   The output is UNKNOWN, never resent, and a later report carrying its nonce still settles it. Each command is
 *   handled on its own: if her history cannot record a proven failure, that output is UNKNOWN instead, the rest still
 *   go out, and a MomentStorageError carrying the moment's result is thrown once the moment is done.
 * - Commands go to the session the body established by answering Core's link probe, never to the session of
 *   whatever record arrived last.
 * - A model call that fails changes nothing: the next moment shows the same `now`.
 * - Take-before-call (old live-choice-host.ts:1105-1117) survives only as `devTakeBeforeCall`, which requires the
 *   DEV_BYPASS marker and stamps every cycle record it touches; such cycles are not naturalness evidence. */
import { createHash, randomBytes } from 'node:crypto';
import { DEV_BYPASS } from './dev-truth-ledger.ts';
import { checkEffectorCommand, EDGE_IFACE } from './edge-percept-contract.ts';
import type { EffectorCommand } from './edge-percept-contract.ts';
import { decodeDecisionV5, selectDecision } from './effector-decision-codec.ts';
import type { SelectedAction } from './effector-decision-codec.ts';
import type { EffectorLedgers } from './effector-ledger.ts';
import type { RecordStore } from './jsonl-store.ts';
import type { EventEntry, HeardEntry } from './percept-history.ts';
import type { ContentSources } from './prompt-check.ts';
import { contentSources, renderCyclePrompt, visibleUnread } from './cycle-prompt.ts';
import type { PromptMessage, PromptView } from './cycle-prompt.ts';
import type { SensoryIngress } from './sensory-ingress.ts';
import { fail } from './sensory-validation.ts';

/** Her own model (OWN_MODEL). Receives exactly the rendered prompt and nothing else. */
export type BrainPort = Readonly<{ complete(messages: readonly PromptMessage[]): string }>;
/** What the effector port can prove about one command. `handed_over`: it left Core (the body's reports will say what it
 * did). `not_sent`: provably never left Core (no connection, refused before a byte went out). Anything else, or a
 * throw, proves neither. */
export type DispatchResult = 'handed_over' | 'not_sent';
/** The body's effector channel (BODY_EFFECTOR). */
export type EffectorPort = Readonly<{ send(command: EffectorCommand): DispatchResult }>;
export type CycleRecord = Readonly<{
  cycle: number; t: number; trigger: string; prompt_sha256: string;
  selected: string; mode: string | null; commands: readonly string[]; code: string | null;
  dev_bypass: 'TAKE_BEFORE_CALL' | null;
  /** How much of her history and event log this moment showed; the next moment starts after it. */
  history_cut: number; event_cut: number;
}>;
export type DevTakeBeforeCall = Readonly<{ marker: typeof DEV_BYPASS;
  take(): Readonly<{ device: 'chat' | 'mail'; from: string | null; text: string }> | null }>;
/** An UNKNOWN output stays in her prompt this long (edge seconds), then only in the ledger. */
export const UNKNOWN_VISIBLE_SECONDS = 600;

/** One moment. `sources` are the content strings this prompt could show (what reached her senses, her own words),
 * for the G-2 provenance check; `notSent` lists the actions her history records as never sent, `unknown` those whose
 * send proved nothing. */
export type MomentResult = Readonly<{ record: CycleRecord; messages: readonly PromptMessage[]; sources: ContentSources;
  commands: readonly EffectorCommand[]; notSent: readonly string[]; unknown: readonly string[] }>;
/** Thrown by `run` when storage failed while recording how a command went. Unlike a failed model call (which changes
 * nothing), the moment happened: its record is written and the other commands went out. `result` says what it was;
 * never run the moment again because of this error. */
export class MomentStorageError extends Error {
  readonly result: MomentResult;
  constructor(result: MomentResult, cause: unknown) {
    super('MOMENT_STORAGE', { cause });
    this.name = 'MomentStorageError';
    this.result = result;
  }
}
export type CueReadCycle = Readonly<{ run(trigger: string): MomentResult }>;

export function createCueReadCycle(options: Readonly<{
  body: Readonly<{ body_id: string; label: string }>; ingress: SensoryIngress; ledgers: EffectorLedgers;
  brain: BrainPort; effectors: EffectorPort; cycles: RecordStore<CycleRecord>; earlierLimit?: number;
  devTakeBeforeCall?: DevTakeBeforeCall; newNonce?: () => string;
}>): CueReadCycle {
  const { body, ingress, ledgers, brain, effectors, cycles } = options;
  const history = ingress.history;
  const earlierLimit = options.earlierLimit ?? 12;
  const newNonce = options.newNonce ?? (() => randomBytes(16).toString('hex'));
  const bypass = options.devTakeBeforeCall;
  if (bypass !== undefined && bypass.marker !== DEV_BYPASS) fail('DEV_BYPASS_MARKER_REQUIRED');
  // Cutoffs: what an earlier moment already showed. Recovered from the last cycle record (append-only), so
  // percepts that arrived before a crash but were never shown still appear as `now` after the restart.
  const last = cycles.all().at(-1);
  let historyCut = last?.history_cut ?? 0, eventCut = last?.event_cut ?? 0, lastCycle = last?.cycle ?? 0;
  return Object.freeze({
    run: (trigger: string) => {
      // Numbering survives a crash between the ledger rows and the cycle record: no cycle number or action id is
      // ever reused (the ledgers remember commanded cycles whose record never got written).
      const cycleNo = Math.max(lastCycle, ledgers.maxCycle()) + 1;
      const entries = history.entries(), events = history.events();
      const nowT = ingress.now();
      const since = entries.slice(historyCut), newEvents: readonly EventEntry[] = events.slice(eventCut);
      const writtenTexts = new Map<string, string>();
      for (const e of entries) if (e.entry === 'wrote') writtenTexts.set(e.action, e.text);
      // @boundary in DEV_BYPASS cue-read-cycle.take-before-call
      const taken = bypass === undefined ? null : bypass.take();
      const ongoing = ledgers.outstanding(nowT).filter(o => o.status === 'in_progress' || nowT - o.since <= UNKNOWN_VISIBLE_SECONDS);
      const view: PromptView = Object.freeze({
        nowT, bodyLabel: body.label,
        heard: since.filter((e): e is HeardEntry => e.entry === 'heard'), hearing: ingress.hearing(),
        noticed: newEvents.filter(e => e.event !== 'self_echo'), unread: ingress.cues(),
        since, ongoing, earlier: entries.slice(Math.max(0, historyCut - earlierLimit), historyCut),
        bypassMessage: taken, writtenTexts,
      });
      const messages = renderCyclePrompt(view);
      // She can pick exactly what she was shown, even if more arrives while the model is thinking.
      const offered = new Set(visibleUnread(view.unread).map(c => c.handle));
      // @boundary out OWN_MODEL cue-read-cycle.brain
      const raw = brain.complete(messages);   // throws -> nothing advanced; the next moment shows the same `now`
      historyCut = entries.length; eventCut = events.length;
      const selected: SelectedAction = selectDecision(decodeDecisionV5(raw), offered);
      const at = Object.freeze({ t: nowT, clock: 'core' });
      const commands: EffectorCommand[] = [];
      let code: string | null = null, mode: string | null = null;
      const session = ingress.currentSession();
      const base = session === null ? null : { iface: EDGE_IFACE, body_id: body.body_id, session } as const;
      if (selected.kind === 'output' && base !== null) {
        const u = selected.utterance; mode = u.mode;
        // Two independent effectors. The spoken text is her `say`; nothing is derived from what she writes.
        if (u.mode === 'SAY' || u.mode === 'BOTH') commands.push(checkEffectorCommand({ ...base, kind: 'say', action: 'say-' + cycleNo,
          nonce: newNonce(), text: u.say, lang: u.lang ?? null }));
        if (u.mode === 'WRITE' || u.mode === 'BOTH') commands.push(checkEffectorCommand({ ...base, kind: 'write', action: 'write-' + cycleNo,
          nonce: newNonce(), device: 'chat', text: u.write }));
      } else if (selected.kind === 'read' && base !== null) {
        const cue = ingress.cueByHandle(selected.item);
        if (cue === null) code = 'ITEM_NOT_OFFERED';
        else if (ledgers.outstanding(nowT).some(o => o.kind === 'read' && o.status === 'in_progress')) code = 'ALREADY_READING';
        else commands.push(checkEffectorCommand({ ...base, kind: 'read', action: 'read-' + cycleNo, nonce: newNonce(), device: cue.device,
          item: cue.item, from: cue.upto }));
      } else if (selected.kind === 'refused') code = selected.code;
      else if (selected.kind === 'not_in_lab') code = 'NOT_IN_LAB';
      else if (selected.kind !== 'quiet') code = 'NO_BODY_SESSION';
      for (const command of commands) {
        if (command.kind === 'say') ledgers.commandSay(command, cycleNo, at);
        else if (command.kind === 'write') ledgers.commandWrite(command, cycleNo, at);
        else ledgers.commandRead(command, cycleNo, at);
      }
      const record: CycleRecord = Object.freeze({ cycle: cycleNo, t: nowT, trigger,
        prompt_sha256: createHash('sha256').update(JSON.stringify(messages)).digest('hex'),
        selected: selected.kind === 'refused' ? 'REFUSED' : selected.option, mode, commands: Object.freeze(commands.map(c => c.action)), code,
        dev_bypass: taken === null ? null : 'TAKE_BEFORE_CALL', history_cut: historyCut, event_cut: eventCut });
      cycles.append(record);
      lastCycle = cycleNo;
      const notSent: string[] = [], unknown: string[] = [];
      let storageFailed = false, storageError: unknown;
      for (const command of commands) {
        let result: unknown;
        // @boundary out BODY_EFFECTOR cue-read-cycle.effectors
        try { result = effectors.send(command); } catch { result = undefined; }
        if (result === 'handed_over') continue;
        // Only the port's typed answer proves the command never left Core; a throw may come after the body took it.
        if (result === 'not_sent') {
          try { ingress.notSent(command, at); notSent.push(command.action); continue; }
          catch (error) {
            if (!storageFailed) { storageFailed = true; storageError = error; }
            // Her history may already say it and only the ledger row failed: then it is recorded as never sent.
            if (!ledgers.outstanding(nowT).some(o => o.action === command.action)) { notSent.push(command.action); continue; }
          }
          // Her history could not say so: claim nothing (UNKNOWN), keep sending the rest, report the failure after.
        }
        unknown.push(command.action);
        ingress.outputUnknown(command);
      }
      const result: MomentResult = Object.freeze({ record, messages, sources: contentSources(view), commands: Object.freeze(commands),
        notSent: Object.freeze(notSent), unknown: Object.freeze(unknown) });
      if (storageFailed) throw new MomentStorageError(result, storageError);
      return result;
    },
  });
}
