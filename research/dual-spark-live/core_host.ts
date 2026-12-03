import type { EffectorCommand, SayCommand } from '../../src/edge-percept-contract.ts';
import type { NativePerceptualSnapshot, PerceptualCyclePort } from '../../src/perceptual-cycle-port.ts';

type Handover = 'handed_over' | 'not_sent';
export type TurnIdentity = Readonly<{
  requestId: string; bodyId: string; session: string; sourceId: string; epoch: number; consentRevision: number;
}>;
type SelectedSpeech = Readonly<{ text: string; lang: 'zh' | 'ja' | 'en'; option: 'SPEAK' | 'ASK' }>;

/** Install send as createPerceptualCycle's original sender. A scope lives only during its synchronous commit.
 * The existing journal owns once/recovery. A scoped command never falls through to a second sender. */
export function createTurnOutput(
  forward: (turn: TurnIdentity, command: SayCommand) => Handover,
  original: (command: EffectorCommand) => Handover,
) {
  let active: Readonly<{ turn: TurnIdentity; valid: () => boolean }> | null = null;
  return {
    send(command: EffectorCommand): Handover {
      if (active === null) return original(command);
      if (command.kind !== 'say' || command.body_id !== active.turn.bodyId
        || command.session !== active.turn.session || !active.valid()) return 'not_sent';
      return forward(active.turn, command);
    },
    commit(port: PerceptualCyclePort, turn: TurnIdentity, snapshot: NativePerceptualSnapshot,
      selected: SelectedSpeech, current: () => boolean): 'HANDED_OVER' | 'NOT_SENT' | 'UNKNOWN' {
      if (active !== null) throw new Error('live speech commit already active');
      const valid = () => current() === true && snapshot.current() && snapshot.timeCurrent();
      if (!valid()) return 'NOT_SENT';
      active = { turn: Object.freeze({ ...turn }), valid };
      try {
        const action = { kind: 'output', option: selected.option,
          utterance: { mode: 'SAY', say: selected.text, lang: selected.lang } } as const;
        const dispatch = port.commit({ requestId: turn.requestId, snapshot, action, validateBeforeSend: valid });
        return dispatch.commands.length === 1 && dispatch.commands[0]?.kind === 'SAY'
          ? dispatch.commands[0].state : 'UNKNOWN';
      } finally {
        active = null;
      }
    },
  };
}
