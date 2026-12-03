import type { VisualAct, VisualGaze } from './visual-glance-decision.ts';
import type { DecisionOption } from './cognitive-decision-codec.ts';
import type { EffectorUtterance } from './cognitive-effector-decision.ts';

export type NativeVisualSituation = Readonly<{ enabled: true; gaze: VisualGaze;
  availableActions: readonly VisualAct['action'][]; frameAvailable: boolean; text: string }>;

/** Native facts from the same capture, not sensor-health or delivery evidence. */
export type NativePerceptualSituation = Readonly<{
  bodyLabel: string; sessionAvailable: boolean;
  eyes: Readonly<{ state: 'closed' | 'opening' | 'open' | 'failed' | 'unknown'; frameReady: boolean }> | null;
  /** Only when configured: a usable model description in this exact captured context, not attached pixels. */
  semanticPresent?: boolean;
}>;

/** Diagnostic cuts (from-exclusive, to-inclusive) of an actual journal commit,
 * not a claim that input was answered or that every covered row was rendered. */
export type PerceptualCommitObservation = Readonly<{
  cycle: number;
  covers: Readonly<{ history: readonly [number, number]; events: readonly [number, number] }>;
  /** Process-local milliseconds sampled when the original foreground SAY sender returned handed_over. */
  firstSayHandover?: Readonly<{ actionId: string; atMs: number }>;
}>;

/** A fixed perceptual view; new input does not revoke it. The Host owns its original cycle deadline. */
export type NativePerceptualSnapshot = Readonly<{
  text: string; digest: string; readableItems: readonly string[]; outputAvailable: boolean;
  current(): boolean;
  /** Pure RAM plus the registered passive clock readers; safe after the Host's final PWS check. */
  timeCurrent(): boolean;
}>;
export type PerceptualAction =
  | Readonly<{ kind: 'output'; option: 'SPEAK' | 'ASK'; utterance: EffectorUtterance }>
  | Readonly<{ kind: 'read'; item: string }>
  | Readonly<{ kind: 'visual'; action: VisualAct }>;
declare const sayContinuation: unique symbol;
/** Opaque live reference to one original selected SAY; never serialized or restored cold. */
export type SayContinuation = Readonly<{ [sayContinuation]: true }>;
export type PerceptualDispatch = Readonly<{
  kind: 'PERCEPTUAL_DISPATCH';
  commands: readonly Readonly<{ actionId: string; kind: 'SAY' | 'WRITE' | 'READ' | 'CLOSE_EYES' | 'OPEN_EYES' | 'BODY_CONTROL' | 'LOOK' | 'SET_GAZE'; state: 'HANDED_OVER' | 'NOT_SENT' | 'UNKNOWN' }>[];
  readActionId: string | null;
  sayContinuation?: SayContinuation;
}>;
export type PerceptualCyclePort = Readonly<{
  capture(): NativePerceptualSnapshot;
  commit(input: Readonly<{
    requestId: string; snapshot: NativePerceptualSnapshot; action: PerceptualAction | null; validateBeforeSend: () => boolean;
    /** Original Host selection, recorded only by an explicit task-feedback owner. */
    selectedOption?: DecisionOption;
    firstClause?: true;
    floorFunction?: 'answer' | 'thinking';
  }>): PerceptualDispatch;
  waitRead(actionId: string, signal: AbortSignal): Promise<'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN'>;
  waitSay?(actionId: string, signal: AbortSignal): Promise<'COMPLETED' | 'INTERRUPTED' | 'UNKNOWN'>;
  appendSay?(input: Readonly<{ continuation: SayContinuation; text: string; floorFunction?: 'answer'; validateBeforeSend: () => boolean }>): PerceptualDispatch;
  /** Optional RAM-only computation hint for one exact future SAY; not a command or a new decision. */
  prepareSay?(input: Readonly<{ continuation: SayContinuation; text: string; floorFunction?: 'answer'; ttlMs: number; validateBeforeSend: () => boolean }>): void;
  /** Idempotent exact-key discard. A committed original SAY is never cancelled by this hint. */
  dropPreparedSay?(continuation: SayContinuation): void;
}>;
