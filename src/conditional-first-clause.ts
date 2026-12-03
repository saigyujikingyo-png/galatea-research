/** One live, process-local conditional choice. Only the native Host can arm it through its original selection. */
import type { WorkingStateSelection } from './private-working-state.ts';
import type { NativePerceptualSnapshot } from './perceptual-cycle-port.ts';
import { readDirectedHearing } from './sensory-ingress.ts';
import type { IngressResult } from './sensory-ingress.ts';
import type { FirstReplyVoice } from './first-reply-preparation.ts';
import type { FloorFunction } from './cognitive-first-clause.ts';

type Hearing = NonNullable<IngressResult['trigger']>;
export type ConditionalVoice = Readonly<{voice: FirstReplyVoice; floorFunction: FloorFunction}>;
type Owner = Readonly<{
  preview: string; expected: string;
  current(): boolean;
  selected(requestId: string, speech: ConditionalVoice | null): void;
  final(requestId: string, hearing: Hearing): NativePerceptualSnapshot | null;
}>;
export function createConditionalFirstClause(owner: Owner) {
  const stop = new AbortController();
  let request: string | null = null, selected = false, published = false, claimed: Hearing | null = null;
  let resolve!: (snapshot: NativePerceptualSnapshot | null) => void;
  const confirmation = new Promise<NativePerceptualSnapshot | null>(finish => { resolve = finish; });
  let release: Promise<void> | null = null;
  function cancel() {
    if (stop.signal.aborted) return;
    stop.abort(); resolve(null);
  }
  return Object.freeze({
    preview: owner.preview, expected: owner.expected, signal: stop.signal, confirmation,
    current: () => !stop.signal.aborted && owner.current(),
    bind(requestId: string) { if (request !== null || stop.signal.aborted) return false; request = requestId; return true; },
    arm(requestId: string, speech: ConditionalVoice | null): boolean {
      if (request !== requestId || selected || stop.signal.aborted || !owner.current()) return false;
      selected = true; owner.selected(requestId, speech); return !stop.signal.aborted;
    },
    accept(result: IngressResult): boolean {
      const hearing=readDirectedHearing(result);
      if (!hearing || hearing==='partial' || !request || !selected || claimed || stop.signal.aborted || !owner.current()) return false;
      const snapshot = owner.final(request, hearing);
      if (!snapshot || stop.signal.aborted || !owner.current()) return false;
      claimed = hearing; resolve(snapshot); return true;
    },
    heard: () => claimed,
    markPublished() { published = true; },
    published: () => published,
    trackRelease(value: Promise<unknown>) { release = value.then(() => {}, () => {}); },
    rawRelease: () => release,
    cancel,
  });
}
export type ConditionalFirstClause = ReturnType<typeof createConditionalFirstClause>;
const originals = new WeakMap<WorkingStateSelection, {id: string; turn: ConditionalFirstClause}>();
export function bindConditionalFirstClause(selection: WorkingStateSelection, id: string, turn: ConditionalFirstClause) {
  if (originals.has(selection) || !turn.bind(id)) return false;
  originals.set(selection,{id,turn}); return true;
}
export function takeConditionalFirstClause(selection: WorkingStateSelection, id: string) {
  const value = originals.get(selection);
  if (value?.id !== id) return null;
  originals.delete(selection); return value.turn;
}
