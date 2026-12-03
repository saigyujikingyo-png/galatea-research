import { createInboxCueIngress } from './inbox-cue-ingress.ts';
import type { InboxCue, InboxCuePolicySelection, InboxCuePublisher } from './inbox-cue-ingress.ts';
import { fail } from './validation.ts';

/** A local metadata slot, not a future-use grant, attention claim or platform receipt. */
export type InboxCueWorkspaceView = Readonly<{ cycle: number; cue: InboxCue | null }>;
export type InboxCueWorkspace = Readonly<{
  resume(selection: InboxCuePolicySelection): InboxCuePublisher;
  advanceCycle(): InboxCueWorkspaceView;
  readCurrent(): InboxCueWorkspaceView;
  pause(): void;
  close(): void;
}>;

/** Privately owns the original C1 owner/consumer; no second queue or dedupe owner. */
export function createInboxCueWorkspace(options: Parameters<typeof createInboxCueIngress>[0]): InboxCueWorkspace {
  const { owner, consumer } = createInboxCueIngress(options);
  let cycle = 0, cue: InboxCue | null = null, busy = false;
  function operate<T>(body: () => T): T {
    if (busy) {
      cue = null;
      // A swallowed wrapper exception must still fence the C1 operation whose
      // Host callback reentered us. Merely throwing would leave that operation live.
      try { owner.pause(); } finally { fail('INBOX_CUE_WORKSPACE_REENTRY'); }
    }
    busy = true;
    try { return body(); }
    catch (error) { cue = null; throw error; }
    finally { busy = false; }
  }
  return Object.freeze({
    resume: (selection: InboxCuePolicySelection) => operate(() => {
      cue = null;
      return owner.resume(selection);
    }),
    advanceCycle: () => operate(() => {
      cue = null;
      // No configurable initial counter or recovery path. Refuse before taking.
      if (cycle >= Number.MAX_SAFE_INTEGER) { owner.close(); fail('INBOX_CUE_WORKSPACE_CYCLE_LIMIT'); }
      const next = consumer.take();
      cycle++;
      cue = next;
      return Object.freeze({ cycle, cue });
    }),
    readCurrent: () => operate(() => {
      consumer.validateCurrent();
      return Object.freeze({ cycle, cue });
    }),
    pause: () => operate(() => { cue = null; owner.pause(); }),
    // close remains permanent even when called from inside a busy Host callback.
    close: () => { cue = null; owner.close(); },
  });
}
