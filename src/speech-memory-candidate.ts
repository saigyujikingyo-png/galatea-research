import { observeNativeSpeechOperation } from './speech-controller.ts';
import type { SpeechController } from './speech-controller.ts';
import type { SpeechOperation, SpeechOperationObservation } from './speech-contract.ts';

export type SpeechMemoryTechnicalEvent = Readonly<{
  kind: 'technical_event';
  report: 'engine_stopped_worker_clean' | 'engine_completed_worker_clean' | 'possible_playback_settlement_unknown';
}>;

/** RAM-only metadata; distinct from Evidence/Proposal and never a current-use capability. */
export type SpeechMemoryCandidate = Readonly<Omit<SpeechOperationObservation, 'kind'> & {
  kind: 'speech-memory-candidate';
  technicalEvent?: SpeechMemoryTechnicalEvent;
}>;

function technicalEvent(outcome: SpeechOperationObservation['outcome']): SpeechMemoryTechnicalEvent | undefined {
  switch (outcome) {
    case 'stopped_reported':
      return Object.freeze({kind:'technical_event',report:'engine_stopped_worker_clean'});
    case 'backend_completed_reported':
      return Object.freeze({kind:'technical_event',report:'engine_completed_worker_clean'});
    case 'unknown_after_dispatch':
      return Object.freeze({kind:'technical_event',report:'possible_playback_settlement_unknown'});
    case 'failed_before_dispatch':
    case 'cancelled_before_dispatch':
      return undefined;
  }
}

/**
 * Observe exactly one original native operation, including after stop/close.
 * No body, storage, learning, replay, approval or current source-use permission.
 * A before-dispatch result is only this operation's intent; it says nothing about
 * earlier speech. A clean engine/worker report never establishes what was heard.
 */
export async function projectSpeechMemoryCandidate(
  controller: SpeechController, operation: SpeechOperation,
): Promise<SpeechMemoryCandidate> {
  const observation: SpeechOperationObservation=await Reflect.apply(observeNativeSpeechOperation,controller,[operation]);
  const event=technicalEvent(observation.outcome);
  return Object.freeze({
    ...observation,kind:'speech-memory-candidate',...(event === undefined ? {} : {technicalEvent:event}),
  });
}
