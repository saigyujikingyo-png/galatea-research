import { speechFail, speechInteger } from './speech-contract.ts';
import type { DetailedSpeechStop, SpeechOperation, SpeechPlan } from './speech-contract.ts';
import type { SpeechController } from './speech-controller.ts';

/** An identity capability, not a serializable authorization or a native generation. */
export type SpeechGenerationToken = Readonly<{ generation: number }>;
export type SpeechBufferPump = Readonly<{ status: 'EMPTY_WAIT' | 'BUSY' }> |
  Readonly<{ status: 'SUBMITTED'; operation: SpeechOperation }>;
type PendingSpeech = Readonly<{ token: SpeechGenerationToken; plan: SpeechPlan; text: string; signal: AbortSignal | undefined }>;

/**
 * One whole-utterance software slot. The trusted Host must make this buffer the
 * controller's sole submitter and supply only authorized committed public expression.
 * prepare validates/copies data; neither it, this token, nor observed publicText
 * authenticates a Host, grants disclosure, or admits private reasoning.
 * No producer/model cancellation, playback cursor, historical "never spoken" claim or ledger.
 */
export class BoundedSpeechBuffer {
  readonly #controller: SpeechController;
  #generation = 0;
  #token: SpeechGenerationToken | null = null;
  #pending: PendingSpeech | null = null;

  constructor(controller: SpeechController) { this.#controller=controller; }

  /** Capture before producing an authorized expression. stop invalidates this exact object. */
  capture(): SpeechGenerationToken {
    if (!this.#token) {
      this.#generation=speechInteger(this.#generation+1,1);
      this.#token=Object.freeze({generation:this.#generation});
    }
    return this.#token;
  }

  /** No gate/claim/dispatch here. The original v1 text, chunk and budget limits apply. */
  admit(token: SpeechGenerationToken, prepared: SpeechPlan, publicExpression: string, signal?: AbortSignal): void {
    this.#checkToken(token);
    if (this.#pending) speechFail('SPEECH_BUFFER_BACKPRESSURE');
    const plan=this.#controller.prepare(prepared,publicExpression);
    // A hostile data trap/callback may have stopped or filled the buffer during prepare.
    this.#checkToken(token);
    if (this.#pending) speechFail('SPEECH_BUFFER_BACKPRESSURE');
    this.#pending=Object.freeze({token,plan,text:publicExpression,signal});
  }

  /** One explicit attempt; completion, settlement and EMPTY_WAIT never schedule another. */
  pump(): SpeechBufferPump {
    const pending=this.#pending;
    if (!pending) return Object.freeze({status:'EMPTY_WAIT'});
    this.#checkToken(pending.token);
    const result=this.#controller.submitIfIdle(pending.plan,pending.text,pending.signal);
    if (result.status==='busy') return Object.freeze({status:'BUSY'});
    // A synchronous stop -> capture -> admit callback can install a different pending item.
    if (this.#pending===pending) this.#pending=null;
    return Object.freeze({status:'SUBMITTED',operation:result.operation});
  }

  /** Invalidate late producers immediately. Cleanup never needs current business permission. */
  stop(): Promise<DetailedSpeechStop> {
    this.#token=null;
    this.#pending=null;
    return this.#controller.stopDetailed();
  }

  #checkToken(token: SpeechGenerationToken): void {
    if (!this.#token || token!==this.#token) speechFail('SPEECH_BUFFER_STALE_TOKEN');
  }
}
