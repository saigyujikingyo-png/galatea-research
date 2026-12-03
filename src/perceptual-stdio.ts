/** Bounded local NDJSON transport. The process operator supplies the binding factory;
 * stdin carries only original edge records and a closed engineering probe request. */
import type { Readable, Writable } from 'node:stream';
import type { CognitiveCycleResult } from './live-choice-host.ts';
import type { PerceptualCycleOptions } from './perceptual-cycle.ts';
import type { FirstReplyPreparationMessage } from './first-reply-preparation.ts';
import { createPerceptualDriver } from './perceptual-driver.ts';
import type { PerceptualDriver, PerceptualDriverBindings } from './perceptual-driver.ts';

export const PERCEPTUAL_STDIO_LIMITS = Object.freeze({
  lineBytes: 262_144, bufferedInputBytes: 524_288, bufferedOutputBytes: 524_288,
});
export type PerceptualBindingsFactory = (ports: Readonly<{ send: PerceptualCycleOptions['send'];
  committedLook?: PerceptualCycleOptions['committedLook'];
  sendVoiceModulation?: PerceptualCycleOptions['sendVoiceModulation'];
  sendSpeechPreparation?: PerceptualCycleOptions['sendSpeechPreparation'];
  sendFirstReply?(message: FirstReplyPreparationMessage): 'handed_over' | 'not_sent' }>)
  => PerceptualDriverBindings | Promise<PerceptualDriverBindings>;
export type PerceptualStdioClose = Readonly<{ reason: 'EOF' | 'ABORTED' | 'ERROR'; code: string | null }>;
export type PerceptualStdioOptions = Readonly<{
  input: Readable; output: Writable; createBindings: PerceptualBindingsFactory; signal?: AbortSignal;
}>;

const KINDS = ['SELECTED', 'NOT_STARTED', 'UNKNOWN', 'REFUSED', 'DECIDED'];
const OPTIONS = ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT'];
const CODES = ['PAUSED', 'CLOSED', 'BUSY', 'AUTHORITY_DENIED', 'MEMORY_DENIED', 'UNAVAILABLE',
  'INVALID_REQUEST', 'INTERACTION_TERMINATED', 'INTERACTION_IDEMPOTENCY_CONFLICT', 'NOT_PARTICIPATING',
  'TIMEOUT', 'CURRENTNESS', 'INVALID_DECISION', 'RAW_FAILURE', 'FENCED', 'OUTPUT_DISABLED',
  'DURABLE_WRITE_FAILED', 'DELIVERY_UNAVAILABLE', 'NO_BOUND_ACTION', 'SUPERSEDED_BY_HEARING'];
const STATES = ['HANDED_OVER', 'NOT_SENT', 'UNKNOWN'];
const READ_STATES = ['COMPLETED', 'INTERRUPTED', 'UNKNOWN', 'NOT_CONTINUED'];
const opaqueId = (value: unknown): string | null => typeof value === 'string'
  && value.length > 0 && value.length <= 128 && /^[A-Za-z0-9_-]+$/.test(value) ? value : null;

/** Enumerate the engineering result fields. In particular never spread/serialize the
 * original result: observation.diagnostic can contain private raw text and context. */
function projectResult(result: CognitiveCycleResult, continuation = false): object {
  if (!KINDS.includes(result.kind)) throw new Error('INVALID_HOST_RESULT');
  const kind = result.kind;
  const code = 'code' in result && CODES.includes(result.code) ? result.code : null;
  const option = 'option' in result && OPTIONS.includes(result.option) ? result.option : null;
  const p = result.perception;
  const perception = p === undefined ? null : (() => {
    if (p.kind !== 'PERCEPTUAL_DISPATCH' || p.commands.length > 2) throw new Error('INVALID_HOST_RESULT');
    const commands = p.commands.map(command => {
      const actionId = opaqueId(command.actionId);
      if (actionId === null || !['SAY', 'WRITE', 'READ', 'CLOSE_EYES', 'OPEN_EYES', 'LOOK', 'SET_GAZE'].includes(command.kind) || !STATES.includes(command.state))
        throw new Error('INVALID_HOST_RESULT');
      return { actionId, kind: command.kind, state: command.state };
    });
    const readActionId = p.readActionId === null ? null : opaqueId(p.readActionId);
    if (p.readActionId !== null && readActionId === null) throw new Error('INVALID_HOST_RESULT');
    return { kind: 'PERCEPTUAL_DISPATCH', commands, readActionId };
  })();
  const read = result.readContinuation;
  const readContinuation = continuation || read === undefined ? null : (() => {
    if (!READ_STATES.includes(read.status)) throw new Error('INVALID_HOST_RESULT');
    return { status: read.status, result: read.result === undefined ? null : projectResult(read.result, true) };
  })();
  const think = result.thinkContinuation;
  const thinkContinuation = continuation || think === undefined ? null : (() => {
    if (!['RETURNED', 'NOT_CONTINUED'].includes(think.status)) throw new Error('INVALID_HOST_RESULT');
    return { status: think.status, result: think.result === undefined ? null : projectResult(think.result, true) };
  })();
  return { kind, code, option, perception, readContinuation, thinkContinuation };
}

/** Resolves after local close callbacks, without awaiting driver.idle() or a model's
 * physical settlement. It owns stream listeners for the lifetime of this connection.
 * A successful write queues bytes only; only original edge receipts prove effects. */
export function runPerceptualStdio(options: PerceptualStdioOptions): Promise<PerceptualStdioClose> {
  const { input, output, createBindings, signal } = options;
  return new Promise(resolve => {
    let driver: PerceptualDriver | null = null;
    let accepting = false, stopped = false, blocked = false, processing = false, finished = false;
    let sending = false, closeFailed = false;
    let pending = Buffer.alloc(0);
    input.pause();

    function writable(): boolean { return !output.destroyed && !output.writableEnded && output.writable; }
    function frame(value: object): 'handed_over' | 'not_sent' {
      if (!writable()) return 'not_sent';
      const encoded = JSON.stringify(value) + '\n', bytes = Buffer.byteLength(encoded, 'utf8');
      if (bytes > PERCEPTUAL_STDIO_LIMITS.lineBytes
        || output.writableLength + bytes > PERCEPTUAL_STDIO_LIMITS.bufferedOutputBytes) {
        stop('ERROR', 'OUTPUT_CAPACITY'); return 'not_sent';
      }
      try {
        // false means the bytes WERE queued. Never turn backpressure into NOT_SENT.
        const ready = output.write(encoded, error => { if (error) stop('ERROR', 'OUTPUT_FAILED'); });
        if (!ready) { blocked = true; input.pause(); }
        return 'handed_over';
      } catch {
        // The call may have handed bytes over before throwing. The cycle's original
        // send catch records UNKNOWN. Defer owner close until its commit stack unwinds.
        stop('ERROR', 'OUTPUT_FAILED'); throw new Error('STDIO_OUTPUT_FAILED');
      }
    }
    function sendHint(command: object): 'handed_over' | 'not_sent' {
      // Hints share the ordered writer. A full queue leaves the ordinary command path available.
      if (!accepting || stopped || blocked || !writable() || output.writableLength !== 0) return 'not_sent';
      sending = true;
      try { return frame({ type: 'command', command }); }
      finally { sending = false; }
    }
    function message(value: object): void {
      if (stopped) return;
      try { if (frame(value) === 'not_sent') stop('ERROR', 'OUTPUT_CLOSED'); }
      catch { /* frame has already fenced the connection */ }
    }
    function cleanupOutput(): void {
      output.removeListener('error', outputError);
      output.removeListener('close', outputClosed);
      output.removeListener('finish', outputFinished);
    }
    function finish(report: PerceptualStdioClose): void {
      if (finished) return;
      finished = true;
      // Preserve the error listener while previously queued writes can still fail.
      // The caller owns the streams; we never destroy/end its stdout.
      if (writable()) {
        try { frame({ type: 'closed', reason: report.reason, code: report.code }); } catch { /* no delivery claim */ }
      }
      if (output.destroyed || output.writableFinished) cleanupOutput();
      resolve(report);
    }
    function stop(reason: PerceptualStdioClose['reason'], code: string | null): void {
      if (stopped) return;
      stopped = true; accepting = false; pending = Buffer.alloc(0); input.pause();
      input.removeListener('data', data); input.removeListener('end', ended);
      input.removeListener('error', inputError); input.removeListener('close', inputClosed);
      output.removeListener('drain', drain); signal?.removeEventListener('abort', aborted);
      const report = Object.freeze({ reason, code });
      const retire = () => {
        const active = driver; driver = null;
        if (active === null) { finish(report); return; }
        void active.close().then(() => finish(closeFailed ? { reason: 'ERROR', code: 'CLOSE_FAILED' } : report),
          () => finish({ reason: 'ERROR', code: 'CLOSE_FAILED' }));
      };
      // Retire immediately on EOF/parse failure so an already queued opportunity
      // cannot start after closure. Only a send stack must finish its journal commit.
      if (sending) queueMicrotask(retire); else retire();
    }
    function fail(code: string): void { message({ type: 'error', code }); stop('ERROR', code); }
    function line(bytes: Buffer): void {
      if (bytes.length > PERCEPTUAL_STDIO_LIMITS.lineBytes) { fail('LINE_TOO_LARGE'); return; }
      if (bytes.at(-1) === 13) bytes = bytes.subarray(0, -1);
      let value: unknown;
      try {
        const decoded = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
        if (decoded.trim() === '') return;
        value = JSON.parse(decoded);
      } catch { fail('INVALID_JSON'); return; }
      if (driver === null) { fail('BINDINGS_UNAVAILABLE'); return; }
      if (value !== null && typeof value === 'object' && !Array.isArray(value)
        && Object.hasOwn(value, 'kind') && (value as { kind: unknown }).kind === 'probe') {
        if (Object.keys(value).length !== 1) { fail('INVALID_CONTROL'); return; }
        try { message({ type: 'probe', probe: driver.probe() }); }
        catch { fail('PROBE_FAILED'); }
        return;
      }
      if (value !== null && typeof value === 'object' && !Array.isArray(value)
        && Object.hasOwn(value, 'iface') && (value as { iface: unknown }).iface === 'auditory-provisional/1') {
        // Disposable RAM hints have no action sequence, ingress receipt or durable text log.
        driver.advisory(value); return;
      }
      const result = driver.receive(value);
      message({ type: 'ingress', result: { outcome: result.outcome, code: result.code, salient: result.salient } });
    }
    function pump(): void {
      if (processing || !accepting || stopped) return;
      processing = true;
      try {
        while (!stopped && !blocked) {
          const newline = pending.indexOf(10);
          if (newline < 0) {
            if (pending.length > PERCEPTUAL_STDIO_LIMITS.lineBytes) fail('LINE_TOO_LARGE');
            break;
          }
          const next = pending.subarray(0, newline);
          pending = pending.subarray(newline + 1);
          line(next);
        }
      } finally { processing = false; }
    }
    function data(chunk: unknown): void {
      if (stopped) return;
      const bytes = Buffer.isBuffer(chunk) ? chunk : typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : null;
      if (bytes === null) { fail('INVALID_INPUT_CHUNK'); return; }
      if (pending.length + bytes.length > PERCEPTUAL_STDIO_LIMITS.bufferedInputBytes) { fail('INPUT_CAPACITY'); return; }
      pending = Buffer.concat([pending, bytes]); pump();
    }
    function drain(): void {
      blocked = false; pump();
      if (accepting && !stopped && !blocked) input.resume();
    }
    function ended(): void {
      if (pending.length !== 0) { fail('TRUNCATED_INPUT'); return; }
      stop('EOF', null);
    }
    function inputError(): void { stop('ERROR', 'INPUT_FAILED'); }
    function inputClosed(): void { if (!input.readableEnded) stop('ERROR', 'INPUT_CLOSED'); }
    function outputError(): void { stop('ERROR', 'OUTPUT_FAILED'); }
    function outputClosed(): void { stop('ERROR', 'OUTPUT_CLOSED'); if (finished) cleanupOutput(); }
    function outputFinished(): void { stop('ERROR', 'OUTPUT_CLOSED'); if (finished) cleanupOutput(); }
    function aborted(): void { stop('ABORTED', null); }

    input.on('data', data); input.on('end', ended); input.on('error', inputError); input.on('close', inputClosed);
    output.on('error', outputError); output.on('close', outputClosed); output.on('finish', outputFinished); output.on('drain', drain);
    signal?.addEventListener('abort', aborted, { once: true });
    if (signal?.aborted) { aborted(); return; }
    if (!writable()) { stop('ERROR', 'OUTPUT_CLOSED'); return; }
    if (input.destroyed || input.readableEnded) { stop(input.readableEnded ? 'EOF' : 'ERROR', input.readableEnded ? null : 'INPUT_CLOSED'); return; }

    // Factory code and paths are selected locally before any edge record is processed.
    void (async () => {
      let bindings: PerceptualDriverBindings | null = null, retiredBindings = false;
      try {
        bindings = await createBindings(Object.freeze({ send: command => {
          if (!accepting || stopped || !writable()) return 'not_sent';
          sending = true;
          try { return frame({ type: 'command', command }); }
          finally { sending = false; }
        }, sendVoiceModulation: sendHint, sendSpeechPreparation: sendHint, sendFirstReply: sendHint }));
        if (stopped) {
          retiredBindings = true;
          try { bindings.perception.close(); } finally { await bindings.close(); }
          return;
        }
        driver = createPerceptualDriver(bindings, {
          onResult: (requestId, result) => message({ type: 'result', requestId, result: projectResult(result) }),
          onError: error => {
            if (error.code === 'CLOSE_FAILED') closeFailed = true;
            message({ type: 'error', code: error.code, requestId: error.requestId }); stop('ERROR', error.code);
          },
        });
        accepting = true;
        message({ type: 'probe', probe: driver.probe() });
        if (!stopped && !blocked) input.resume();
      } catch {
        if (driver === null && bindings !== null && !retiredBindings) {
          try { bindings.perception.close(); } catch { /* preserve fixed failure */ }
          try { await bindings.close(); } catch { /* preserve fixed failure */ }
        }
        fail('BINDINGS_FAILED');
      }
    })();
  });
}
