/** Install as the forward argument of the existing createTurnOutput, on the trusted Core host. */
import { createHash } from 'node:crypto';
import { closeSync, fsyncSync, openSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { SayCommand } from '../../../src/edge-percept-contract.ts';

type Turn = Readonly<{
  requestId: string; bodyId: string; session: string; sourceId: string; epoch: number; consentRevision: number;
}>;
type Handover = 'handed_over' | 'not_sent';
type CoreReceipt = Readonly<{ bytes: Buffer; sha256: string }>;

function sha(data: string | Buffer): string {
  return createHash('sha256').update(data).digest('hex');
}

export function bindGenerationForward(
  privateRoot: string, current: (turn: Turn) => boolean,
  forward: (turn: Turn, command: SayCommand, receipt: CoreReceipt) => Handover,
): (turn: Turn, command: SayCommand) => Handover {
  return (turn, command) => {
    if (!current(turn)) return 'not_sent';
    const directory = join(privateRoot, sha(JSON.stringify(turn.requestId) + '\n'));
    const intent = JSON.parse(readFileSync(join(directory, 'intent.json'), 'utf8'));
    const raw = readFileSync(join(directory, 'selection.json'));
    const selection = JSON.parse(raw.toString('utf8'));
    const scope = intent.scope;
    if (scope.request_id !== turn.requestId || scope.body_id !== turn.bodyId || scope.session !== turn.session
      || scope.source_id !== turn.sourceId || scope.epoch !== turn.epoch || scope.consent_revision !== turn.consentRevision
      || command.kind !== 'say' || command.body_id !== turn.bodyId || command.session !== turn.session
      || !command.action || !command.nonce || selection.request_id !== turn.requestId
      || selection.client_uid !== intent.request.client_uid || selection.nonce !== intent.request.nonce
      || selection.event_id !== intent.event_id || selection.ready_id !== intent.ready_id
      || selection.choice !== 'SAY' || selection.finish_reason !== 'stop'
      || selection.text_sha256 !== sha(command.text) || selection.language !== command.lang) {
      throw new Error('Core SAY differs from the scoped model selection');
    }
    const bytes = Buffer.from(JSON.stringify({
      request_id: turn.requestId, client_uid: selection.client_uid, model_nonce: selection.nonce,
      selection_sha256: sha(raw), body_id: command.body_id, session: command.session,
      action: command.action, nonce: command.nonce, text_sha256: selection.text_sha256, lang: command.lang,
    }) + '\n');
    // Seal the single action before delivery. A partial/crashed record consumes this request.
    writeFileSync(join(directory, 'core-command.json'), bytes, { flag: 'wx', mode: 0o600, flush: true });
    const fd = openSync(directory, 'r');
    try { fsyncSync(fd); } finally { closeSync(fd); }
    if (!current(turn)) return 'not_sent';
    return forward(turn, command, { bytes, sha256: sha(bytes) });
  };
}
