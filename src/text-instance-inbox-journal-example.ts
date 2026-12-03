import { receiveTextInstanceInput, TextInstanceInboxJournal } from './text-instance-inbox-journal.ts';
import type { InboxScope } from './text-instance-inbox-journal.ts';

export function runSyntheticInboxRestartExample(instanceDirectory: string) {
  const scope: InboxScope = { tenantId: 'example-tenant', subjectId: 'example-subject', personaId: 'example-persona',
    relationshipId: 'example-relationship', scopeId: 'example-scope', generation: 1, consentRevision: 1 };
  const options = { instanceDirectory, journalId: 'example-inbox', scope,
    readCurrent: () => ({ scope, now: 1_000, expiresAt: 3_000, read: true, write: true }) };
  const received = receiveTextInstanceInput({ scope,
    source: { senderId: 'example-sender', channelId: 'example-channel', serverEpoch: 'example-boot', sessionRef: 'example-session-reference' },
    clientMessageId: 'example-message', text: 'Only synthetic local work.', receivedAt: 1_000, expiresAt: 2_000 });
  const first = TextInstanceInboxJournal.create(options);
  try { first.commit(received); } finally { first.close(); }
  const reopened = TextInstanceInboxJournal.open(options);
  try {
    const inspected = reopened.recover().records[0]!;
    if (!inspected.input) throw new Error('SYNTHETIC_INPUT_NOT_AVAILABLE');
    const duplicate = reopened.commit(received);
    const consumed = reopened.dispose(inspected.receipt.identity, { kind: 'CONSUMED', operationId: 'example-explicit-take' });
    const syntheticWork = inspected.input.text.length;
    return Object.freeze({ kind: 'SYNTHETIC_ONLY', inspectedState: inspected.receipt.state, duplicateResult: duplicate.result,
      consumedState: consumed.receipt.state, syntheticWork, recoverableBodyAfterConsume: reopened.recover().records[0]!.input });
  } finally { reopened.close(); }
}
