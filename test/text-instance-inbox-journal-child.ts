import { DatabaseSync } from 'node:sqlite';
import { receiveTextInstanceInput, TextInstanceInboxJournal,
  TextInstanceInboxJournalError } from '../src/text-instance-inbox-journal.ts';
import type { InboxInput, InboxScope } from '../src/text-instance-inbox-journal.ts';
import { identityOf } from '../src/text-instance-inbox-journal-format.ts';

const directory = process.argv[2]!, mode = process.argv[3]!;
const scope: InboxScope = { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona',
  relationshipId: 'synthetic-relationship', scopeId: 'synthetic-scope', generation: 1, consentRevision: 1 };
const input: InboxInput = { scope, source: { senderId: 'sender-1', channelId: 'channel-1', serverEpoch: 'server-1', sessionRef: 'session-ref-1' },
  clientMessageId: 'message-1', text: 'Synthetic input only.\nExact text.', receivedAt: 1_000, expiresAt: 2_000 };
const options = { instanceDirectory: directory, journalId: 'synthetic-journal', scope,
  readCurrent: () => ({ scope, now: 1_000, expiresAt: 100_000, read: true, write: true }) };
const held: unknown[] = [];
try {
  if (mode === 'dirty-hold') {
    let database: DatabaseSync | undefined;
    const original = DatabaseSync.prototype.exec;
    DatabaseSync.prototype.exec = function(sql: string) {
      if (sql.includes('PRAGMA max_page_count=')) database = this;
      original.call(this, sql);
    };
    held.push(TextInstanceInboxJournal.open(options));
    DatabaseSync.prototype.exec = original;
    database!.exec("BEGIN EXCLUSIVE; UPDATE inbox_metadata SET head='uncommitted';");
  } else {
    const journal = mode === 'committed-hold' ? TextInstanceInboxJournal.create(options) : TextInstanceInboxJournal.open(options);
    held.push(journal);
    if (mode === 'committed-hold') journal.commit(receiveTextInstanceInput(input));
    if (mode === 'consumed-hold') journal.dispose(identityOf(input), { kind: 'CONSUMED', operationId: 'explicit-consume' });
    if (mode === 'probe') {
      const snapshot = journal.recover();
      console.log(JSON.stringify({ states: snapshot.records.map(record => record.receipt.state), texts: snapshot.records.map(record => record.input?.text ?? null) }));
      journal.close();
    }
  }
  if (mode !== 'probe') { process.send!({ ready: true }); setInterval(() => { void held.length; }, 1_000); }
} catch (error) {
  if (error instanceof TextInstanceInboxJournalError) console.log(JSON.stringify({ code: error.code }));
  else throw error;
}
