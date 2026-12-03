import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { TrainingJournal } from '../src/training-journal.ts';
import { canonicalTrainingEvent, tjHash } from '../src/training-journal-format.ts';
import type { TrainingEvent } from '../src/training-journal-format.ts';

const base = { runId: 'run', attemptId: 'attempt', runnerId: 'owner', jobId: 'job' };
const intent = { purpose: 'synthetic golden', requestDigest: 'a'.repeat(64), datasetDigest: 'b'.repeat(64),
  modelDigest: null, parentAttemptId: null, seed: null, plannedSteps: '3' };
function fixture(t: TestContext) {
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'tj-native-')));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ synthetic: true, test: t.name, retain: true }) + '\n', { flag: 'wx' });
  const options = { directory, journalId: 'native-test', authority: () => ({ scopeId: 'scope', generation: '0', consentRevision: '0',
    runtimeId: 'runtime', now: 1, expiresAt: 100, read: true, write: true, export: true }) };
  const journals: TrainingJournal[] = [], journal = TrainingJournal.create(options); journals.push(journal);
  t.after(() => { for (const j of journals) j.close(); });
  function reopen() { journal.close(); const j = TrainingJournal.open(options); journals.push(j); return j; }
  return { journal, reopen };
}
function event(sequence: number, kind: TrainingEvent['kind'], data: unknown, native = false) {
  return JSON.stringify({ version: 2, executionMode: native ? 'NATIVE_OWNER' : 'OWNER_PORT_FIXTURE',
    datasetOrigin: native ? 'PROCESSED_MEMORY_TRACE' : 'SYNTHETIC', ...base, eventId: 'event-' + sequence, sequence: String(sequence), kind, data });
}

test('V1 canonical bytes, digest and projection shape stay unchanged', t => {
  const f = fixture(t), raw = JSON.stringify({ version: 1, executionMode: 'SYNTHETIC_FIXTURE', datasetOrigin: 'SYNTHETIC',
    ...base, eventId: 'event-1', sequence: '1', kind: 'INTENT', data: intent });
  assert.equal(canonicalTrainingEvent(raw), raw); f.journal.append(raw);
  assert.equal(tjHash(f.journal.exportCanonical()), tjHash(raw + '\n'));
  assert.equal(f.journal.status().executionMode, 'SYNTHETIC_FIXTURE'); assert.equal(f.journal.status().realTrainingPerformed, false);
  assert(!('nativeOrigin' in f.journal.readAttempt('run', 'attempt').projection));
});

for (const native of [false, true]) test('V2 ' + (native ? 'native declaration' : 'fixture') + ' cold recovery retains mode without authenticating execution', t => {
  const f = fixture(t), first = event(1, 'INTENT', intent, native);
  f.journal.append(first); assert.equal(f.journal.append(first).duplicate, true);
  f.journal.append(event(2, 'STARTED', {}, native)); f.journal.append(event(3, 'STEP', { optimizerSteps: '3', batches: null, metrics: [] }, native));
  f.journal.append(event(4, 'TERMINAL', { outcome: 'COMPLETED' }, native));
  const reopened = f.reopen(), status = reopened.status(), read = reopened.readAttempt('run', 'attempt');
  assert.equal(status.recovery, 'COMPLETE'); assert.equal(status.events, 4); assert.equal(read.projection.state, 'COMPLETED');
  assert.equal(status.executionMode, native ? 'NATIVE_OWNER' : 'OWNER_PORT_FIXTURE');
  assert.equal(status.realTrainingPerformed, native ? 'UNKNOWN' : false); assert.equal(read.assurance, 'NOT_AUTHENTICATED');
  assert.equal(read.continuation, 'NOT_EXECUTED');
});

test('an attempt cannot switch between fixture/native/V1 namespaces', t => {
  const f = fixture(t); f.journal.append(event(1, 'INTENT', intent));
  assert.throws(() => f.journal.append(event(2, 'STARTED', {}, true)), /TJ_ORDER/);
  const legacy = { ...JSON.parse(event(2, 'STARTED', {})), version: 1, executionMode: 'SYNTHETIC_FIXTURE' };
  assert.throws(() => f.journal.append(JSON.stringify(legacy)), /TJ_ORDER/);
  const wrongOrigin = { ...JSON.parse(event(2, 'STARTED', {}, true)), datasetOrigin: 'SYNTHETIC' };
  assert.throws(() => f.journal.append(JSON.stringify(wrongOrigin)), /TJ_INVALID/);
  assert.equal(f.journal.status().events, 1);
});

test('V2 can preserve a lost first switch ACK as UNKNOWN, never as ACTIVE or retry permission', t => {
  const f = fixture(t), hash = 'd'.repeat(64);
  for (const raw of [event(1, 'INTENT', intent), event(2, 'STARTED', {}), event(3, 'TERMINAL', { outcome: 'COMPLETED' }),
    event(4, 'ARTIFACT', { artifactDigest: hash, artifactKind: 'EXPORT' }),
    event(5, 'ACTIVATION', { artifactDigest: hash, state: 'UNKNOWN' })]) f.journal.append(raw);
  const p = f.journal.readAttempt('run', 'attempt').projection;
  assert.equal(p.activation, 'UNKNOWN'); assert.equal(p.everActivated, false); assert.equal(p.activeArtifact, null);
  assert.throws(() => f.journal.append(event(6, 'ACTIVATION', { artifactDigest: hash, state: 'ACTIVE' })), /TJ_ORDER/);
  assert.equal(f.reopen().readAttempt('run', 'attempt').projection.activation, 'UNKNOWN');
});
