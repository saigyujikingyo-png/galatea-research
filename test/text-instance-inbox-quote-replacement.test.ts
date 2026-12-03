import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'node:net';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import { TextInstanceInboxJournal } from '../src/text-instance-inbox-journal.ts';
import { prepareInboxQuoteReplacement } from '../src/text-instance-inbox-quote-replacement.ts';
import { inboxQuoteNativeId } from '../src/text-instance-inbox-quote.ts';
import type { InboxQuoteSelection } from '../src/text-instance-inbox-quote.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import type { InboxQuoteReplacementConfig as Config } from '../src/text-instance-inbox-quote-replacement.ts';
import { fixture, login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { encodeKeys, freePort } from './fixtures/text-instance-launcher-child.ts';
import { OwnedChild, bounded } from './fixtures/text-instance-process-recovery-driver.ts';

const oldText = 'bay 23', newText = 'bay 42', lookup = { query: 'bay', limit: 8 };
async function setup(t: TestContext) {
  const lab = await fixture(t), base = await lab.config();
  const quotation = { ...base.quotation, speakerId: base.contact.sender.id };
  const seed = await lab.launch({ ...base, quotation }), inbox = seed.inbox!, scopeId = seed.descriptor.scopeId;
  const client = tlsClient(t, base.tls.port), session = await login(client, () => seed.issuePairingCode());
  async function letter(body: string) {
    const sent = await receive(client, session, body), received = inbox.received().find(row => row.reference.clientMessageId === sent.body.clientMessageId)!;
    const rec = inbox.save(received.reference).receipt;
    return { rec, select(exactText: string): InboxQuoteSelection {
      const start = Buffer.byteLength(body.slice(0, body.indexOf(exactText)));
      return { identity: rec.identity, original: { journalId: base.inbox!.journalId, key: rec.key, commitSequence: rec.commitSequence },
        range: { unit: 'UTF8_BYTES', startInclusive: start, endExclusive: start + Buffer.byteLength(exactText) }, exactText };
    } };
  }
  const first = await letter(`原📬 ${oldText} / ${newText}`), other = await letter(`次📬 ${newText}`);
  const a = first.select(oldText), c = other.select(newText), sibling = first.select(newText);
  const seen = inbox.previewQuote(a); assert.equal(seen.status, 'MATCH_AT_THIS_READ');
  const admitted = seen.admit(); assert.equal(admitted.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  const published = admitted.approveQuote(); assert.equal(published.status, 'APPROVED_AFTER_MATCH_AT_READ');
  const manual = { nativeId: inboxQuoteNativeId(a.original, a.range), exactText: oldText }, b = seed.admitSelected(manual);
  const pubB = seed.approveQuote({ ...manual, sourceRef: b }), original = seed.recall(lookup), survivor = original.filter(x => x.id === pubB.id);
  assert.equal(original.length, 2); assert.notDeepEqual(b, admitted.sourceRef); assert.deepEqual(survivor[0]!.sourceRefs, [b]);
  const locator = { identity: a.identity, original: a.original, range: a.range, sourceRef: admitted.sourceRef };
  await seed.close();
  const config = async (permissions: Partial<Config['quotation']['permissions']> = {}) => ({ ...(await lab.config(scopeId) as Config),
    quotation: { ...quotation, permissions: { ...quotation.permissions, ...permissions } } });
  // Observe the actual hosts for tests. Both opens delegate unchanged to the installed native operator.
  let afterOpen: (() => Promise<void>) | undefined;
  const hosts: TextInstance[] = [], operator = { binding: lab.operator.binding, async launch(conf: Config) {
    const live = await lab.launch(conf); hosts.push(live); const hook = afterOpen; afterOpen = undefined; await hook?.(); return live;
  } };
  const plan = async (conf: Config, old = locator, candidate = c) => {
    const result = await prepareInboxQuoteReplacement(operator, conf, old, candidate); t.after(() => result.close()); return result;
  };
  const read = async () => { const audit = await lab.launch(await config()); try { return audit.recall(lookup); } finally { await audit.close(); } };
  t.after(() => assert.equal(lab.model.bodies.length, 0));
  return { lab, a, c, sibling, first, other, locator, b, pubB, published, scopeId, original, survivor, hosts, config, plan, read,
    onNextOpen(hook: () => Promise<void>) { afterOpen = hook; } };
}

test('configuration pinning never turns a refused permission getter into a real revoke', async t => {
  const x = await setup(t), conf = await x.config({ revoke: false }), revoke = t.mock.method(MemoryStore.prototype, 'revoke'); let reads = 0;
  Object.defineProperty(conf.quotation.permissions, 'revoke', { enumerable: true, get() { reads++; return true; } });
  await assert.rejects(x.lab.operator.launch(conf), { code: 'INVALID_CONFIG' }); assert.equal(reads, 0);
  let result: string = 'REJECTED';
  try { const flow = await x.plan(conf); try { result = flow.withdrawOld().withdrawal; } finally { await flow.close(); } } catch (e) {
    if (!(e instanceof TypeError) || e.message !== 'ORIGINAL_OPEN_CONFIG_REQUIRED') throw e;
  }
  assert.deepEqual({ reads, writes: revoke.mock.callCount(), result }, { reads: 0, writes: 0, result: 'REJECTED' });
  assert.deepEqual(await x.read(), x.original);
});

test('a clock rollback during the last witness read refuses approval before publish', async t => {
  const x = await setup(t), flow = await x.plan(await x.config()); flow.withdrawOld(); await flow.admitNew();
  const publish = t.mock.method(MemoryStore.prototype, 'publish'), clock = t.mock.method(Date, 'now', () => x.other.rec.committedAt - 1);
  let state; try { state = flow.approveNew(); } finally { clock.mock.restore(); }
  assert.deepEqual([state.withdrawal, state.admission, state.approval, state.reason, state.next, publish.mock.callCount()],
    ['CONFIRMED', 'CONFIRMED', 'REFUSED', 'CLOCK_FAILED', 'NONE', 0]); assert.equal(flow.approveNew(), state);
  await flow.close(); assert.deepEqual(await x.read(), x.survivor);
});

test('invalid config descriptors never invoke traps, drop fields or rewrite an unsafe directory', async t => {
  const x = await setup(t), revoke = t.mock.method(MemoryStore.prototype, 'revoke'); let calls = 0;
  for (const change of ['mode', 'proxy', 'prototype', 'symbol', 'hidden', 'array getter', 'extra', 'path'] as const) {
    const c = await x.config();
    if (change === 'mode') Object.defineProperty(c, 'mode', { enumerable: true, get() { calls++; return 'open'; } });
    if (change === 'proxy') c.quotation.permissions = new Proxy(c.quotation.permissions, { ownKeys(obj) { calls++; return Reflect.ownKeys(obj); } });
    if (change === 'prototype') Object.setPrototypeOf(c.quotation.permissions, { unwanted: true });
    if (change === 'symbol') Object.defineProperty(c.quotation, Symbol('unwanted'), { enumerable: true, value: 1 });
    if (change === 'hidden') Object.defineProperty(c.quotation.permissions, 'admit', { enumerable: false, value: true });
    if (change === 'array getter') Object.defineProperty(c.choice.refs, '0', { enumerable: true, get() { calls++; return { id: 'forged', revision: 1 }; } });
    if (change === 'extra') Object.assign(c.quotation.permissions, { extra: true });
    if (change === 'path') Object.assign(c.inbox!, { directory: `${c.inbox!.directory}/../inbox` });
    if (change === 'extra') { const stopped = await x.plan(c); assert.equal(stopped.snapshot().reason, 'OPEN_FAILED'); await stopped.close(); }
    else await assert.rejects(x.plan(c), { message: 'ORIGINAL_OPEN_CONFIG_REQUIRED' }, change);
  }
  assert.deepEqual([calls, revoke.mock.callCount(), x.hosts.length], [0, 0, 0]); assert.deepEqual(await x.read(), x.original);
});

test('a clock rollback between the reopened preview and its native admit witness never dispatches admission', async t => {
  const x = await setup(t), flow = await x.plan(await x.config()); flow.withdrawOld();
  const admit = t.mock.method(MemoryStore.prototype, 'acceptEvent'), verify = TextInstanceInboxJournal.prototype.verifyCommittedUtf8Range;
  let reads = 0;
  t.mock.method(TextInstanceInboxJournal.prototype, 'verifyCommittedUtf8Range', function(this: TextInstanceInboxJournal, ...args: Parameters<typeof verify>) {
    if (++reads !== 2) return verify.apply(this, args);
    const clock = t.mock.method(Date, 'now', () => x.other.rec.committedAt - 1);
    try { return verify.apply(this, args); } finally { clock.mock.restore(); }
  });
  const s = await flow.admitNew(); assert.deepEqual([reads, s.withdrawal, s.admission, s.approval, s.reason, admit.mock.callCount()],
    [2, 'CONFIRMED', 'REFUSED', 'NOT_ATTEMPTED', 'CLOCK_FAILED', 0]); assert.equal(await flow.admitNew(), s);
  await flow.close(); assert.deepEqual(await x.read(), x.survivor);
});

test('receipts for A, manual B and new C remain distinct; the fixed original namespace survives operator edits', async t => {
  const x = await setup(t), conf = await x.config(), old = structuredClone(x.locator), cand = structuredClone(x.sibling);
  const op = await x.plan(conf, old, cand), before = op.snapshot();
  assert.equal(before.next, 'WITHDRAW_OLD'); assert.equal(before.withdrawal, 'NOT_ATTEMPTED');
  assert.deepEqual(x.hosts[0]!.recall(lookup), x.original);
  assert.throws(() => Reflect.apply(op.withdrawOld, null, [x.b]), { code: 'INVALID_INPUT' });
  assert.equal(await op.admitNew(), before); assert.equal(op.approveNew(), before);
  conf.quotation.namespace = 'another-namespace'; Object.assign(old, { sourceRef: x.b }); Object.assign(cand, { exactText: oldText });
  const withdrawn = op.withdrawOld(); assert.equal(withdrawn.withdrawal, 'CONFIRMED'); assert.deepEqual(withdrawn.oldSource, x.locator.sourceRef);
  assert.equal(withdrawn.next, 'REOPEN_AND_ADMIT_NEW'); assert.equal(x.hosts[0]!.snapshot().state, 'RUN_ENDED');
  await assert.rejects(Reflect.apply(op.admitNew, null, [x.hosts[0]]), { code: 'INVALID_INPUT' });
  assert.equal(op.withdrawOld(), withdrawn); assert.equal(op.approveNew(), withdrawn);
  const inProgress = op.admitNew(); await op.admitNew(); const saved = await inProgress;
  assert.equal(x.hosts.length, 2); assert.equal(saved.admission, 'CONFIRMED'); assert.equal(saved.approval, 'NOT_ATTEMPTED');
  assert.equal(saved.publication, null); assert.deepEqual(x.hosts[1]!.recall(lookup), x.survivor);
  assert.notDeepEqual(saved.newSource, saved.oldSource); assert.notDeepEqual(saved.newSource, x.b);
  assert.throws(() => Reflect.apply(op.approveNew, null, [x.pubB]), { code: 'INVALID_INPUT' });
  const done = op.approveNew(); assert.equal(done.approval, 'CONFIRMED'); assert.equal(done.next, 'NONE'); assert.equal(op.approveNew(), done);
  assert.notEqual(done.publication!.id, x.published.receipt.id); assert.notEqual(done.publication!.id, x.pubB.id);
  const recalled = x.hosts[1]!.recall(lookup), publishedC = recalled.find(r => r.id === done.publication!.id)!;
  assert.equal(recalled.length, 2); assert.deepEqual(recalled.find(r => r.id === x.pubB.id), x.survivor[0]);
  assert.equal(publishedC.statement, newText); assert.deepEqual(publishedC.sourceRefs, [done.newSource]); await op.close();
  // Independent cold read by the three exact publication IDs, without a text search or a new run.
  const authority = LocalSqliteAuthority.open(conf.authority); let auditVault: AnchoredVault | undefined;
  try {
    const v = conf.vault; auditVault = AnchoredVault.open({ directory: v.directory, vaultId: v.vaultId, identity: v.identity,
      storageDomain: v.storageDomain, keys: v.keys, authority }, v.maxCalls);
    const store = auditVault.store, scope = store.scope(x.scopeId);
    assert.equal(store.read(scope, { id: x.published.receipt.id, revision: 1 }), null);
    assert.deepEqual(store.read(scope, { id: x.pubB.id, revision: 1 }), x.survivor[0]);
    assert.deepEqual(store.read(scope, { id: done.publication!.id, revision: 1 }), publishedC);
  } finally { try { auditVault?.close(); } finally { authority.close(); } }
  // Only the original namespace can withdraw this exact C. A read match in a different namespace is insufficient.
  const wrong = await x.lab.launch({ ...await x.config(), quotation: conf.quotation });
  const locatorC = { identity: x.sibling.identity, original: x.sibling.original, range: x.sibling.range, sourceRef: done.newSource! };
  assert.equal(wrong.inbox!.previewQuote(x.sibling).status, 'MATCH_AT_THIS_READ');
  assert.throws(() => wrong.inbox!.withdrawQuote(locatorC), { code: 'SOURCE_CHANGED' }); await wrong.close();
  const right = await x.lab.launch(await x.config()); right.inbox!.withdrawQuote(locatorC); await right.close();
  assert.deepEqual(await x.read(), x.survivor);
});

test('bad new origin, bytes, range, identical source, forged B or old sender never withdraw A or B', async t => {
  const x = await setup(t), revoke = t.mock.method(MemoryStore.prototype, 'revoke');
  for (const [candidate, reason] of [
    [{ ...x.c, original: x.a.original }, 'NO_WITNESS:ORIGIN_MISMATCH'], [{ ...x.c, exactText: oldText }, 'NO_WITNESS:BYTES_DIFFER'],
    [{ ...x.c, range: { ...x.c.range, endExclusive: x.c.range.startInclusive } }, 'NO_WITNESS:INVALID_RANGE'], [x.a, 'SAME_INBOX_SOURCE'],
  ] as const) {
    const op = await x.plan(await x.config(), x.locator, candidate); assert.equal(op.snapshot().reason, reason);
    assert.equal(op.withdrawOld().withdrawal, 'NOT_ATTEMPTED'); await op.close();
  }
  for (const [old, reason] of [[{ ...x.locator, sourceRef: x.b }, 'SOURCE_CHANGED'],
    [{ ...x.locator, identity: { ...x.a.identity, source: { ...x.a.identity.source, senderId: 'other' } } }, 'BINDING_MISMATCH']] as const) {
    const op = await x.plan(await x.config(), old); assert.equal(op.snapshot().next, 'WITHDRAW_OLD');
    assert.equal(op.withdrawOld().reason, reason); assert.equal(op.snapshot().withdrawal, 'REFUSED');
    assert.equal((await op.admitNew()).admission, 'NOT_ATTEMPTED'); await op.close();
  }
  assert.equal(revoke.mock.callCount(), 0); assert.deepEqual(await x.read(), x.original);
});

for (const denied of ['revoke', 'admit', 'publishQuote'] as const) test(`correct cannot replace the separate ${denied} permission`, async t => {
  const x = await setup(t), op = await x.plan(await x.config({ [denied]: false, correct: true }));
  op.withdrawOld(); await op.admitNew(); const s = op.approveNew();
  assert.deepEqual([s.withdrawal, s.admission, s.approval], denied === 'revoke' ? ['REFUSED', 'NOT_ATTEMPTED', 'NOT_ATTEMPTED'] :
    denied === 'admit' ? ['CONFIRMED', 'REFUSED', 'NOT_ATTEMPTED'] : ['CONFIRMED', 'CONFIRMED', 'REFUSED']);
  assert.equal(s.next, 'NONE'); assert.equal(s.reason, 'NOT_ALLOWED'); await op.close();
  assert.deepEqual(await x.read(), denied === 'revoke' ? x.original : x.survivor);
});

for (const phase of ['beforeWithdrawal', 'beforeAdmission', 'beforeApproval'] as const) test(`new evidence is rechecked ${phase}`, async t => {
  const x = await setup(t), op = await x.plan(await x.config());
  if (phase === 'beforeWithdrawal') x.hosts[0]!.inbox!.dispose(x.c.identity, { kind: 'REVOKED', operationId: 'retire-new-letter' });
  op.withdrawOld();
  // At the exact native TTL boundary, without a disposition. The original preview was successful.
  if (phase === 'beforeAdmission') t.mock.method(Date, 'now', () => x.other.rec.expiresAt);
  await op.admitNew();
  if (phase === 'beforeApproval') x.hosts[1]!.inbox!.dispose(x.c.identity, { kind: 'REVOKED', operationId: 'retire-before-publish' });
  const s = op.approveNew(); assert.equal(s.reason, 'NO_WITNESS:NOT_READABLE'); assert.equal(s.next, 'NONE');
  assert.deepEqual([s.withdrawal, s.admission, s.approval], phase === 'beforeWithdrawal' ? ['NOT_ATTEMPTED', 'NOT_ATTEMPTED', 'NOT_ATTEMPTED'] :
    phase === 'beforeAdmission' ? ['CONFIRMED', 'NOT_ATTEMPTED', 'NOT_ATTEMPTED'] : ['CONFIRMED', 'CONFIRMED', 'REFUSED']);
  await op.close(); assert.deepEqual(await x.read(), phase === 'beforeWithdrawal' ? x.original : x.survivor);
});

test('an already retired original letter does not prevent exact A withdrawal and separate approval of another letter', async t => {
  const x = await setup(t), op = await x.plan(await x.config());
  x.hosts[0]!.inbox!.dispose(x.a.identity, { kind: 'REVOKED', operationId: 'withdraw-old-letter' });
  assert.equal(x.hosts[0]!.inbox!.previewQuote(x.a).status, 'NO_WITNESS:NOT_READABLE');
  assert.equal(op.withdrawOld().withdrawal, 'CONFIRMED'); await op.admitNew(); const s = op.approveNew();
  assert.equal(s.approval, 'CONFIRMED'); assert.notDeepEqual(s.oldSource, s.newSource); await op.close();
  const got = await x.read(); assert.equal(got.length, 2); assert.deepEqual(got.find(r => r.id === s.publication!.id)!.sourceRefs, [s.newSource]);
});

for (const stage of ['withdrawal', 'admission', 'approval'] as const) for (const committed of [false, true])
  test(`a lost ${stage} response stays UNKNOWN with no repeat (real write = ${committed})`, async t => {
    const x = await setup(t), op = await x.plan(await x.config()); let attempts = 0, returnedWrites = 0;
    const fault = (write: () => unknown): never => { attempts++; if (committed) { write(); returnedWrites++; } throw new Error('SYNTHETIC_RESULT_LOSS'); };
    if (stage === 'withdrawal') { const native = MemoryStore.prototype.revoke;
      t.mock.method(MemoryStore.prototype, 'revoke', function(this: MemoryStore, ...args: Parameters<typeof native>) { return fault(() => native.apply(this, args)); }); }
    if (stage === 'admission') { const native = MemoryStore.prototype.acceptEvent;
      t.mock.method(MemoryStore.prototype, 'acceptEvent', function(this: MemoryStore, ...args: Parameters<typeof native>) { return fault(() => native.apply(this, args)); }); }
    if (stage === 'approval') { const native = MemoryStore.prototype.publish;
      t.mock.method(MemoryStore.prototype, 'publish', function(this: MemoryStore, ...args: Parameters<typeof native>) { return fault(() => native.apply(this, args)); }); }
    op.withdrawOld(); await op.admitNew(); const s = op.approveNew(); assert.equal(s.reason, 'OUTCOME_UNKNOWN'); assert.equal(s.next, 'NONE');
    assert.equal(s[stage], 'UNKNOWN'); assert.equal(s.publication, null);
    assert.deepEqual([s.withdrawal, s.admission, s.approval], stage === 'withdrawal' ? ['UNKNOWN', 'NOT_ATTEMPTED', 'NOT_ATTEMPTED'] :
      stage === 'admission' ? ['CONFIRMED', 'UNKNOWN', 'NOT_ATTEMPTED'] : ['CONFIRMED', 'CONFIRMED', 'UNKNOWN']);
    assert.equal(op.withdrawOld(), s); assert.equal(await op.admitNew(), s); assert.equal(op.approveNew(), s); await op.close();
    const got = await x.read(); assert.deepEqual(got.find(r => r.id === x.pubB.id), x.survivor[0]);
    assert.equal(got.some(r => r.id === x.published.receipt.id), stage === 'withdrawal' && !committed);
    assert.equal(got.some(r => r.statement === newText), stage === 'approval' && committed);
    assert.deepEqual([attempts, returnedWrites], [1, Number(committed)]);
  });

test('native reopen failure after confirmed withdrawal leaves admission untouched even when the port is released', async t => {
  const x = await setup(t), config = await x.config(), op = await x.plan(config);
  op.withdrawOld(); await x.hosts[0]!.close();
  const occupied = createServer();
  await new Promise<void>((resolve, reject) => { occupied.once('error', reject); occupied.listen(config.tls.port, config.tls.host, resolve); });
  try {
    const work = op.admitNew(); assert.equal(op.snapshot().next, 'WAIT_FOR_REOPEN');
    const stopped = await work; assert.equal(stopped.reason, 'REOPEN_FAILED');
    assert.deepEqual([stopped.withdrawal, stopped.admission, stopped.approval], ['CONFIRMED', 'NOT_ATTEMPTED', 'NOT_ATTEMPTED']);
  } finally { await new Promise<void>((resolve, reject) => occupied.close(e => e ? reject(e) : resolve())); }
  assert.equal((await op.admitNew()).reason, 'REOPEN_FAILED'); assert.equal(x.hosts.length, 1);
  await op.close(); assert.deepEqual(await x.read(), x.survivor);
});

test('new-source confirmation is per operation: C may already have an independent publication', async t => {
  const x = await setup(t), earlier = await x.lab.launch(await x.config()), preview = earlier.inbox!.previewQuote(x.c);
  assert.equal(preview.status, 'MATCH_AT_THIS_READ'); const admitted = preview.admit(); assert.equal(admitted.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  const published = admitted.approveQuote(); assert.equal(published.status, 'APPROVED_AFTER_MATCH_AT_READ'); await earlier.close();
  const op = await x.plan(await x.config({ publishQuote: false })); op.withdrawOld(); const s = await op.admitNew();
  assert.deepEqual(s.newSource, admitted.sourceRef); assert.equal(s.approval, 'NOT_ATTEMPTED'); assert.equal(s.publication, null);
  assert.equal(op.approveNew().reason, 'NOT_ALLOWED'); await op.close();
  assert.deepEqual((await x.read()).find(r => r.id === published.receipt.id)!.sourceRefs, [s.newSource]);
});

test('closing during native reopen cancels the pending admission and leaves B unchanged', async t => {
  const x = await setup(t), op = await x.plan(await x.config()); op.withdrawOld();
  const work = op.admitNew(); await op.close(); const stopped = await work;
  assert.equal(stopped.reason, 'OPERATOR_CLOSED'); assert.equal(stopped.admission, 'NOT_ATTEMPTED');
  assert.equal(stopped.withdrawal, 'CONFIRMED'); assert.equal(x.hosts.length, 1); assert.deepEqual(await x.read(), x.survivor);
});

test('closing after the second native open starts also closes its returned host without admitting', async t => {
  const x = await setup(t), op = await x.plan(await x.config()); op.withdrawOld();
  let signal!: () => void, release!: () => void;
  const started = new Promise<void>(r => { signal = r; }), held = new Promise<void>(r => { release = r; });
  const admit = t.mock.method(MemoryStore.prototype, 'acceptEvent'); x.onNextOpen(async () => { signal(); await held; });
  const work = op.admitNew(); await bounded(started, 'second-native-open'); const stopping = op.close(); release();
  await stopping; const s = await work; assert.equal(x.hosts.length, 2); assert.equal(x.hosts[1]!.snapshot().state, 'CLOSED');
  assert.deepEqual([s.withdrawal, s.admission, s.approval, s.reason, admit.mock.callCount()], ['CONFIRMED', 'NOT_ATTEMPTED', 'NOT_ATTEMPTED', 'OPERATOR_CLOSED', 0]);
  assert.deepEqual(await x.read(), x.survivor);
});

test('process exits after durable revoke before an ACK; another process opens for observation without submitting another command', async t => {
  const x = await setup(t), boot = { root: x.lab.root, keys: encodeKeys(x.lab.keys), endpoint: x.lab.model.endpoint, scopeId: x.scopeId };
  const child = fork(new URL('./fixtures/text-instance-inbox-quote-replacement-crash.ts', import.meta.url), [], { stdio: ['ignore', 'ignore', 'ignore', 'ipc'], execArgv: [] });
  const exited = once(child, 'exit'); let replies = 0; child.on('message', () => { replies++; });
  try {
    child.send({ ...boot, port: await freePort(), old: x.locator, candidate: x.c });
    assert.deepEqual(await bounded(exited, 'post-commit-exit'), [73, null]); assert.equal(replies, 0);
  } finally { if (child.exitCode === null && child.signalCode === null) child.kill(); }
  const audit = new OwnedChild('launcher');
  try {
    const ready = await audit.ready; assert.notEqual(ready.pid, process.pid); assert.notEqual(ready.pid, child.pid);
    await audit.call('boot', { ...boot, port: await freePort(), transport: 'native' });
    assert.deepEqual(await audit.call('recall', lookup), x.survivor); assert.equal((await audit.call('status')).rawCalls, 0);
  } finally { await audit.dispose(); }
});
