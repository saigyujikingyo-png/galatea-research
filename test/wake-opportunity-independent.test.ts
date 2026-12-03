import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { emptySlots, tick, until, withWakeFixture } from './fixtures/wake-opportunity-independent.ts';

const completed = { state: 'completed_no_output', reserved: true, deliveryId: null };
const unknown = { state: 'unknown', reserved: true, deliveryId: null };

test('wake fixture has native idle authority and records no automatic work', async context => {
  await withWakeFixture(context, async fixture => {
    const host = fixture.mount();
    host.select(emptySlots());
    host.resume();
    await tick();
    assert.equal(host.snapshot().state, 'AWAY');
    assert.equal(host.snapshot().logicalPending, false);
    assert.equal(host.snapshot().actualPending, false);
    assert.equal(fixture.native.rawCalls.length, 0);
    assert.equal(fixture.native.vault.reserved, 0);
    assert.deepEqual(fixture.native.stats, { dispatches: 0, offers: 0, takes: 0 });
  });
});

for (const choice of ['REST', 'ENTER'] as const) {
  test(`one explicit wake ${choice} has no external input or automatic continuation`, async context => {
    await withWakeFixture(context, async fixture => {
      const host = fixture.mount(), request = fixture.request(host, 'single-' + choice);
      fixture.plan(choice);
      assert.deepEqual(await host.wakeOnce(request), { kind: 'DECIDED', cycleId: request.requestId, choice, delivery: null });
      await fixture.idle();
      await tick();
      const content = fixture.native.rawCalls[0]!.messages[1]!.content;
      assert.ok(typeof content === 'string');
      const prompt = JSON.parse(content);
      assert.equal(prompt.mode, 'AWAY');
      assert.equal(prompt.input, null);
      assert.equal(host.snapshot().lastCycle?.inputTaken, false);
      assert.equal(host.snapshot().state, choice === 'ENTER' ? 'PARTICIPATING' : 'AWAY');
      assert.deepEqual(fixture.native.stats, { dispatches: 1, offers: 0, takes: 0 });
      assert.equal(fixture.native.rawCalls.length, 1);
      assert.equal(fixture.native.vault.reserved, 1);
      assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), completed);
      if (choice === 'ENTER') {
        const next = fixture.request(host, 'not-a-second-wake');
        assert.deepEqual(await host.wakeOnce(next), { kind: 'NOT_STARTED', code: 'NOT_AWAY' });
        assert.equal(fixture.native.vault.requestReceipt(next.requestId), null);
        assert.deepEqual(fixture.native.stats, { dispatches: 1, offers: 0, takes: 0 });
        assert.equal(fixture.native.rawCalls.length, 1);
      }
    });
  });
}

test('wake request rejects input and authority extensions without evaluating their accessors', async context => {
  await withWakeFixture(context, async fixture => {
    const host = fixture.mount(), request = fixture.request(host, 'closed-wake');
    let reads = 0;
    for (const field of ['input', 'inbox', 'recall', 'receiptContext', 'clock', 'budget', 'permit', 'permission']) {
      const extended = Object.defineProperty({ ...request }, field, { enumerable: true, get() { reads++; throw Error('UNREAD_EXTENSION'); } });
      assert.deepEqual(await host.wakeOnce(extended), { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
    }
    const proxied = new Proxy(request, { ownKeys() { reads++; throw Error('UNREAD_PROXY'); } });
    assert.deepEqual(await host.wakeOnce(proxied), { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
    assert.equal(reads, 0);
    assert.equal(fixture.native.rawCalls.length, 0);
    assert.equal(fixture.native.vault.requestReceipt(request.requestId), null);
    assert.equal(fixture.native.vault.reserved, 0);
  });
});

test('consumed wake IDs refuse before reading a stale selected body or calling raw again', async context => {
  await withWakeFixture(context, async fixture => {
    const host = fixture.mount(), request = fixture.request(host, 'consumed-wake');
    fixture.plan('REST');
    assert.equal((await host.wakeOnce(request)).kind, 'DECIDED');
    await fixture.idle();
    const current = { ...request, selection: host.select(emptySlots()) };
    let wallReads = 0;
    fixture.native.hooks.wall = () => { wallReads++; throw Error('DUPLICATE_MUST_NOT_READ_PWS'); };
    try {
      assert.deepEqual(await host.wakeOnce(request), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
      assert.deepEqual(await host.wakeOnce(current), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
    } finally { delete fixture.native.hooks.wall; }
    assert.equal(wallReads, 0);
    assert.equal(fixture.native.rawCalls.length, 1);
    assert.equal(fixture.native.vault.reserved, 1);
    assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), completed);
  });
});

test('new wake cannot use a replaced selection, missing decision grant, or paused/closed host', async context => {
  await withWakeFixture(context, async fixture => {
    const host = fixture.mount(), stale = fixture.request(host, 'stale');
    fixture.request(host, 'replacement');
    assert.deepEqual(await host.wakeOnce(stale), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
    host.pause();
    assert.deepEqual(await host.wakeOnce(stale), { kind: 'NOT_STARTED', code: 'PAUSED' });
    host.close();
    assert.deepEqual(await host.wakeOnce(stale), { kind: 'NOT_STARTED', code: 'CLOSED' });
    const denied = fixture.mount({ decide: false });
    assert.deepEqual(await denied.wakeOnce(fixture.request(denied, 'no-decision-grant')),
      { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
    assert.equal(fixture.native.rawCalls.length, 0);
    assert.equal(fixture.native.vault.reserved, 0);
  });
});

for (const cancel of ['pause', 'close'] as const) {
  test(`${cancel} leaves wake UNKNOWN and holds its native worker until late ENTER settles`, async context => {
    await withWakeFixture(context, async fixture => {
      fixture.retain('EXPECTED_UNKNOWN_AND_PHYSICAL_HOLD');
      const host = fixture.mount(), sibling = fixture.mount();
      const request = fixture.request(host, 'held-' + cancel), next = fixture.request(sibling, 'next-' + cancel);
      const held = fixture.plan('ENTER', { hold: true });
      const pending = host.wakeOnce(request);
      await until(() => fixture.native.stats.dispatches === 1);
      host[cancel]();
      const result = await pending;
      assert.equal(result.kind, 'UNKNOWN');
      if (result.kind === 'UNKNOWN') assert.equal(result.code, cancel === 'pause' ? 'PAUSED' : 'CLOSED');
      assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), unknown);
      assert.equal(host.snapshot().actualPending, true);
      assert.deepEqual(await host.wakeOnce(request), { kind: 'NOT_STARTED', code: cancel === 'pause' ? 'PAUSED' : 'CLOSED' });
      assert.equal(sibling.snapshot().actualPending, true);
      assert.deepEqual(await sibling.wakeOnce(next), { kind: 'NOT_STARTED', code: 'BUSY' });
      assert.equal(fixture.native.vault.requestReceipt(next.requestId), null);
      assert.equal(fixture.native.vault.reserved, 1);
      held.release();
      await fixture.idle();
      assert.notEqual(host.snapshot().state, 'PARTICIPATING');
      assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), unknown);
      assert.equal(fixture.native.stats.offers, 0);
      assert.equal(fixture.native.stats.takes, 0);
      assert.equal(fixture.native.rawCalls.length, 1);
      assert.equal(fixture.native.vault.reserved, 1);
      fixture.plan('REST');
      assert.equal((await sibling.wakeOnce(next)).kind, 'DECIDED');
      await fixture.idle();
      assert.equal(fixture.native.rawCalls.length, 2);
      assert.equal(fixture.native.vault.reserved, 2);
    });
  });
}

test('revocation rejects a released late wake ENTER by currentness, not by waiting for timeout', async context => {
  await withWakeFixture(context, async fixture => {
    fixture.retain('EXPECTED_UNKNOWN_AFTER_REVOCATION');
    const source = fixture.native.seed('wake-revoked-source').source;
    const host = fixture.mount(), request = fixture.request(host, 'revoked-wake');
    const held = fixture.plan('ENTER', { hold: true });
    const pending = host.wakeOnce(request);
    await until(() => fixture.native.stats.dispatches === 1);
    fixture.native.store.revoke(fixture.native.store.scope(fixture.native.scope.id), source);
    held.release();
    assert.deepEqual(await pending, { kind: 'UNKNOWN', cycleId: request.requestId, code: 'CLOSED' });
    await fixture.idle();
    assert.equal(host.snapshot().state, 'CLOSED');
    assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), unknown);
    assert.equal(fixture.native.vault.reserved, 1);
    assert.equal(fixture.native.rawCalls.length, 1);
    assert.deepEqual(fixture.native.stats, { dispatches: 1, offers: 0, takes: 0 });
  });
});

test('pause then resume before the wake final gate cannot turn the old cycle into a send', async context => {
  await withWakeFixture(context, async fixture => {
    fixture.retain('EXPECTED_UNKNOWN_BEFORE_SEND');
    const host = fixture.mount(), request = fixture.request(host, 'fenced-at-gate');
    fixture.plan('ENTER', { beforeGate() { host.pause(); host.resume(); } });
    const result = await host.wakeOnce(request);
    assert.equal(result.kind, 'UNKNOWN');
    await fixture.idle();
    assert.deepEqual(fixture.gates, [false]);
    assert.equal(host.snapshot().state, 'AWAY');
    assert.equal(fixture.native.vault.reserved, 0);
    assert.equal(fixture.native.stats.dispatches, 0);
    assert.equal(fixture.native.stats.takes, 0);
    assert.equal(fixture.native.stats.offers, 0);
  });
});

test('wake cancellation during native reservation denies dispatch without refunding committed spend', async context => {
  await withWakeFixture(context, async fixture => {
    fixture.retain('EXPECTED_UNKNOWN_WITH_COMMITTED_RESERVATION');
    const host = fixture.mount(), request = fixture.request(host, 'consuming-gate-wake');
    let interrupted = false;
    fixture.plan('ENTER', { beforeGate() {
      fixture.native.hooks.fault = point => {
        if (point !== 'stage-written') return;
        delete fixture.native.hooks.fault;
        interrupted = true;
        host.pause(); host.resume();
      };
    } });
    const result = await host.wakeOnce(request);
    await fixture.idle();
    assert.equal(interrupted, true);
    assert.equal(result.kind, 'UNKNOWN');
    assert.deepEqual(fixture.gates, [false]);
    assert.equal(fixture.native.vault.reserved, 1);
    assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), unknown);
    assert.equal(fixture.native.stats.dispatches, 0);
    assert.equal(fixture.native.stats.takes, 0);
    assert.equal(fixture.native.stats.offers, 0);
    assert.equal(host.snapshot().state, 'AWAY');
  });
});

test('new cold process stays AWAY and preserves wake spend/UNKNOWN without auto-start or restored selection', async context => {
  await withWakeFixture(context, async fixture => {
    fixture.retain('COLD_UNKNOWN_EVIDENCE');
    const host = fixture.mount();
    fixture.plan('REST');
    assert.equal((await host.wakeOnce(fixture.request(host, 'cold-rest'))).kind, 'DECIDED');
    await fixture.idle();
    fixture.plan('ENTER', { hold: true });
    const pending = host.wakeOnce(fixture.request(host, 'cold-unknown'));
    await until(() => fixture.native.stats.dispatches === 2);
    host.pause();
    assert.equal((await pending).kind, 'UNKNOWN');
    await fixture.close();
    const keys = fixture.native.config.keys;
    const input = { root: fixture.native.root, scopeId: fixture.native.scope.id,
      keys: { version: 2, keyEpoch: keys.keyEpoch, storageDEK: Buffer.from(keys.storageDEK).toString('base64'),
        ingressKey: Buffer.from(keys.ingressKey).toString('base64') } };
    const child = spawnSync(process.execPath, [fileURLToPath(new URL('./fixtures/wake-opportunity-independent.ts', import.meta.url)),
      '--wake-cold-observe'], { input: JSON.stringify(input), encoding: 'utf8', windowsHide: true,
      timeout: 15_000, maxBuffer: 65_536, env: process.env });
    writeFileSync(join(fixture.native.root, 'cold-child.stdout.log'), child.stdout ?? '', { flag: 'wx' });
    writeFileSync(join(fixture.native.root, 'cold-child.stderr.log'), child.stderr ?? '', { flag: 'wx' });
    assert.equal(child.error, undefined);
    assert.equal(child.signal, null);
    assert.equal(child.status, 0);
    const observed = JSON.parse(child.stdout);
    assert.equal(observed.state, 'AWAY');
    assert.equal(observed.logicalPending, false);
    assert.equal(observed.actualPending, false);
    assert.equal(observed.rawCalls, 0);
    assert.equal(observed.takes, 0);
    assert.equal(observed.offers, 0);
    assert.equal(observed.networkAttempts, 0);
    assert.equal(observed.consumed, 2);
    assert.deepEqual(observed.rest, completed);
    assert.deepEqual(observed.unknown, unknown);
    assert.equal(observed.testRoot, process.env.GALATEA_TEST_ROOT);
  });
});
