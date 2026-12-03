import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import {
  createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveChoiceHost,
} from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { isCurrentNativeBudgetView, readNativeBudgetView } from '../src/native-budget-view.ts';
import { MemoryStore } from '../src/store.ts';

// Root identified this missing native-owner/anchored-host coverage before these tests.
// Frozen expectation: the original service episode can end inside the original budget
// clock while its real MemoryStore run remains valid. Neither read nor current validation
// may accept the retired episode. No synthetic allowed(false) or native-version mutation.
function anchoredOwnerFixture(context: TestContext, stage: 'read' | 'current') {
  const configuredRoot = process.env.GALATEA_TEST_ROOT;
  if (configuredRoot !== undefined) assert(isAbsolute(configuredRoot));
  const leaf = 'native-budget-owner-anchored-' + stage;
  const root = configuredRoot === undefined
    ? mkdtempSync(join(tmpdir(), leaf + '-')) : join(configuredRoot, leaf);
  assert(!root.toLowerCase().includes('onedrive'), 'synthetic runtime data must stay outside OneDrive');
  if (configuredRoot !== undefined) mkdirSync(root, { mode: 0o700 });
  context.diagnostic('Synthetic fixture retained: ' + root);

  const hooks: { budgetClock?: () => void } = {};
  const counts = { rawCalls: 0, budgetReads: 0, ownerCalls: 0 };
  const closeOwned: Array<() => void> = [];
  context.after(() => {
    delete hooks.budgetClock;
    const errors: unknown[] = [];
    for (const close of closeOwned.reverse()) {
      try { close(); } catch (error) { errors.push(error); }
    }
    // Retain all fixture directories. The run owner cleans only successful registered
    // paths after this process has exited; failed/UNKNOWN evidence is never removed here.
    if (errors.length !== 0) throw new AggregateError(errors, 'SYNTHETIC_NATIVE_HANDLE_CLOSE_FAILED');
  });

  const authority = LocalSqliteAuthority.create({
    directory: join(root, 'authority'), authorityId: 'synthetic-budget-owner-authority',
    custodyDomain: 'synthetic-budget-owner-custody',
  });
  closeOwned.push(() => authority.close());
  const vault = AnchoredVault.create({
    directory: join(root, 'vault'), vaultId: 'synthetic-budget-owner-vault',
    identity: 'synthetic-budget-owner-instance', storageDomain: 'synthetic-budget-owner-payload',
    authority, keys: generateKeySet(),
  }, 5, { clock: { wall: () => 100_000, monotonic: () => 1000 } });
  closeOwned.push(() => vault.close());
  const store = vault.store;
  assert.equal(Object.getPrototypeOf(store), MemoryStore.prototype);
  const identity = {
    tenantId: 'synthetic-budget-owner', subjectId: 'synthetic-subject',
    personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship',
  };
  const scope = store.ensureScope(identity), run = store.beginRun(scope);
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => 1000,
    readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n',
  });
  closeOwned.push(() => memory.close());
  const service = createChatHttpService({
    publicOrigin: 'https://synthetic-budget-owner.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
    channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: () => 100_000, monotonic: () => 1000 },
  });
  closeOwned.push(() => service.owner.close());
  const worker = createAnchoredLiveChoiceWorker({
    vault, memory, limits: { total: 5, hourly: 5, daily: 5 },
    raw: Object.freeze({
      generate(): Promise<string> {
        counts.rawCalls++;
        throw new Error('RAW_EXECUTION_FORBIDDEN_IN_NATIVE_OBSERVATION');
      },
    }),
    clock: () => { counts.budgetReads++; hooks.budgetClock?.(); return 1000; },
  });
  const host = createAnchoredPublishedMemoryLiveChoiceHost({
    worker, run, identity, service,
    route: {
      lease: 'synthetic-budget-owner-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
      decide: true, takeInput: false, express: false,
    },
    contextGrant: {
      purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true,
    },
    timeoutMs: 1000, clock: () => 1000,
  });
  closeOwned.push(() => host.close());
  return { hooks, counts, vault, store, run, service, host };
}

for (const scenario of [
  { stage: 'read', ownerMethod: 'revokeSessions' },
  { stage: 'current', ownerMethod: 'close' },
] as const) {
  test('anchored native budget ' + scenario.stage + ' refuses original owner ' + scenario.ownerMethod + ' inside its clock',
    context => {
      const fixture = anchoredOwnerFixture(context, scenario.stage);
      const source = fixture.host.openBudgetView(), initial = readNativeBudgetView(source);
      assert.equal(initial.kind, 'OBSERVED');
      assert(initial.kind === 'OBSERVED');
      assert.equal(isCurrentNativeBudgetView(source, initial.observation), true);
      assert.deepEqual(initial.observation.calls.total, { limit: 5, used: 0, remaining: 5 });
      assert.deepEqual(initial.observation.physical, { calls: false, transport: false, neural: false });
      assert.equal(initial.observation.version, 1);
      assert.equal(initial.observation.asOfBudgetClockMs, 1000);
      fixture.store.validateRun(fixture.run);
      const scopeBefore = fixture.store.scope(fixture.run.id), headBefore = fixture.vault.head;
      const observationBefore = JSON.stringify(initial.observation), budgetReadsBefore = fixture.counts.budgetReads;
      assert.equal(fixture.vault.reserved, 0);

      fixture.hooks.budgetClock = () => {
        delete fixture.hooks.budgetClock;
        fixture.counts.ownerCalls++;
        fixture.service.owner[scenario.ownerMethod]();
      };
      if (scenario.stage === 'read') {
        const result = readNativeBudgetView(source);
        assert.equal(result.kind, 'UNAVAILABLE');
        assert.deepEqual(Object.keys(result).sort(), ['kind', 'reason'], 'no fallback balance after native owner revocation');
      } else assert.equal(isCurrentNativeBudgetView(source, initial.observation), false);

      assert.equal(fixture.counts.ownerCalls, 1);
      assert(fixture.counts.budgetReads > budgetReadsBefore, 'revocation must occur inside the original RequestBudget clock');
      assert.equal(fixture.counts.rawCalls, 0);
      assert.equal(fixture.vault.reserved, 0);
      assert.deepEqual(fixture.vault.head, headBefore);
      fixture.store.validateRun(fixture.run);
      assert.deepEqual(fixture.store.scope(fixture.run.id), scopeBefore);
      assert.equal(JSON.stringify(initial.observation), observationBefore);
      const state = fixture.host.snapshot();
      assert.equal(state.callsConsumed, 0);
      assert.equal(state.logicalPending, false);
      assert.equal(state.actualPending, false);
    });
}
