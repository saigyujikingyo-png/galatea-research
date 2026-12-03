import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { SceneAuthorityService } from '../src/scene-authority.ts';
import type { StaticImagePerceptionResult } from '../src/static-image-perception.ts';
import { launchTextInstance, TextInstanceError } from '../src/text-instance-launcher.ts';
import { completed, deferred, emptySlots, imageReceipt, nativeFixture, scriptedText,
  unknown, until, within, WHO } from './fixtures/image-native-independent.ts';
import type { NativeFixture } from './fixtures/image-native-independent.ts';

// Expectations were frozen by Root/R before production implementation; author tests were not read.
// This suite deliberately needs the frozen production candidate. No skips or fallback implementation.
// Prototype observation is serial and forwards to the real native objects in a retained D: fixture.
const boundedTest = { timeout: 60_000, concurrency: false } as const;
function bodyFree(result: StaticImagePerceptionResult, status: 'NOT_STARTED' | 'UNKNOWN'): void {
  assert.equal(result.status, status);
  assert.deepEqual(Object.keys(result).sort(), ['code', 'status']);
}
function notStarted(result: StaticImagePerceptionResult, code: string): void {
  assert.deepEqual(result, { status: 'NOT_STARTED', code });
}
function counts(f: NativeFixture) {
  return { text: f.text.calls.length, image: f.image.calls.length, reserved: f.vault.reserved };
}
function assertNoClaim(f: NativeFixture, id: string, before: ReturnType<typeof counts>): void {
  assert.equal(f.vault.requestReceipt(id), null);
  assert.deepEqual(counts(f), before);
}
async function completedImage(f: NativeFixture, id: string): Promise<StaticImagePerceptionResult> {
  f.image.answer();
  const old = f.live();
  const result = await within(f.client.imageOnce(f.request(id)), 'IMAGE_' + id);
  assert.equal(result.status, 'COMPLETED');
  assert.deepEqual(f.vault.requestReceipt(id), completed);
  await f.idle();
  assert.equal(f.live().state, old.state);
  assert.deepEqual(f.live().lastCycle, old.lastCycle);
  return result;
}
async function reopen(t: TestContext, f: NativeFixture, raw = scriptedText()) {
  assert(f.config && f.instance);
  const instance = await within(launchTextInstance({ ...f.config, mode: 'open',
    scope: { identity: WHO, scopeId: f.scope.id }, raw: raw.raw,
    choice: { ...f.config.choice, refs: [f.selected.memory, f.unselected.memory] } }), 'REOPEN', 10_000);
  t.after(async () => { await within(instance.close(), 'REOPEN_CLOSE'); raw.releaseAll(); });
  return { instance, raw };
}

test('image is opt-in, explicit PARTICIPATING only, and rejects request-local authority injection', boundedTest, async t => {
  await t.test('disabled is preclaim even with unusable bodies', async child => {
    const f = await nativeFixture(child, { enabled: false });
    assert(f.instance);
    const input = f.request('disabled'), before = counts(f);
    notStarted(await within(f.instance.imageOnce({ ...input, requestJson: 'not-json', catalogJson: 'not-json' }), 'DISABLED'), 'IMAGE_DISABLED');
    assertNoClaim(f, input.requestId, before);
  });
  for (const denied of ['false', 'throw', 'thenable'] as const) await t.test('fixed authorize ' + denied, async child => {
    const f = await nativeFixture(child); assert(f.instance);
    await f.choose('enter', 'ENTER');
    let thenReads = 0;
    f.hooks.authorize = () => {
      if (denied === 'false') return false;
      if (denied === 'throw') throw new Error('SYNTHETIC_AUTHORIZATION_THROW');
      return Object.defineProperty({}, 'then', { get() { thenReads++; throw new Error('NO_ASSIMILATION'); } });
    };
    const request = f.request('denied-image'), before = counts(f);
    notStarted(await within(f.instance.imageOnce(request), 'DENIED_IMAGE'),
      denied === 'throw' ? 'IMAGE_FAILED' : 'IMAGE_USE_DENIED');
    assert.equal(thenReads, 0); assertNoClaim(f, request.requestId, before);
    delete f.hooks.authorize; await completedImage(f, 'fresh-after-denied');
  });
  await t.test('AWAY, mismatched id and injected capability never claim', async child => {
    const f = await nativeFixture(child); assert(f.instance);
    const away = f.request('away'), before = counts(f);
    notStarted(await within(f.instance.imageOnce(away), 'AWAY'), 'NOT_PARTICIPATING');
    assertNoClaim(f, away.requestId, before);
    await f.choose('enter', 'ENTER');
    const mismatch = f.request('outer'), inner = JSON.parse(mismatch.requestJson) as { id: string };
    inner.id = 'different-inner';
    const afterEnter = counts(f);
    notStarted(await within(f.instance.imageOnce({ ...mismatch, requestJson: JSON.stringify(inner) }), 'ID_MISMATCH'), 'INVALID_REQUEST');
    assertNoClaim(f, mismatch.requestId, afterEnter);
    for (const key of ['worker', 'authorize', 'permit', 'resources', 'source'] as const) {
      const input = f.request('injected-' + key);
      const injected = { ...input, [key]: key === 'worker' ? f.image.worker : () => true };
      notStarted(await within(f.instance.imageOnce(injected), 'INJECTION_' + key), 'INVALID_REQUEST');
      assertNoClaim(f, input.requestId, afterEnter);
    }
    await completedImage(f, 'fresh-authorized');
  });
});

test('launcher image uses only exact selected roots from its original Store and leaves mode/lastCycle unchanged', boundedTest, async t => {
  const f = await nativeFixture(t); assert(f.instance);
  await f.choose('enter', 'ENTER');
  const before = f.store.snapshot(), old = f.live();
  f.image.answer();
  const input = f.request('selected-image');
  const bind = SceneAuthorityService.prototype.bind, apply = Reflect.apply;
  const descriptor = Object.getOwnPropertyDescriptor(Reflect, 'apply')!;
  let pending: Promise<StaticImagePerceptionResult>;
  // Production pins bind at module import. Observe that exact native function only during
  // this synchronous imageOnce entry, forwarding every receiver/argument/result unchanged.
  Object.defineProperty(Reflect, 'apply', { ...descriptor,
    value(target: Function, receiver: unknown, args: ArrayLike<unknown>): unknown {
      const result: unknown = apply(target, receiver, args);
      if (target === bind) f.trace.reads.sceneBinds++;
      return result;
    },
  });
  try { pending = f.instance.imageOnce(input); }
  finally { Object.defineProperty(Reflect, 'apply', descriptor); }
  assert.deepEqual(Object.getOwnPropertyDescriptor(Reflect, 'apply'), descriptor);
  const result = await within(pending, 'IMAGE_selected-image');
  assert.equal(result.status, 'COMPLETED');
  assert.deepEqual(f.vault.requestReceipt('selected-image'), completed);
  await f.idle();
  assert.equal(f.live().state, old.state);
  assert.deepEqual(f.live().lastCycle, old.lastCycle);
  if (result.status !== 'COMPLETED') assert.fail('completion required');
  assert.deepEqual(result.observation.declaration.sourceRefs, [f.selected.source]);
  assert.equal(f.image.calls.length, 1);
  assert(f.trace.reads.sceneBinds > 0 && f.trace.reads.scene > 0, 'real SF0 must bind and read');
  assert(f.trace.sceneStores.length > 0);
  assert(f.trace.sceneStores.every(store => store === f.store), 'same names cannot replace the original vault.store');
  assert(f.authorizations.length > 0);
  for (const context of f.authorizations) {
    assert.equal(context.request.id, 'selected-image');
    assert.equal(context.requestDigest, result.requestDigest);
    assert.deepEqual(context.source.roots.map(root => root.ref), [f.selected.source]);
    assert(!context.source.roots.some(root => root.ref.id === f.unselected.source.id));
  }
  assert.deepEqual(f.store.snapshot(), before, 'an observation does not publish into Store');
  assert.equal(f.vault.status.lastAcknowledgedDeliveryId, null);
});

// 1. Actual TextInstance wiring, not a manually shared permit.
test('held image blocks original text/wake and held text blocks image before any claim; fresh IDs succeed after settlement', boundedTest, async t => {
  const f = await nativeFixture(t); assert(f.instance);
  await f.choose('enter', 'ENTER');
  const imageRequest = f.request('image-held'), selection = imageRequest.selection;
  const heldImage = f.image.hold(), imageResult = f.instance.imageOnce(imageRequest);
  await within(heldImage.entered, 'IMAGE_ENTERED');
  assert.equal(f.live().actualPending, true);
  const before = counts(f);
  for (const [method, id] of [['consider', 'text-blocked'], ['wakeOnce', 'wake-blocked']] as const) {
    assert.deepEqual(await within<unknown>(f.instance[method]({ requestId: id, selection }), 'BLOCK_' + method),
      { kind: 'NOT_STARTED', code: 'BUSY' });
    assertNoClaim(f, id, before);
  }
  heldImage.release();
  assert.equal((await within(imageResult, 'IMAGE_SETTLED')).status, 'COMPLETED'); await f.idle();
  await f.choose('text-fresh-after-image', 'SILENT');
  const reverse = f.request('image-blocked');
  const heldText = f.text.hold('SILENT');
  const textResult = f.instance.consider({ requestId: 'text-held', selection: reverse.selection });
  await within(heldText.entered, 'TEXT_ENTERED');
  const secondBefore = counts(f);
  notStarted(await within(f.instance.imageOnce(reverse), 'REVERSE_BUSY'), 'BUSY');
  assertNoClaim(f, reverse.requestId, secondBefore);
  heldText.release(); assert.equal((await within(textResult, 'TEXT_SETTLED')).kind, 'DECIDED'); await f.idle();
  await completedImage(f, 'image-fresh-after-text');
});

// 2. Logical cancellation and physical settlement are independent.
for (const ending of ['pause', 'close', 'generation'] as const)
test('image ' + ending + ' returns bounded UNKNOWN, holds cross-modal ownership through launcher close, and discards late completion', boundedTest, async t => {
  const f = await nativeFixture(t); assert(f.instance && f.config);
  await f.choose('enter', 'ENTER');
  const input = f.request('held-image'), selection = input.selection, held = f.image.hold();
  const pending = f.instance.imageOnce(input); await within(held.entered, 'HELD_IMAGE_ENTERED');
  const closing = ending === 'close' ? f.instance.close() : null;
  if (ending === 'pause') f.instance.pause();
  if (ending === 'generation') f.image.generation.abort();
  const result = await within(pending, 'PROMPT_' + ending); bodyFree(result, 'UNKNOWN');
  assert.equal(f.live().actualPending, true);
  if (ending !== 'close') {
    assert.deepEqual(f.vault.requestReceipt('held-image'), unknown);
    assert.equal(f.vault.reserved, 2); assert.equal(f.vault.status.unknownRequests, 1);
  }
  const textCalls = f.text.calls.length;
  const blocked = await within(f.instance.consider({ requestId: 'blocked-after-' + ending, selection }), 'OTHER_MODALITY');
  assert.equal(blocked.kind, 'NOT_STARTED'); assert.equal(f.text.calls.length, textCalls);
  const report = await within(closing ?? f.instance.close(), 'CLOSE_WITH_RAW_PENDING');
  assert.equal(report.physicalPendingAtClose, true); assert.equal(report.live.actualPending, true);
  const closedReceipt = f.coldRead(['held-image', 'blocked-after-' + ending]);
  assert.equal(closedReceipt.reserved, 2); assert.deepEqual(closedReceipt.receipts['held-image'], unknown);
  assert.equal(closedReceipt.receipts['blocked-after-' + ending], null);
  const otherRaw = scriptedText();
  // An aborted generation fails configuration before holder lookup; it is not RAW_HELD evidence.
  await assert.rejects(within(launchTextInstance({ ...f.config, mode: 'open',
    scope: { identity: WHO, scopeId: f.scope.id }, raw: otherRaw.raw }), 'SAME_IMAGE_REUSE'),
    error => error instanceof TextInstanceError && error.code === (ending === 'generation' ? 'INVALID_CONFIG' : 'RAW_HELD'));
  const lateBefore = f.trace.late.length; assert.equal(lateBefore, 0);
  held.release(); await until(() => !f.live().actualPending, 'LATE_PHYSICAL_SETTLEMENT');
  assert.equal(f.trace.late.length, lateBefore, 'late settlement must not touch the closed original vault');
  const settledReceipt = f.coldRead(['held-image']);
  assert.equal(settledReceipt.reserved, 2); assert.deepEqual(settledReceipt.receipts['held-image'], unknown);
  assert.equal(f.live().state, 'CLOSED');
  // A cancelled image generation stays cancelled; only pause/close have a live generation to reuse.
  if (ending !== 'generation') {
    const next = await reopen(t, f, otherRaw);
    next.raw.answer('ENTER');
    const selected = next.instance.select({ ...emptySlots(), goal: f.selected.memory });
    assert.equal((await within(next.instance.consider({ requestId: 'fresh-after-settlement', selection: selected }), 'FRESH_ENTER')).kind, 'DECIDED');
  }
});

test('synchronous close inside authorize or process is tracked before start and shares the original closing Promise', boundedTest, async t => {
  for (const stage of ['authorize', 'process'] as const) await t.test(stage, async child => {
    const f = await nativeFixture(child); assert(f.instance);
    const instance = f.instance;
    await f.choose('enter', 'ENTER');
    let closing: ReturnType<typeof instance.close> | undefined, reentrant: ReturnType<typeof instance.close> | undefined;
    let closeEntries = 0, abortEntries = 0, firstCloseReturned = false, abortBeforeReturn = false;
    const abortErrors: unknown[] = [];
    const closeInside = () => {
      closeEntries++; closing = instance.close(); firstCloseReturned = true;
    };
    // Keep the separate track-before-start counterexample at the fixed authorization callback.
    if (stage === 'authorize') f.hooks.authorize = () => { closeInside(); return true; };
    else f.image.steps.push(call => {
      call.validateBeforeUse();
      call.signal.addEventListener('abort', () => {
        // Synchronous native abort dispatch: capture facts only, never throw an assertion here.
        abortEntries++; abortBeforeReturn = !firstCloseReturned;
        try { reentrant = instance.close(); } catch (error) { abortErrors.push(error); }
      }, { once: true });
      closeInside();
      return Object.freeze(Promise.resolve(imageReceipt(call)));
    });
    const pending = instance.imageOnce(f.request('sync-close'));
    const result = await within(pending, 'SYNC_CLOSE_RESULT');
    assert.equal(closeEntries, 1); assert(closing);
    if (stage === 'process') {
      assert.equal(abortEntries, 1); assert.equal(abortBeforeReturn, true);
      assert.deepEqual(abortErrors, []);
      assert.strictEqual(reentrant, closing, 'first close must latch its original Promise before synchronous abort dispatch');
    }
    bodyFree(result, stage === 'authorize' ? 'NOT_STARTED' : 'UNKNOWN');
    await within(closing, 'SYNC_CLOSE_COMPLETES');
    await until(() => !instance.snapshot().live.actualPending, 'SYNC_CLOSE_SETTLEMENT');
    assert.equal(f.trace.operations.filter(call => call.method === 'close').length, 1,
      'one original vault close despite reentrant TextInstance.close');
    const disk = f.coldRead(['sync-close']);
    assert.deepEqual(disk.receipts['sync-close'], stage === 'authorize' ? null : unknown);
    assert.equal(disk.reserved, stage === 'authorize' ? 1 : 2);
    assert.deepEqual(f.trace.late, []);
  });
});

// 3. Original ENTER is call 1, image is the last call 2; repeated worker gates do not reserve again.
for (const unknownOutcome of [false, true])
test('total=2 keeps original ENTER plus final image exactly once' + (unknownOutcome ? ' including UNKNOWN' : ''), boundedTest, async t => {
  const f = await nativeFixture(t, { maxCalls: 2 }); assert(f.instance);
  await f.choose('enter', 'ENTER'); assert.equal(f.vault.reserved, 1);
  const input = f.request('last-image'), selection = input.selection;
  f.image.answer(4, unknownOutcome ? 'FAILED' : 'COMPLETED');
  const result = await within(f.instance.imageOnce(input), 'LAST_IMAGE_CALL');
  if (unknownOutcome) bodyFree(result, 'UNKNOWN'); else assert.equal(result.status, 'COMPLETED');
  await f.idle();
  assert.equal(f.live().state, 'PARTICIPATING', 'next requests must reach the exhausted budget with live authority');
  assert.equal(f.trace.writes.filter(write => write.method === 'reserve' && write.requestId === 'last-image').length, 1);
  assert.equal(f.image.calls.length, 1); assert.equal(f.text.calls.length, 1);
  const before = counts(f);
  const nextImage = { ...input, requestId: 'image-after-budget',
    requestJson: JSON.stringify({ ...JSON.parse(input.requestJson) as object, id: 'image-after-budget' }) };
  const denied = await within(f.instance.imageOnce(nextImage), 'EXHAUSTED_IMAGE');
  assert.notEqual(denied.status, 'COMPLETED');
  const textDenied = await within(f.instance.consider({ requestId: 'text-after-budget', selection }), 'EXHAUSTED_TEXT');
  assert.notEqual(textDenied.kind, 'DECIDED'); assert.deepEqual(counts(f), before);
  await f.close();
  const disk = f.coldRead(['enter', 'last-image']);
  assert.equal(disk.reserved, 2); assert.deepEqual(disk.receipts.enter, completed);
  assert.deepEqual(disk.receipts['last-image'], unknownOutcome ? unknown : completed);
});

// 4. Real owner/store/time invalidation at original boundaries, with original committed facts.
test('original owner close, Store revocation and published-ref TTL fence entry/reserve/complete tails', boundedTest, async t => {
  for (const cause of ['owner', 'revoke', 'ttl'] as const) {
    for (const boundary of ['entry', 'reserve', 'completeNoOutput'] as const) await t.test(cause + '-' + boundary, async child => {
      const f = await nativeFixture(child, { entry: 'host', validTo: cause === 'ttl' ? 100_100 : null });
      assert(f.host && f.service);
      await f.choose('enter', 'ENTER');
      const input = f.request('fenced-image');
      let hits = 0;
      const invalidate = () => {
        hits++;
        if (cause === 'owner') f.service!.owner.close();
        else if (cause === 'revoke') f.store.revoke(f.store.scope(f.scope.id), f.selected.source);
        else f.wall.advanceTo(100_100);
      };
      if (boundary === 'entry') invalidate();
      else f.trace.hooks.afterWrite = write => {
        if (write.requestId === input.requestId && write.method === boundary) {
          delete f.trace.hooks.afterWrite; invalidate();
        }
      };
      f.image.answer();
      const result = await within(f.host.imageOnce(input), 'FENCE_' + cause + '_' + boundary);
      assert.equal(hits, 1); bodyFree(result, boundary === 'entry' ? 'NOT_STARTED' : 'UNKNOWN');
      assert.equal(f.image.calls.length, boundary === 'completeNoOutput' ? 1 : 0);
      assert.equal(f.vault.reserved, boundary === 'entry' ? 1 : 2);
      assert.deepEqual(f.vault.requestReceipt(input.requestId),
        boundary === 'entry' ? null : boundary === 'reserve' ? unknown : completed);
      if (boundary === 'reserve') await f.idle();
      assert.equal(f.live().actualPending, false);
      assert.equal(f.vault.status.lastAcknowledgedDeliveryId, null);
    });
  }
});

test('image after-authorization and final native commit callbacks cannot evade the callback-free owner/time tail', boundedTest, async t => {
  for (const stage of ['image-after-callback', 'postcommit-owner', 'postcommit-ttl'] as const) await t.test(stage, async child => {
    const f = await nativeFixture(child, { entry: 'host', validTo: 100_100 }); assert(f.service);
    await f.choose('enter', 'ENTER');
    const input = f.request('tail-image');
    let hits = 0, afterAuthorizations = 0;
    if (stage === 'image-after-callback') f.hooks.authorize = context => {
      if (context.phase === 'after') {
        afterAuthorizations++;
        if (hits === 0) { hits++; f.service!.owner.close(); }
      }
      return true;
    };
    else f.faultAt('completeNoOutput', input.requestId, 'finalized', () => {
      if (stage === 'postcommit-ttl') { hits++; f.wall.advanceTo(100_100); }
      else { hits++; f.service!.owner.close(); }
    });
    f.image.answer();
    const result = await within(f.client.imageOnce(input), 'FINAL_TAIL');
    bodyFree(result, 'UNKNOWN'); assert.equal(hits, 1);
    if (stage === 'image-after-callback') assert(afterAuthorizations > 0);
    assert.equal(f.image.calls.length, 1); assert.equal(f.vault.reserved, 2);
    assert.deepEqual(f.vault.requestReceipt(input.requestId), stage === 'image-after-callback' ? unknown : completed);
  });
});

test('the original Host deadline includes image preflight and is not reset before process', boundedTest, async t => {
  const f = await nativeFixture(t, { entry: 'host', timeoutMs: 1000 });
  await f.choose('enter', 'ENTER');
  const input = f.request('deadline-image'), start = f.hostClock.read();
  let beforeCalls = 0;
  f.hooks.authorize = context => {
    if (context.phase === 'before' && beforeCalls++ === 0) f.hostClock.advanceTo(start + 900);
    return true;
  };
  f.image.steps.push(call => {
    call.validateBeforeUse(); f.hostClock.advanceTo(start + 1001);
    return Object.freeze(Promise.resolve(imageReceipt(call)));
  });
  bodyFree(await within(f.client.imageOnce(input), 'ORIGINAL_DEADLINE'), 'UNKNOWN');
  assert.equal(f.image.calls.length, 1); assert.equal(f.vault.reserved, 2);
  assert.deepEqual(f.vault.requestReceipt(input.requestId), unknown);
});

// 5. Every earlier modality/state reaches the original ledger before body/PWS/Scene/worker work.
test('text, wake and image IDs in pending/UNKNOWN/completed_no_output refuse altered image bodies before interpretation', boundedTest, async t => {
  for (const origin of ['text', 'wake', 'image'] as const) {
    for (const priorState of ['pending', 'unknown', 'completed_no_output'] as const) await t.test(origin + '-' + priorState, async child => {
      const f = await nativeFixture(child); assert(f.instance);
      if (origin === 'image') await f.choose('enter', 'ENTER');
      const id = 'prior-' + origin, imageInput = f.request(id), selection = imageInput.selection;
      const run = (): Promise<unknown> => origin === 'image' ? f.instance!.imageOnce(imageInput)
        : origin === 'wake' ? f.instance!.wakeOnce({ requestId: id, selection }) : f.instance!.consider({ requestId: id, selection });
      if (priorState === 'pending') {
        // The actual original claim commits, then the caller loses its return. No substitute ledger or native gate.
        let hit = 0;
        f.trace.hooks.afterWrite = write => {
          if (write.method === 'claim' && write.requestId === id) {
            delete f.trace.hooks.afterWrite; hit++; throw new Error('SYNTHETIC_LOST_CLAIM_RETURN');
          }
        };
        const result = await within(run(), 'CLAIM_RETURN_LOST') as { kind?: string; status?: string };
        assert.equal(result.status ?? result.kind, 'UNKNOWN'); assert.equal(hit, 1);
        assert.equal(f.trace.operations.filter(call => call.method === 'terminal' && call.requestId === id).length, 0);
        assert.equal(f.vault.requestReceipt(id)?.state, 'pending');
      } else if (priorState === 'unknown') {
        const held = origin === 'image' ? f.image.hold() : f.text.hold('ENTER');
        const result = run(); await within<unknown>(held.entered, 'PRIOR_ENTERED');
        f.instance.pause(); await within(result, 'PRIOR_UNKNOWN');
        held.release(); await f.idle(); f.instance.resume();
        assert.deepEqual(f.vault.requestReceipt(id), unknown);
      } else {
        if (origin === 'image') f.image.answer(); else f.text.answer('ENTER');
        await within(run(), 'PRIOR_COMPLETED'); await f.idle();
        assert.deepEqual(f.vault.requestReceipt(id), completed);
      }
      if (f.live().state === 'AWAY') await f.choose('fresh-enter-for-dedup', 'ENTER');
      const next = f.request(id), prior = f.vault.requestReceipt(id), head = f.vault.head, before = counts(f);
      const beforeReads = { ...f.trace.reads }, beforeAuth = f.authorizations.length;
      // All fields retain the exact outer shape. Corrupt body strings/PNG detect interpretation before old-ID lookup.
      const corrupt = { ...next, requestJson: 'unparseable old-id body', bytes: new Uint8Array(),
        catalogJson: 'unparseable old-id catalog', packetJson: 'unparseable old-id scene' };
      notStarted(await within(f.instance.imageOnce(corrupt), 'OLD_ID_CORRUPT_BODY'), 'INTERACTION_TERMINATED');
      const changed = next.bytes.slice(); changed[changed.length - 1] = changed[changed.length - 1]! ^ 1;
      const declaration = JSON.parse(next.requestJson) as { question: string; media: { sha256: string } };
      declaration.question = 'A different synthetic question';
      declaration.media.sha256 = createHash('sha256').update(changed).digest('hex');
      notStarted(await within(f.instance.imageOnce({ ...next, requestJson: JSON.stringify(declaration), bytes: changed }), 'OLD_ID_CHANGED_IMAGE'),
        'INTERACTION_TERMINATED');
      assert.deepEqual(f.trace.reads, beforeReads); assert.equal(f.authorizations.length, beforeAuth);
      assert.deepEqual(f.vault.requestReceipt(id), prior); assert.deepEqual(f.vault.head, head); assert.deepEqual(counts(f), before);
      await completedImage(f, 'fresh-image-positive');
    });
  }
});

test('text and wake each retain the b650 fingerprint bytes, and image has a separate domain', boundedTest, async t => {
  const f = await nativeFixture(t, { entry: 'host', captureNativeBinding: true });
  const actualBinding = f.nativeBinding; assert(actualBinding);
  // Independent oracle from b650ba1699e9c2071df64f07c44c98464e25db64:
  // published-memory-live-choice-host.ts:270-279 and published-memory-live-choice-codec.ts:22-38.
  // Only the unpredictable epochs come from the original native bind return. All semantics and
  // property order below are frozen old rules, not current candidate fingerprint/codec output.
  const run = { id: f.scope.id, generation: f.scope.generation, consentRevision: f.scope.consentRevision,
    runtimeEpoch: f.scope.runtimeEpoch, artifactId: null };
  const binding = { run, routeLease: 'synthetic-image-route', serverEpoch: actualBinding.serverEpoch,
    roomEpoch: actualBinding.roomEpoch, senderId: 'synthetic-sender', channelId: 'synthetic-channel' };
  assert.deepEqual(actualBinding, binding);
  const identity = { tenantId: WHO.tenantId, subjectId: WHO.subjectId, personaId: WHO.personaId, relationshipId: WHO.relationshipId };
  const route = { lease: 'synthetic-image-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
    decide: true, takeInput: true, express: true };
  const selectedRef = { id: f.selected.memory.id, revision: f.selected.memory.revision };
  const contextGrant = { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',
    refs: [selectedRef, { id: f.unselected.memory.id, revision: f.unselected.memory.revision }],
    read: true, choiceUse: true, disclosure: 'NONE' };
  const selected = { ref: selectedRef, kind: 'claim', basis: 'observation',
    statement: 'SYNTHETIC_PUBLISHED_selected', validFrom: null, validTo: null };
  const publishedMemory = JSON.stringify({ version: 1, purpose: 'published-working-memory-for-live-choice', selectedBy: 'host',
    slots: { goal: selected, adoptedConclusion: null, openQuestion: null, nextStep: selected } });
  const purpose = 'anchored-published-memory-live-delivery';
  const bytes = JSON.stringify({ version: 1, purpose, run, identity, route, binding, mode: 'AWAY',
    contextGrant, publishedMemory, limits: { total: f.maxCalls, hourly: f.maxCalls, daily: f.maxCalls }, timeoutMs: f.timeoutMs });
  const expected = purpose + '-v1:' + createHash('sha256').update(bytes, 'utf8').digest('hex');
  await f.choose('text-rest', 'REST'); await f.choose('wake-rest', 'REST', true);
  const claim = (id: string) => {
    const value = f.trace.writes.find(write => write.method === 'claim' && write.requestId === id)?.fingerprint;
    assert(value); return value;
  };
  assert.equal(claim('text-rest'), expected, 'text must match independently serialized b650 bytes');
  assert.equal(claim('wake-rest'), expected, 'wake must separately match independently serialized b650 bytes');
  await f.choose('enter', 'ENTER'); await completedImage(f, 'image-domain');
  assert.notEqual(claim('image-domain').split(':')[0], expected.split(':')[0], 'different content alone is not domain separation');
});

// 6. Exact native fault and witness delta; do not repeat standalone image35.
test('reserve-finalized fault is UNKNOWN with process=0 and durable spend confirmed by original authority/cold reopen', boundedTest, async t => {
  const f = await nativeFixture(t, { entry: 'host', maxCalls: 2 });
  await f.choose('enter', 'ENTER');
  const input = f.request('reserve-fault');
  const fault = f.faultAt('reserve', input.requestId, 'finalized', () => { throw new Error('SYNTHETIC_RESERVE_FINALIZED'); });
  f.image.answer();
  bodyFree(await within(f.client.imageOnce(input), 'RESERVE_FAULT'), 'UNKNOWN');
  assert.equal(fault.hits, 1); assert.equal(f.image.calls.length, 0);
  await f.idle();
  assert.equal(f.live().actualPending, false, 'beforeProcess did not call process, so no unobservable raw witness exists');
  // A poisoned hot vault may not expose even its getters; RAM callsConsumed is not durable spend evidence.
  assert.throws(() => f.vault.reserved, /ANCHOR_UNAVAILABLE/);
  await f.close();
  const disk = f.coldRead(['enter', input.requestId]);
  assert.equal(disk.anchorStatus, 'ACTIVE'); assert.equal(disk.reserved, 2);
  assert.deepEqual(disk.receipts.enter, completed); assert.deepEqual(disk.receipts[input.requestId], unknown);
});

test('claim-finalized throw remains UNKNOWN without an extra terminal write or reservation', boundedTest, async t => {
  const f = await nativeFixture(t, { entry: 'host' });
  await f.choose('enter', 'ENTER');
  const input = f.request('claim-fault');
  const fault = f.faultAt('claim', input.requestId, 'finalized', () => { throw new Error('SYNTHETIC_CLAIM_FINALIZED'); });
  bodyFree(await within(f.client.imageOnce(input), 'CLAIM_FAULT'), 'UNKNOWN');
  assert.equal(fault.hits, 1); assert.equal(f.image.calls.length, 0);
  assert.equal(f.trace.operations.filter(call => call.method === 'terminal' && call.requestId === input.requestId).length, 0);
  assert.equal(f.trace.writes.filter(write => write.requestId === input.requestId && write.method !== 'claim').length, 0);
  await f.close();
  const disk = f.coldRead([input.requestId]);
  assert.equal(disk.reserved, 1);
  assert.deepEqual(disk.receipts[input.requestId], { state: 'unknown', reserved: false, deliveryId: null });
});

test('beforeProcess refusal releases original calls, while already entered process failures remain claimed UNKNOWN', boundedTest, async t => {
  await t.test('pause after original reserve returns: process=0, raw released, fresh native positive', async child => {
    const f = await nativeFixture(child); assert(f.instance);
    await f.choose('enter', 'ENTER');
    const input = f.request('before-process');
    let hits = 0;
    f.trace.hooks.afterWrite = write => {
      if (write.method === 'reserve' && write.requestId === input.requestId) {
        delete f.trace.hooks.afterWrite; hits++; f.instance!.pause();
      }
    };
    bodyFree(await within(f.instance.imageOnce(input), 'BEFORE_PROCESS_REFUSAL'), 'UNKNOWN');
    assert.equal(hits, 1); assert.equal(f.image.calls.length, 0);
    await f.idle(); assert.equal(f.live().actualPending, false);
    assert.deepEqual(f.vault.requestReceipt(input.requestId), unknown); assert.equal(f.vault.reserved, 2);
    f.instance.resume(); await f.choose('fresh-enter', 'ENTER'); await completedImage(f, 'fresh-after-refusal');
  });
  await t.test('real worker FAILED is UNKNOWN after claim, with an actual native settlement', async child => {
    const f = await nativeFixture(child);
    await f.choose('enter', 'ENTER'); f.image.answer(1, 'FAILED');
    bodyFree(await within(f.client.imageOnce(f.request('worker-failed')), 'WORKER_FAILED'), 'UNKNOWN');
    await f.idle(); assert.deepEqual(f.vault.requestReceipt('worker-failed'), unknown);
    assert.equal(f.vault.reserved, 2); await completedImage(f, 'fresh-after-failed');
  });
});

for (const behavior of ['throw', 'thenable'] as const)
test('new owner preserves RAW_HELD for process ' + behavior + ' without a native witness', boundedTest, async t => {
  const f = await nativeFixture(t); assert(f.instance && f.config);
  await f.choose('enter', 'ENTER');
  let thenReads = 0, processEntries = 0;
  const entered = deferred<typeof behavior>();
  f.image.steps.push(call => {
    call.validateBeforeUse(); processEntries++; entered.resolve(behavior);
    if (behavior === 'throw') throw new Error('SYNTHETIC_PROCESS_THROW');
    return Object.defineProperty({}, 'then', { get() { thenReads++; throw new Error('THENABLE_MUST_NOT_BE_ASSIMILATED'); } }) as Promise<string>;
  });
  const pending = f.instance.imageOnce(f.request('no-witness'));
  assert.equal(await within(entered.promise, 'NO_WITNESS_PROCESS_ENTERED'), behavior);
  assert.equal(processEntries, 1); assert.equal(f.image.calls.length, 1);
  // Confirm original process entry, then explicitly cancel. The 30s operation timeout is unchanged;
  // this independent 2.5s watchdog must not stand in for cancellation of an unobservable raw operation.
  f.instance.pause();
  bodyFree(await within(pending, 'NO_WITNESS_CANCELLED'), 'UNKNOWN');
  assert.equal(f.live().state, 'PAUSED');
  assert.equal(f.image.calls.length, 1); assert.equal(thenReads, 0);
  assert.equal(f.live().actualPending, true); assert.deepEqual(f.vault.requestReceipt('no-witness'), unknown);
  assert.equal(f.vault.reserved, 2);
  await f.close(); assert.equal(f.live().actualPending, true);
  await assert.rejects(within(launchTextInstance({ ...f.config, mode: 'open',
    scope: { identity: WHO, scopeId: f.scope.id }, raw: scriptedText().raw }), 'NO_WITNESS_REUSE'),
    error => error instanceof TextInstanceError && error.code === 'RAW_HELD');
  assert.deepEqual(f.coldRead(['no-witness']).receipts['no-witness'], unknown);
  t.diagnostic('INTENTIONALLY_HELD: no native settlement witness; no reset, retry or synthetic release.');
});
