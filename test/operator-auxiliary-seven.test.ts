import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { channel } from 'node:diagnostics_channel';
import { mkdirSync } from 'node:fs';
import type { ClientRequest } from 'node:http';
import type { Socket } from 'node:net';
import { join } from 'node:path';
import { test } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { SEVEN_INSTRUCTION } from '../src/cognitive-seven-choice.ts';
import type { SevenObservationIntent } from '../src/native-seven-observation-types.ts';
import { readNativeConsiderObservation, readNativeSevenOpportunityObservation } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { createTextInstanceOperatorWithDiagnostics, TEXT_INSTANCE_MODEL_BASELINE } from '../src/text-instance-operator.ts';
import type { TextInstanceOperatorConfig } from '../src/text-instance-operator.ts';
import { runAuxiliarySevenOnce } from '../research/synthetic-cap-feasibility/auxiliary-driver.ts';
import { admission, decision, freePort, provision, tempRoot } from './fixtures/text-instance-launcher-child.ts';
import { launchConfig, login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

const sha = (text: string): string => createHash('sha256').update(text, 'utf8').digest('hex');

test('diagnostic operator composes one native auxiliary ENTER and selected-inbox seven SILENT at cap512',
  { timeout: 30_000 }, async t => {
    // Fresh declarations precede factory creation, launch and both original observed calls.
    const ids = Object.freeze(['operator-aux-' + randomUUID(), 'operator-seven-' + randomUUID()] as const);
    assert.notEqual(ids[0], ids[1]);
    const prompt = 'Fresh synthetic operator auxiliary input: 合成縦断; no real conversation.';
    const targetIntent: SevenObservationIntent = Object.freeze({
      planId: 'scap-' + sha('operator-auxiliary-seven-plan:' + ids[1]),
      protocolSha256: sha('operator-auxiliary-seven-test-only'),
      datasetSha256: sha('operator-auxiliary-seven-input:' + prompt),
      opportunityId: 'op-' + sha(ids[1]), promptId: 'operator-auxiliary-seven-fresh',
      languageId: 'en', promptSha256: sha(prompt), capId: 'cap512', maxTokens: 512,
      nativeRequestId: ids[1],
    });
    const config: TextInstanceOperatorConfig = {
      model: { repository: TEXT_INSTANCE_MODEL_BASELINE, revision: 'unknown', adapter: { kind: 'unknown' } },
      backend: { kind: 'vllm', version: 'unknown', precision: {
        weightStorage: 'nvfp4', compute: 'unknown', kvCache: 'unknown', ssmState: 'unknown',
      } },
      http: { endpoint: 'http://127.0.0.1:9/v1/chat/completions', model: 'synthetic-operator-auxiliary-seven',
        protocol: 'openai-chat-completions', responseProfile: 'vllm-0.31-final-v1', maxTokens: 512,
        requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 } },
    };
    const contents = [decision('ENTER'), JSON.stringify({ version: 1, option: 'SILENT' })] as const;
    const responses = contents.map((content, index) => JSON.stringify({
      choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 11 + index, completion_tokens: 3, total_tokens: 14 + index },
    }));
    const bodies: string[] = [];
    let fetchCalls = 0, fetchFailure: unknown = null;
    const syntheticFetch = (async (url, init) => {
      const index = fetchCalls++;
      try {
        assert(index < 2, 'UNPLANNED_THIRD_FETCH');
        assert.equal(String(url), config.http.endpoint);
        assert.equal(init?.method, 'POST'); assert.equal(init?.redirect, 'error');
        assert.equal(typeof init?.body, 'string');
        const body = init!.body as string, envelope = JSON.parse(body);
        assert.equal(body, JSON.stringify(envelope));
        assert.deepEqual(Object.keys(envelope),
          ['model', 'stream', 'max_tokens', 'messages', 'temperature', 'top_p', 'chat_template_kwargs']);
        assert.equal(envelope.model, config.http.model); assert.equal(envelope.stream, false);
        assert.equal(envelope.max_tokens, 512);
        assert.equal(envelope.temperature, 0); assert.equal(envelope.top_p, 1);
        assert.deepEqual(envelope.chat_template_kwargs, { enable_thinking: false, medium_effort: false });
        assert.equal(envelope.messages.length, 4);
        assert.deepEqual(envelope.messages.map((message: { role: string }) => message.role),
          ['system', 'user', 'system', 'user']);
        assert.deepEqual(JSON.parse(envelope.messages[3].content), {
          version: 1, purpose: 'published-working-memory-for-live-choice', selectedBy: 'host',
          slots: { goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null },
        });
        const carrier = JSON.parse(envelope.messages[1].content);
        assert.equal(carrier.version, 1); assert.equal(carrier.cycleId, ids[index]);
        assert.equal(carrier.purpose, index === 0 ? 'live-participation-choice' : 'cognitive-seven-choice');
        assert.equal(carrier.mode, index === 0 ? 'AWAY' : 'PARTICIPATING');
        if (index === 0) {
          assert.equal(carrier.input, null); assert.equal(body.includes(prompt), false);
          assert(envelope.messages[0].content.includes('"choice":"ENTER"'));
        } else {
          assert.equal(envelope.messages[0].content, SEVEN_INSTRUCTION);
          assert.equal(carrier.input.kind, 'DURABLE_INBOX_INPUT');
          assert.equal(carrier.input.journalId, 'synthetic-inbox');
          assert.equal(carrier.input.input.text, prompt);
          assert.equal(carrier.input.input.clientMessageId, clientMessageId);
        }
        bodies.push(body);
        return new Response(responses[index]!, { status: 200, headers: { 'content-type': 'application/json' } });
      } catch (error) { fetchFailure = error; throw error; }
    }) as typeof fetch;
    const clientMessageId = randomUUID();
    const operator = createTextInstanceOperatorWithDiagnostics(config, { fetch: syntheticFetch });
    assert.equal(operator.binding.request.maxTokens, 512);
    assert.deepEqual(operator.binding.request.requestRecipe, config.http.requestRecipe);
    assert.equal(operator.binding.backendEvidence, 'NOT_VERIFIED');

    const root = tempRoot(), memory = admission();
    let instance: TextInstance | undefined, instanceClosed = false;
    // Observe the existing TLS helper's own native requests, without replacing its transport.
    // Its call() destroys after EOF; only these close events establish client cleanup.
    const requestChannel = channel('http.client.request.start');
    const tlsRequests: Array<{ method: string; path: string; requestClosed: boolean; socketClosed: boolean }> = [];
    const closeBarriers: Promise<void>[] = [];
    const port = await freePort();
    const onRequest = (message: unknown): void => {
      const request = (message as { request: ClientRequest }).request;
      if (request.getHeader('host') !== 'localhost:' + port) return;
      const evidence = { method: request.method, path: request.path, requestClosed: false, socketClosed: false };
      tlsRequests.push(evidence);
      const requestClosed = new Promise<void>(resolve => request.once('close', () => {
        evidence.requestClosed = true; resolve();
      }));
      const socketClosed = new Promise<void>(resolve => {
        const watch = (socket: Socket): void => { socket.once('close', () => {
          evidence.socketClosed = true; resolve();
        }); };
        if (request.socket) watch(request.socket); else request.once('socket', watch);
      });
      closeBarriers.push(Promise.all([requestClosed, socketClosed]).then(() => undefined));
    };
    requestChannel.subscribe(onRequest);
    t.after(async () => {
      try {
        if (instance && !instanceClosed) { await instance.close(); instanceClosed = true; }
        await Promise.all(closeBarriers);
      } finally {
        requestChannel.unsubscribe(onRequest); memory.close();
        t.diagnostic('ATTEMPT_CLEANUP=' + JSON.stringify({ fetchCalls, instanceClosed, tlsRequests,
          fetchFailure: fetchFailure instanceof Error ? fetchFailure.message : fetchFailure }));
      }
    });
    t.diagnostic('SYNTHETIC_ROOT=' + root + '; PREDECLARED_IDS=' + JSON.stringify(ids)
      + '; CLIENT_MESSAGE_ID=' + clientMessageId + '; cap=512; maxCalls=hourly=daily=2');
    provision(root); mkdirSync(join(root, 'inbox'), { mode: 0o700 });
    const base = launchConfig(root, generateKeySet(), port, memory);
    instance = await operator.launch({ ...base, vault: { ...base.vault, maxCalls: 2 },
      choice: { ...base.choice, hourly: 2, daily: 2 } });
    const active = instance, scopeId = active.descriptor.scopeId;
    assert(Object.isFrozen(active));
    assert.equal(active.snapshot().live.state, 'AWAY');
    assert.equal(active.snapshot().live.callsConsumed, 0); assert.equal(fetchCalls, 0);
    const client = tlsClient(t, port), session = await login(client, () => active.issuePairingCode());
    const received = await receive(client, session, prompt, 'inbox', undefined, clientMessageId);
    assert.equal(received.receipt.kind, 'ACCEPTED_VOLATILE');
    assert(active.inbox);
    const pending = active.inbox.received();
    assert.equal(pending.length, 1);
    const saved = active.inbox.save(pending[0]!.reference);
    assert.equal(saved.result, 'COMMITTED'); assert.equal(saved.receipt.state, 'COMMITTED');
    const selectedInbox = saved.receipt.identity;
    assert.equal(selectedInbox.clientMessageId, clientMessageId);
    assert.equal(selectedInbox.source.serverEpoch, session.epoch);
    assert.equal(active.inbox.received().length, 0);
    assert.equal(fetchCalls, 0, 'TLS receive/save must not dispatch inference');

    // The actual frozen instance goes directly to the research driver; no raw/Promise wrapper or alternate entry.
    const result = await runAuxiliarySevenOnce(active, Object.freeze({
      auxiliaryRequestId: ids[0], targetIntent, selectedInbox,
    }));
    t.diagnostic('NATIVE_SNAPSHOTS=' + JSON.stringify([result.auxiliarySnapshot, result.targetSnapshot]));
    assert.ifError(fetchFailure);
    assert.equal(result.auxiliaryInvoked, true); assert.equal(result.targetInvoked, true);
    assert.equal(result.auxiliaryError, null); assert.equal(result.auxiliaryErrorPhase, null);
    assert.equal(result.targetError, null); assert.equal(result.targetErrorPhase, null);
    assert.equal(result.auxiliaryObservationIssue, null); assert.equal(result.targetObservationIssue, null);
    assert.equal(result.eligible, true); assert.equal(result.eligibility, 'ELIGIBLE');
    assert.equal(result.before?.live.state, 'AWAY'); assert.equal(result.before?.live.callsConsumed, 0);
    assert.equal(result.afterAux?.state, 'OPEN'); assert.equal(result.afterAux?.live.state, 'PARTICIPATING');
    assert.equal(result.afterAux?.live.callsConsumed, 1);
    assert.equal(result.afterAux?.live.logicalPending, false); assert.equal(result.afterAux?.live.actualPending, false);

    assert(result.auxiliaryObservation); assert(result.targetObservation);
    const auxiliary = readNativeConsiderObservation(result.auxiliaryObservation);
    const target = readNativeSevenOpportunityObservation(result.targetObservation);
    assert(auxiliary); assert(target);
    assert.strictEqual(auxiliary, result.auxiliarySnapshot); assert.strictEqual(target, result.targetSnapshot);
    assert.equal(readNativeConsiderObservation(result.targetObservation), null);
    assert.equal(readNativeSevenOpportunityObservation(result.auxiliaryObservation), null);
    assert.equal(readNativeConsiderObservation(JSON.parse(JSON.stringify(result.auxiliaryObservation))), null);
    assert.equal(readNativeSevenOpportunityObservation(JSON.parse(JSON.stringify(result.targetObservation))), null);
    assert.notStrictEqual(result.auxiliaryObservation, result.targetObservation);
    assert.equal(auxiliary.format, 'NATIVE_CONSIDER_OBSERVATION_V1');
    assert.equal(target.format, 'NATIVE_SEVEN_OBSERVATION_V1');
    assert.equal(auxiliary.nativeRequestId, ids[0]);
    assert.equal(target.association, 'BOUND'); assert.equal(target.associationFailure, null);
    assert(target.intent); assert.deepEqual({ ...target.intent }, { ...targetIntent });
    assert.deepEqual(target.source.selectedInbox, selectedInbox);
    assert.equal(Object.hasOwn(auxiliary.source, 'selectedInbox'), false);
    assert.equal(auxiliary.source.instanceId, target.source.instanceId); assert(auxiliary.source.instanceId);
    assert.deepEqual(auxiliary.source.run, target.source.run);
    assert.equal(auxiliary.source.run.id, scopeId); assert.equal(target.source.run.id, scopeId);
    assert.deepEqual(auxiliary.source.routeGeneration, target.source.routeGeneration);
    assert.equal(target.source.routeGeneration.serverEpoch, session.epoch);
    assert.equal(target.source.routeGeneration.senderId, selectedInbox.source.senderId);
    assert.equal(target.source.routeGeneration.channelId, selectedInbox.source.channelId);
    assert.deepEqual(auxiliary.nativeResult, { kind: 'DECIDED', cycleId: ids[0], choice: 'ENTER', delivery: null });
    assert.deepEqual(target.nativeResult, { kind: 'SELECTED', cycleId: ids[1], option: 'SILENT', delivery: null });
    assert.notStrictEqual(auxiliary.raw, target.raw);
    for (const [index, snapshot] of [auxiliary, target].entries()) {
      assert(Object.isFrozen(snapshot));
      assert.equal(snapshot.asOf, 'HOST_RETURN'); assert.equal(snapshot.collectionStatus, 'RECORDED');
      assert.equal(snapshot.designConditions, 'NOT_EVALUATED');
      assert.equal(snapshot.durableReservedForRequest, 'UNKNOWN'); assert.equal(snapshot.publicText, null);
      assert.equal(snapshot.callsConsumedBefore, index); assert.equal(snapshot.callsConsumedAfter, index + 1);
      assert.equal(snapshot.physicalPendingAtHostReturn, false);
      // BOUND is evidence from the private original port/Promise registry, not a new access seam.
      assert.equal(snapshot.rawBinding, 'BOUND'); assert(snapshot.raw);
      const raw = snapshot.raw, body = bodies[index]!;
      assert(Object.isFrozen(raw));
      assert.equal(raw.requestId, ids[index]); assert.equal(raw.actualMaxTokens, 512);
      assert.equal(raw.actualBodyUtf8, body); assert.equal(raw.actualBodyUtf8Sha256, sha(body));
      assert.equal(raw.actualBodyUtf8Bytes, Buffer.byteLength(body, 'utf8'));
      assert.equal(raw.responseBodySha256, sha(responses[index]!));
      assert.equal(raw.responseBodyBytes, Buffer.byteLength(responses[index]!, 'utf8'));
      assert.equal(raw.returnedContentUtf8Sha256, sha(contents[index]!));
      assert.equal(raw.returnedContentUtf8Bytes, Buffer.byteLength(contents[index]!, 'utf8'));
      assert.equal(raw.sendGate, 'PASSED'); assert.equal(raw.postInvocationCount, 1);
      assert.equal(raw.settlement, 'OBSERVED'); assert(raw.diagnostic);
      assert.equal(raw.diagnostic.outcome, 'ACCEPTED'); assert.equal(raw.diagnostic.settled, true);
      assert.equal(raw.diagnostic.eofObserved, true); assert.equal(raw.diagnostic.usageUnverified, true);
      assert.equal(raw.diagnostic.promptTokens, 11 + index); assert.equal(raw.diagnostic.completionTokens, 3);
      assert.equal(raw.diagnostic.totalTokens, 14 + index);
    }
    assert.equal(fetchCalls, 2); assert.equal(bodies.length, 2); assert.notEqual(bodies[0], bodies[1]);
    const afterTarget = active.snapshot();
    assert.equal(afterTarget.state, 'OPEN'); assert.equal(afterTarget.live.state, 'PARTICIPATING');
    assert.equal(afterTarget.live.callsConsumed, 2);
    assert.equal(afterTarget.live.logicalPending, false); assert.equal(afterTarget.live.actualPending, false);
    assert.equal(active.descriptor.scopeId, scopeId);
    const records = active.inbox.inspect().records;
    assert.equal(records.length, 1); assert.equal(records[0]!.receipt.state, 'CONSUMED');
    assert.deepEqual(records[0]!.receipt.identity, selectedInbox);
    assert.equal(records[0]!.receipt.disposition?.kind, 'CONSUMED');
    assert(records[0]!.receipt.disposition?.operationId); // The inbox owns its separate native disposition ID.

    const closed = await active.close();
    instanceClosed = true;
    await Promise.all(closeBarriers);
    assert.equal(closed.physicalPendingAtClose, false);
    assert.equal(closed.live.logicalPending, false); assert.equal(closed.live.actualPending, false);
    assert.equal(active.snapshot().state, 'CLOSED');
    assert.equal(active.snapshot().live.actualPending, false);
    assert.deepEqual(tlsRequests.map(({ method, path }) => [method, path]),
      [['GET', '/api/session'], ['POST', '/api/session'], ['POST', '/api/inbox']]);
    assert(tlsRequests.every(item => item.requestClosed && item.socketClosed));
    assert.equal(fetchCalls, 2, 'cleanup must not dispatch inference');
    t.diagnostic('NATIVE_PAIR=' + JSON.stringify({
      requestIds: ids, instanceId: auxiliary.source.instanceId, run: auxiliary.source.run,
      route: auxiliary.source.routeGeneration, selectedInbox, budget: [0, 1, 2],
      raw: [auxiliary.raw, target.raw].map(raw => ({ requestId: raw!.requestId,
        bodySha256: raw!.actualBodyUtf8Sha256, bodyBytes: raw!.actualBodyUtf8Bytes,
        maxTokens: raw!.actualMaxTokens, settlement: raw!.settlement })),
      fakeFetchCalls: fetchCalls, realApiCalls: 0, close: closed, tlsRequests,
    }));
  });
