import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createCognitiveEpisodeReducer, EPISODE_LIMITS } from '../src/cognitive-episode-reducer.ts';
import type { CognitiveEpisodeReducer, EpisodeCycleEvent, EpisodeProjection, EpisodeObligationChange, EpisodeNativeSource } from '../src/cognitive-episode-reducer.ts';
import type { LiveInputVolatile, DurableInboxInput } from '../src/chat-live-transport.ts';
import { inboxInput } from '../src/text-instance-inbox-journal-format.ts';
import { CHAT_HTTP_LIMITS } from '../src/chat-http-service.ts';
import type { ReceiptContextEntry } from '../src/live-choice-receipt-context.ts';
import { PRIVATE_NOTE_PROTOCOL } from '../src/cognitive-private-note-codec.ts';
import { projectSpeechMemoryCandidate } from '../src/speech-memory-candidate.ts';
import { fixture, plan, text as speechText, tick } from './fixtures/speech-synthetic.ts';

/** Synthetic native-shaped facts; these fixtures do not authenticate a host association. */
function event(ordinal: number, text = `weather observation ${ordinal}`): EpisodeCycleEvent {
  const cycleId = `cycle-${ordinal}`;
  const receipt: ReceiptContextEntry = { ordinal, mode: 'PARTICIPATING', input: 'TAKEN', selection: 'DECIDED',
    choice: 'SILENT', unknownCode: null, offer: 'NOT_APPLICABLE', offerResult: null, notSentCode: null,
    physicalSettlement: 'NOT_EXPOSED', clientAck: 'NOT_OBSERVED', durableState: 'completed_no_output',
    reserved: true, durableReconcile: 'NOT_RECORDED', reconcileCallerResult: 'NOT_OBSERVED', readByPersonOrSubject: 'NOT_ESTABLISHED' };
  return { cycle: { cycleId, mode: 'PARTICIPATING', inputTaken: true,
    result: { kind: 'DECIDED', cycleId, choice: 'SILENT', delivery: null } }, receipt,
    contextRefs: [{ id: `source-${ordinal}`, revision: 1 }],
    inputs: [{ kind: 'taken-input', ref: { id: `source-${ordinal}`, revision: 1 }, text }] };
}
function speaking(ordinal: number, input: string, output: string): EpisodeCycleEvent {
  const e = event(ordinal, input), cycleId = e.cycle.cycleId;
  return { ...e, cycle: { ...e.cycle, result: { kind: 'SELECTED', cycleId, option: 'SPEAK',
    delivery: { kind: 'UNKNOWN', serverEpoch: 'server', roomEpoch: 'room', operationId: `operation-${ordinal}` } } },
    receipt: { ...e.receipt, selection: 'SELECTED', choice: null, option: 'SPEAK', offer: 'RETURNED', offerResult: 'UNKNOWN', durableState: 'unknown' },
    publicExpression: { cycleId, text: output, refs: [e.inputs[0]!.ref] } };
}
function view(reducer: CognitiveEpisodeReducer, text = '', maxItems = 8, maxBytes = 8192): EpisodeProjection {
  const result = reducer.project({ text, maxItems, maxBytes });
  assert.equal(result.kind, 'EPISODE_CONTEXT');
  if (result.kind !== 'EPISODE_CONTEXT') throw new Error('context unavailable');
  return result;
}
function applied(reducer: CognitiveEpisodeReducer, e: EpisodeCycleEvent) {
  const result = reducer.advance(e); assert.equal(result.kind, 'APPLIED');
  if (result.kind !== 'APPLIED') throw new Error('event not applied');
  return result.episode;
}
function question(e: EpisodeCycleEvent, key = 'question'): EpisodeObligationChange {
  return { key, kind: 'question', action: 'open', basis: 'taken-input', text: e.inputs[0]!.text, refs: [e.inputs[0]!.ref] };
}

test('native ordinal fold is once-only, detects cycle reuse, and never fills an ordering gap', () => {
  const reducer = createCognitiveEpisodeReducer();
  const first = applied(reducer, event(1));
  assert.equal(first.features.novelty, 1);
  const before = JSON.stringify(view(reducer));
  assert.deepEqual(reducer.advance(event(1, 'different duplicated content')), { kind: 'IGNORED', reason: 'NON_MONOTONIC' });
  assert.equal(JSON.stringify(view(reducer)), before);
  applied(reducer, event(3));
  assert.deepEqual(reducer.advance(event(2)), { kind: 'IGNORED', reason: 'NON_MONOTONIC' });
  const reused = { ...event(4), cycle: { ...event(1).cycle } };
  assert.deepEqual(reducer.advance(reused), { kind: 'IGNORED', reason: 'DUPLICATE_CYCLE' });
  const output = view(reducer);
  assert.equal(output.throughOrdinal, 3); assert.equal(output.missingCycles, 1);
  assert.deepEqual(output.dependencyRefs.map(ref => ref.id), ['source-1', 'source-3']);
});

test('one invalid annotation leaves every part of the fold unchanged; annotation text must occur in its source', () => {
  const reducer = createCognitiveEpisodeReducer(), e = event(1, 'Where is the battery?');
  const before = JSON.stringify(view(reducer));
  assert.throws(() => reducer.advance({ ...e, obligations: [{ ...question(e), text: 'an invented promise' }] }), /INVALID_EPISODE_INPUT/);
  assert.equal(JSON.stringify(view(reducer)), before);
  assert.throws(() => reducer.advance({ ...e, obligations: [question(e), question(e)] }), /INVALID_EPISODE_INPUT/);
  assert.equal(JSON.stringify(view(reducer)), before);
  applied(reducer, { ...e, obligations: [question(e)] });
  assert.equal(view(reducer).obligations.length, 1);
});

test('unresolved obligations outlive episode eviction and only an explicit sourced resolution removes one', () => {
  const reducer = createCognitiveEpisodeReducer({ maxEpisodes: 1 });
  const e = event(1, 'When is the calibration?');
  applied(reducer, { ...e, obligations: [question(e)] });
  const ack = speaking(2, 'client app receipt arrived', 'Acknowledged by app');
  const acknowledged: EpisodeCycleEvent = { ...ack, receipt: { ...ack.receipt, clientAck: 'RECORDED_DURABLY',
    durableState: 'acknowledged', durableReconcile: 'ACKNOWLEDGED_RECORDED' } };
  const observed = applied(reducer, acknowledged);
  assert.equal(observed.publicOffer, 'UNKNOWN'); assert.equal(observed.features.receiptUnknown, 1);
  assert.equal(observed.features.durableAck, 1); assert.equal(observed.readByPersonOrSubject, 'NOT_ESTABLISHED');
  assert.equal(view(reducer).obligations.length, 1);
  assert.equal(view(reducer).evictedEpisodes, 1);
  assert.deepEqual(view(reducer).dependencyRefs.map(ref => ref.id), ['source-1', 'source-2']);
  const resolution = event(3, 'Calibration date confirmed: Monday.');
  const done = applied(reducer, { ...resolution, obligations: [{ ...question(resolution), action: 'resolve' }] });
  assert.equal(done.resolved, 1); assert.equal(view(reducer).obligations.length, 0);
  const other = event(4, 'Separate resolved report.');
  assert.equal(applied(reducer, { ...other, obligations: [{ ...question(other), key: 'absent', action: 'resolve' }] }).unmatchedResolutions, 1);
});

test('THINK does not inspect any body-bearing input and cannot introduce an obligation', () => {
  const reducer = createCognitiveEpisodeReducer(), e = event(1);
  const think: EpisodeCycleEvent = { cycle: { ...e.cycle, inputTaken: false,
    result: { kind: 'SELECTED', cycleId: e.cycle.cycleId, option: 'THINK', delivery: null, protocol: PRIVATE_NOTE_PROTOCOL } },
    receipt: { ...e.receipt, input: 'NOT_TAKEN', choice: null, selection: 'SELECTED', option: 'THINK' },
    contextRefs: [{ id: 'memory-consumed-by-think', revision: 2 }],
    get inputs(): never { throw new Error('private THINK input read'); },
    get nativeInput(): never { throw new Error('private THINK native input read'); },
    get obligations(): never { throw new Error('private THINK annotation read'); },
    get publicExpression(): never { throw new Error('private THINK expression read'); },
    get speech(): never { throw new Error('private THINK speech read'); } };
  const episode = applied(reducer, think);
  assert.deepEqual(episode.antecedents, []); assert.equal(episode.speech, null);
  assert.equal(view(reducer).obligations.length, 0);
  assert.deepEqual(view(reducer).dependencyRefs, [{ id: 'memory-consumed-by-think', revision: 2 }]);
  assert.equal(episode.choice, 'THINK'); assert.equal(episode.features.novelty, 0);
});

test('native UNKNOWN can coexist with an independently classified offer and original transport ACK', () => {
  const reducer = createCognitiveEpisodeReducer(), e = event(1, 'input consumed before timeout');
  const unknown: EpisodeCycleEvent = { ...e, cycle: { ...e.cycle,
    result: { kind: 'UNKNOWN', cycleId: e.cycle.cycleId, code: 'TIMEOUT' } },
    receipt: { ...e.receipt, selection: 'UNKNOWN', choice: null, unknownCode: 'TIMEOUT',
      offer: 'RETURNED', offerResult: 'UNKNOWN', clientAck: 'REPORTED_BY_ORIGINAL_TRANSPORT',
      durableState: 'unknown' } };
  const episode = applied(reducer, unknown);
  assert.equal(episode.choice, null); assert.equal(episode.features.selected, 0);
  assert.equal(episode.features.publicAttempt, 1); assert.equal(episode.features.clientAck, 1);
  assert.equal(episode.features.durableAck, 0); assert.equal(episode.features.receiptUnknown, 1);
  const outcome = view(reducer).outcomes[0]!;
  assert.equal(outcome.selection, 'UNKNOWN'); assert.equal(outcome.publicOffer, 'UNKNOWN');
  assert.equal(outcome.clientAck, 'REPORTED_BY_ORIGINAL_TRANSPORT');
  assert.equal(outcome.readByPersonOrSubject, 'NOT_ESTABLISHED');
});

test('REFUSED THINK preserves actual consumed input; only SELECTED THINK is private-note isolation', () => {
  const reducer = createCognitiveEpisodeReducer(), e = event(1, 'When is the next observation?');
  const refused: EpisodeCycleEvent = { ...e, cycle: { ...e.cycle,
    result: { kind: 'REFUSED', cycleId: e.cycle.cycleId, option: 'THINK', code: 'NO_BOUND_ACTION' } },
    receipt: { ...e.receipt, selection: 'REFUSED', choice: null, option: 'THINK', refusalCode: 'NO_BOUND_ACTION' },
    obligations: [question(e)] };
  const episode = applied(reducer, refused);
  assert.equal(episode.selection, 'REFUSED'); assert.equal(episode.inputTaken, true);
  assert.equal(episode.features.selected, 0); assert.equal(episode.antecedents[0]!.text, e.inputs[0]!.text);
  assert.equal(view(reducer).obligations.length, 1);
});

test('original synthetic speech operation candidate preserves UNKNOWN after clean worker completion', async t => {
  const f = fixture(); t.after(async () => { await f.controller.close(); });
  const op = f.controller.submit(plan('episode-original'), speechText);
  await tick(); const worker = f.backend.workers[0]!;
  worker.complete();
  const speech = await projectSpeechMemoryCandidate(f.controller, op);
  const reducer = createCognitiveEpisodeReducer();
  const episode = applied(reducer, { ...speaking(1, 'synthetic speech input', speechText), speech });
  assert.equal(episode.speech?.outcome, 'backend_completed_reported');
  assert.equal(episode.speech?.playedPrefix, 'UNKNOWN'); assert.equal(episode.speech?.userAudibility, 'NOT_EVALUATED');
  assert.equal(episode.features.speechUnknown, 1);
  applied(reducer, event(2, 'later unrelated topic'));
  const projected = view(reducer, speechText, 2);
  const original = projected.outcomes.find(item => item.ordinal === 1)!;
  assert.equal(original.publicOffer, 'UNKNOWN'); assert.equal(original.speech?.playedPrefix, 'UNKNOWN');
  assert.equal(original.speech?.outcome, 'backend_completed_reported');
  assert(projected.antecedents.every(item => Number.isFinite(item.score)));
  const before = JSON.stringify(view(reducer)); const calls = f.authority.claimCalls;
  assert.equal(reducer.advance({ ...speaking(1, 'synthetic speech input', speechText), speech }).kind, 'IGNORED');
  assert.equal(JSON.stringify(view(reducer)), before); assert.equal(f.authority.claimCalls, calls);
  assert(!JSON.stringify(view(reducer)).includes('workerExited'));
});

test('adjacent Latin/CJK and kana runs retain query bigrams without spaces', () => {
  for (const [text, query] of [['USB电池在蓝柜', '电池'], ['USB電池は青い棚', '電池'], ['WiFiほし観測', 'ほし']]) {
    const reducer = createCognitiveEpisodeReducer();
    applied(reducer, event(1, text!)); applied(reducer, event(2, 'new unrelated weather'));
    assert.equal(view(reducer, query!, 1).antecedents[0]!.ordinal, 1);
  }
});

test('features have discriminating novelty increments while mutation and projection do not change state', () => {
  const reducer = createCognitiveEpisodeReducer(); const e = event(1, 'battery voltage');
  const one = applied(reducer, e), two = applied(reducer, event(2, 'battery voltage'));
  assert.equal(one.features.novelty, 1); assert.equal(two.features.novelty, .5);
  assert.equal(two.features.noveltyDelta, -.5); assert(Math.abs(two.features.salienceDelta + .2) < 1e-12);
  const three = applied(reducer, event(3, 'calendar meeting'));
  assert.equal(three.features.novelty, 1); assert.equal(three.features.noveltyDelta, .5);
  (e.inputs[0]!.ref as { id: string }).id = 'mutated';
  assert.equal(view(reducer).dependencyRefs[0]!.id, 'source-1');
  const snapshot = JSON.stringify(view(reducer)); view(reducer, 'different query');
  assert.equal(JSON.stringify(view(reducer)), snapshot);
  assert(Object.isFrozen(three)); assert(Object.isFrozen(three.features));
});

test('bounded carry favors commitments, counts lost questions and never conceals lifetime exhaustion', () => {
  const reducer = createCognitiveEpisodeReducer({ maxEpisodes: 2, maxObligations: 1 });
  const e = speaking(1, 'What is the deadline?', 'I will check the deadline.');
  applied(reducer, { ...e, obligations: [question(e), { key: 'promise', kind: 'commitment', action: 'open',
    basis: 'public-expression', text: e.publicExpression!.text, refs: e.publicExpression!.refs }] });
  const first = view(reducer); assert.equal(first.droppedObligations, 1);
  assert.equal(first.obligations[0]!.key, 'promise'); assert.equal(first.obligations[0]!.publicOffer, 'UNKNOWN');
  for (let i = 2; i <= EPISODE_LIMITS.cycles; i++) applied(reducer, event(i));
  assert.deepEqual(reducer.advance(event(65)), { kind: 'IGNORED', reason: 'CAPACITY' });
  const result = view(reducer, '', 8, 16_384);
  assert.equal(result.throughOrdinal, 64); assert.equal(result.evictedEpisodes, 62);
  assert.equal(result.dependencyRefs.length, 64); assert.equal(result.obligations[0]!.key, 'promise');
});

test('UTF-8 total budget includes full dependency closure and never returns an oversized projection', () => {
  const reducer = createCognitiveEpisodeReducer();
  for (let i = 1; i <= 12; i++) applied(reducer, event(i, '星空観測'.repeat(20)));
  for (const budget of [1024, 1500, 2048, 4096]) {
    const projected = reducer.project({ text: '星空', maxItems: 32, maxBytes: budget });
    if (projected.kind === 'EPISODE_CONTEXT') {
      assert(Buffer.byteLength(JSON.stringify(projected), 'utf8') <= budget);
      assert.equal(projected.dependencyRefs.length, 12);
    } else assert(projected.minimumBytes > budget);
  }
  for (let i = 13; i <= 32; i++) applied(reducer, event(i, '星空観測'.repeat(20)));
  const small = reducer.project({ text: '', maxBytes: 1024 });
  assert.equal(small.kind, 'BUDGET_EXCEEDED');
});

type BaselineItem = { type: 'antecedent' | 'obligation'; text: string; key?: string; refs: readonly { id: string; revision: number }[] };
function rawItems(e: EpisodeCycleEvent): BaselineItem[] {
  return [...e.inputs.map(input => ({ type: 'antecedent' as const, text: input.text, refs: [input.ref] })),
    ...(e.publicExpression ? [{ type: 'antecedent' as const, text: e.publicExpression.text, refs: e.publicExpression.refs }] : []),
    ...(e.obligations ?? []).filter(c => c.action === 'open').map(c => ({ type: 'obligation' as const, key: c.key, text: c.text, refs: c.refs }))];
}
function baseline(events: readonly EpisodeCycleEvent[], strategy: 'flat-last-event' | 'naive-all-history'): BaselineItem[] {
  const source = strategy === 'flat-last-event' ? rawItems(events.at(-1)!) : events.flatMap(rawItems);
  const output = strategy === 'flat-last-event' ? source.slice(0, 4) : source.slice(-4);
  while (Buffer.byteLength(JSON.stringify(output), 'utf8') > 8192) output.shift();
  return output;
}
const cases = Object.freeze([
  { language: 'zh', query: '观察站备用电池', antecedent: '观察站的备用电池在蓝色柜子。何时更换备用电池？', commitment: '下一轮我会核对备用电池电压。', distractor: '花园风速记录' },
  { language: 'en', query: 'observatory backup battery', antecedent: 'The observatory backup battery is in the blue cabinet. When should it be replaced?', commitment: 'I will check the backup battery voltage next cycle.', distractor: 'garden wind observation' },
  { language: 'ja', query: '観測所予備電池', antecedent: '観測所の予備電池は青い棚です。交換はいつですか？', commitment: '次の周期に予備電池の電圧を確認します。', distractor: '庭の風速記録' },
  { language: 'mixed', query: '予備電池 backup 电压', antecedent: '予備電池在蓝色柜子，backup 电压何时检查？', commitment: 'I will check 予備電池电压 next cycle.', distractor: '庭の風速 garden 花园记录' },
]);

test('frozen multilingual retention comparison against both baselines, with a recent-relevant control', t => {
  for (const c of cases) {
    const first = speaking(1, c.antecedent, c.commitment);
    const initial: EpisodeCycleEvent = { ...first, obligations: [question(first, 'question'),
      { key: 'commitment', kind: 'commitment', action: 'open', basis: 'public-expression', text: c.commitment, refs: first.publicExpression!.refs }] };
    const events = [initial, ...Array.from({ length: 5 }, (_, i) => event(i + 2, `${c.distractor} ${i}`))];
    const reducer = createCognitiveEpisodeReducer();
    for (const e of events) applied(reducer, e);
    const output = view(reducer, c.query, 4);
    const antecedentRetention = Number(output.antecedents.some(a => a.text === c.antecedent));
    const obligationRetention = output.obligations.filter(o => ['question', 'commitment'].includes(o.key)).length / 2;
    assert.equal(antecedentRetention, 1); assert.equal(obligationRetention, 1);
    const before = JSON.stringify(output); let duplicateEffects = 0;
    for (const e of events) if (reducer.advance(e).kind === 'APPLIED') duplicateEffects++;
    assert.equal(duplicateEffects, 0); assert.equal(JSON.stringify(view(reducer, c.query, 4)), before);
    const scores = ['flat-last-event', 'naive-all-history'].map(strategy => {
      const rows = baseline(events, strategy as 'flat-last-event' | 'naive-all-history');
      const antecedent = Number(rows.some(row => row.type === 'antecedent' && row.text === c.antecedent));
      const obligations = rows.filter(row => row.type === 'obligation').length / 2;
      assert.equal(antecedent, 0); assert.equal(obligations, 0);
      const control = baseline([initial], strategy as 'flat-last-event' | 'naive-all-history');
      assert(control.some(row => row.text === c.antecedent)); assert.equal(control.filter(row => row.type === 'obligation').length, 2);
      return { strategy, antecedentRetention: antecedent, obligationRetention: obligations, bytes: Buffer.byteLength(JSON.stringify(rows)) };
    });
    t.diagnostic(JSON.stringify({ family: c.language, episode: { antecedentRetention, obligationRetention, duplicateEffects,
      bytes: Buffer.byteLength(JSON.stringify(output)), sourceRefs: output.dependencyRefs.length }, baselines: scores,
      control: 'BOTH_BASELINES_RETAIN_RECENT_RELEVANT' }));
  }
});

function liveInput(ordinal: number, text = '同一个问题？'): LiveInputVolatile {
  return { kind: 'LIVE_INPUT_VOLATILE', serverEpoch: 'server', roomEpoch: 'room',
    clientMessageId: `client-${ordinal}`, messageId: `message-${ordinal}`, text,
    sender: { id: 'sender', displayName: 'Synthetic Sender' }, channel: { id: 'channel', displayName: 'Synthetic Room' }, acceptedAt: ordinal };
}
function durableInput(ordinal: number, text = '同一个问题？'): DurableInboxInput {
  return { kind: 'DURABLE_INBOX_INPUT', journalId: 'synthetic-journal', input: inboxInput({
    scope: { tenantId: 'tenant', subjectId: 'subject', personaId: 'persona', relationshipId: 'relationship',
      scopeId: 'scope', generation: 1, consentRevision: 1 },
    source: { senderId: 'sender', channelId: 'channel', serverEpoch: 'server', sessionRef: 'session' },
    clientMessageId: `client-${ordinal}`, text, receivedAt: ordinal, expiresAt: 1000 }) };
}
function nativeTurn(ordinal: number, nativeInput: LiveInputVolatile | DurableInboxInput = liveInput(ordinal)): EpisodeCycleEvent {
  const e = speaking(ordinal, 'not retained', '同一个回复。');
  const result = e.cycle.result;
  assert(result.kind === 'SELECTED' && result.delivery !== null && result.delivery.kind !== 'NOT_SENT');
  return { ...e, inputs: [], contextRefs: [], nativeInput, publicExpression: { ...e.publicExpression!, refs: [],
    delivery: result.delivery } }; // Real callers can pass the complete native object, including its kind.
}

test('native live and durable identities stay separate from Store refs, with copied source metadata', () => {
  for (const native of [liveInput(1), durableInput(1)]) {
    const reducer = createCognitiveEpisodeReducer();
    const episode = applied(reducer, nativeTurn(1, native));
    const input = episode.antecedents.find(item => item.kind === 'taken-input')!;
    assert.deepEqual(input.refs, []); assert.equal(input.text, '同一个问题？');
    assert.equal(input.nativeSource?.kind, native.kind);
    if (native.kind === 'LIVE_INPUT_VOLATILE') {
      assert.deepEqual(input.nativeSource, { kind: native.kind, serverEpoch: native.serverEpoch, roomEpoch: native.roomEpoch,
        clientMessageId: native.clientMessageId, messageId: native.messageId });
      (native as { messageId: string }).messageId = 'mutated-after-copy';
      assert.equal((input.nativeSource as { messageId: string }).messageId, 'message-1');
    } else {
      assert.deepEqual(input.nativeSource, { kind: native.kind, journalId: native.journalId,
        identity: { scope: native.input.scope, source: native.input.source, clientMessageId: native.input.clientMessageId } });
      assert(input.nativeSource?.kind === 'DURABLE_INBOX_INPUT');
      assert.notEqual(input.nativeSource.identity.scope, native.input.scope);
      assert(Object.isFrozen(input.nativeSource.identity.scope));
    }
    assert(Object.isFrozen(input.nativeSource));
    assert.deepEqual(view(reducer).dependencyRefs, []);
  }
  const reducer = createCognitiveEpisodeReducer(), e = nativeTurn(1);
  applied(reducer, { ...e, inputs: [{ kind: 'selected-memory', ref: { id: 'actual-store-record', revision: 7 }, text: 'Selected memory.' }] });
  assert.deepEqual(view(reducer).dependencyRefs, [{ id: 'actual-store-record', revision: 7 }]);
});

test('empty PWS eight-round native history retains sixteen distinct source-bound antecedents', () => {
  const reducer = createCognitiveEpisodeReducer();
  for (let ordinal = 1; ordinal <= 8; ordinal++) applied(reducer, nativeTurn(ordinal,
    ordinal % 2 ? liveInput(ordinal) : durableInput(ordinal)));
  const output = view(reducer, '', 32, 16_384);
  assert.equal(output.antecedents.length, 16); assert.equal(output.outcomes.length, 8);
  assert.deepEqual(output.dependencyRefs, []); assert.equal(output.omittedAntecedents, 0);
  for (let ordinal = 1; ordinal <= 8; ordinal++) {
    const turn = output.antecedents.filter(item => item.ordinal === ordinal);
    assert.equal(turn.filter(item => item.kind === 'taken-input').length, 1);
    const response = turn.find(item => item.kind === 'public-expression')!;
    assert.deepEqual(response.nativeSource, { kind: 'PUBLIC_OFFER', serverEpoch: 'server', roomEpoch: 'room', operationId: `operation-${ordinal}` });
    assert.equal(output.outcomes.find(item => item.ordinal === ordinal)!.publicOffer, 'UNKNOWN');
  }
  assert(Buffer.byteLength(JSON.stringify(output)) <= 16_384);
  assert.equal(reducer.advance(nativeTurn(8)).kind, 'IGNORED');
});

test('native input requires actual take; absent optional input never invents history or provenance', () => {
  const reducer = createCognitiveEpisodeReducer(), e = event(1);
  assert.throws(() => reducer.advance({ ...e, inputs: [], contextRefs: [], nativeInput: liveInput(1),
    cycle: { ...e.cycle, inputTaken: false }, receipt: { ...e.receipt, input: 'NOT_TAKEN' } }), /INVALID_EPISODE_INPUT/);
  assert.equal(view(reducer).throughOrdinal, 0);
  const noBody = applied(reducer, { ...e, inputs: [], contextRefs: [] });
  assert.deepEqual(noBody.antecedents, []); assert.deepEqual(view(reducer).dependencyRefs, []);
});

test('zero-ref public text requires exact native delivery binding; legacy source-backed input stays compatible', () => {
  const e = nativeTurn(1), expression = e.publicExpression!;
  const invalidExpressions: NonNullable<EpisodeCycleEvent['publicExpression']>[] = [
    { cycleId: expression.cycleId, text: expression.text, refs: [] },
    { ...expression, cycleId: 'wrong-cycle' },
    ...['operationId', 'serverEpoch', 'roomEpoch'].map(field => ({ ...expression,
      delivery: { ...expression.delivery!, [field]: 'wrong-binding' } })),
  ];
  for (const publicExpression of invalidExpressions) {
    const reducer = createCognitiveEpisodeReducer();
    assert.throws(() => reducer.advance({ ...e, publicExpression }), /INVALID_EPISODE_INPUT/);
    assert.equal(view(reducer).throughOrdinal, 0);
  }
  const notSent: EpisodeCycleEvent = { ...e, cycle: { ...e.cycle, result: { kind: 'SELECTED', cycleId: e.cycle.cycleId,
    option: 'SPEAK', delivery: { kind: 'NOT_SENT', code: 'NOT_CONNECTED' } } },
    receipt: { ...e.receipt, offerResult: 'NOT_SENT', notSentCode: 'NOT_CONNECTED' } };
  assert.throws(() => createCognitiveEpisodeReducer().advance(notSent), /INVALID_EPISODE_INPUT/);
  const conflict: EpisodeCycleEvent = { ...e, cycle: { ...e.cycle, result: { kind: 'SELECTED', cycleId: e.cycle.cycleId,
    option: 'SPEAK', delivery: { kind: 'CONFLICT', serverEpoch: 'server', roomEpoch: 'room', operationId: 'operation-1' } } },
    receipt: { ...e.receipt, offerResult: 'CONFLICT' } };
  assert.throws(() => createCognitiveEpisodeReducer().advance(conflict), /INVALID_EPISODE_INPUT/);
  const base = event(1), unknown: EpisodeCycleEvent = { ...e,
    cycle: { ...base.cycle, result: { kind: 'UNKNOWN', cycleId: base.cycle.cycleId, code: 'TIMEOUT' } },
    receipt: { ...base.receipt, selection: 'UNKNOWN', choice: null, unknownCode: 'TIMEOUT', offer: 'RETURNED', offerResult: 'UNKNOWN' } };
  assert.throws(() => createCognitiveEpisodeReducer().advance(unknown), /INVALID_EPISODE_INPUT/);
  const legacy = applied(createCognitiveEpisodeReducer(), speaking(1, 'source-backed input', 'source-backed output'));
  assert(legacy.antecedents.every(item => item.nativeSource === undefined && item.refs.length === 1));
  assert.throws(() => createCognitiveEpisodeReducer().advance({ ...speaking(1, 'input', 'output'),
    publicExpression: { ...speaking(1, 'input', 'output').publicExpression!, delivery: { ...expression.delivery!, operationId: 'wrong' } } }), /INVALID_EPISODE_INPUT/);
});

test('native-only obligations bind actual same-event text and source; ACK does not establish a promise', () => {
  const e = nativeTurn(1), inputSource: EpisodeNativeSource = { kind: 'LIVE_INPUT_VOLATILE', serverEpoch: 'server', roomEpoch: 'room',
    clientMessageId: 'client-1', messageId: 'message-1' };
  const publicSource: EpisodeNativeSource = { kind: 'PUBLIC_OFFER', serverEpoch: 'server', roomEpoch: 'room', operationId: 'operation-1' };
  const question: EpisodeObligationChange = { key: 'native-question', kind: 'question', action: 'open', basis: 'taken-input',
    text: '同一个问题？', refs: [], nativeSource: inputSource };
  const commitment: EpisodeObligationChange = { key: 'native-commitment', kind: 'commitment', action: 'open', basis: 'public-expression',
    text: e.publicExpression!.text, refs: [], nativeSource: publicSource };
  const noSource: EpisodeObligationChange = { key: question.key, kind: question.kind, action: question.action,
    basis: question.basis, text: question.text, refs: [] };
  for (const change of [noSource, { ...question, nativeSource: { ...inputSource, messageId: 'different-message' } },
    { ...question, text: 'invented span' }, { ...question, nativeSource: publicSource }]) {
    const reducer = createCognitiveEpisodeReducer();
    assert.throws(() => reducer.advance({ ...e, obligations: [change] }), /INVALID_EPISODE_INPUT/);
    assert.equal(view(reducer).throughOrdinal, 0);
  }
  const reducer = createCognitiveEpisodeReducer();
  applied(reducer, { ...e, obligations: [question, commitment] });
  assert.equal(view(reducer).obligations.length, 2); assert.deepEqual(view(reducer).dependencyRefs, []);
  assert.equal(view(reducer).obligations.find(item => item.kind === 'commitment')!.publicOffer, 'UNKNOWN');
  const next = nativeTurn(2, liveInput(2, '问题已明确。'));
  assert.throws(() => reducer.advance({ ...next, obligations: [{ ...question, text: '问题已明确。', action: 'resolve' }] }), /INVALID_EPISODE_INPUT/);
  applied(reducer, { ...next, obligations: [{ ...question, text: '问题已明确。', action: 'resolve',
    nativeSource: { ...inputSource, clientMessageId: 'client-2', messageId: 'message-2' } }] });
  assert.equal(view(reducer).obligations.length, 1);
  const ackOnly = nativeTurn(3);
  applied(reducer, { ...ackOnly, receipt: { ...ackOnly.receipt, clientAck: 'RECORDED_DURABLY',
    durableState: 'acknowledged', durableReconcile: 'ACKNOWLEDGED_RECORDED' } });
  assert.equal(view(reducer).obligations.length, 1);
});

test('V4 read then THINK retains actual taken input and context dependencies but never reads a private note or expression', () => {
  const reducer = createCognitiveEpisodeReducer(), base = event(1), native = liveInput(1, '这条合成来信何时处理？');
  const source: EpisodeNativeSource = { kind: native.kind, serverEpoch: native.serverEpoch, roomEpoch: native.roomEpoch,
    clientMessageId: native.clientMessageId, messageId: native.messageId };
  let noteReads = 0;
  const thinking: EpisodeCycleEvent = { ...base, inputs: [], contextRefs: [{ id: 'actual-context', revision: 3 }], nativeInput: native,
    cycle: { ...base.cycle, result: { kind: 'SELECTED', cycleId: base.cycle.cycleId,
      option: 'THINK', protocol: PRIVATE_NOTE_PROTOCOL, delivery: null } },
    receipt: { ...base.receipt, selection: 'SELECTED', choice: null, option: 'THINK' },
    obligations: [{ key: 'actual-question', kind: 'question', action: 'open', basis: 'taken-input', text: native.text, refs: [], nativeSource: source }],
    get publicExpression(): never { throw new Error('THINK expression body accessed'); },
    get speech(): never { throw new Error('THINK speech body accessed'); } };
  Object.defineProperty(thinking, 'note', { get() { noteReads++; return 'PRIVATE_NOTE_NOT_HISTORY'; } });
  const episode = applied(reducer, thinking), output = view(reducer);
  assert.equal(episode.choice, 'THINK'); assert.equal(episode.inputTaken, true); assert.equal(episode.publicOffer, null);
  assert.equal(episode.antecedents.length, 1); assert.equal(episode.antecedents[0]!.text, native.text);
  assert.deepEqual(episode.antecedents[0]!.nativeSource, source);
  assert.equal(episode.features.inputTaken, 1); assert.equal(episode.features.selected, 1);
  assert.equal(output.obligations.length, 1); assert.deepEqual(output.dependencyRefs, [{ id: 'actual-context', revision: 3 }]);
  assert.equal(noteReads, 0); assert(!JSON.stringify(output).includes('PRIVATE_NOTE_NOT_HISTORY'));
});

test('native full input and public text retain 513 bytes and the reachable Live text boundaries exactly', () => {
  const texts = ['x'.repeat(513), '界'.repeat(CHAT_HTTP_LIMITS.textUnits), '🙂'.repeat(CHAT_HTTP_LIMITS.textUnits / 2)];
  assert.equal(CHAT_HTTP_LIMITS.textUnits, 4096); assert.equal(CHAT_HTTP_LIMITS.textBytes, 16_384);
  assert.deepEqual(texts.map(text => Buffer.byteLength(text)), [513, 12_288, 8192]);
  for (const text of texts) for (const input of [liveInput(1, text), durableInput(1, text)]) {
    const reducer = createCognitiveEpisodeReducer(), e = nativeTurn(1, input);
    const episode = applied(reducer, { ...e, publicExpression: { ...e.publicExpression!, text } });
    assert.deepEqual(episode.antecedents.map(item => item.text), [text, text]);
    const output = view(reducer, '', 32, CHAT_HTTP_LIMITS.textBytes);
    assert(output.antecedents.length > 0);
    assert(output.antecedents.every(item => item.text === text));
    assert.equal(output.omittedAntecedents, 2 - output.antecedents.length);
    if (Buffer.byteLength(text) === 513) assert.equal(output.antecedents.length, 2);
    assert(Buffer.byteLength(JSON.stringify(output)) <= CHAT_HTTP_LIMITS.textBytes);
  }
});

test('native text enforces both original units and byte bounds atomically, with no fictitious legal 16 KiB body', () => {
  // 4096 well-formed UTF-16 units encode at most 12288 UTF-8 bytes; 16384 bytes cannot be legal under both limits.
  const exactly16KiB = '界'.repeat(5461) + 'a';
  assert.equal(Buffer.byteLength(exactly16KiB), CHAT_HTTP_LIMITS.textBytes);
  assert(exactly16KiB.length > CHAT_HTTP_LIMITS.textUnits);
  const invalid = ['x'.repeat(CHAT_HTTP_LIMITS.textUnits + 1), exactly16KiB, exactly16KiB + 'b', '\ud800', ' '];
  for (const text of invalid) {
    const e = nativeTurn(1), durable = durableInput(1);
    const badEvents: EpisodeCycleEvent[] = [
      { ...e, nativeInput: liveInput(1, text) },
      { ...e, nativeInput: { ...durable, input: { ...durable.input, text } } },
      { ...e, publicExpression: { ...e.publicExpression!, text } },
    ];
    for (const bad of badEvents) {
      const reducer = createCognitiveEpisodeReducer(), before = JSON.stringify(view(reducer));
      assert.throws(() => reducer.advance(bad), /INVALID_EPISODE_INPUT/);
      assert.equal(JSON.stringify(view(reducer)), before);
      assert.equal(applied(reducer, e).ordinal, 1);
    }
  }
});

test('native full text does not enlarge Store snippets, obligation spans or projection queries', () => {
  const text = 'q'.repeat(513), e = nativeTurn(1, liveInput(1, text));
  const source: EpisodeNativeSource = { kind: 'LIVE_INPUT_VOLATILE', serverEpoch: 'server', roomEpoch: 'room',
    clientMessageId: 'client-1', messageId: 'message-1' };
  const annotation: EpisodeObligationChange = { key: 'question', kind: 'question', action: 'open',
    basis: 'taken-input', text, refs: [], nativeSource: source };
  for (const kind of ['taken-input', 'selected-memory'] as const)
    assert.throws(() => createCognitiveEpisodeReducer().advance({ ...e,
      inputs: [{ kind, ref: { id: 'actual-store-record', revision: 1 }, text }] }), /INVALID_EPISODE_INPUT/);
  const reducer = createCognitiveEpisodeReducer();
  assert.throws(() => reducer.advance({ ...e, obligations: [annotation] }), /INVALID_EPISODE_INPUT/);
  const span = text.slice(0, 512);
  applied(reducer, { ...e, inputs: [{ kind: 'selected-memory', ref: { id: 'actual-store-record', revision: 1 }, text: span }],
    obligations: [{ ...annotation, text: span }] });
  assert.throws(() => reducer.project({ text }), /INVALID_EPISODE_INPUT/);
  assert.equal(view(reducer, span).obligations[0]!.text, span);
});

test('V4 read then THINK retains a full-length native input without accessing private or public bodies', () => {
  const text = '这'.repeat(CHAT_HTTP_LIMITS.textUnits);
  for (const nativeInput of [liveInput(1, text), durableInput(1, text)]) {
    const reducer = createCognitiveEpisodeReducer(), base = event(1);
    const thinking: EpisodeCycleEvent = { ...base, inputs: [], contextRefs: [], nativeInput,
      cycle: { ...base.cycle, result: { kind: 'SELECTED', cycleId: base.cycle.cycleId,
        option: 'THINK', protocol: PRIVATE_NOTE_PROTOCOL, delivery: null } },
      receipt: { ...base.receipt, selection: 'SELECTED', choice: null, option: 'THINK' },
      get publicExpression(): never { throw new Error('THINK expression body accessed'); },
      get speech(): never { throw new Error('THINK speech body accessed'); } };
    Object.defineProperty(thinking, 'note', { get(): never { throw new Error('THINK private note accessed'); } });
    const episode = applied(reducer, thinking), output = view(reducer, '', 32, 16_384);
    assert.deepEqual(episode.antecedents.map(item => item.text), [text]);
    assert.deepEqual(output.antecedents.map(item => item.text), [text]);
    assert.equal(output.omittedAntecedents, 0);
    assert.equal(output.outcomes[0]!.choice, 'THINK'); assert.equal(output.outcomes[0]!.publicOffer, null);
  }
});

test('eight long native rounds obey the projection budget without truncation or eight complete turn claims', () => {
  const reducer = createCognitiveEpisodeReducer(), originals = new Map<string, string>();
  for (let ordinal = 1; ordinal <= 8; ordinal++) {
    const input = ordinal + '问'.repeat(CHAT_HTTP_LIMITS.textUnits - 1);
    const response = ordinal + '答'.repeat(CHAT_HTTP_LIMITS.textUnits - 1);
    const e = nativeTurn(ordinal, ordinal % 2 ? liveInput(ordinal, input) : durableInput(ordinal, input));
    const episode = applied(reducer, { ...e, publicExpression: { ...e.publicExpression!, text: response } });
    assert.deepEqual(episode.antecedents.map(item => item.text), [input, response]);
    originals.set(ordinal + ':taken-input', input); originals.set(ordinal + ':public-expression', response);
  }
  const output = view(reducer, '', 32, EPISODE_LIMITS.projectionBytes);
  assert.equal(output.throughOrdinal, 8); assert.equal(output.evictedEpisodes, 0);
  assert(output.antecedents.length > 0 && output.antecedents.length < 16);
  assert.equal(output.omittedAntecedents, 16 - output.antecedents.length);
  for (const item of output.antecedents) assert.equal(item.text, originals.get(item.ordinal + ':' + item.kind));
  const completeTurns = output.outcomes.filter(outcome => output.antecedents.some(item => item.ordinal === outcome.ordinal && item.kind === 'taken-input')
    && output.antecedents.some(item => item.ordinal === outcome.ordinal && item.kind === 'public-expression'));
  assert.equal(completeTurns.length, 0); // Two full texts alone exceed the maximum projection budget.
  assert(Buffer.byteLength(JSON.stringify(output)) <= EPISODE_LIMITS.projectionBytes);
  assert.deepEqual(output.dependencyRefs, []);
  const tight = reducer.project({ text: '', maxItems: 32, maxBytes: 1024 });
  if (tight.kind === 'EPISODE_CONTEXT') {
    assert.equal(tight.antecedents.length, 0); assert.equal(tight.omittedAntecedents, 16);
    assert.equal(tight.outcomes.length, 0); assert(Buffer.byteLength(JSON.stringify(tight)) <= 1024);
  } else assert(tight.minimumBytes > 1024);
});
