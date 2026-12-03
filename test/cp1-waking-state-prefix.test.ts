import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { firstClauseProtocol } from '../src/cognitive-first-clause.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import { BODY_SUMMARY_UNITS } from '../src/edge-body-summary.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import { SITUATED_LEGEND_FIELDS, SITUATED_LEGEND_CONVENTION, SITUATED_DATA_NOTE } from '../src/situated-context.ts';
import { captureSleepPhysiologyView } from '../src/sleep-physiology.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { wakingPhysiology } from './fixtures/waking-physiology.ts';

const partial = 'cobalt ribbon', expected = 'cobalt ribbon parcel', corrected = 'cancel yellow delivery';
const legend = [SITUATED_LEGEND_FIELDS, SITUATED_LEGEND_CONVENTION, SITUATED_DATA_NOTE].join('\n');
const protocol = { role: 'system', content: firstClauseProtocol(false) };
const tokens = [11, 17, 26], intents = ['parcel', 'cancel'];
const sha = (s: string) => createHash('sha256').update(s).digest('hex');
const nextTurn = () => new Promise<void>(done => setImmediate(done));
type Message = { role: string; content: string };
type Wire = { messages: Message[]; stream: boolean; return_token_ids?: boolean;
  vllm_xargs?: { response_preparation_tokens: number[] } };
function sse(events: unknown[]) {
  return new Response(events.map(value => 'data: ' + JSON.stringify(value) + '\n\n').join('') + 'data: [DONE]\n\n',
    { headers: { 'content-type': 'text/event-stream' } });
}

// Both request bodies are taken at the actual CP1 fetch boundary. Only the model
// transport and the offline tokenizer are replaced; the native sleep/driver/Host remain.
for (const scenario of ['unchanged', 'changed-state', 'corrected', 'not-ready', 'disabled'] as const) {
  test('original waking CP1 sends the current target after provisional state preparation: ' + scenario, async t => {
    const root = mkdtempSync(join(tmpdir(), 'cp1-state-prefix-')), run = join(root, 'run');
    mkdirSync(run);
    const base = cp1BodyFixtureConfig(root, run), sleep = wakingPhysiology();
    const counted: string[] = [], drafts: Wire[] = [], targets: Wire[] = [], sends: unknown[] = [];
    const tokenizer = t.mock.method(childProcess, 'spawnSync', ((command: string, _args: unknown, options: { input: string }) => {
      assert.equal(command, base.tokenizer.pythonPath);
      const request = JSON.parse(options.input), messages = JSON.stringify(request.messages);
      assert.equal(sha(messages), request.messagesSha256); counted.push(messages);
      const stdout = JSON.stringify({ tokens: request.messages.length, messagesSha256: request.messagesSha256 });
      return { pid: 0, status: 0, stderr: '', stdout, signal: null };
    }) as typeof childProcess.spawnSync);
    syncBuiltinESMExports();
    let release!: () => void;
    const draftPending = new Promise<void>(done => { release = done; });
    const fetchBefore = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
      assert.equal(String(url), base.http.endpoint);
      const body: Wire = JSON.parse(String(init?.body));
      if (body.return_token_ids) {
        drafts.push(body);
        if (scenario === 'not-ready') await draftPending;
        return sse([{ choices: [{ index: 0, delta: { content: 'PRIVATE_DRAFT_CANARY' }, token_ids: tokens, finish_reason: 'length' }] }]);
      }
      targets.push(body);
      const content = JSON.stringify({ stream_version: 1, head: { version: 6,
        z: DECISION_OPTIONS.map(o => o === 'SILENT' ? 4 : -4), payloads: {} }, tails: [] });
      return sse([{ id: 'synthetic-state-target', model: base.http.model, object: 'chat.completion.chunk',
        choices: [{ index: 0, delta: { content }, finish_reason: 'stop' }] }]);
    };
    t.after(() => { release(); globalThis.fetch = fetchBefore; tokenizer.mock.restore(); syncBuiltinESMExports(); });
    const live = createCp1LocalBindings({ ...base, sleep, decisionWire: 'first-clause-v1', promptLayout: 'stable-prefix',
      situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: ['Private identity canary.'] },
      auditoryPreparation: { endpoint: base.http.endpoint, model: base.http.model, targetKey: 'synthetic-state-prefix',
        maxTokens: base.http.maxTokens!, requestRecipe: base.http.requestRecipe!, visual: false, vocabularySize: 256,
        ...(scenario === 'disabled' ? {} : { statePrefix: true as const }),
        maxDraftTokens: 8, budgetMs: 20, computePrice: 0,
        branches: intents.map((intent, i) => ({ intent, anticipatedInput: i === 0 ? expected : corrected,
          estimatedSavedMs: i === 0 ? 80 : 0, estimatedPreparationMs: 2 })),
        examples: [{ intent: 'parcel', text: expected }, { intent: 'parcel', text: partial },
          { intent: 'cancel', text: corrected }, { intent: 'cancel', text: 'yellow cancel delivery' }] } },
    { send(command) { sends.push(command); return 'not_sent'; } });
    const results: CognitiveCycleResult[] = [], errors: string[] = [];
    const driver = createPerceptualDriver(live, { onResult: (_id, result) => results.push(result), onError: error => errors.push(error.code) });
    t.after(() => driver.close());
    const bodyId = base.perception.body.body_id, session = 'synthetic-state', clock = 'edge-mono';
    let seq = 0;
    const envelope = () => ({ iface: EDGE_IFACE, body_id: bodyId, session, seq: ++seq });
    assert.equal(driver.receive({ ...envelope(), kind: 'link_echo', nonce: driver.probe().nonce, clocks: { [clock]: 100 } }).outcome, 'ADMITTED');
    const values = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(key => [key,
      key === 'cpu_load' ? { value: .3, n: 30 } : { unknown: 'unsupported' }]));
    assert.equal(driver.receive({ ...envelope(), iface: 'edge-perception/0.4', kind: 'body_summary', clock,
      t_start: 70, t_end: 100, t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2',
      source: base.perception.interoception.source, values, unreadable_limits: [] }).outcome, 'ADMITTED');
    const initial = live.sleep!.snapshot().physiology;
    driver.advisory({ iface: 'auditory-provisional/1', kind: 'provisional', body_id: bodyId, session, job_id: 1, clock,
      speech_on: 99, t_audio_end: 100, t_observed: 100, source: 'sensevoice', text: partial, lang: 'en', addressed: 'unknown', ttl_ms: 8000 });
    await nextTurn(); await nextTurn();
    assert.equal(drafts.length, 1); assert.equal(targets.length, 0); assert.deepEqual(sends, []);
    if (scenario === 'changed-state') {
      // Tick the actual same owner before the final observation. Neither request fabricates a state tag.
      assert.equal(live.sleep!.tick(), false);
      assert.notEqual(live.sleep!.snapshot().physiology.pressure, initial.pressure);
    }
    const current = captureSleepPhysiologyView(live.sleep!.snapshot().physiology);
    const finalWords = scenario === 'corrected' ? corrected : expected;
    assert.equal(driver.receive({ ...envelope(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' },
      label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100, clock, clock_unc: 0, valid_until: null,
      stage: 'final', segment: seq, content: finalWords, confidence: .9, alternatives: [], lang: 'en', affect_other: null,
      events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text',
      self_output: false, raw_ref: null }).outcome, 'ADMITTED');
    await driver.idle();
    assert.deepEqual(errors, []); assert.equal(targets.length, 1); assert.equal(drafts.length, 1);
    assert.equal(results.length, 1);
    const result = results[0]!;
    assert(result.kind === 'SELECTED', JSON.stringify(result));
    assert.equal(result.option, 'SILENT');
    assert(result.observation); assert.equal(result.observation.callsAfter! - result.observation.callsBefore!, 1);
    assert.deepEqual(sends, []);
    const draft = drafts[0]!, target = targets[0]!, messages = target.messages;
    assert(counted.includes(JSON.stringify(messages)), 'full final messages entered the original token counter');
    const native = messages.find(m => m.content.includes('"new_observation"'));
    assert(native); assert(JSON.parse(native.content).now.heard.some((h: { heard: string }) => h.heard === finalWords));
    const actions = messages.find(m => m.content.includes('"purpose":"available-internal-actions"'));
    assert(actions);
    const heardSoFar = { now: { hearing: { heard_so_far: partial, stage: 'partial', addressed: 'unknown', lang: 'en', lang_source: 'text_guess' } },
      provisional_hypothesis: { intent: 'parcel', possible_continuation: expected,
        meaning: 'Unconfirmed possibility only, not final heard words, permission or a completed user turn.' } };
    assert.equal(draft.messages.at(-1)!.content, JSON.stringify(heardSoFar));
    assert(!JSON.stringify(draft.messages).includes('Private identity canary.'));
    assert(!JSON.stringify(draft.messages).includes('ownerEpoch'));
    assert(!JSON.stringify(messages).includes('PRIVATE_DRAFT_CANARY'));
    assert(!JSON.stringify(messages).includes('provisional_hypothesis'));
    if (scenario === 'corrected') assert(!JSON.stringify(messages).includes(expected));
    const oldFinalPrefix: RawTextMessage[] = [protocol as RawTextMessage, { role: 'system', content: legend }];
    const actionsData = JSON.parse(actions.content);
    if (scenario === 'disabled') {
      assert.equal(JSON.stringify(draft.messages), JSON.stringify([protocol, { role: 'user', content: JSON.stringify(heardSoFar) }]));
      assert.equal(JSON.stringify(messages.slice(0, 2)), JSON.stringify(oldFinalPrefix));
      assert.equal(JSON.parse(messages[2]!.content).purpose, 'bounded-cognitive-cycle-context');
      assert.equal(actions.content, JSON.stringify({ purpose: 'available-internal-actions', pending: actionsData.pending, sleep: current }));
    } else {
      const state = (s: typeof initial) => ({ role: 'user', content: JSON.stringify({ sleep: {
        semantics: s.semantics, phase: s.phase, recommendation: s.recommendation, pressure: s.pressure } }) });
      assert.deepEqual(draft.messages.slice(0, 3), [...oldFinalPrefix, state(initial)]);
      assert.deepEqual(messages.slice(0, 3), [...oldFinalPrefix, state(current)]);
      assert.equal(JSON.parse(messages[3]!.content).purpose, 'bounded-cognitive-cycle-context');
      const moved = JSON.parse(messages[2]!.content).sleep, remainder = actionsData.sleep;
      for (const key of Object.keys(moved)) assert(!Object.hasOwn(remainder, key));
      assert.deepEqual({ ...remainder, ...moved }, current, 'the original final sleep cut is losslessly partitioned');
    }
    if (scenario === 'unchanged' || scenario === 'disabled') assert.deepEqual(target.vllm_xargs?.response_preparation_tokens, tokens);
    else assert.equal(target.vllm_xargs, undefined);
    release(); await nextTurn();
    assert.equal(targets.length, 1); assert.equal(drafts.length, 1);
    const common = draft.messages.findIndex((message, i) => JSON.stringify(message) !== JSON.stringify(messages[i]));
    t.diagnostic(JSON.stringify({ scenario, commonMessages: common, commonJsonBytes: Buffer.byteLength(JSON.stringify(messages.slice(0, common))),
      commonSha256: sha(JSON.stringify(messages.slice(0, common))), draftPosts: drafts.length, targetPosts: targets.length,
      externalTokensSubmitted: target.vllm_xargs?.response_preparation_tokens.length ?? 0, result: result.option }));
  });
}
