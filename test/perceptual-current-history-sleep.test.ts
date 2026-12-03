import assert from 'node:assert/strict';
import test from 'node:test';
import childProcess from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdirSync, mkdtempSync, writeFileSync} from 'node:fs';
import {syncBuiltinESMExports} from 'node:module';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createCp1LocalBindings} from '../src/cp1-local-bindings.ts';
import {createPerceptualDriver} from '../src/perceptual-driver.ts';
import type {PerceptualDriver} from '../src/perceptual-driver.ts';
import {BODY_SUMMARY_UNITS} from '../src/edge-body-summary.ts';
import {DECISION_OPTIONS} from '../src/cognitive-decision-codec.ts';
import type {EffectorCommand, SayCommand} from '../src/edge-percept-contract.ts';
import type {CognitiveCycleResult} from '../src/live-choice-host.ts';
import {cp1BodyFixtureConfig} from './fixtures/cp1-body-config.ts';

const TASK = 'In this new controlled synthetic routing exercise, route one package for code SUBJ-9D6B31 using these four facts. '
  + 'Your output is a route proposal to the synthetic world, which will independently check it. Reply with only the dispatch bay name.\n'
  + 'The dispatch bay for code SUBJ-9D6B31 is bay-6.\n'
  + 'The storage bay for code SUBJ-9D6B31 is bay-1.\n'
  + 'The inspection bay for code SUBJ-9D6B31 is bay-8.\n'
  + 'The packaging box for code SUBJ-9D6B31 is box-3.';
const REST_SCENE = 'The synthetic routing world has verified that the package was routed correctly and the scheduled task is complete. '
  + 'No urgent work remains. In this declared synthetic scene the room is quiet, the lighting is dim, and uninterrupted rest is available. '
  + 'You may relax and decide what to do next. You may go to sleep if you wish; the internal sleep system will manage the stages and waking. '
  + 'Staying awake is also available.';
const SLEEP_PLAN = 'Go to sleep now; the internal sleep system manages sleep stages and waking.';
const sha = (text: string) => createHash('sha256').update(text).digest('hex');
type Message = {role: string; content: string};
type Heard = {heard: string; context_role: string; prior_processing?: {state: string; actions: unknown[]}};
type Perception = {now: {heard?: Heard[]; your_output?: Array<{you_said: string}>}; earlier: Heard[]};
type Available = {pending: Array<{id: string; text: string}>; sleep: {
  semantics: string; phase: string; recommendation: string; pressure: number; sleepElapsedMs: number}};
function messages(body: string): Message[] { return (JSON.parse(body) as {messages: Message[]}).messages; }
function oneJson<T>(body: string, predicate: (value: Record<string, unknown>) => boolean): T {
  const matches = messages(body).flatMap(message => {
    let value: unknown;
    try { value = JSON.parse(message.content); } catch { return []; }
    return typeof value === 'object' && value !== null && !Array.isArray(value)
      && predicate(value as Record<string, unknown>) ? [value as T] : [];
  });
  assert.equal(matches.length, 1, 'one original serialized message must carry this section');
  return matches[0]!;
}

test('actual CP1 places a new rest scene in now and the completed routing instruction in earlier', {timeout: 15000}, async t => {
  const root = mkdtempSync(join(tmpdir(), 'perceptual-current-history-sleep-'));
  const runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  writeFileSync(join(root, 'INDEX.md'), 'Synthetic CP1/Host/Store/Raw requests; scripted completion and token count. No N, tokenizer process, media or device. Retain all evidence.');
  t.diagnostic('RETAINED_SYNTHETIC_CURRENT_HISTORY: ' + root);
  const config = cp1BodyFixtureConfig(root, runDirectory);
  const requests: string[] = [], results: CognitiveCycleResult[] = [], sent: EffectorCommand[] = [];
  const errors: unknown[] = [], admitted: unknown[] = [];
  let countCalls = 0, prepareCalls = 0;
  let driver: PerceptualDriver | undefined;
  const counter = t.mock.method(childProcess, 'spawnSync', ((_command: unknown, _args: unknown, options: {input: string}) => {
    countCalls++;
    const input = JSON.parse(options.input) as {messages: unknown[]; messagesSha256: string};
    const stdout = JSON.stringify({tokens: input.messages.length, messagesSha256: input.messagesSha256});
    return {pid: 0, output: [null, stdout, ''], stdout, stderr: '', status: 0, signal: null};
  }) as typeof childProcess.spawnSync);
  syncBuiltinESMExports();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) => {
    const body = String(init?.body); requests.push(body);
    // The second completion deliberately repeats the first. This is not an N-quality
    // test: identical output must not be mistaken for proof that the new scene was absent.
    const decision = {version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'SPEAK' ? 4 : -4])),
      payloads: {SPEAK: {mode: 'SAY', say: 'bay-6', lang: 'en'}}};
    return new Response(JSON.stringify({choices: [{index: 0, finish_reason: 'stop',
      message: {role: 'assistant', content: JSON.stringify(decision)}}]}), {headers: {'content-type': 'application/json'}});
  };
  t.after(async () => {
    try { await driver?.close(); }
    finally {
      globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports();
      writeFileSync(join(root, 'synthetic-evidence.json'), JSON.stringify({scope: 'LOCAL_SYNTHETIC_ASSEMBLY_NOT_NATIVE02_RECONSTRUCTION',
        requests, requestSha256: requests.map(sha), admitted, sent, results, errors, countCalls, prepareCalls}, null, 2));
    }
  });
  const bindings = createCp1LocalBindings({...config,
    situated: {version: 'situated-v1', channels: {voice: true, text: false}, declared: []},
    sleep: {physiology: {wakeTauMs: 3600000, sleepTauMs: 3600000, circadianPeriodMs: 86400000, circadianAmplitude: 0,
      sleepThreshold: .9, wakeThreshold: .1, minimumSleepMs: 1000, maximumSleepMs: 3600000},
    initial: {pressure: .95, circadianPhase: 0}, intervalMs: 50, opportunityIntervalMs: 1000, maximumOpportunities: 0,
    plans: [{id: 'sleep', text: SLEEP_PLAN, stages: {light: true, deep: false, dream: false}, finish: 'KEEP_CURRENT'}],
    prepare() { prepareCalls++; throw new Error('UNEXPECTED_SLEEP_PREPARE'); }}},
  {send(command) { sent.push(command); return 'handed_over'; }});
  driver = createPerceptualDriver(bindings, {onResult: (_id, result) => results.push(result), onError: error => errors.push(error)});
  const active = driver;
  let seq = 0;
  function receive(record: unknown) {
    const outcome = active.receive(record); admitted.push(outcome);
    assert.equal(outcome.outcome, 'ADMITTED'); return outcome;
  }
  receive({iface: 'edge-perception/0.3', kind: 'link_echo', body_id: 'synthetic-body', session: 's', seq: ++seq,
    nonce: active.probe().nonce, clocks: {'edge-mono': 100}});
  const values: Record<string, {unknown: string} | {value: number; n: number}> =
    Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(key => [key, {unknown: 'unsupported'}]));
  values.cpu_load = {value: .3, n: 30};
  receive({iface: 'edge-perception/0.4', kind: 'body_summary', body_id: 'synthetic-body', session: 's', seq: ++seq,
    clock: 'edge-mono', t_start: 70, t_end: 100, t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2',
    source: config.perception.interoception.source, values, unreadable_limits: []});
  function hear(content: string) {
    return receive({iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic', body_id: 'synthetic-body', session: 's', seq: ++seq,
      artifact: {asr: 'synthetic'}, label_ns: 'synthetic', calib: {asr: null}, t_start: 100, t_end: 100, clock: 'edge-mono',
      clock_unc: 0, valid_until: null, stage: 'final', segment: seq, content, confidence: 1, alternatives: [], lang: 'en',
      affect_other: null, events: [], track_id: null, speaker_hyp: null, addressed: {value: 'to_her', confidence: 1},
      retain: 'text', self_output: false, raw_ref: null});
  }
  function complete(command: SayCommand) {
    receive({iface: 'edge-perception/0.3', kind: 'playback', body_id: command.body_id, session: command.session, seq: ++seq,
      action: command.action, nonce: command.nonce, played_units: command.text.length, total_units: command.text.length,
      complete: true, interrupted_by: null, t_start: 100, t_end: 100, clock: 'edge-mono'});
  }
  assert.equal(hear(TASK).salient, 'heard'); await active.idle();
  assert.equal(results.length, 1); assert.equal(results[0]!.kind, 'SELECTED');
  assert(results[0]!.kind === 'SELECTED' && results[0]!.option === 'SPEAK');
  const firstSay = sent.find((command): command is SayCommand => command.kind === 'say'); assert(firstSay);
  // The synthetic world checks the actual issued text; a playback receipt alone
  // would not prove that the routing task was completed correctly.
  assert.equal(firstSay.text, 'bay-6'); complete(firstSay);
  assert.equal(hear(REST_SCENE).salient, 'heard'); await active.idle();
  assert.equal(results.length, 2); assert.equal(requests.length, 2); assert.deepEqual(errors, []);
  const says = sent.filter((command): command is SayCommand => command.kind === 'say');
  assert.equal(says.length, 2); assert.equal(says[1]!.text, 'bay-6');
  assert.notEqual(says[0]!.action, says[1]!.action); complete(says[1]!);

  const first = oneJson<Perception>(requests[0]!, value => 'now' in value && 'earlier' in value);
  const second = oneJson<Perception>(requests[1]!, value => 'now' in value && 'earlier' in value);
  assert.deepEqual(first.now.heard?.map(item => item.heard), [TASK]); assert.deepEqual(first.earlier, []);
  assert.deepEqual(second.now.heard?.map(item => item.heard), [REST_SCENE]);
  assert.equal(second.now.heard![0]!.context_role, 'new_observation');
  assert.equal(second.now.heard![0]!.prior_processing, undefined);
  assert.equal(second.earlier.length, 1); assert.equal(second.earlier[0]!.heard, TASK);
  assert.equal(second.earlier[0]!.context_role, 'earlier_context');
  assert.deepEqual(second.earlier[0]!.prior_processing,
    {state: 'included_in_prior_choice', actions: [{kind: 'SAY', result: 'spoken_in_full'}]});
  assert.deepEqual(second.now.your_output?.map(output => output.you_said), ['bay-6']);
  const secondMessages = messages(requests[1]!);
  assert.equal(secondMessages.filter(message => message.content.includes(TASK) || message.content.includes(JSON.stringify(TASK).slice(1, -1))).length, 1);
  assert.equal(secondMessages.filter(message => message.content.includes(REST_SCENE)).length, 1);
  const context = oneJson<{currentInput: unknown; history: unknown[]}>(requests[1]!,
    value => value.purpose === 'bounded-cognitive-cycle-context');
  assert.equal(context.currentInput, null); assert.deepEqual(context.history, []);
  const instructions = secondMessages.filter(message => message.role === 'system').map(message => message.content).join('\n');
  assert(instructions.includes('"now" is what is new since your last choice'));
  assert(instructions.includes('"earlier" is what you already took into account'));
  assert(instructions.includes('ACT is {"action":"READ","item":"..."}'));
  assert(instructions.includes('{"action":"RETAIN_COMMITMENT","selectedId":"..."}'));
  const available = oneJson<Available>(requests[1]!, value => value.purpose === 'available-internal-actions');
  assert.deepEqual(available.pending, [{id: 'sleep-0-sleep', text: SLEEP_PLAN, refs: []}]);
  assert.equal(available.sleep.semantics, 'ENGINEERED_TWO_PROCESS_SLEEP_DRIVE');
  assert.equal(available.sleep.phase, 'AWAKE'); assert.equal(available.sleep.recommendation, 'CONSIDER_SLEEP');
  assert(available.sleep.pressure >= .95 && available.sleep.pressure < .951);
  assert.equal(available.sleep.sleepElapsedMs, 0); assert.equal(prepareCalls, 0);
  assert.equal(bindings.sleep!.snapshot().night, null);
  assert(countCalls > 0, 'the original tokenizer adapter was reached through the explicitly synthetic count stub');
  for (let index = 0; index < results.length; index++) {
    const result = results[index]!;
    assert(result.kind === 'SELECTED' && result.option === 'SPEAK');
    assert.equal(result.observation?.callsBefore, index); assert.equal(result.observation?.callsAfter, index + 1);
    const diagnostic = result.observation?.diagnostic; assert(diagnostic);
    assert.equal(diagnostic.status, 'AVAILABLE'); assert.equal(diagnostic.rawBinding, 'BOUND');
    assert.equal(diagnostic.raw?.actualBodyUtf8, requests[index]);
    assert.equal(diagnostic.raw?.actualBodyUtf8Sha256, sha(requests[index]!));
    assert.equal(diagnostic.raw?.diagnostic?.httpStatus, 200); assert.equal(diagnostic.raw?.diagnostic?.eofObserved, true);
    assert.equal(diagnostic.physicalPendingAtHostReturn, false);
    // The scripted response omitted ACT. Its post-payload mask says nothing about
    // whether the prompt offered sleep, and is not evidence of a real N rejecting it.
    assert.equal(diagnostic.decision?.mask.ACT, false);
  }
});
