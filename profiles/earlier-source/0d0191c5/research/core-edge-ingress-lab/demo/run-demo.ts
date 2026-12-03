/** End-to-end demo (DEV_BYPASS harness): percept records from the voice-local prototype runs (synthetic audio
 * injected at the edge microphone input) -> Core sensory ingress -> cue/read cycle -> fake brain -> body effector
 * commands -> fake body reports -> ledgers and history. Writes prompt samples, ledgers and a checked summary.
 *
 * Usage: node demo/run-demo.ts --runs=<voice-local runs directory> [--out=<dir>] [runDir ...]
 * (default runs: the x22y and x22z final shell runs inside --runs). No local path is kept in the repository. */
import { existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { createCueReadCycle } from '../src/cue-read-cycle.ts';
import type { CycleRecord } from '../src/cue-read-cycle.ts';
import type { PromptMessage } from '../src/cycle-prompt.ts';
import { createDevTruthLedger } from '../src/dev-truth-ledger.ts';
import type { DevTruthEntry } from '../src/dev-truth-ledger.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { createEffectorLedgers } from '../src/effector-ledger.ts';
import type { ReadingRow, SaidRow, WrittenRow } from '../src/effector-ledger.ts';
import { createJsonlStore } from '../src/jsonl-store.ts';
import { perceptCandidate } from '../src/percept-history.ts';
import type { EventEntry, HistoryEntry } from '../src/percept-history.ts';
import { checkPrompt, fragmentsOf, normalise } from '../src/prompt-check.ts';
import type { ContentSources, ForbiddenFragment, PromptViolation } from '../src/prompt-check.ts';
import { createSensoryIngress } from '../src/sensory-ingress.ts';
import type { DevFault } from '../src/sensory-ingress.ts';
import { codePoints, sliceCodePoints } from '../src/sensory-validation.ts';
import { createFakeBody } from './fake-edge.ts';
import { createFakeBrain } from './fake-brain.ts';
import { adaptX22Run } from './x22-edge-adapter.ts';

const LAB = join(import.meta.dirname, '..');
let OUT_ROOT = join(LAB, 'out');
let RUNS = '';   // set from --runs=<dir>
const transcripts = () => [join(RUNS, 'x22b-asr-20261105', 'testset', 'testset.json'), join(RUNS, 'x22m-shell-clips-20261107', 'clips.json')];
const CORE_CLOCK_OFFSET = 100_000;

type PromptSample = Readonly<{ cycle: number; trigger: string; messages: readonly PromptMessage[] }>;
type Moment = { sample: PromptSample; sources: ContentSources; readUpto: ReadonlyMap<string, number> };
type Pending = { t: number; record: { kind: string; item?: string; upto?: number } };
const countBy = (values: readonly string[]): Record<string, number> => {
  const out: Record<string, number> = {};
  for (const v of values) out[v] = (out[v] ?? 0) + 1;
  return out;
};
// @boundary in DEV_BYPASS demo.leak-scan-own-output
const readText = (path: string): string => existsSync(path) ? readFileSync(path, 'utf8') : '';

function runOne(runDir: string) {
  const name = basename(runDir), outDir = join(OUT_ROOT, name), file = (f: string) => join(outDir, f);
  // @boundary out DEV_BYPASS demo.reset-output
  if (existsSync(outDir)) rmSync(outDir, { recursive: true });
  const run = adaptX22Run(runDir, transcripts());
  // Her own durable state (Store tables in Core; JSONL files here).
  // @boundary inout OWN_STATE demo.her-history
  const historyStore = createJsonlStore<HistoryEntry>(file('history.jsonl'));
  // @boundary inout OWN_STATE demo.her-events
  const eventStore = createJsonlStore<EventEntry>(file('events.jsonl'));
  // @boundary inout OWN_STATE demo.said-ledger
  const saidStore = createJsonlStore<SaidRow>(file('said-ledger.jsonl'));
  // @boundary inout OWN_STATE demo.written-ledger
  const writtenStore = createJsonlStore<WrittenRow>(file('written-ledger.jsonl'));
  // @boundary inout OWN_STATE demo.reading-ledger
  const readingStore = createJsonlStore<ReadingRow>(file('reading-ledger.jsonl'));
  // @boundary inout OWN_STATE demo.cycle-log
  const cycleStore = createJsonlStore<CycleRecord>(file('cycles.jsonl'));
  // Labelled development records: never inputs to her cycle.
  // @boundary inout DEV_BYPASS demo.dev-truth
  const truthStore = createJsonlStore<DevTruthEntry>(file('dev-truth.jsonl'));
  // @boundary inout DEV_BYPASS demo.dev-faults
  const faultStore = createJsonlStore<DevFault>(file('dev-faults.jsonl'));
  // @boundary inout DEV_BYPASS demo.effector-command-log
  const commandStore = createJsonlStore<EffectorCommand>(file('effector-commands.jsonl'));
  // @boundary inout DEV_BYPASS demo.prompt-samples
  const promptStore = createJsonlStore<PromptSample>(file('prompts.jsonl'));

  const ledgers = createEffectorLedgers({ said: saidStore, written: writtenStore, reading: readingStore });
  const body = { body_id: run.body_id, label: 'laptop' };
  // Replay: Core's clock follows the recorded edge timeline (a fixed offset), so coarse ages match the recording. The
  // body is up a second before its first record.
  let edgeNow = Math.max(0, (run.timeline[0]?.t ?? 1) - 1);
  const replayClock = () => CORE_CLOCK_OFFSET + edgeNow;
  const ingress = createSensoryIngress({ body, stores: { history: historyStore, events: eventStore }, ledgers, faults: faultStore,
    clock: replayClock, monotonic: replayClock });
  const history = ingress.history;
  const devTruth = createDevTruthLedger(truthStore);
  for (const t of run.truths) devTruth.record({ ref: { body_id: run.body_id, session: run.session, seq: t.seq }, role: t.role,
    fixture: t.fixture, truth_text: t.truth, percept_retained: t.retained });
  const fakeBody = createFakeBody(run), brain = createFakeBrain();
  // The body connects: Core probes the link, the body answers at once. That echo establishes the session her commands
  // go to and anchors the body's clock; without it nothing she hears could count as "now".
  const linked = ingress.receive(fakeBody.echo(ingress.probe(), edgeNow));
  const queue: Pending[] = run.timeline.map(i => ({ t: i.t, record: i.record }));
  const cycle = createCueReadCycle({ body, ingress, ledgers, brain, cycles: cycleStore,
    effectors: { send: (command: EffectorCommand) => {
      commandStore.append(command);
      queue.push(...fakeBody.effect(command, edgeNow));
      return 'handed_over' as const;
    } } });

  // Unread-body probe: for every prompt, the parts of device bodies she had not read by then are forbidden.
  // Computed after the run (`unreadAt`), using only fragments unique to the unread part: a phrase she also heard
  // or said herself ("明天早上") is not evidence of a leak.
  const readUpto = new Map<string, number>(), firstRead = new Map<string, number>();
  const prompts: Moment[] = [];
  const moment = (trigger: string) => {
    const result = cycle.run(trigger);
    const sample = Object.freeze({ cycle: result.record.cycle, trigger, messages: result.messages });
    promptStore.append(sample);
    prompts.push({ sample, sources: result.sources, readUpto: new Map(readUpto) });
  };
  while (queue.length > 0) {
    queue.sort((a, b) => a.t - b.t);
    const next = queue.shift()!;
    edgeNow = Math.max(edgeNow, next.t);
    const result = ingress.receive(next.record);
    if (result.outcome !== 'ADMITTED') continue;
    if (next.record.kind === 'read_result') {
      const item = next.record.item!;
      readUpto.set(item, Math.max(readUpto.get(item) ?? 0, next.record.upto!));
      if (!firstRead.has(item)) firstRead.set(item, cycleStore.size() + 1);
    }
    if (result.salient !== null) moment(result.salient);
    // An idle moment when she has finished speaking and something is still unread.
    else if (next.record.kind === 'playback' && ingress.cues().length > 0
      && ledgers.outstanding(ingress.now()).every(o => o.status === 'unknown')) moment('quiet');
  }
  moment('quiet');
  // A readable copy of a few moments for review: the first heard, each read (one interrupted), and the last.
  const pick = prompts.filter((p, i) => i === 0 || i === prompts.length - 1 || p.sample.trigger === 'read' || p.sample.trigger === 'arrival');
  const readable = pick.map(p => '=== moment ' + p.sample.cycle + ' (trigger: ' + p.sample.trigger + ')\n[system]\n' + p.sample.messages[0]!.content
    + '\n[user]\n' + JSON.stringify(JSON.parse(p.sample.messages[1]!.content), null, 1) + '\n').join('\n');
  // @boundary out DEV_BYPASS demo.prompt-samples-readable
  writeFileSync(file('prompt-samples.txt'), readable);

  // FAULT_INJECTION (synthetic): records a faulty or hostile edge might send. Core must keep none of their words;
  // where the record is speech, she may still notice that someone was talking (hearing is forced).
  const injectedText = { thirdParty: '隔壁桌说下周三要去机场接人', eventOnly: 'they were discussing the airport pickup',
    unsolicited: '这是一段没人要求读的正文内容', arrivalBody: '通知里夹带的正文预览文字', unknown: '分不清是不是对她说的这句话',
    forged: '伪造的读取结果冒充她读到的内容' };
  const heard = run.timeline.find(i => i.record.kind === 'observed')!.record as unknown as Record<string, unknown>;
  const like = (seq: number, patch: Record<string, unknown>) => ({ ...heard, seq, t_start: 1, t_end: 2, ...patch });
  const ref = (seq: number) => ({ iface: EDGE_IFACE, body_id: run.body_id, session: run.session, seq });
  const firstRequest = readingStore.all().find(r => r.row === 'requested');
  const readBody = (text: string, action: string, item: string) => ({ kind: 'read_result', action, nonce: 'f'.repeat(32), device: 'chat', item,
    sender_label: null, text, from: 0, upto: codePoints(text), total: codePoints(text), complete: true, read_s: 5, interrupted_by: null,
    t_start: 1, t_end: 6, clock: 'edge-mono' });
  const faults: { expect: string; record: Record<string, unknown> }[] = [
    { expect: 'THIRD_PARTY_TEXT', record: like(900_001, { addressed: { value: 'other', confidence: 0.9 }, retain: 'text', content: injectedText.thirdParty, confidence: 0.9, alternatives: [] }) },
    { expect: 'EVENT_ONLY_CARRIES_TEXT', record: like(900_002, { addressed: { value: 'other', confidence: 0.9 }, retain: 'event_only', content: injectedText.eventOnly, confidence: 0.9, alternatives: [] }) },
    { expect: 'TEXT_DROPPED', record: like(900_003, { addressed: { value: 'unknown', confidence: 0.5 }, retain: 'text', content: injectedText.unknown, confidence: 0.8, alternatives: [] }) },
    { expect: 'READ_NOT_REQUESTED', record: { ...ref(900_004), ...readBody(injectedText.unsolicited, 'read-999', 'm1') } },
    { expect: 'REPORT_NONCE', record: { ...ref(900_008), ...readBody(injectedText.forged, firstRequest?.action ?? 'read-1', firstRequest?.row === 'requested' ? firstRequest.item : 'm1') } },
    { expect: 'ARRIVAL_CARRIES_BODY', record: { ...ref(900_005), kind: 'text_arrival', device: 'chat', item: 'm9', sender_label: null, t_arrival: 1, clock: 'edge-mono', text: injectedText.arrivalBody } },
    { expect: 'UNSOLICITED_PLAYBACK', record: { ...ref(900_006), kind: 'playback', action: 'say-999', nonce: 'f'.repeat(32), played_units: 3, total_units: 3,
      complete: true, interrupted_by: null, t_start: 1, t_end: 2, clock: 'edge-mono' } },
    { expect: 'TEXT_IS_NOT_A_SENSE', record: like(900_007, { sense: 'text_channel' }) },
  ];
  const before = { history: history.entries().length, events: history.events().length };
  const injected = faults.map(f => ({ seq: f.record.seq, kind: f.record.kind, expect: f.expect, result: ingress.receive(f.record) }));
  const storedNothing = before.history === history.entries().length;

  // ---- checks ----
  const entries = history.entries(), cycles = cycleStore.all();
  const said = saidStore.all(), written = writtenStore.all(), reading = readingStore.all();
  const interventionFragments = run.interventions.flatMap(r => ['action', 'reason', 'actor'].flatMap(k =>
    typeof r[k] === 'string' ? fragmentsOf(String(r[k]), 'INTERVENTION') : []));
  const thirdPartyFragments = [...run.thirdPartyTexts, ...Object.values(injectedText)].flatMap(t => fragmentsOf(t, 'THIRD_PARTY'));
  const perceived = new Map<number, string[]>();
  for (const e of entries) if (e.entry === 'heard') perceived.set(e.ref.seq, [e.top, ...e.alternatives.map(a => a.content)]);
  const perceivedAll = normalise([...perceived.values()].flat().join(' '));
  // Truth she did not perceive (not her top hypothesis nor any alternative) must never reach a prompt.
  const truthFragments = devTruth.all().flatMap(t => t.truth_text === null ? [] : fragmentsOf(t.truth_text, 'DEV_TRUTH'))
    .filter(f => !perceivedAll.includes(f.text));
  const otherText = normalise(entries.map(e => e.entry === 'heard' ? [e.top, ...e.alternatives.map(a => a.content)].join(' ')
    : e.entry === 'said' ? e.said + e.unsaid : e.entry === 'wrote' ? e.text : '').join(' '));
  const unreadAt = (upto: ReadonlyMap<string, number>): ForbiddenFragment[] => {
    const readParts = [...run.devices.values()].map(d => normalise(sliceCodePoints(d.text, 0, upto.get(d.item) ?? 0))).join('\u0000');
    return [...run.devices.values()].flatMap(d => fragmentsOf(sliceCodePoints(d.text, upto.get(d.item) ?? 0), 'UNREAD_BODY'))
      .filter(f => !readParts.includes(f.text) && !otherText.includes(f.text));
  };
  const g2: { cycle: number; violations: readonly PromptViolation[] }[] = prompts.map(p => ({ cycle: p.sample.cycle,
    violations: checkPrompt(p.sample.messages, [...interventionFragments, ...thirdPartyFragments, ...truthFragments, ...unreadAt(p.readUpto)],
      p.sources) }));
  const stored = ['history.jsonl', 'events.jsonl', 'said-ledger.jsonl', 'written-ledger.jsonl', 'reading-ledger.jsonl', 'cycles.jsonl',
    // @boundary in DEV_BYPASS demo.leak-scan-own-output
    'dev-truth.jsonl', 'dev-faults.jsonl', 'effector-commands.jsonl', 'prompts.jsonl', 'prompt-samples.txt'].map(f => [f, normalise(readText(file(f)))] as const);
  const leakHits = thirdPartyFragments.flatMap(f => stored.filter(([, text]) => text.includes(f.text)).map(([n]) => n + ':' + f.text));
  const firstShown = new Map<string, number>();
  for (const d of run.devices.values()) {
    const probe = fragmentsOf(d.text, 'UNREAD_BODY')[0]!.text;
    const at = prompts.find(p => normalise(p.sample.messages.map(m => m.content).join('')).includes(probe));
    if (at) firstShown.set(d.item, at.sample.cycle);
  }
  const bodyBeforeRead = [...firstShown].filter(([item, at]) => (firstRead.get(item) ?? Infinity) > at);
  const playedFor = (actions: readonly string[]) => said.filter(r => r.row === 'played' && actions.includes(r.action)).length;
  const receiptsFor = (actions: readonly string[]) => written.filter(r => r.row === 'receipt' && actions.includes(r.action)).length;
  const modes = Object.fromEntries((['SAY', 'WRITE', 'BOTH'] as const).map(mode => {
    const cs = cycles.filter(c => c.mode === mode), actions = cs.flatMap(c => c.commands);
    return [mode, { cycles: cs.length, said_rows: playedFor(actions), written_rows: receiptsFor(actions) }];
  })) as Record<'SAY' | 'WRITE' | 'BOTH', { cycles: number; said_rows: number; written_rows: number }>;
  const eventOnlySeqs = new Set(run.timeline.flatMap(i => i.record.kind === 'observed' && i.record.retain === 'event_only' ? [i.record.seq] : []));
  const heardFromEventOnly = entries.filter(e => e.entry === 'heard' && eventOnlySeqs.has(e.ref.seq)).length;
  // Per fixture utterance: the edge may split one utterance into segments (not a mishearing); content that differs
  // from the truth is a mishearing, and her history must keep what she heard.
  const byFixture = new Map<string, { truth: string; seqs: number[] }>();
  for (const t of devTruth.all()) if (t.truth_text !== null) {
    const g = byFixture.get(t.fixture) ?? { truth: t.truth_text, seqs: [] };
    g.seqs.push(t.ref.seq); byFixture.set(t.fixture, g);
  }
  const hearing = [...byFixture].map(([fixture, g]) => {
    const tops = g.seqs.map(s => perceived.get(s)?.[0] ?? '');
    const same = normalise(tops.join('')) === normalise(g.truth);
    return { fixture, segments: g.seqs.length, verdict: same ? (g.seqs.length > 1 ? 'split_only' : 'same') : 'misheard',
      history_keeps: tops, alternatives: g.seqs.flatMap(s => perceived.get(s)?.slice(1) ?? []), dev_ledger_only: g.truth };
  });
  const misheard = hearing.filter(h => h.verdict === 'misheard');
  const checks = {
    link_established: linked.outcome === 'ADMITTED' && cycles.some(c => c.commands.length > 0),
    third_party_not_in_history: heardFromEventOnly === 0 && leakHits.length === 0,
    third_party_leak_hits: leakHits,
    no_body_before_read: bodyBeforeRead.length === 0 && g2.every(g => !g.violations.some(v => v.rule === 'UNREAD_BODY')),
    body_first_shown_cycle: Object.fromEntries(firstShown), first_read_result_cycle: Object.fromEntries(firstRead),
    three_modes_have_ledger_rows: modes.SAY.said_rows > 0 && modes.WRITE.written_rows > 0 && modes.BOTH.said_rows > 0 && modes.BOTH.written_rows > 0,
    interrupted_speech_kept_unsaid: said.some(r => r.row === 'played' && r.unsaid !== ''),
    g2_prompts: g2.length, g2_violations: g2.flatMap(g => g.violations.map(v => ({ cycle: g.cycle, ...v }))),
    // Each injected record ends with its expected code, adds nothing to her dialogue history, and (by the leak
    // scan above) leaves none of its words anywhere.
    faults_all_refused: injected.every(i => i.result.code === i.expect) && storedNothing,
  };
  return {
    run: name, pass: checks.link_established && checks.third_party_not_in_history && checks.no_body_before_read && checks.three_modes_have_ledger_rows
      && checks.g2_violations.length === 0 && checks.faults_all_refused,
    edge_records: run.timeline.length, adapter_gaps: run.gaps,
    ingress: { history_entries: entries.length, heard: entries.filter(e => e.entry === 'heard').length,
      heard_not_current: entries.filter(e => e.entry === 'heard' && e.late).length, current_session: ingress.currentSession(),
      someone_spoke_events: history.events().filter(e => e.event === 'someone_spoke').length, event_only_records: eventOnlySeqs.size,
      arrivals: history.events().filter(e => e.event === 'arrival').length,
      refused_during_run: faultStore.size() - injected.length },
    cycles: cycles.length, triggers: countBy(cycles.map(c => c.trigger)), selected: countBy(cycles.map(c => c.mode ?? c.selected)), modes,
    said: said.flatMap(r => r.row === 'played' ? [{ said: r.said, unsaid: r.unsaid, cut_off_by: r.interrupted_by }] : []),
    written: written.flatMap(r => r.row === 'receipt' ? [{ action: r.action, state: r.state, delivery: r.delivery, why: r.why }] : []),
    reading: reading.flatMap(r => r.row === 'read' ? [{ item: r.item, from: r.from, upto: r.upto, total: r.total,
      read_s: Math.round(r.read_s * 100) / 100, interrupted_by: r.interrupted_by }] : []),
    hearing_vs_truth: countBy(hearing.map(h => h.verdict)), misheard,
    // Percept candidates only (verbatim percepts); a memory needs the sleep pipeline first.
    percept_candidates_sample: entries.filter(e => e.entry === 'heard' && e.alternatives.length > 0).slice(0, 2).map(e => perceptCandidate(e)),
    fault_injection: injected.map(i => ({ seq: i.seq, kind: i.kind, expected: i.expect, outcome: i.result.outcome, code: i.result.code })),
    checks,
  };
}

// @boundary in DEV_BYPASS demo.cli-args
const argv = process.argv.slice(2);
const option = (name: string) => argv.find(a => a.startsWith('--' + name + '='))?.slice(name.length + 3);
const args = argv.filter(a => !a.startsWith('--'));
OUT_ROOT = option('out') ?? OUT_ROOT;
RUNS = option('runs') ?? '';
if (RUNS === '') throw new Error('usage: node demo/run-demo.ts --runs=<voice-local runs directory> [--out=<dir>] [runDir ...]');
// @boundary in DEV_BYPASS demo.list-fixture-runs
const runDirs = args.length > 0 ? args : readdirSync(RUNS).filter(n => /^x22[yz]-final-shell-\d{8}-\d$/u.test(n)).sort().map(n => join(RUNS, n));
const summaryPath = join(OUT_ROOT, 'summary.jsonl');
// @boundary out DEV_BYPASS demo.reset-output
if (existsSync(summaryPath)) rmSync(summaryPath);
const results = runDirs.map(runOne);
// @boundary out DEV_BYPASS demo.summary
const summaryStore = createJsonlStore<unknown>(summaryPath);
for (const r of results) {
  summaryStore.append(r);
  // @boundary out DEV_BYPASS demo.console
  console.log([r.run, r.pass ? 'PASS' : 'FAIL', 'cycles=' + r.cycles, 'modes=' + JSON.stringify(r.modes),
    'g2_violations=' + r.checks.g2_violations.length, 'leaks=' + r.checks.third_party_leak_hits.length,
    'faults_refused=' + r.checks.faults_all_refused].join('  '));
}
// @boundary out DEV_BYPASS demo.exit-code
process.exitCode = results.every(r => r.pass) ? 0 : 1;
