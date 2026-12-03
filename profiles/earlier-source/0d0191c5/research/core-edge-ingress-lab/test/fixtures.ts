/** Synthetic v0.3 records and an in-memory Core assembly for the unit tests. No real data.
 *
 * Time in the tests: Core's fake clock starts at 1000 and moves only when a test moves it. makeCore links the body at
 * once: the echo says the body's `edge-mono` clock reads 100 at Core time 1000 (a zero round trip), so the default
 * records below (edge times 95-99.5) were observed a few Core seconds ago. A test that needs another edge time either
 * links again (`core.link`) or moves Core's clock. */
import { createCueReadCycle } from '../src/cue-read-cycle.ts';
import type { BrainPort, CycleRecord, DevTakeBeforeCall, DispatchResult } from '../src/cue-read-cycle.ts';
import type { PromptMessage } from '../src/cycle-prompt.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, LinkProbe } from '../src/edge-percept-contract.ts';
import { createEffectorLedgers } from '../src/effector-ledger.ts';
import type { ReadingRow, SaidRow, WrittenRow } from '../src/effector-ledger.ts';
import { createMemoryStore } from '../src/jsonl-store.ts';
import type { RecordStore } from '../src/jsonl-store.ts';
import type { EventEntry, HistoryEntry } from '../src/percept-history.ts';
import { createSensoryIngress } from '../src/sensory-ingress.ts';
import type { DevFault, IngressPolicy } from '../src/sensory-ingress.ts';

export const BODY = Object.freeze({ body_id: 'edge-test', label: 'test' });
export const SESSION = 's1';
let seq = 0, nonces = 0;
export const nextSeq = () => ++seq;
export const nextNonce = () => (++nonces).toString(16).padStart(32, '0');
type Commanded = { action: string; nonce: string };

export function heard(patch: Record<string, unknown> = {}): Record<string, unknown> {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY.body_id, session: SESSION, seq: nextSeq(),
    artifact: { asr: ['asr-a', 'asr-b'] }, label_ns: 'test-v0', calib: { confidence: 'calib-test', addressed: null },
    t_start: 95, t_end: 96.5, clock: 'edge-mono', clock_unc: 0.064, valid_until: null,
    content: '今天下午三点开会。', confidence: 0.82, alternatives: [{ content: '今天下午四点开会。', confidence: 0.15 }],
    lang: 'zh', affect_other: { label: 'NEUTRAL', calibrated: false }, events: ['Speech'], track_id: 'v1',
    speaker_hyp: { label: 'v1', confidence: 0.91 }, addressed: { value: 'to_her', confidence: 0.88 },
    retain: 'text', self_output: false, raw_ref: null, ...patch };
}
export function eventOnly(patch: Record<string, unknown> = {}): Record<string, unknown> {
  return heard({ addressed: { value: 'other', confidence: 0.93 }, retain: 'event_only', content: null, confidence: null,
    alternatives: [], ...patch });
}
export function arrival(patch: Record<string, unknown> = {}): Record<string, unknown> {
  return { iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY.body_id, session: SESSION, seq: nextSeq(), device: 'chat',
    item: 'msg-a', sender_label: '小林', t_arrival: 97, clock: 'edge-mono', size: 'short', ...patch };
}
export function readResult(command: Commanded & { device: string; item: string; from: number }, body: string, upto: number,
  patch: Record<string, unknown> = {}): Record<string, unknown> {
  const chars = [...body], part = chars.slice(command.from, upto).join('');
  return { iface: EDGE_IFACE, kind: 'read_result', body_id: BODY.body_id, session: SESSION, seq: nextSeq(), action: command.action,
    nonce: command.nonce, device: command.device, item: command.item, sender_label: '小林', text: part === '' ? null : part,
    from: command.from, upto, total: chars.length, complete: upto === chars.length, read_s: 0.4 + (upto - command.from) / 12,
    interrupted_by: upto === chars.length ? null : 'speech_to_her', t_start: 97, t_end: 97.4 + (upto - command.from) / 12,
    clock: 'edge-mono', ...patch };
}
export function playback(command: Commanded, total: number, played: number, patch: Record<string, unknown> = {}): Record<string, unknown> {
  return { iface: EDGE_IFACE, kind: 'playback', body_id: BODY.body_id, session: SESSION, seq: nextSeq(), action: command.action,
    nonce: command.nonce, played_units: played, total_units: total, complete: played === total,
    interrupted_by: played === total ? null : 'speech_to_her', t_start: 98, t_end: 99, clock: 'edge-mono', ...patch };
}
export function receipt(command: Commanded, state: string, delivery: string | null, why: string | null = null,
  patch: Record<string, unknown> = {}): Record<string, unknown> {
  return { iface: EDGE_IFACE, kind: 'write_receipt', body_id: BODY.body_id, session: SESSION, seq: nextSeq(), action: command.action,
    nonce: command.nonce, state, delivery, why, t: 99.5, clock: 'edge-mono', ...patch };
}
/** The body's answer to a link probe: its session and the reading of each clock. */
export const DEFAULT_CLOCKS = Object.freeze({ 'edge-mono': 100 });
export function linkEcho(probe: LinkProbe, patch: Record<string, unknown> = {}): Record<string, unknown> {
  return { iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY.body_id, session: SESSION, seq: nextSeq(), nonce: probe.nonce,
    clocks: DEFAULT_CLOCKS, ...patch };
}

/** Brain that returns queued decisions (V5 JSON) and records every prompt it was given. */
export function scriptedBrain(): BrainPort & { prompts: (readonly PromptMessage[])[]; queue: (string | Error)[] } {
  const prompts: (readonly PromptMessage[])[] = [], queue: (string | Error)[] = [];
  return { prompts, queue, complete: (messages: readonly PromptMessage[]) => {
    prompts.push(messages);
    const next = queue.shift() ?? silent();
    if (next instanceof Error) throw next;
    return next;
  } };
}
const z = (best: string) => ({ THINK: -2, RECALL: -2, SPEAK: best === 'SPEAK' ? 3 : -1, ASK: best === 'ASK' ? 3 : -2,
  ACT: best === 'ACT' ? 3 : -1, REST: -2, SILENT: best === 'SILENT' ? 1 : 0 });
export const silent = () => JSON.stringify({ version: 5, z: z('SILENT'), payloads: {} });
export const say = (text: string, lang?: string) => JSON.stringify({ version: 5, z: z('SPEAK'),
  payloads: { SPEAK: { mode: 'SAY', say: text, ...(lang === undefined ? {} : { lang }) } } });
export const write = (text: string) => JSON.stringify({ version: 5, z: z('SPEAK'), payloads: { SPEAK: { mode: 'WRITE', write: text } } });
export const both = (s: string, w: string) => JSON.stringify({ version: 5, z: z('SPEAK'), payloads: { SPEAK: { mode: 'BOTH', say: s, write: w } } });
export const readItem = (item: string) => JSON.stringify({ version: 5, z: z('ACT'), payloads: { ACT: { action: 'READ', item } } });

export type Stores = { history: RecordStore<HistoryEntry>; events: RecordStore<EventEntry>; said: RecordStore<SaidRow>;
  written: RecordStore<WrittenRow>; reading: RecordStore<ReadingRow>; cycles: RecordStore<CycleRecord>; faults: RecordStore<DevFault> };
export const memoryStores = (): Stores => ({ history: createMemoryStore(), events: createMemoryStore(), said: createMemoryStore(),
  written: createMemoryStore(), reading: createMemoryStore(), cycles: createMemoryStore(), faults: createMemoryStore() });

/** Core's clock for tests: starts at 1000 s and moves only when a test advances it. */
export function fakeClock(start = 1000) {
  let now = start;
  return Object.assign(() => now, { advance: (seconds: number) => { now += seconds; }, set: (t: number) => { now = t; } });
}
/** `link: false` starts with no link (a Core that just restarted, before the body answers a probe). `send` may return a
 * typed result or throw; by default every command is handed over. `clock` is Core's wall clock; `monotonic` (default:
 * the same fake, so the two move together) carries the proofs. */
export function makeCore(options: { stores?: Stores; policy?: Partial<IngressPolicy>; devTakeBeforeCall?: DevTakeBeforeCall;
  send?: (command: EffectorCommand) => DispatchResult | void; clock?: ReturnType<typeof fakeClock>;
  monotonic?: ReturnType<typeof fakeClock>;
  link?: false | Readonly<{ clocks?: Readonly<Record<string, number>>; session?: string }> } = {}) {
  const stores = options.stores ?? memoryStores();
  const clock = options.clock ?? fakeClock();
  const monotonic = options.monotonic ?? clock;
  const ledgers = createEffectorLedgers({ said: stores.said, written: stores.written, reading: stores.reading });
  const ingress = createSensoryIngress({ body: BODY, stores: { history: stores.history, events: stores.events }, ledgers, faults: stores.faults,
    clock, monotonic, ...(options.policy === undefined ? {} : { policy: options.policy }) });
  const brain = scriptedBrain(), sent: EffectorCommand[] = [];
  const cycle = createCueReadCycle({ body: BODY, ingress, ledgers, brain, cycles: stores.cycles, newNonce: nextNonce,
    effectors: { send: (c: EffectorCommand) => {
      const result = options.send?.(c) ?? 'handed_over';
      if (result === 'handed_over') sent.push(c);
      return result;
    } },
    ...(options.devTakeBeforeCall === undefined ? {} : { devTakeBeforeCall: options.devTakeBeforeCall }) });
  /** Probe the link and answer it as the body would (after `rtt` Core seconds). */
  const link = (clocks: Readonly<Record<string, number>> = DEFAULT_CLOCKS, session = SESSION, rtt = 0) => {
    const probe = ingress.probe();
    clock.advance(rtt);
    if (monotonic !== clock) monotonic.advance(rtt);
    return ingress.receive(linkEcho(probe, { clocks, session }));
  };
  if (options.link !== false) {
    const linked = link(options.link?.clocks, options.link?.session);
    if (linked.outcome !== 'ADMITTED') throw new Error('fixture link failed: ' + linked.code);
  }
  return { stores, history: ingress.history, ledgers, ingress, brain, sent, cycle, clock, monotonic, link };
}
export const userJson = (messages: readonly PromptMessage[]) => JSON.parse(messages[1]!.content) as {
  now: Record<string, unknown>; earlier: Record<string, unknown>[] };
