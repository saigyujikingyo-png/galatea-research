/** DEMO FAKE BODY (stands in for the edge host; not Core). Answers Core's link probe at once with its session and the
 * reading of each clock it uses, and executes Core's effector commands against the recorded timeline, answering with
 * v0.3 reports: the speaker's playback cursor, the chat tool's receipts and the reading result. Timing follows the
 * voice-local prototype's rules (reading 0.4 s + 12 units/s, typing 0.3 s + 20 units/s); speech to her that starts
 * while she speaks, types or reads interrupts that action, as on the real edge. */
import { codePoints, sliceCodePoints } from '../src/sensory-validation.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, LinkEchoRecord, LinkProbe, PlaybackRecord, ReadResultRecord, WriteReceiptRecord } from '../src/edge-percept-contract.ts';
import type { AdaptedRun } from './x22-edge-adapter.ts';

export type Scheduled = Readonly<{ t: number; record: PlaybackRecord | ReadResultRecord | WriteReceiptRecord }>;
export const FAKE_BODY_RATES = Object.freeze({ latency: 0.35, cjkPerSecond: 4.5, latinPerSecond: 13, reaction: 0.25,
  readBase: 0.4, readPerSecond: 12, typeBase: 0.3, typePerSecond: 20, deliveryAfter: 0.4 });

export function createFakeBody(run: AdaptedRun): Readonly<{ echo(probe: LinkProbe, now: number): LinkEchoRecord;
  effect(command: EffectorCommand, now: number): readonly Scheduled[] }> {
  let seq = 100_000;
  const r = FAKE_BODY_RATES;
  // Every clock the recorded body stamps its records with (the prototype uses one monotonic clock).
  const clocks = [...new Set(run.timeline.map(i => i.record.clock)), 'edge-mono'];
  const toHerStarts = run.timeline.flatMap(i => i.record.kind === 'observed' && i.record.addressed.value === 'to_her'
    && i.record.retain === 'text' ? [i.record.t_start] : []);
  const speechStart = (from: number, to: number): number | null => toHerStarts.find(s => s > from && s < to) ?? null;
  return Object.freeze({
    echo: (probe: LinkProbe, now: number): LinkEchoRecord => Object.freeze({ iface: EDGE_IFACE, kind: 'link_echo', body_id: run.body_id,
      session: run.session, seq: ++seq, nonce: probe.nonce, clocks: Object.freeze(Object.fromEntries(clocks.map(c => [c, now]))) }),
    effect: (command: EffectorCommand, now: number): readonly Scheduled[] => {
      // Every report echoes the command's nonce: that is what binds it to her command.
      const base = () => ({ iface: EDGE_IFACE, body_id: run.body_id, session: run.session, seq: ++seq, clock: 'edge-mono', nonce: command.nonce });
      const start = now + r.latency;
      if (command.kind === 'say') {
        const total = codePoints(command.text);
        const rate = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u.test(command.text) ? r.cjkPerSecond : r.latinPerSecond;
        const spokenEnd = start + total / rate, end = spokenEnd + 0.2, cut = speechStart(start, end);
        // The edge ducks and stops shortly after speech to her begins; past the last character nothing is lost.
        const cutAt = cut === null || cut + r.reaction >= spokenEnd ? null : cut + r.reaction;
        const tEnd = cutAt ?? end;
        const played = cutAt === null ? total : Math.max(0, Math.min(total - 1, Math.floor((cutAt - start) * rate)));
        return [{ t: tEnd, record: { ...base(), kind: 'playback', action: command.action, played_units: played, total_units: total,
          complete: played === total, interrupted_by: played === total ? null : 'speech_to_her', t_start: start, t_end: tEnd } }];
      }
      if (command.kind === 'write') {
        const end = start + r.typeBase + codePoints(command.text) / r.typePerSecond, cut = speechStart(start, end);
        if (cut !== null) return [{ t: cut, record: { ...base(), kind: 'write_receipt', action: command.action, state: 'unsent',
          delivery: null, why: 'speech_to_her_while_typing', typing_s: cut - start, t: cut } }];
        return [
          { t: end, record: { ...base(), kind: 'write_receipt', action: command.action, state: 'sent', delivery: 'UNKNOWN', why: null,
            typing_s: end - start, t: end } },
          { t: end + r.deliveryAfter, record: { ...base(), kind: 'write_receipt', action: command.action, state: 'sent',
            delivery: 'CLIENT_REPORTED_RECEIVED', why: null, typing_s: null, t: end + r.deliveryAfter } },
        ];
      }
      const item = run.devices.get(command.item);
      if (item === undefined) return [];
      const total = codePoints(item.text), remaining = total - command.from;
      const end = start + r.readBase + remaining / r.readPerSecond, cut = speechStart(start, end);
      const upto = cut === null ? total
        : command.from + Math.max(0, Math.min(remaining - 1, Math.floor((cut - start - r.readBase) * r.readPerSecond)));
      const tEnd = cut ?? end, part = sliceCodePoints(item.text, command.from, upto);
      return [{ t: tEnd, record: { ...base(), kind: 'read_result', action: command.action, device: item.device, item: item.item,
        sender_label: null, text: part === '' ? null : part, from: command.from, upto, total, complete: upto === total,
        read_s: tEnd - start, interrupted_by: upto === total ? null : 'speech_to_her', t_start: start, t_end: tEnd } }];
    },
  });
}
