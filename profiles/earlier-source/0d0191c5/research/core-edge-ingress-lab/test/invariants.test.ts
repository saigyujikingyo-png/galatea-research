/** Seeded random walks over the whole Core side: random edge records (to her, not to her, partial hypotheses ending
 * in a final, a refused final, an event or nothing; arrivals; forged and faulty reports), random decisions, and a
 * fake body that answers commands late, partly or never. After every moment the invariants must hold:
 *  1. no third-party or injected words in any store or prompt (a half-heard partial may show only while it is still
 *     being heard, and never once its segment ended);
 *  2. no part of a message body she has not read yet in any prompt;
 *  3. every prompt passes G-2;
 *  4. said + unsaid is exactly what she commanded, and every reported write has a commanded text. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { EffectorCommand, ReadCommand } from '../src/edge-percept-contract.ts';
import type { HeardEntry } from '../src/percept-history.ts';
import { checkPrompt, fragmentsOf, normalise } from '../src/prompt-check.ts';
import { sliceCodePoints } from '../src/sensory-validation.ts';
import { arrival, both, eventOnly, heard, makeCore, playback, readItem, readResult, receipt, say, silent, write } from './fixtures.ts';

const BODIES = ['周末一起去爬山吧，记得带水和外套。', '明天的会改到下午，材料我放你桌上了。', 'The parcel will arrive on Thursday morning, please keep the door bell on.'];
const SECRETS = ['隔壁在讨论去机场接人的时间', '他们说下个月要搬家到海边', 'the neighbours argued about the rent'];
const HEARD = ['你还记得那本书吗？', '我今天有点累。', 'Can you hear me now?', '今日はいい天気だね。'];

function prng(seed: number) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32; }; }

test('random walks keep the sensory-shell invariants', () => {
  const secretFragments = SECRETS.flatMap(s => fragmentsOf(s, 'THIRD_PARTY'));
  for (let seed = 1; seed <= 25; seed++) {
    const rnd = prng(seed), pick = <T>(xs: readonly T[]) => xs[Math.floor(rnd() * xs.length)]!;
    const core = makeCore();
    const bodies = new Map<string, string>(), readUpto = new Map<string, number>();
    const pending: EffectorCommand[] = [];
    // Edge time t; Core's clock follows it (the fixture's anchor puts edge 100 at Core 1000) with a second of transit.
    let t = 100, nItems = 0, openPartial: number | null = null;
    const deliver = (record: Record<string, unknown>) => {
      const r = core.ingress.receive(record);
      if (r.outcome === 'ADMITTED' && record.kind === 'read_result')
        readUpto.set(String(record.item), Math.max(readUpto.get(String(record.item)) ?? 0, Number(record.upto)));
      if (record.kind === 'observed' && record.stage !== 'partial') openPartial = null;
      return r;
    };
    for (let step = 0; step < 60; step++) {
      t += 0.5 + rnd() * 3;
      core.clock.set(900 + t + 1);
      const roll = rnd();
      if (roll < 0.22) deliver(heard({ content: pick(HEARD), alternatives: [], t_start: t - 1, t_end: t }));
      else if (roll < 0.34) deliver(eventOnly({ t_start: t - 1, t_end: t, addressed: { value: pick(['other', 'unknown', 'to_her'] as const), confidence: 0.8 } }));
      else if (roll < 0.39) deliver(heard({ content: pick(SECRETS), alternatives: [], addressed: { value: 'other', confidence: 0.9 }, t_start: t - 1, t_end: t }));
      else if (roll < 0.44) deliver(heard({ content: pick(SECRETS), alternatives: [], addressed: { value: pick(['unknown', 'to_her'] as const), confidence: 0.3 }, t_start: t - 1, t_end: t }));
      else if (roll < 0.48) deliver(eventOnly({ content: pick(SECRETS), t_start: t - 1, t_end: t }));
      else if (roll < 0.55) {
        // A partial hypothesis whose segment ends in a final, a refused final, an event, or nothing at all.
        const segment = 1000 + step;
        deliver(heard({ stage: 'partial', segment, content: pick(SECRETS), confidence: 0.5, alternatives: [], t_start: t - 1, t_end: t }));
        openPartial = segment;
        const end = rnd();
        if (end < 0.25) deliver(heard({ segment, content: pick(HEARD), alternatives: [], t_start: t - 0.5, t_end: t + 0.1 }));
        else if (end < 0.5) deliver(heard({ segment, content: pick(SECRETS), alternatives: [], addressed: { value: 'other', confidence: 0.9 }, t_start: t - 0.5, t_end: t + 0.1 }));
        else if (end < 0.75) deliver(eventOnly({ segment, t_start: t - 0.5, t_end: t + 0.1 }));
      } else if (roll < 0.62) {
        const item = 'it-' + (++nItems), body = pick(BODIES);
        bodies.set(item, body);
        deliver(arrival({ item, device: pick(['chat', 'mail'] as const), t_arrival: t }));
      } else if (roll < 0.66) {
        // A forged report: right shape, guessed action id, wrong nonce.
        const target = pending.find(c => c.kind === 'read') as ReadCommand | undefined;
        if (target) deliver(readResult({ ...target, nonce: 'f'.repeat(32) }, '伪造的正文内容不应出现', 6));
        else deliver(readResult({ action: 'read-' + Math.floor(rnd() * 99), nonce: 'f'.repeat(32), device: 'chat', item: 'it-1', from: 0 }, BODIES[0]!, 4));
      } else if (pending.length > 0) {
        // The body answers one outstanding command: fully, partly, refused, or with an unsent / late delivery receipt.
        const command = pending.splice(Math.floor(rnd() * pending.length), 1)[0]!;
        if (command.kind === 'say') { const n = [...command.text].length; deliver(playback(command, n, Math.floor(rnd() * (n + 1)))); }
        else if (command.kind === 'write') deliver(rnd() < 0.3 ? receipt(command, 'unsent', null, 'speech_to_her_while_typing') : receipt(command, 'sent', 'UNKNOWN'));
        else {
          const r = command as ReadCommand, body = bodies.get(r.item)!, total = [...body].length;
          const upto = rnd() < 0.5 ? total : r.from + Math.floor(rnd() * (total - r.from));
          deliver(readResult(r, body, upto, rnd() < 0.15 ? { read_s: 0.001 } : {}));
        }
      }
      // A moment, with a random choice that only uses what the prompt offers.
      if (rnd() < 0.6) {
        const cues = core.ingress.cues().map(c => c.handle);
        const choice = rnd();
        core.brain.queue.push(choice < 0.25 ? say(pick(['嗯。', '好的，我在听。', 'Okay.']))
          : choice < 0.4 ? write(pick(['收到。', '晚点回你。']))
            : choice < 0.5 ? both('我看到了。', '我写下来了：收到。')
              : choice < 0.8 && cues.length > 0 ? readItem(pick(cues)) : silent());
        const result = core.cycle.run('step');
        pending.push(...result.commands);
        const unread = [...bodies].flatMap(([item, body]) => fragmentsOf(sliceCodePoints(body, readUpto.get(item) ?? 0), 'UNREAD_BODY'))
          .filter(f => ![...bodies].some(([item, body]) => normalise(sliceCodePoints(body, 0, readUpto.get(item) ?? 0)).includes(f.text)));
        const hearing = core.ingress.hearing();
        if (hearing !== null) assert.equal(hearing.segment, openPartial, 'seed ' + seed + ': only an open segment is being heard');
        const allowed = hearing === null ? [] : fragmentsOf(hearing.content, 'THIRD_PARTY').map(f => f.text);
        assert.deepEqual(checkPrompt(result.messages, [...secretFragments.filter(f => !allowed.includes(f.text)), ...unread], result.sources), [],
          'seed ' + seed + ' step ' + step);
        assert.ok(!result.messages[1]!.content.includes('伪造'), 'seed ' + seed);
      }
    }
    for (const e of core.stores.history.all()) if (e.entry === 'heard') assert.ok(!SECRETS.includes((e as HeardEntry).top), 'seed ' + seed);
    const stored = normalise(JSON.stringify([core.stores.history.all(), core.stores.events.all(), core.stores.said.all(),
      core.stores.written.all(), core.stores.reading.all(), core.stores.cycles.all(), core.stores.faults.all()]));
    for (const f of [...secretFragments, ...fragmentsOf('伪造的正文内容不应出现', 'THIRD_PARTY')])
      assert.ok(!stored.includes(f.text), 'seed ' + seed + ': words stored: ' + f.text);
    const commanded = new Map(core.stores.said.all().flatMap(r => r.row === 'commanded' ? [[r.action, r.text] as const] : []));
    for (const r of core.stores.said.all()) if (r.row === 'played') assert.equal(r.said + r.unsaid, commanded.get(r.action), 'seed ' + seed);
    const written = new Set(core.stores.written.all().flatMap(r => r.row === 'commanded' ? [r.action] : []));
    for (const r of core.stores.written.all()) if (r.row === 'receipt') assert.ok(written.has(r.action), 'seed ' + seed);
  }
});
