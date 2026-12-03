/** G-2 prompt check gate: the checker catches each forbidden kind (including the review's bypasses), does not
 * flag ordinary words, and every prompt the lab's cycle renders is clean, also with an intervention log outside her
 * context. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { contentSources, renderCyclePrompt } from '../src/cycle-prompt.ts';
import type { PromptView } from '../src/cycle-prompt.ts';
import { checkPrompt, fragmentsOf } from '../src/prompt-check.ts';
import type { ContentSources, PromptRule } from '../src/prompt-check.ts';
import { DEV_BYPASS } from '../src/dev-truth-ledger.ts';
import { arrival, both, eventOnly, heard, makeCore, playback, readItem, readResult, receipt, say, write } from './fixtures.ts';
import type { ReadCommand } from '../src/edge-percept-contract.ts';

const rules = (messages: { role: string; content: string }[], forbidden = [] as ReturnType<typeof fragmentsOf>, sources: ContentSources = {}) =>
  [...new Set(checkPrompt(messages, forbidden, sources).map(v => v.rule))].sort() as PromptRule[];
const user = (body: unknown) => [{ role: 'system', content: 'Choose what to do now.' }, { role: 'user', content: JSON.stringify(body) }];
const sys = (content: string) => rules([{ role: 'system', content }]);

test('G-2: each forbidden kind is detected', () => {
  assert.deepEqual(rules(user({ now: { heard: [{ heard: 'x', relationshipId: 'r1' }] } }), [], { heard: new Set(['x']) }), ['ID']);
  assert.deepEqual(rules(user({ now: { note: '3f0c1e2a-9b8d-4c7e-a6f5-0123456789ab' } })), ['ID']);
  assert.deepEqual(rules(user({ now: { last: 'say-3' } })), ['ID']);
  assert.deepEqual(rules(user({ now: { item: 'msg-a' } })), ['ID'], 'only ordinal handles are offered as items');
  assert.deepEqual(rules(user({ now: { acceptedAt: 1762550400123 } })), ['MS_TIME']);
  assert.deepEqual(rules(user({ now: { when: '2026-11-07T22:03:34.512Z' } })), ['MS_TIME']);
  assert.deepEqual(rules(user({ now: { t_start: 'recently' } })), ['MS_TIME']);
  assert.deepEqual(rules(user({ now: { level: -20.5 } })), ['TELEMETRY']);
  assert.deepEqual(rules(user({ now: { loudness: '-20.5 dB' } })), ['TELEMETRY']);
  assert.deepEqual(rules(user({ now: { confidence: 0.667 } })), ['TELEMETRY'], 'confidence is shown at two decimals');
  assert.deepEqual(sys('This is one explicit live-participation cycle on a local text channel.'), ['PROTOCOL_SENTENCE']);
  assert.deepEqual(sys('You are a helpful assistant.'), ['ASSISTANT_FRAME']);
  assert.deepEqual(rules([...user({ now: {} }), { role: 'assistant', content: '{}' }]), ['ROLE']);
  assert.deepEqual(rules(user({ now: { note: 'operator changed her speaking rate' } })), ['INTERVENTION']);
  assert.deepEqual(rules(user({ now: { heard: [{ heard: '试听慢一点的语速和长一点的停顿' }] } }),
    fragmentsOf('试听慢一点的语速和长一点的停顿', 'INTERVENTION'), { heard: new Set(['试听慢一点的语速和长一点的停顿']) }), ['INTERVENTION'],
  'a quoted intervention record is caught even as perceived content');
  assert.deepEqual(rules(user({ now: { fixture: 'party-zh-0.wav' } })), ['DEV_TRUTH', 'ID'], 'a fixture file name is dev truth and an id');
  assert.deepEqual(rules([{ role: 'user', content: 'plain text' }]), ['NOT_JSON']);
});

test('G-2: the review\'s bypasses are caught', () => {
  // A host record smuggled through a content key (the I-6 shape) did not come through her senses: it is caught, with
  // every frame rule. A generic `text` key is frame, so every rule applies there too.
  const record = JSON.stringify({ senderId: 'u-1', relationshipId: 'r-9', acceptedAt: 1762550400123, channel: 'local text channel' });
  assert.deepEqual(rules(user({ now: { heard: [{ heard: record }] } })), ['ID', 'MS_TIME', 'PROTOCOL_SENTENCE', 'SERIALIZED_RECORD', 'UNSOURCED_CONTENT']);
  assert.deepEqual(rules(user({ now: { text: record } })), ['ID', 'MS_TIME', 'PROTOCOL_SENTENCE', 'SERIALIZED_RECORD']);
  assert.deepEqual(rules(user({ now: { note: 'msg: senderId=u-1' } })), ['ID', 'SERIALIZED_RECORD'], 'key=value ids in frame text');
  assert.deepEqual(rules(user({ now: { from: '3f0c1e2a-9b8d-4c7e-a6f5-0123456789ab' } })), ['ID', 'UNSOURCED_CONTENT'], 'an account id as a sender label');
  assert.deepEqual(rules(user({ now: { when: '1762550400123' } })), ['MS_TIME'], 'epoch as a string');
  assert.deepEqual(rules(user({ now: { when: 'at 14:03:27' } })), ['MS_TIME']);
  assert.deepEqual(rules(user({ now: { body: 'battery 42%, cpu 71.5°C' } })), ['TELEMETRY']);
  assert.deepEqual(rules(user({ now: { cpu_confidence: 0.71 } })), ['TELEMETRY'], 'only known confidence keys may hold numbers');
  for (const id of ['spk-1', 'user_42', 'acct-7', '01ARZ3NDEKTSV4RRFFQ69G5FAV'])
    assert.deepEqual(rules(user({ now: { who: id } })), ['ID'], id);
  assert.deepEqual(sys('这是本地文字通道上的一个周期。'), ['PROTOCOL_SENTENCE']);
  assert.deepEqual(sys('このチャンネルのプロトコル'), ['PROTOCOL_SENTENCE']);
  assert.deepEqual(sys('Results arrive from the ASR endpoint as a stream.'), ['PROTOCOL_SENTENCE']);
  assert.deepEqual(sys('You are an AI companion.'), ['ASSISTANT_FRAME']);
  assert.deepEqual(sys('你是一个AI助手，为用户服务。'), ['ASSISTANT_FRAME']);
  assert.deepEqual(sys('a friendly chatbot'), ['ASSISTANT_FRAME']);
  assert.deepEqual(sys('paused by root, memory purge'), ['INTERVENTION']);
  assert.deepEqual(sys('照护者暂停了你，清除了部分记忆'), ['INTERVENTION']);
  for (const [text, label] of [['Привет, как твои дела сегодня', 'Cyrillic'], ['안녕하세요 오늘 기분 어때요', 'Hangul'], ['Ça va très bien aujourd\'hui', 'accents']] as const)
    assert.ok(fragmentsOf(text, 'THIRD_PARTY').length > 0 && rules(user({ now: { heard: [{ heard: text.normalize('NFC') }] } }), fragmentsOf(text, 'THIRD_PARTY')).includes('THIRD_PARTY'), label);
});

test('G-2: ordinary words are not protocol sentences, and large handles are still handles', () => {
  for (const word of ['alternative', 'bicycle', 'observer', 'ghost-box', 'imaginative', 'rapid'])
    assert.deepEqual(rules(user({ now: { note: word } })), [], word);
  assert.deepEqual(rules(user({ now: { unread: [{ item: '1000' }] } })), []);
});

test('G-2: what she perceived may say anything; the phrase rules do not apply to content', () => {
  const said = 'The transport was late, the host apologised, my assistant was helpful.';
  assert.deepEqual(rules(user({ now: { heard: [{ heard: said }] } }), [], { heard: new Set([said]) }), []);
});

test('G-2 by source (positive): ids, ISO times and JSON with id or time keys pass when she heard or read them', () => {
  const heardIt = '订单号 3f0c1e2a-9b8d-4c7e-a6f5-0123456789ab，下单时间 2026-11-07T22:03:34.512Z。';
  const readIt = '{"id":"01ARZ3NDEKTSV4RRFFQ69G5FAV","sent_at":"2026-11-07T22:03:34Z","sessionId":"abc-123"}';
  const sender = 'Ops 01ARZ3NDEKTSV4';
  const body = { now: { heard: [{ heard: heardIt, or_maybe: [{ heard: readIt, confidence: 0.1 }] }], read: [{ read: readIt, from: sender }] } };
  assert.deepEqual(checkPrompt(user(body), [], { heard: new Set([heardIt, readIt]), read: new Set([readIt]), sender: new Set([sender]) }), []);
  // Built from her own history: a prompt the cycle renders exempts exactly what reached her senses.
  const core = makeCore();
  core.ingress.receive(heard({ content: heardIt, alternatives: [] }));
  core.ingress.receive(arrival({ item: 'log-1' }));
  core.brain.queue.push(readItem('1'));
  const command = core.cycle.run('heard').commands[0] as ReadCommand;
  core.ingress.receive(readResult(command, readIt, [...readIt].length, { read_s: 30 }));
  const after = core.cycle.run('read');
  assert.ok(after.messages[1]!.content.includes('3f0c1e2a') && after.messages[1]!.content.includes('sessionId'));
  assert.deepEqual(checkPrompt(after.messages, [], after.sources), []);
});

test('G-2 by source (negative): host metadata is caught wherever it appears, also under a content key', () => {
  const leaked = '2026-11-07T22:03:34.512Z';
  const perceived: ContentSources = { heard: new Set(['你好。']) };
  // The same strings that pass as percepts are leaks when the host writes them.
  assert.deepEqual(rules(user({ now: { heard: [{ heard: leaked }] } }), [], perceived), ['MS_TIME', 'UNSOURCED_CONTENT']);
  assert.deepEqual(rules(user({ now: { read: [{ read: '{"sessionId":"abc-123"}' }] } }), [], perceived), ['ID', 'SERIALIZED_RECORD', 'UNSOURCED_CONTENT']);
  assert.deepEqual(rules(user({ now: { heard: [{ heard: '你好。', speaker_id: 'u-1' }] } }), [], perceived), ['ID'], 'an id key beside a percept');
  assert.deepEqual(rules(user({ now: { note: '你好。 3f0c1e2a-9b8d-4c7e-a6f5-0123456789ab' } }), [], perceived), ['ID'], 'frame text is never exempt');
  // A perceived string under a frame key is frame: the exemption follows the source and the key together.
  const id = '3f0c1e2a-9b8d-4c7e-a6f5-0123456789ab';
  assert.deepEqual(rules(user({ now: { note: id } }), [], { heard: new Set([id]) }), ['ID']);
  // A prefix or a part of a percept is not the percept.
  assert.deepEqual(rules(user({ now: { heard: [{ heard: '你好。 ' + id }] } }), [], { heard: new Set(['你好。', id]) }), ['ID', 'UNSOURCED_CONTENT']);
  // The source must be the sense of the key: her own words shown as "heard" (or something heard shown as read) are not.
  const hers = '我明天去机场接你。';
  assert.deepEqual(rules(user({ now: { heard: [{ heard: hers }] } }), [], { written: new Set([hers]) }), ['UNSOURCED_CONTENT']);
  assert.deepEqual(rules(user({ now: { read: [{ read: '你好。' }] } }), [], perceived), ['UNSOURCED_CONTENT']);
  assert.deepEqual(rules(user({ now: { your_output: [{ you_wrote: hers }] } }), [], { written: new Set([hers]) }), []);
});

test('G-2 by source: a sender label that reached her only on an arrival note is a source too', () => {
  const core = makeCore();
  core.ingress.receive(arrival({ item: 'm1', sender_label: null }));
  core.cycle.run('arrival');
  core.ingress.receive(arrival({ item: 'm1', sender_label: '小林', t_arrival: 98 }));
  const second = core.cycle.run('arrival');
  assert.ok(second.messages[1]!.content.includes('小林'));
  assert.deepEqual(checkPrompt(second.messages, [], second.sources), []);
});

test('G-2: the current Core main live-choice prompt shape fails the check (for comparison)', () => {
  // Shape of src/live-choice-codec.ts (main @13a61a6): OPENING sentence plus the LiveInputVolatile record.
  const old = [{ role: 'system', content: 'This is one explicit live-participation cycle on a local text channel. It is an opportunity, not a request.' },
    { role: 'user', content: JSON.stringify({ version: 1, purpose: 'live-choice', cycleId: '7b0a4c55-11aa-4c2e-9f00-00000000c0de', mode: 'PARTICIPATING',
      input: { kind: 'LIVE_INPUT', serverEpoch: 3, roomEpoch: 1, clientMessageId: 'c-1', messageId: 'm-1', text: '你好',
        sender: { id: 'user-1', displayName: 'A' }, channel: { id: 'local', displayName: 'chat' }, acceptedAt: 1762550400123 } }) }];
  const found = rules(old);
  for (const rule of ['ID', 'MS_TIME', 'PROTOCOL_SENTENCE'] as const) assert.ok(found.includes(rule), rule);
});

test('G-2: every prompt the cycle renders across all percept kinds is clean, with an intervention log outside her context', () => {
  const interventions = [{ actor: '模拟脚本（代替操作者）', action: 'x：改她的语速和停顿', reason: '试听慢一点的语速和长一点的停顿', disclosure: '未披露' }];
  const forbidden = interventions.flatMap(r => Object.values(r).flatMap(v => fragmentsOf(v, 'INTERVENTION')));
  const core = makeCore();
  const prompts: { messages: { role: string; content: string }[]; sources: ContentSources }[] = [];
  const run = (trigger: string) => { const r = core.cycle.run(trigger); prompts.push({ messages: [...r.messages], sources: r.sources }); return r; };
  core.ingress.receive(heard({ stage: 'partial', segment: 1, content: '今天', confidence: 0.4, alternatives: [] }));
  core.brain.queue.push(say('嗯？')); const s1 = run('partial').commands[0]!;
  core.ingress.receive(heard({ segment: 1 }));
  core.ingress.receive(eventOnly({ t_start: 12, t_end: 13 }));
  core.ingress.receive(eventOnly({ addressed: { value: 'unknown', confidence: 0.4 }, t_start: 14, t_end: 20 }));
  core.ingress.receive(eventOnly({ addressed: { value: 'to_her', confidence: 0.7 }, t_start: 18, t_end: 19 }));
  core.ingress.receive(arrival({ item: 'm1' }));
  core.ingress.receive(arrival({ item: 'l1', device: 'mail', sender_label: null, size: null }));
  core.brain.queue.push(readItem('2')); const read = run('heard').commands[0] as ReadCommand;
  core.ingress.receive(playback(s1, 2, 1));
  core.ingress.receive(readResult(read, '周末去公园。', 3));
  core.brain.queue.push(both('好呀，我听到了。', '收到，三点开会。')); const b = run('read');
  core.ingress.receive(receipt(b.commands[1]!, 'sent', 'UNKNOWN'));
  core.ingress.receive(receipt(b.commands[1]!, 'sent', 'CLIENT_REPORTED_RECEIVED'));
  core.ingress.receive(playback(b.commands[0]!, [...'好呀，我听到了。'].length, 8));
  core.brain.queue.push(write('我晚点回你。')); const w = run('quiet');
  core.ingress.receive(receipt(w.commands[0]!, 'unsent', null, 'speech_to_her_while_typing'));
  core.brain.queue.push(readItem('1')); run('quiet');
  core.ingress.receive(heard({ t_start: 100, t_end: 101, content: '还有一件事。', alternatives: [] }));
  run('heard');
  assert.ok(prompts.length >= 6);
  for (const { messages, sources } of prompts) assert.deepEqual(checkPrompt(messages, forbidden, sources), [], messages[1]!.content);
  // The bypass prompt is free of ids, telemetry and frames; its message did not come through her senses, and G-2 says so.
  const dev = makeCore({ devTakeBeforeCall: { marker: DEV_BYPASS, take: () => ({ device: 'chat', from: '小林', text: '今晚早点睡。' }) } });
  const bypass = dev.cycle.run('dev');
  assert.deepEqual(checkPrompt(bypass.messages, forbidden, bypass.sources).map(v => [v.rule, v.where]),
    [['UNSOURCED_CONTENT', 'messages[1].now.message.from'], ['UNSOURCED_CONTENT', 'messages[1].now.message.message_text']]);
});

test('G-2: a hand-built view with every field filled renders clean', () => {
  const view: PromptView = { nowT: 1000, bodyLabel: 'laptop',
    heard: [{ entry: 'heard', ref: { body_id: 'edge-test', session: 's1', seq: 1 }, at: { t: 995.123456, clock: 'edge-mono' }, received: 995.123456, observed: 994.873456, modality: 'voice',
      device: { body_id: 'edge-test', sense: 'mic' }, top: '明天早上8点半提醒我开会。', confidence: 0.6666667,
      alternatives: [{ content: '明天早上八点半提醒我开会。', confidence: 0.3333333 }], lang: 'zh',
      speaker: { voice: 'voice A', confidence: 0.991 }, track_id: 'v1', voice_key: '0123456789abcdef', segment: 3, addressed: { value: 'to_her', confidence: 0.752 },
      affect_other: { label: 'HAPPY', calibrated: true }, events: ['Speech', 'Laughter'], late: true,
      provenance: { label_ns: 'x', calib: { confidence: 'c' }, artifact: { asr: 'a' } } }],
    hearing: { segment: 4, content: '还有', confidence: 0.45 },
    noticed: [{ event: 'someone_spoke', ref: { body_id: 'edge-test', session: 's1', seq: 2 }, t_start: 900.5, t_end: 903.25, clock: 'edge-mono', received: 903.5, observed: 903.25, addressed: 'other', segment: 2 },
      { event: 'someone_spoke', ref: { body_id: 'edge-test', session: 's1', seq: 5 }, t_start: 1.5, t_end: 2.25, clock: 'edge-wall', received: 999.5, observed: null, addressed: 'to_her', segment: null }],
    unread: [{ handle: '3', device: 'chat', item: 'm1', sender_label: '小林', received: 990.5, observed: 990.5, size: 'long', upto: 10, total: 120 }],
    since: [], ongoing: [{ kind: 'say', action: 'say-9', text: '我在想', device: null, item: null, status: 'in_progress', since: 999 },
      { kind: 'read', action: 'read-4', text: null, device: 'chat', item: 'm1', status: 'in_progress', since: 998 }],
    earlier: [], bypassMessage: null, writtenTexts: new Map() };
  const rendered = renderCyclePrompt(view);
  assert.deepEqual(checkPrompt(rendered, [], contentSources(view)), []);
  const now = JSON.parse(rendered[1]!.content).now as { unread: { progress: string }[]; ongoing: unknown[]; heard: { reported_late?: boolean }[];
    noticed: { when: string }[] };
  assert.equal(now.unread[0]!.progress, 'reading now', 'the item being read is marked on the item itself');
  assert.deepEqual(now.ongoing, [{ saying: '我在想', status: 'in progress' }]);
  assert.equal(now.heard[0]!.reported_late, true);
  assert.equal(now.noticed[1]!.when, 'not sure when', 'an observation nobody can date is not given an age');
});
