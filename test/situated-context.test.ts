// Situated context (situated-v1): the text she is given about the present situation.
//
// Positive tests assert the exact text for realistic inputs. The first input is the shape of today's voice
// loop assembly (src/cp1-local-bindings.ts at 77cfe84): hearing and voice through the edge body, no sight,
// no recall of memory traces bound, no record lookup, nothing declared or recorded about her. The body label is the one the default-path
// fixture shows in `via` (test/fixtures/default-path-host-baseline.v1.json: "synthetic body mic"). The
// second input is the first real session on the edge host (2026-11-12), where the text channel was off.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { errorCode } from '../src/sensory-validation.ts';
import { renderSituatedContext, SITUATED_CONTEXT_VERSION, SITUATED_DATA_NOTE, SITUATED_LANGUAGE_RULE, SITUATED_LEGEND_CONVENTION,
  SITUATED_LEGEND_FIELDS } from '../src/situated-context.ts';
import type { SituatedInput, SituatedMemory, SituatedNote } from '../src/situated-context.ts';

const today: SituatedInput = Object.freeze({
  body: Object.freeze({ label: 'synthetic body', hearing: 'working', voice: 'working', sight: 'not_connected', textIn: 'working', textOut: 'working' }),
  availability: Object.freeze({ say: true, write: true, recall: false, readableItems: 0 }), note: 'none', memory: 'not_connected',
  declared: Object.freeze([]), self: Object.freeze([]),
});
const withInput = (change: Partial<SituatedInput>): SituatedInput => ({ ...today, ...change });
const NOT_CONNECTED = '- Recall from your memory traces is not connected in this session. This says nothing about other impressions or access to records through explicit tools. '
  + 'A question about the past is not proof that it happened.';
const ALWAYS = '- You can always think, rest or stay silent.';

test('today\'s voice loop distinguishes an unbound trace recall from other impressions and explicit records', () => {
  const text = renderSituatedContext(today);
  assert.equal(text.version, SITUATED_CONTEXT_VERSION);
  assert.equal(text.self, 'Reply in the language the person is using with you.\nNothing about who you are has been recorded yet.');
  assert.equal(text.body, [
    'Your body ("synthetic body") at the moment:',
    '- Hearing: working, through its microphone.',
    '- Voice: working, through its speaker.',
    '- Sight: not connected.',
    '- Reading messages: working.',
    '- Writing messages: working.',
    'Nothing else is connected: no touch, smell or taste, and no way to move things.',
  ].join('\n'));
  assert.equal(text.now, ['Right now:', '- You can speak or write.', NOT_CONNECTED, ALWAYS].join('\n'));
});

test('the text channel is off, as in the first real session: she is told she can speak and that writing is not available', () => {
  const text = renderSituatedContext(withInput({ body: { ...today.body, textIn: 'off', textOut: 'off' },
    availability: { say: true, write: false, recall: false, readableItems: 0 } }));
  assert.equal(text.now, ['Right now:', '- You can speak. Writing is not available right now.', NOT_CONNECTED, ALWAYS].join('\n'));
  assert.deepEqual(text.body.split('\n').slice(4, 6), ['- Reading messages: off.', '- Writing messages: off.']);
});

test('an established connection is told as a past event and never as working: it does not show that the device works now', () => {
  const text = renderSituatedContext(withInput({ body: { ...today.body, hearing: 'connected', voice: 'connected', textIn: 'off', textOut: 'off' },
    availability: { say: true, write: false, recall: false, readableItems: 0 } }));
  assert.deepEqual(text.body.split('\n').slice(1, 3), [
    '- Hearing: connection established, through its microphone; whether it works now is not confirmed.',
    '- Voice: connection established, through its speaker; whether it works now is not confirmed.']);
  assert.ok(!text.body.includes('unknown'));
  const mixed = renderSituatedContext(withInput({ body: { ...today.body, hearing: 'working', voice: 'connected', textIn: 'connected', textOut: 'unknown' } }));
  assert.deepEqual(mixed.body.split('\n').slice(1, 6), ['- Hearing: working, through its microphone.',
    '- Voice: connection established, through its speaker; whether it works now is not confirmed.',
    '- Sight: not connected.', '- Reading messages: connection established; whether it works now is not confirmed.',
    '- Writing messages: state unknown.']);
  // The four sense lines, for every state: only `connected` carries the reminder, only `working` says "working",
  // and the other three states keep their own words with nothing added.
  const plain = { off: 'off', not_connected: 'not connected', unknown: 'state unknown' } as const;
  for (const state of ['working', 'connected', 'off', 'not_connected', 'unknown'] as const) {
    const lines = renderSituatedContext(withInput({ body: { ...today.body, hearing: state, voice: state, textIn: state, textOut: state } })).body.split('\n');
    const senses = [lines[1]!, lines[2]!, lines[4]!, lines[5]!];
    for (const line of senses) {
      assert.equal(line.includes('whether it works now is not confirmed'), state === 'connected', line);
      assert.equal(line.includes('working'), state === 'working', line);
    }
    if (state !== 'working' && state !== 'connected') assert.deepEqual(senses, ['- Hearing: ', '- Voice: ', '- Reading messages: ',
      '- Writing messages: '].map(head => head + plain[state] + '.'));
  }
});

test('unread messages and an available lookup are stated; one message is singular', () => {
  const two = renderSituatedContext(withInput({ availability: { say: true, write: true, recall: true, readableItems: 2 }, memory: 'not_queried' }));
  assert.equal(two.now, ['Right now:', '- You can speak or write.', '- You have 2 unread messages you can choose to read.',
    '- You have not tried to remember anything yet. You can use RECALL to search your memory.', ALWAYS].join('\n'));
  const one = renderSituatedContext(withInput({ availability: { say: true, write: true, recall: false, readableItems: 1 }, memory: 'not_queried' }));
  assert.equal(one.now, ['Right now:', '- You can speak or write.', '- You have 1 unread message you can choose to read.',
    '- You have not tried to remember anything, and searching your memory is not available this time.', ALWAYS].join('\n'));
});

test('each memory state has its own sentence', () => {
  const line = (memory: SituatedMemory) => renderSituatedContext(withInput({ memory })).now.split('\n')[2];
  assert.equal(line('not_connected'), NOT_CONNECTED);
  assert.equal(line('none_found'), '- You tried to remember and nothing came up. That does not mean it never happened.');
  assert.equal(line('unavailable'), '- Your memory cannot be reached at the moment.');
  assert.equal(line('provided'), '- What you remembered is listed under "memory".');
});

test('a private note explains why she cannot speak; a usable note says what it is', () => {
  const quiet = { say: false, write: false, recall: false, readableItems: 0 };
  const kept = renderSituatedContext(withInput({ availability: quiet, note: 'private' }));
  assert.equal(kept.now, ['Right now:', '- You cannot speak or write this time, because the note below is private.', NOT_CONNECTED,
    '- A note you wrote for yourself is included. Keep its content to yourself.', ALWAYS].join('\n'));
  const usable = renderSituatedContext(withInput({ note: 'usable' }));
  assert.equal(usable.now, ['Right now:', '- You can speak or write.', NOT_CONNECTED,
    '- A note you wrote for yourself is included. You may use it in what you say; it is your own thought, not something anyone said and not an established fact.',
    ALWAYS].join('\n'));
  assert.equal(renderSituatedContext(withInput({ availability: quiet })).now.split('\n')[1], '- You cannot speak or write this time.');
});

test('the expression sentence follows what will be accepted, not the state of the devices', () => {
  const second = (say: boolean, write: boolean) =>
    renderSituatedContext(withInput({ availability: { say, write, recall: false, readableItems: 0 } })).now.split('\n')[1];
  assert.equal(second(true, true), '- You can speak or write.');
  assert.equal(second(true, false), '- You can speak. Writing is not available right now.');
  assert.equal(second(false, true), '- You can write. Speaking is not available right now.');
  assert.equal(second(false, false), '- You cannot speak or write this time.');
  const closed = renderSituatedContext(withInput({ body: { ...today.body, voice: 'off', sight: 'closed' } }));
  assert.deepEqual(closed.body.split('\n').slice(2, 4), ['- Voice: off.', '- Sight: eyes closed.']);
});

// Her eyes can be open, with a first frame, while nothing carries what they see to her. Told alone, open eyes
// would read as sight, and she could go on to say what she sees.
test('open eyes are told together with the fact that nothing they see reaches her; the other sight states keep their words', () => {
  const states = ['open', 'closed', 'unknown', 'not_connected'] as const;
  const render = (sight: typeof states[number]) => renderSituatedContext(withInput({ body: { ...today.body, sight } }));
  const line = (sight: typeof states[number]) => render(sight).body.split('\n')[3]!;
  assert.equal(line('open'), '- Sight: eyes open, but nothing they see reaches you yet.');
  assert.equal(line('closed'), '- Sight: eyes closed.');
  assert.equal(line('unknown'), '- Sight: state unknown.');
  assert.equal(line('not_connected'), '- Sight: not connected.');
  const base = renderSituatedContext(today);
  for (const sight of states) {
    const text = render(sight);
    // Only the open state speaks of open eyes, and it never does so without saying that nothing arrives.
    assert.equal(text.body.includes('eyes open'), sight === 'open', sight);
    assert.equal(text.body.includes('nothing they see reaches you'), sight === 'open', sight);
    // The state of her eyes changes that one line and nothing else of the text.
    assert.deepEqual(text.body.split('\n').filter((_, i) => i !== 3), base.body.split('\n').filter((_, i) => i !== 3), sight);
    assert.deepEqual([text.legend, text.self, text.now], [base.legend, base.self, base.now], sight);
    // No part of the text tells her that she sees.
    for (const part of [text.legend, text.self, text.body, text.now]) assert.ok(!/\byou (can |now )?see\b/i.test(part), sight);
    assert.match(text.body, /^[\x20-\x7E\n]+$/, sight);
  }
  assert.throws(() => renderSituatedContext(withInput({ body: { ...today.body, sight: 'half' as 'open' } })),
    (error: unknown) => errorCode(error) === 'SITUATED_CONTEXT');
});

test('declared lines come right after the language rule; recorded facts follow, in any script', () => {
  // Synthetic lines for the test. The real ones come from trusted configuration and are the user's to decide.
  const declared = ['You are taking part in this conversation as yourself, not as an assistant on duty.'];
  const both = renderSituatedContext(withInput({ declared, self: [{ label: 'name', value: '合成名（测试）' }, { label: 'languages', value: '中文, 日本語, English' }] }));
  assert.equal(both.self, [SITUATED_LANGUAGE_RULE, declared[0], 'What is recorded about you:', '- name: 合成名（测试）',
    '- languages: 中文, 日本語, English'].join('\n'));
  assert.equal(renderSituatedContext(withInput({ declared })).self, SITUATED_LANGUAGE_RULE + '\n' + declared[0]);
});

test('the legend never changes, and the stable parts do not move when only the opportunity changes', () => {
  const base = renderSituatedContext(today);
  assert.equal(base.legend, SITUATED_LEGEND_FIELDS + '\n' + SITUATED_LEGEND_CONVENTION + '\n' + SITUATED_DATA_NOTE);
  assert.ok(base.legend.endsWith('not that something is false.'));
  const other = renderSituatedContext(withInput({ availability: { say: false, write: false, recall: true, readableItems: 7 }, note: 'private', memory: 'none_found' }));
  assert.equal(other.legend, base.legend);
  assert.equal(other.self, base.self);
  assert.equal(other.body, base.body);
  assert.notEqual(other.now, base.now);
});

test('every field the legend explains is one the perceptual text can contain', () => {
  const sources = ['../src/perceptual-renderer.ts', '../src/edge-percept-contract.ts']
    .map(path => readFileSync(new URL(path, import.meta.url), 'utf8')).join('\n');
  const names = [...SITUATED_LEGEND_FIELDS.matchAll(/"([a-z_]+)"/g)].map(match => match[1]!).filter(name => name !== 'mm' && name !== 'yeah');
  assert.ok(names.length >= 20);
  for (const name of new Set(names)) assert.ok(sources.includes(name), name);
});

test('over every combination, the text never offers what will not be accepted', () => {
  const notes: readonly SituatedNote[] = ['none', 'private', 'usable'];
  const memories: readonly SituatedMemory[] = ['not_connected', 'not_queried', 'none_found', 'unavailable', 'provided'];
  let count = 0;
  for (const say of [true, false]) for (const write of [true, false]) for (const recall of [true, false])
    for (const readableItems of [0, 1, 3]) for (const note of notes) for (const memory of memories) {
      const text = renderSituatedContext(withInput({ availability: { say, write, recall, readableItems }, note, memory }));
      const where = JSON.stringify({ say, write, recall, readableItems, note, memory });
      count += 1;
      if (!say) assert.ok(!text.now.includes('You can speak'), where);
      if (!write) assert.ok(!/You can write|speak or write\./.test(text.now), where);
      if (!recall) assert.ok(!text.now.includes('RECALL'), where);
      if (memory !== 'provided') assert.ok(!text.now.includes('"memory"'), where);
      if (readableItems === 0) assert.ok(!text.now.includes('unread'), where);
      for (const part of [text.legend, text.self, text.body, text.now]) {
        assert.ok(part.length > 0 && part.trim() === part, where);
        // The two sentences this view exists to stop sending when they are not true.
        assert.ok(!part.includes('no public response is authorized') && !part.includes('no-supported-evidence'), where);
        assert.match(part, /^[\x20-\x7E\n]+$/, where);
      }
    }
  assert.equal(count, 2 * 2 * 2 * 3 * 3 * 5);
});

test('a malformed input is refused with one code', () => {
  const refused = (input: unknown) => assert.throws(() => renderSituatedContext(input as SituatedInput),
    (error: unknown) => errorCode(error) === 'SITUATED_CONTEXT');
  refused(withInput({ body: { ...today.body, label: 'two\nlines' } }));
  refused(withInput({ availability: { say: true, write: true, recall: false, readableItems: -1 } }));
  refused(withInput({ memory: 'forgotten' as SituatedMemory }));
  refused(withInput({ declared: ['one line\nand another'] }));
});


test('an available glance is different from a picture actually included in this moment', () => {
  const ready = renderSituatedContext(withInput({ body: { ...today.body, sight: 'glance_ready' } }));
  const attached = renderSituatedContext(withInput({ body: { ...today.body, sight: 'view_attached' } }));
  assert.match(ready.body, /may look, but this moment contains no picture/);
  assert.match(attached.body, /panorama and its focused detail from the same captured view/);
  assert.deepEqual([ready.legend, ready.self, ready.now], [attached.legend, attached.self, attached.now]);
});
