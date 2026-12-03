import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PRIVATE_NOTE_MAX_BYTES, PRIVATE_NOTE_PROTOCOL, buildPrivateNoteInstruction,
  decodePrivateNoteChoice } from '../src/cognitive-private-note-codec.ts';
import { decodeSevenChoice, SEVEN_PROTOCOL } from '../src/cognitive-seven-choice.ts';
import { CHAT_HTTP_LIMITS } from '../src/chat-http-service.ts';
import { RAW_TEXT_HTTP_LIMITS } from '../src/raw-text-http.ts';

// Pure protocol checks for manual execution. These do not exercise a native note owner, Host or provider.
const note = (text: unknown) => JSON.stringify({ version: 2, option: 'THINK', text });
const plain = (option: string) => JSON.stringify({ version: 2, option });

test('opt-in note grammar is distinct and does not upgrade default V1 THINK', () => {
  assert.equal(PRIVATE_NOTE_PROTOCOL, 'COGNITIVE_SEVEN_PRIVATE_NOTE_V1');
  assert.equal(SEVEN_PROTOCOL, 'COGNITIVE_SEVEN_V1');
  assert.equal(PRIVATE_NOTE_MAX_BYTES, 1024);
  assert.deepEqual(decodeSevenChoice('{"version":1,"option":"THINK"}'), { choice: 'UNAVAILABLE', option: 'THINK' });
  assert.equal(decodeSevenChoice('{"version":1,"option":"THINK","text":"private"}'), null);
  assert.equal(decodeSevenChoice(note('private')), null);
  assert.equal(decodePrivateNoteChoice('{"version":1,"option":"THINK"}', 1024), null);
  assert.equal(decodePrivateNoteChoice('{"version":1,"option":"THINK","text":"private"}', 1024), null);
  const decoded = decodePrivateNoteChoice(note('One synthetic working note.'), 1024);
  assert.deepEqual(decoded, { choice: 'PRIVATE_NOTE', option: 'THINK', text: 'One synthetic working note.' });
  assert(Object.isFrozen(decoded));
});

test('the trusted byte limit is exact for ASCII, multibyte text and JSON-escaped strings', () => {
  assert(decodePrivateNoteChoice(note('a'), 1));
  assert.equal(decodePrivateNoteChoice(note('é'), 1), null);
  assert(decodePrivateNoteChoice(note('é'), 2));
  assert(decodePrivateNoteChoice(note('界'), 3));
  assert.equal(decodePrivateNoteChoice(note('🙂'), 3), null);
  assert(decodePrivateNoteChoice(note('🙂'), 4));
  const boundary = '界'.repeat(341) + 'a';
  assert.equal(Buffer.byteLength(boundary, 'utf8'), 1024);
  assert.equal(decodePrivateNoteChoice(note(boundary), 1024)?.option, 'THINK');
  assert.equal(decodePrivateNoteChoice(note(boundary + 'b'), 1024), null);
  const escaped = 'colon: "quote" and ' + String.fromCharCode(92) + ' slash';
  const bytes = Buffer.byteLength(escaped, 'utf8');
  assert.deepEqual(decodePrivateNoteChoice(note(escaped), bytes), { choice: 'PRIVATE_NOTE', option: 'THINK', text: escaped });
  assert.equal(decodePrivateNoteChoice(note(escaped), bytes - 1), null);
});

test('notes reject empty, invalid Unicode, NUL and non-string bodies without coercion', () => {
  for (const text of ['', ' \r\n\t ', String.fromCharCode(0), 'a' + String.fromCharCode(0) + 'b',
    String.fromCharCode(0xd800), String.fromCharCode(0xdc00), null, false, 1, [], { text: 'nested' }]) {
    assert.equal(decodePrivateNoteChoice(note(text), 1024), null);
  }
  assert(decodePrivateNoteChoice(note('line one\nline two'), 1024));
});

test('closed V2 fields reject duplicates, escaped aliases and caller-shaped capabilities', () => {
  const invalid = [
    '{"version":2,"version":2,"option":"THINK","text":"note"}',
    '{"version":2,"option":"THINK","text":"first","text":"second"}',
    '{"version":2,"option":"THINK","text":"note","te\\u0078t":"alias"}',
    '{"version":2,"option":"THINK","text":"note","permission":true}',
    '{"version":2,"option":"THINK","text":"note","sourceRefs":[]}',
    '{"version":2,"option":"THINK","text":"note","maxNoteBytes":1024}',
    '{"version":2,"option":"THINK","note":"wrong field"}',
    '{"version":2,"option":"THINK"}',
    '{"version":2,"option":"ENTER"}',
    '{"version":2,"option":"LEAVE"}',
    '{"version":3,"option":"THINK","text":"note"}',
    '{"version":"2","option":"THINK","text":"note"}',
    '{"version":true,"option":"THINK","text":"note"}',
    '{"option":"THINK","text":"note"}',
    '{"version":2,"text":"note"}',
    '[]', 'null', 'true', '42', 'not json',
  ];
  for (const raw of invalid) assert.equal(decodePrivateNoteChoice(raw, 1024), null, raw);
  for (const option of ['REST', 'SILENT', 'RECALL', 'ACT'])
    assert.equal(decodePrivateNoteChoice(JSON.stringify({ version: 2, option, text: 'extra' }), 1024), null);
});

test('decoding other choices retains their existing effect classification and public text bounds', () => {
  for (const option of ['REST', 'SILENT'])
    assert.deepEqual(decodePrivateNoteChoice(plain(option), 1), { choice: 'NO_OUTPUT', option });
  for (const option of ['RECALL', 'ACT'])
    assert.deepEqual(decodePrivateNoteChoice(plain(option), 1), { choice: 'UNAVAILABLE', option });
  for (const option of ['SPEAK', 'ASK']) {
    const raw = JSON.stringify({ version: 2, option, text: 'Original public grammar.' });
    assert.deepEqual(decodePrivateNoteChoice(raw, 1), { choice: 'PUBLIC_TEXT', option, text: 'Original public grammar.' });
    assert.equal(decodePrivateNoteChoice(plain(option), 1024), null);
    assert.equal(decodePrivateNoteChoice(JSON.stringify({ version: 2, option, text: ' ' }), 1024), null);
    assert.equal(decodePrivateNoteChoice(JSON.stringify({ version: 2, option, text: 'x'.repeat(CHAT_HTTP_LIMITS.textUnits + 1) }), 1024), null);
  }
  // A decoded PUBLIC_TEXT is only syntax. The consuming Host must deny offers for a previous-note cycle.
});

test('invalid bound and foreign input do not coerce, inspect properties or enlarge RawText limits', () => {
  let accessed = 0;
  const foreign = new Proxy({}, { get() { accessed++; throw new Error('FOREIGN_INPUT_READ'); } });
  for (const value of [0, -1, 1.5, 1025, Number.NaN, Number.POSITIVE_INFINITY, '1024', null, foreign]) {
    const bound = value as number;
    assert.equal(buildPrivateNoteInstruction(bound), null);
    assert.equal(decodePrivateNoteChoice(note('note'), bound), null);
  }
  assert.equal(decodePrivateNoteChoice(foreign, 1024), null);
  assert.equal(accessed, 0);
  assert.equal(decodePrivateNoteChoice(note('note') + ' '.repeat(RAW_TEXT_HTTP_LIMITS.finalBytes), 1024), null);
  const instruction = buildPrivateNoteInstruction(17);
  assert(instruction !== null);
  assert.match(instruction, /at most 17 UTF-8 bytes/);
  assert.match(instruction, /version":2/);
  assert.match(instruction, /prior private note cannot offer public text/);
});
