/** S2-2 renderer: what one moment looks like to her. Two messages: the action format (system) and one data object
 * (user) with `now` (what reached her senses and tools since the last moment) and `earlier` (her own history).
 *
 * Rendering rules (checked by G-2, prompt-check.ts):
 * - No ids: no body/session/seq/track/action refs, no transport ids. Unread items get small ordinal handles.
 * - No precise time: only coarse "when"/"took"/"length" words. "When" is Core time since the observation, through the
 *   anchor of its edge clock; an observation nobody can date says "not sure when".
 * - No raw telemetry: the only numbers are calibrated confidences, rounded to two decimals.
 * - No sentences describing her world as a protocol; no assistant framing; no dev truth or intervention records.
 * - Unread messages show device, displayed sender and coarse arrival only. A body appears only in `read`, after her READ.
 * - Bounded: many "someone was talking" events fold into one; at most 10 unread items and 4 ongoing outputs are listed.
 *   (Token budgeting stays Core's `composeCycleContext` with its pinned tokenizer.)
 * - v0.3: `addressed: to_her` is written `to_you` here, the one rename; everything else keeps the interface terms.
 * Language: the frame is English (identity card is English, user 11-04); heard and read content stays as perceived. */
import { COGNITIVE_DECISION_V5 } from './effector-decision-codec.ts';
import type { OutstandingOutput } from './effector-ledger.ts';
import type { EventEntry, HeardEntry, HistoryEntry } from './percept-history.ts';
import type { ContentSources } from './prompt-check.ts';
import type { Cue, HearingSlot } from './sensory-ingress.ts';

export type PromptMessage = Readonly<{ role: 'system' | 'user'; content: string }>;
export type PromptView = Readonly<{
  /** Core time of this moment (seconds). Ages are Core time since the earliest time the observation can have
   * happened (anchored, never understated); without an anchor the time is unknown and shown as such. */
  nowT: number; bodyLabel: string;
  heard: readonly HeardEntry[]; hearing: HearingSlot | null;
  noticed: readonly EventEntry[]; unread: readonly Cue[];
  since: readonly HistoryEntry[]; ongoing: readonly OutstandingOutput[];
  earlier: readonly HistoryEntry[];
  /** Only the labelled DEV_BYPASS take-before-call path sets this. */
  bypassMessage: Readonly<{ device: 'chat' | 'mail'; from: string | null; text: string }> | null;
  /** Her own written texts by action, so a later receipt can name what it is about. */
  writtenTexts: ReadonlyMap<string, string>;
}>;
export const PROMPT_CAPS = Object.freeze({ noticed: 6, unread: 10, ongoing: 4 });
const age = (nowT: number, s: { observed: number | null }) => s.observed === null ? null : Math.max(0, nowT - s.observed);
/** The content strings a prompt built from this view may show, by where they came from: what she heard (and is
 * hearing), what she read, displayed sender labels (cues, arrivals, read messages), her own speech (said, unsaid, still
 * saying) and her own writing (written, still typing). The DEV_BYPASS message is not among them. G-2 exempts exactly
 * these, each only under the keys of its own family (prompt-check.ts). */
export function contentSources(view: PromptView): ContentSources {
  const heard = new Set<string>(), read = new Set<string>(), sender = new Set<string>(), said = new Set<string>(), written = new Set<string>();
  const add = (set: Set<string>, s: string | null | undefined) => { if (typeof s === 'string') set.add(s); };
  for (const e of [...view.heard, ...view.since, ...view.earlier]) {
    if (e.entry === 'heard') { add(heard, e.top); for (const a of e.alternatives) add(heard, a.content); }
    else if (e.entry === 'read') { add(read, e.text); add(sender, e.sender_label); }
    else if (e.entry === 'said') { add(said, e.said); add(said, e.unsaid); }
    else if (e.entry === 'wrote') add(written, e.text);
  }
  add(heard, view.hearing?.content);
  for (const c of view.unread) add(sender, c.sender_label);
  for (const e of view.noticed) if (e.event === 'arrival') add(sender, e.sender_label);
  for (const o of view.ongoing) add(o.kind === 'say' ? said : written, o.text);
  for (const text of view.writtenTexts.values()) add(written, text);
  return Object.freeze({ heard, read, sender, said, written });
}
/** The unread items shown to her, and therefore the only ones she can pick: all of them, or the five oldest and the
 * five newest, so neither old nor new messages are hidden for good. */
export function visibleUnread<T>(cues: readonly T[]): readonly T[] {
  if (cues.length <= PROMPT_CAPS.unread) return cues;
  const half = PROMPT_CAPS.unread / 2;
  return [...cues.slice(0, half), ...cues.slice(-half)];
}

const conf = (c: number): number => Math.round(c * 100) / 100;
export function coarseWhen(ago: number | null): string {
  if (ago === null) return 'not sure when';
  if (ago < 10) return 'just now';
  if (ago < 60) return 'less than a minute ago';
  if (ago < 600) return 'a few minutes ago';
  if (ago < 3600) return 'within the hour';
  if (ago < 6 * 3600) return 'a few hours ago';
  return 'earlier';
}
export function coarseTook(seconds: number): string {
  return seconds < 2 ? 'a moment' : seconds < 10 ? 'a few seconds' : seconds < 60 ? 'under a minute' : 'a while';
}
export function coarseLength(seconds: number): string {
  return seconds < 1.5 ? 'short' : seconds < 6 ? 'a few seconds' : 'a while';
}
const howMany = (n: number) => n < 10 ? 'several' : 'many';
const CUT_BY: Readonly<Record<string, string>> = Object.freeze({ speech_to_her: 'someone speaking to you', stopped: 'you stopped',
  voice_off: 'your voice was off', fault: 'your body failed to do it' });
const UNSENT_WHY: Readonly<Record<string, string>> = Object.freeze({ speech_to_her_while_typing: 'someone spoke to you while you were typing',
  tool_unavailable: 'the chat tool was not available', stopped: 'it stopped before it went out' });
const STATE: Readonly<Record<string, string>> = Object.freeze({ sent: 'sent', unsent: 'not sent', handed_over: 'handed to the chat tool' });
const DELIVERY = (d: string | null) => d === 'CLIENT_REPORTED_RECEIVED' ? { delivery: 'received' } : d === 'UNKNOWN' ? { delivery: 'not confirmed yet' } : {};

function heardItem(e: HeardEntry, bodyLabel: string): Record<string, unknown> {
  return {
    heard: e.top, confidence: conf(e.confidence),
    ...(e.alternatives.length === 0 ? {} : { or_maybe: e.alternatives.map(a => ({ heard: a.content, confidence: conf(a.confidence) })) }),
    ...(e.speaker === null ? {} : { voice: e.speaker.voice, ...(e.speaker.confidence === null ? {} : { voice_confidence: conf(e.speaker.confidence) }) }),
    addressed: e.addressed.value === 'to_her' ? 'to_you' : 'unknown', addressed_confidence: conf(e.addressed.confidence),
    via: bodyLabel + ' mic',
    // An uncalibrated tone label is noise presented as perception (v0.2 §2/§8); only a calibrated guess is shown.
    ...(e.affect_other === null || !e.affect_other.calibrated ? {} : { tone_guess: e.affect_other.label.toLowerCase() }),
    // Not proven current (a backfill, or no way to tell when): a past observation, never evidence that someone is here now.
    ...(e.late ? { reported_late: true } : {}),
  };
}
function item(e: HistoryEntry, view: PromptView): Record<string, unknown> {
  const when = coarseWhen(age(view.nowT, e));
  switch (e.entry) {
    case 'heard': return { when, ...heardItem(e, view.bodyLabel) };
    case 'read': return { when, read: e.text, device: e.device, ...(e.sender_label === null ? {} : { from: e.sender_label }),
      ...(e.from > 0 ? { continued: true } : {}), complete: e.complete, took: coarseTook(e.read_s),
      ...(e.interrupted_by === null ? {} : { stopped_by: CUT_BY[e.interrupted_by] ?? 'something' }) };
    case 'said': return { when, you_said: e.said === '' ? null : e.said, ...(e.unsaid === '' ? {} : { unsaid: e.unsaid }),
      ...(e.interrupted_by === null ? {} : { cut_off_by: CUT_BY[e.interrupted_by] ?? 'something' }) };
    case 'wrote': return { when, you_wrote: e.text, state: STATE[e.state] ?? 'unclear', ...DELIVERY(e.delivery),
      ...(e.why === null ? {} : { why: UNSENT_WHY[e.why] ?? 'it did not go out' }) };
    case 'delivery': return { when, your_message: view.writtenTexts.get(e.action) ?? null, now: STATE[e.state] ?? 'unclear',
      ...DELIVERY(e.delivery), ...(e.why === null ? {} : { why: UNSENT_WHY[e.why] ?? 'it did not go out' }) };
  }
}
/** A later receipt that follows her written message in the same window folds into that message: she sees the
 * latest state once, not the same text twice. A receipt whose message is outside the window stays. */
function foldReceipts(list: readonly HistoryEntry[]): readonly HistoryEntry[] {
  const shown = new Set(list.flatMap(e => e.entry === 'wrote' ? [e.action] : []));
  const latest = new Map<string, HistoryEntry & { entry: 'delivery' }>();
  for (const e of list) if (e.entry === 'delivery' && shown.has(e.action)) latest.set(e.action, e);
  return list.flatMap(e => {
    if (e.entry === 'delivery' && shown.has(e.action)) return [];
    const update = e.entry === 'wrote' ? latest.get(e.action) : undefined;
    return e.entry === 'wrote' && update ? [{ ...e, state: update.state, delivery: update.delivery, why: update.why }] : [e];
  });
}
function noticed(events: readonly EventEntry[], nowT: number): Record<string, unknown>[] {
  const one = (e: EventEntry): Record<string, unknown> | null => {
    switch (e.event) {
      case 'someone_spoke': return { what: 'someone was talking', addressed: e.addressed === 'to_her' ? 'to_you' : e.addressed,
        ...(e.addressed === 'to_her' ? { words: 'not caught' } : {}), when: coarseWhen(age(nowT, e)), length: coarseLength(e.t_end - e.t_start) };
      case 'arrival': return { what: e.device === 'mail' ? 'a letter arrived' : 'a message arrived', device: e.device,
        ...(e.sender_label === null ? {} : { from: e.sender_label }), when: coarseWhen(age(nowT, e)) };
      case 'self_echo': return null;
    }
  };
  const visible = events.filter(e => e.event !== 'self_echo');
  if (visible.length <= PROMPT_CAPS.noticed) return visible.map(one).filter((n): n is Record<string, unknown> => n !== null);
  // Keep the newest few as they are; fold the older ones into at most two lines (talk, arrivals).
  const keep = visible.slice(-(PROMPT_CAPS.noticed - 2));
  const older = visible.slice(0, -(PROMPT_CAPS.noticed - 2));
  const talk = older.filter(e => e.event === 'someone_spoke'), arrivals = older.filter(e => e.event === 'arrival');
  const first = talk[0];
  return [
    ...(first === undefined || first.event !== 'someone_spoke' ? [] : [{ what: 'people kept talking', how_often: howMany(talk.length),
      since: coarseWhen(age(nowT, first)) }]),
    ...(arrivals.length === 0 ? [] : [{ what: 'more messages arrived', how_often: howMany(arrivals.length) }]),
    ...keep.map(one).filter((n): n is Record<string, unknown> => n !== null),
  ];
}

export function renderCyclePrompt(view: PromptView): readonly PromptMessage[] {
  const now: Record<string, unknown> = {};
  if (view.bypassMessage !== null) now.message = { device: view.bypassMessage.device,
    ...(view.bypassMessage.from === null ? {} : { from: view.bypassMessage.from }), message_text: view.bypassMessage.text };
  if (view.heard.length) now.heard = view.heard.map(e => ({ when: coarseWhen(age(view.nowT, e)), ...heardItem(e, view.bodyLabel) }));
  if (view.hearing !== null) now.hearing = { heard_so_far: view.hearing.content, confidence: conf(view.hearing.confidence), stage: 'partial' };
  const notes = noticed(view.noticed, view.nowT);
  if (notes.length) now.noticed = notes;
  // A read she started and the body has not answered yet shows on the item itself.
  const readingNow = new Set(view.ongoing.flatMap(o => o.kind === 'read' && o.status === 'in_progress' ? [o.device + '\u0000' + o.item] : []));
  const unread = visibleUnread(view.unread);
  if (unread.length) now.unread = unread.map(c => ({ item: c.handle, device: c.device,
    ...(c.sender_label === null ? {} : { from: c.sender_label }), when: coarseWhen(age(view.nowT, c)),
    ...(c.size === null ? {} : { size: c.size }),
    progress: readingNow.has(c.device + '\u0000' + c.item) ? 'reading now' : c.upto > 0 ? 'partly read' : 'unread' }));
  if (view.unread.length > PROMPT_CAPS.unread) now.other_unread = howMany(view.unread.length - PROMPT_CAPS.unread);
  const read = view.since.filter(e => e.entry === 'read');
  if (read.length) now.read = read.map(e => item(e, view));
  const outputs = foldReceipts(view.since.filter(e => e.entry === 'said' || e.entry === 'wrote' || e.entry === 'delivery'));
  if (outputs.length) now.your_output = outputs.map(e => item(e, view));
  const ongoing = view.ongoing.filter(o => o.kind !== 'read').slice(-PROMPT_CAPS.ongoing);
  if (ongoing.length) now.ongoing = ongoing.map(o => o.kind === 'say' ? { saying: o.text, status: o.status === 'unknown' ? 'unknown' : 'in progress' }
    : { typing: o.text, status: o.status === 'unknown' ? 'unknown' : 'in progress' });
  const body = { now, earlier: foldReceipts(view.earlier).map(e => item(e, view)) };
  return Object.freeze([
    Object.freeze({ role: 'system' as const, content: COGNITIVE_DECISION_V5 }),
    Object.freeze({ role: 'user' as const, content: JSON.stringify(body) }),
  ]);
}
