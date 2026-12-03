import type { HistoryEntry } from './percept-history.ts';
import type { VisualResultRecord } from './visual-glance-contract.ts';
import { traceDigest, traceTextDigest } from './memory-trace.ts';
import type { ToolRecordRef } from './memory-trace.ts';

/** Day-only synopsis of a directly received percept. A journal locator is not a published Store ref. */
export type IntradayPercept = Readonly<{ id: string; receivedAtMs: number; observedAtMs: number | null;
  origin: ToolRecordRef | Readonly<{kind:'visual_result';journalId:string;bodyId:string;session:string;sequence:number;sha256:string}>;
  gist: string; tags: readonly string[]; precision: 'category'; qualification: 'REPORTED_PERCEPT_ONLY' }>;
export type IntradayRetention = (origin: IntradayPercept['origin']) => boolean;
/** A directed turn or a sender label establishes perception only. Other people's inputs and scenes
 * require separate trusted, source-specific retention authority. The edge cannot grant it. */
export function admittedPercept(event: IntradayPercept, permission?: IntradayRetention): boolean {
  const origin = event.origin;
  if (!permission) return origin.kind === 'percept_record_ref' && (origin.percept === 'said' || origin.percept === 'wrote');
  try { return permission(Object.freeze({...origin})) === true; } catch { return false; }
}
const topics: readonly [string, RegExp][] = [
  ['schedule', /日程|订票|会议|开会|预定|预约|行程|几点|什么时候|何時|予定|会議|schedule|meeting|appointment|timetable|deadline/iu],
  ['product', /产品|商品|型号|设备|包裹|货品|製品|商品|機種|product|model number|device|package/iu],
  ['place', /地点|位置|哪个屋|場所|位置|where|location|address/iu],
  ['quantity', /数量|几件|多少|何個|いくつ|how many|quantity|amount/iu],
  ['weather', /天气|降雨|气温|天気|weather|rain|temperature/iu],
  ['music', /音乐|歌曲|音楽|music|song/iu],
  ['visual scene', /画面|场景|視野|風景|picture|scene|view/iu],
];
function tags(text: string): string[] { return topics.filter(([, words]) => words.test(text)).map(([tag]) => tag); }
const withheld = /不要记|别记|保密|不要保存|do not (?:remember|save|record)|don't (?:remember|save|record)|off the record|記録しない|覚えないで/iu;

export function summarizeHeardOrDone(entry: HistoryEntry, index: number, journalId: string): IntradayPercept | null {
  const incoming = entry.entry === 'heard' || entry.entry === 'read';
  if (entry.entry === 'heard' && (entry.addressed.value !== 'to_her' || entry.late)
    || entry.entry === 'read' && (!entry.complete || !entry.ref)
    || entry.entry === 'wrote' && entry.state !== 'sent') return null;
  if (!incoming && entry.entry !== 'said' && entry.entry !== 'wrote') return null;
  const ref = incoming ? entry.ref : entry.report;
  const words = entry.entry === 'heard' ? entry.top : entry.entry === 'said' ? entry.said : entry.text;
  if (!ref || !words?.trim() || words.length > 4096 || withheld.test(words)) return null;
  const receivedAtMs = Math.floor(entry.received * 1000), observedAtMs = entry.observed === null ? null : Math.floor(entry.observed * 1000);
  const common = { kind:'percept_record_ref' as const, journalId, bodyId:ref.body_id, session:ref.session,
    sequence:ref.seq, historyIndex:index, contentSha256:traceTextDigest(words), contentUnits:words.length, receivedAtMs, observedAtMs };
  const origin: ToolRecordRef = entry.entry === 'heard' || entry.entry === 'read'
    ? {...common, percept:entry.entry, readAction:entry.entry === 'read' ? entry.action : null}
    : entry.entry === 'said' ? {...common, percept:'said', action:entry.action, outcome:entry.complete ? 'said_in_full' : 'said_partly'}
    : {...common, percept:'wrote', action:entry.action, outcome:entry.delivery === 'CLIENT_REPORTED_RECEIVED'
      ? 'sent:CLIENT_REPORTED_RECEIVED' : 'sent:UNKNOWN'};
  const themes = tags(words), question = /[?？]/u.test(words);
  const action = entry.entry === 'heard' ? 'I heard a turn addressed to me' : entry.entry === 'read' ? 'I read a message'
    : entry.entry === 'said' ? (entry.complete ? 'I finished saying something' : 'I spoke only part of a turn')
    : 'I sent written text';
  return {id:'percept-'+traceDigest([journalId,ref.body_id,ref.session,ref.seq,index,entry.entry]), receivedAtMs, observedAtMs, origin,
    gist:action+(themes.length ? ' about '+themes.join(' and ') : '')+(question ? ' with a question.' : '.'),
    tags:[entry.entry,...themes,...(question ? ['question'] : [])], precision:'category', qualification:'REPORTED_PERCEPT_ONLY'};
}

export function summarizeScene(record: VisualResultRecord, journalId: string, received: number, observed: number | null): IntradayPercept | null {
  if (record.status !== 'seen' || !record.frame) return null;
  const sha256 = traceDigest(record);
  return {id:'percept-'+sha256, receivedAtMs:Math.floor(received*1000), observedAtMs:observed === null ? null : Math.floor(observed*1000),
    origin:{kind:'visual_result',journalId,bodyId:record.body_id,session:record.session,sequence:record.seq,sha256},
    gist:'I received a visual observation of a scene.', tags:['seen','visual scene'], precision:'category', qualification:'REPORTED_PERCEPT_ONLY'};
}

/** Only registered coarse topic cues nominate episodes. Equal evidence keeps multiple referents unresolved. */
export function selectIntradayPercept(events: readonly IntradayPercept[], query: string): IntradayPercept | null {
  const wanted = tags(query);
  const ranked = events.map(event => ({event, score: wanted.filter(tag => event.tags.includes(tag)).length}))
    .filter(row => row.score > 0).sort((a,b) => b.score - a.score);
  return ranked[0] && ranked[0].score !== ranked[1]?.score ? ranked[0].event : null;
}
