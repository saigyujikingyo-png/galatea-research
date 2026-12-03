import type { SourceRef } from './contracts.ts';
import type { RetrievalSnapshot } from './retrieval-types.ts';
import type { MemoryHybridHit, MemoryHybridResult } from './memory-hybrid-retrieval.ts';
import { memoryLexicalTerms } from './memory-hybrid-retrieval.ts';
import { memoryTraceRecords, traceTextDigest } from './memory-trace.ts';
import type { DialogueRecordRef, MemoryTrace, ToolRecordRef } from './memory-trace.ts';
import { canonical } from './wf1-json.ts';

type Origin = ToolRecordRef | DialogueRecordRef;
type Memory = RetrievalSnapshot['selected'][number]['memory'];
export type EpisodeQuestion = Readonly<{ dayClaim: 2; cue: string; day: string; knownByMs?: number;
  relation?: string; askedFor?: string; source?: Origin['percept']; basis?: 'auto' | 'note' | 'original' }>;
export type ClaimCandidate = Readonly<{ memory: Memory; trace: MemoryTrace; turn: number; origin: Origin }>;
type Position = 'BEFORE' | 'AT' | 'AFTER';
type EpisodeEntry = Readonly<{ ref: Readonly<SourceRef>; position: Position; validFromDay: string;
  validToDay: string | null; knownAtMs: number; source: Origin['percept']; operation: 'assert' | 'change' | 'correct' }>;
export type EpisodeContext = Readonly<{ knownByMs: number; candidateRefs: readonly Readonly<SourceRef>[];
  distinctRecords: number; timeline: readonly EpisodeEntry[];
  conflict?: true;
  navigation?: Readonly<{ route: EpisodeRoute; ordinaryReason: MemoryHybridResult['reason'] }>;
  leads?: readonly Readonly<{ ref: Readonly<SourceRef>; source: Origin['percept']; knownAtMs: number; validFromDay: string; validToDay: string | null }>[];
  links: readonly Readonly<{ from: Readonly<SourceRef>; to: Readonly<SourceRef>; operation: 'change' | 'correct' }>[] }>;
export type EpisodeRoute = 'SITUATION_CUE' | 'CUE_LEAD_ONLY' | 'SEMANTIC_LEAD_ONLY' | 'NO_LEAD';
export type EpisodeNavigation = Readonly<{ route: EpisodeRoute; hits: readonly MemoryHybridHit[]; ordinaryReason: MemoryHybridResult['reason'] }>;
export const isEpisodeLead = (route: EpisodeRoute) => route === 'CUE_LEAD_ONLY' || route === 'SEMANTIC_LEAD_ONLY';
export type NativeRecallRanking = MemoryHybridResult & Readonly<{ episodeNavigation?: EpisodeNavigation }>;
type Plan = Readonly<{ episode: EpisodeContext; leadOnly: boolean; target: ClaimCandidate | null; basis: 'note' | 'original';
  reason: 'INVALID_QUESTION' | 'NO_GRANTED_MATCH' | 'NOT_RETRIEVED' | 'AMBIGUOUS' | 'UNRECORDED_ATTRIBUTE' | 'NO_EXACT_QUOTE' | null }>;

const normalized = (s: string) => s.normalize('NFKC').toLowerCase().trim();
const ref = (m: Readonly<SourceRef>) => Object.freeze({ id: m.id, revision: m.revision });
const key = (m: Readonly<SourceRef>) => JSON.stringify([m.id, m.revision]);
const stop = new Set(('a an the and or of in on at to is was were it that this from for with what where when did do you i '
  + 'remember about by as into out off through up upon over under along beside near during after before around between among '
  + 'which who my me please could would our does how 的 了 是 在 那个 这个 我 你 什么 那 这 边 上 呢 吗').split(' '));
const directional = new Set('above below over under underneath before after behind inside outside left right 左 右 上 下 前 后 上方 下方 左侧 右侧 上面 下面 之前 之后 前面 后面 里面 外面'.split(' '));
function withoutRestatedDay(value: string, day: string): string {
  const [year, month, date] = day.split('-').map(Number), months = 'January February March April May June July August September October November December'.split(' ');
  const name = months[(month ?? 0) - 1];
  if (!name || !year || !date) return value;
  const monthWord = '(?:' + name + '|' + name.slice(0, 3) + '\\.?)', dayWord = '0?' + date + '(?:st|nd|rd|th)?';
  const yearIfGiven = '(?:,?\\s+' + year + '\\b|(?!,?\\s+\\d{4}\\b))';
  const english = '\\b(?:' + monthWord + '\\s+' + dayWord + '|' + dayWord + '\\s+(?:of\\s+)?' + monthWord + ')\\b' + yearIfGiven;
  const chinese = '(?<![\\d年])(?:' + year + '年)?0?' + month + '月0?' + date + '[日号]';
  return value.replace(new RegExp('(?<!\\d)' + day + '(?!\\d)|' + english + '|' + chinese, 'giu'), ' ');
}
// Speech-act terms are stripped only for finding a possible topic in an unanchored question.
// These words are never used to excuse a missing qualifier on a confirmed reference.
const discourseWords = new Set(('am are be been being can could have had has would should will may might saw see seen hear heard read wrote '
  + 'said say says saying tell told give gave given note notes record records original exact quote verbatim worded wording phrased word words ask asked mention mentioned '
  + 'get find check look up verify recorded reported remember happened happen mean meant one ones item thing other it its they them '
  + 'about this these that those there here then their mine yours we us was were from our own '
  + '我 想 请 它 它的 这个 那个 那件 物品 那件事 哪 何处 哪里 如何 怎么 怎样 能 原始 记录 笔记 原文 原句 原话 告诉 核对 核实 说 听到 看到').split(' '));
function discoveryWords(request: string): string {
  return cueWords(request).filter(word => !discourseWords.has(word) && !directional.has(word)).join(' ');
}
function chineseEvidenceReference(clause: string): { reference: string; attribute?: string } | null {
  // Split the epistemic predicate from its object, on either side of the topic. Preserve a
  // proposed material or other substantive complement even when phrased as a yes/no question.
  const frame = /(?:(?:在)?(?:当时|那时|彼时|那个时候)\s*)?(?:(?:你|我们|当事人)\s*)?(?:能不能|能否|可不可以|是否能|是否可以|可以|能够|能)\s*(?:确认|确定|核对|核实|查明)/u.exec(clause);
  if (!frame) return null;
  const before = clause.slice(0, frame.index).trim();
  const after = clause.slice(frame.index + frame[0].length).trim().replace(/[吗呢]$/u, '').trim()
    .replace(/^(?:当时|那时|彼时)\s*/u, '');
  const generic = /^(?:到|出|的|是|了|一下|还有|究竟|到底|哪些|哪个|什么|哪一[条份个项次种]|情况|内容|结论|说法|记录|状态|事实|真伪|这一点|这件事|如此|是否属实|\s)*$/u;
  const scoped = /^(.+?)\s*(?:当时|彼时|那时|那个时候)\s*的\s*(.+)$/u.exec(before);
  const reference = [scoped?.[1]?.trim() ?? before, generic.test(after) ? '' : after].filter(Boolean).join(' ');
  return scoped ? { reference, attribute: scoped[2]!.trim() } : { reference };
}
// Wording is an operation on a source. Remove just that predicate before testing what
// the note must say, leaving any object, event or method in its complement intact.
const englishQuoteSubject = String.raw`(?:it|that|this|they|(?:the |that |this |its |their )?(?:original |source )?(?:note|record|log|entry|line|sentence|statement|speaker|author))`;
const quotePassive = new RegExp(String.raw`\bhow\s+(?:(?:exactly|precisely)\s+)?(?:was|were|is|are)\s+${englishQuoteSubject}\s+(?:(?:originally|exactly)\s+)?(?:worded|phrased|expressed)\b`, 'giu');
const quoteActive = new RegExp(String.raw`\bhow\s+(?:did|does|do)\s+${englishQuoteSubject}\s+(?:(?:word|phrase|express)(?:\s+it\b)?\b|put\s+it(?:\s+in\s+words)?(?=\s*$))`, 'giu');
const quoteWords = new RegExp(String.raw`\bwhat\s+(?:(?:exact|original)\s+)?(?:words|wording|phrase)\s+(?:did|does|do)\s+${englishQuoteSubject}\s+(?:use|choose)\b`, 'giu');
const zhSource = String.raw`(?:原文|原句|原话|(?:原始|原本的|原|这份|那份)?(?:笔记|记录|日志))(?:里面|里|中|上)?`;
const quotePredicate = new RegExp(zhSource + String.raw`(?:究竟|到底|具体|原来)?是?(?:怎么|怎样|如何)(?:(?:措辞|表述|记述)的?|(?:写|说|记)(?:下来|下)?(?:的|着)?(?:呢|吗)?(?=\s*$))`, 'gu');
const quoteInverted = new RegExp('(?:' + zhSource + ')?' + String.raw`(?:写|说|记|用)(?:下来|下)?的?(?:是|成|了)?(?:怎样|什么|哪种)(?:样|的)?(?:原话|原句|字句|措辞|表述)`, 'gu');
const wordingNoun = /^(?:(?:the |its )?(?:exact |original )?(?:words|wording|phrase)|原话|原句|原文|措辞)$/iu;
function wordingComplement(text: string, original: boolean): string {
  const rest = text.replace(quotePassive, ' ').replace(quoteActive, ' ').replace(quoteWords, ' ')
    .replace(quotePredicate, ' ').replace(quoteInverted, ' ')
    .replace(/(?:怎样|怎么|如何)(?:措辞|表述|遣词)(?:的)?/gu, ' ');
  if (original && /^(?:请|核对|核实|告诉我|具体|究竟|到底|是|\s)*(?:怎么|如何|怎样)(?:写|说|记)(?:的|呢|吗|\s)*$/u.test(rest)) return '';
  return rest;
}
/** Match the scene separately from the requested attribute or evidence operation. */
export function episodeCue(q: EpisodeQuestion): Readonly<{ reference: string; request: string; excluded: readonly string[]; discovery: string; wording: boolean; attribute?: string }> {
  const focus: string[] = [], implied: string[] = [], requests: string[] = [], excluded: string[] = [];
  const attributes: string[] = [];
  let needsName = false, wording = false;
  const named = /^(?:(?:yes|right|correct)[,\s]+)?(?:i (?:meant?\b|was referring to|am referring to|was talking about|am talking about)|i['’]m (?:referring to|talking about)|the (?:one|item|object) i (?:mean|meant) (?:is|was)|as for|regarding|about|我(?:指的是|指的|指|说的是|说的|问的是|问的|确认的是)|说的是|就是|关于|至于|说到|说起)\s*/iu;
  const operation = /^(?:(?:and|then|now|please)\s+)*(?:what|which|when|where|who|how|can you|could you|would you|does|did|tell|show|quote|check|verify|look up|read back|give me|remind me)\b|^(?:请|帮我|麻烦|告诉我|核对|核实|能否|能不能|查一下|查一查|我想知道|它的.{0,16}(?:是什么|多少)|原(?:文|话|句)(?:是|怎么))/iu;
  const enTail = /\b(about|regarding|concerning|for|belongs? to|goes? with|corresponds? to|is assigned to)\s+(.+)$/iu;
  const zhTarget = /(?:关于|有关|针对)(.+?)(?:的(?:原始记录|记录|原文|笔记|原句|原话)|[。？?]|$)/u;
  const denial = /\b(?:not|never|except|excluding|neither|instead of|rather than|don't|don’t|didn't|didn’t)\b|(?:不是|并非|并不是|不指|别把|不要把|并不指|排除)/iu;
  const chunks = withoutRestatedDay(q.cue.normalize('NFKC'), q.day).replace(/\s+(?:and|then)\s+(?=(?:what|which|where|tell me|check|quote|look up)\b)/giu, ', ')
    .replace(/(?<=[\p{Script=Han}」』”])(?=请(?:帮我|查|核|告|问|找|看)|告诉我|我想知道)/gu, '，')
    .split(/[,.!?;:，。！？；：、—–\n]+/u).map(s => s.trim()).filter(Boolean);
  for (const chunk of chunks) {
    if (/^(?:yes|right|okay|correct|对|嗯|没错|是的)$/iu.test(chunk)) continue;
    const retracts = /^(?:no|wrong one|the other one|不对|是另一个|另一个|我(?:把它们?)?(?:弄混|记错|搞混)了|i (?:mixed them up|confused the two))$/iu.test(chunk);
    if (denial.test(chunk) || retracts) {
      excluded.push(...focus, chunk); focus.length = 0; implied.length = 0; needsName = true; continue;
    }
    const complement = wordingComplement(chunk, q.basis === 'original');
    const asksWording = complement !== chunk;
    wording ||= asksWording;
    const verification = chineseEvidenceReference(complement);
    if (verification) {
      requests.push('核实');
      if (verification.attribute) attributes.push(verification.attribute);
    }
    const clause = (verification?.reference ?? complement).replace(/^yes\b\s*/iu, '').trim();
    if (!clause) continue;
    const other = /^(?:(?:是|就是)另一个|the other one is)\s*/iu;
    if (asksWording && focus.length) { requests.push(clause); continue; }
    if ((!asksWording || named.test(chunk)) && (named.test(clause) || other.test(clause))) {
      const item = clause.replace(named.test(clause) ? named : other, '').trim();
      if (item && !/^(?:it|the other (?:one|item)|(?:that|this) (?:one|item)|另一个|那个|它)$/iu.test(item)) {
        if (other.test(clause)) { excluded.push(...focus); focus.length = 0; }
        focus.push(item); needsName = false;
      }
    } else if (asksWording || operation.test(clause) || /怎么|怎样|如何/u.test(clause) || /^(?:its|that note|the note|其|它的|该(?:物品|物件)).*(?:which|what|give|say|什么|哪|多少|原句)/iu.test(clause)) {
      requests.push(clause);
      const indirect = enTail.exec(clause);
      const target = indirect?.[2] ?? zhTarget.exec(clause)?.[1];
      if (target && !/^(?:it\b|its\b|their\b|this one\b|that one\b|the same (?:item|object)\b|它|此物|该(?:物品|物件|物体))/iu.test(target)) {
        // "For shipment" in a question about an already named item can describe the use
        // of the requested code. Only use this indirect phrase to locate an otherwise unnamed item.
        if (indirect?.[1]?.toLowerCase() === 'for') implied.push(target.trim());
        else { focus.push(target.trim()); needsName = false; }
      }
    } else {
      // A correction may be followed by a bare noun phrase. A retracted turn is resolved
      // downstream only by a complete approved subject with all of its supplied qualifiers.
      const item = clause.replace(/^(?:it(?:'s|’s| is| was)|actually[, ]+|(?:其实)?是(?:那个|那件)?)\s*/iu, '').trim();
      if (needsName && /^(?:it|(?:the )?(?:other|another|different|same|wrong) (?:one|item|object)|this one|that one|另一个|那个|它)$/iu.test(item)) continue;
      if (item) { focus.push(item); needsName = false; }
    }
  }
  const reference = needsName ? '' : (focus.length ? focus : implied).join(' ');
  const discovery = !reference && !excluded.length ? discoveryWords(requests.join(' ')) : '';
  // A structured field may name an attribute, ask a concrete event question, or ask for
  // the original words. It can refine the evidence request, never identify a new object.
  for (const field of (q.askedFor ?? '').normalize('NFKC').split(/[,.!?;:，。！？；：\n]+/u).map(s => s.trim()).filter(Boolean)) {
    const rest = wordingComplement(field, q.basis === 'original').trim();
    const quotes = rest !== field || wordingNoun.test(rest);
    wording ||= quotes;
    if (!rest || wordingNoun.test(rest)) continue;
    requests.push(rest);
    if (!quotes && !operation.test(rest) && !/怎么|怎样|如何|何时|哪里|多少|什么/u.test(rest)) attributes.push(rest);
  }
  return { reference, request: requests.join(' '), excluded, wording, discovery,
    ...(attributes.length ? { attribute: attributes.join(' ') } : {}) };
}
function terms(s: string) {
  return new Set([...memoryLexicalTerms(normalized(s)).keys()].map(t => t.slice(2)).filter(t => !stop.has(t)));
}
const orderedWords = new Intl.Segmenter('zh', { granularity: 'word' });
function cueWords(s: string): string[] {
  // The discovery vocabulary contains overlapping splits in three languages. Use a single
  // ordered spelling for a spatial relation so those alternative splits cannot move an endpoint.
  const value = normalized(s).replace(/(在[\p{Script=Han}]{1,12}?)([上下左右前后])(?=的|[。，]|$)/gu, '$1 $2 ');
  return [...orderedWords.segment(value)].filter(p => p.isWordLike).map(p => p.segment)
    .filter(t => !stop.has(t) || directional.has(t));
}
function spatialOrder(descriptors: readonly string[], statement: string): boolean {
  const actual = normalized(statement);
  return descriptors.every((term, index) => {
    if (!directional.has(term)) return true;
    // English generally places the relation between the endpoints; Chinese can put it after both.
    const start = Math.max(0, Math.min(index - 1, descriptors.length - 3));
    const triple = descriptors.slice(start, start + 3);
    if (triple.length < 3) return false;
    let offset = 0;
    return triple.every(word => {
      const at = actual.indexOf(word, offset);
      if (at < 0) return false;
      offset = at + word.length; return true;
    });
  });
}
function requestedAttribute(parsed: ReturnType<typeof episodeCue>): QuestionProperty {
  const { request, reference } = parsed;
  // A named result slot ("what price did ...", "what was its price?", "它的价格是多少")
  // differs from a general request to report what the note said.
  const head = /\b(?:what|which)\s+(?!(?:is|are|was|were|did|do|does|has|had|can|could|would|will)\b)([\p{L}\p{N}'’ -]{1,64}?)\s+(?:did|do|does|was|were|is|are|has|had|will|belongs?(?=\s+to)|goes?(?=\s+with)|corresponds?(?=\s+to))\b/iu;
  const possessive = /\b(?:what|which)\s+(?:is|was|were|are)\s+(?:its|their)\s+([\p{L}\p{N}-]+(?:\s+[\p{L}\p{N}-]+){0,2})/iu;
  const zh = /(?:它|其|这(?:个|件)物品|该物品)的?([\p{Script=Han}]{1,10}?)(?:是什么|是多少|是哪[一种个]|多少)/u;
  const bare = /^(?:请问)?([\p{Script=Han}]{1,12}?)(?:是什么|是多少|是哪[一种个]|多少)(?=[呢吗]?(?:\s|$))/u;
  const named = parsed.attribute ?? head.exec(request)?.[1] ?? possessive.exec(request)?.[1] ?? zh.exec(request)?.[1] ?? bare.exec(request)?.[1];
  // Asking for verbatim evidence does not replace a specific cost, event or method in the question.
  const label = named && !wordingNoun.test(named.trim()) ? named : undefined;
  // Remove evidence-operation phrases as units. ICU can split 原句 into two characters,
  // while the adjacent event (such as 复位) describes what the cited source must cover.
  const source = label ?? request.replace(/(?:请|帮我|麻烦)?(?:核对|核实|查阅|告诉我)(?:一下)?|关于|有关|针对|(?:该|此)(?:物品|物体|物件)|原始记录|原件|原句|原话|原文|逐字|其(?=[\p{Script=Han}])/gu, ' ');
  const frame = /\b(where|when|how)\b/iu.exec(request)?.[1]?.toLowerCase();
  const role = label ? null
    : frame === 'where' || /哪里|何处|什么地方|哪个地点/u.test(request) ? 'place'
    : frame === 'when' || /何时|什么时候|几点/u.test(request) ? 'time'
    : /\bhow\s+(?:did|do|does|can|was|were)\b|怎么|怎样|如何/iu.test(request) ? 'method' : null;
  const referenceWords = terms(reference);
  const needed = cueWords(source).filter(t => !discourseWords.has(t) && !directional.has(t)
    && (label !== undefined || !referenceWords.has(t)));
  return { needed, role };
}
type QuestionProperty = Readonly<{ needed: readonly string[]; role: 'place' | 'time' | 'method' | null }>;
function wordRoot(t: string): string {
  if (!/^[a-z]{4,}$/u.test(t)) return t;
  return t.replace(/ies$/u, 'y').replace(/(?:ing|ed|s)$/u, '').replace(/e$/u, '');
}
function supportsAttribute(trace: MemoryTrace, property: QuestionProperty): boolean {
  if (!property.needed.length && !property.role) return true;
  const subject = normalized(trace.semantics.subject!.text);
  const relation = (trace.semantics.relation ?? '').replace(/[_-]+/g, ' ');
  const statement = normalized(trace.statement).split(subject).join(' ');
  const contains = (s: string) => {
    const words = new Set([...terms(s)].map(wordRoot));
    return property.needed.every(t => words.has(wordRoot(t)));
  };
  if (!property.role) return contains(relation + ' ' + statement);
  // A request for an event's place, time or means needs both roles in one source clause.
  // Publication and validity clocks do not establish when an event occurred.
  const role = property.role;
  const typed = { place: /\b(?:place|location|site|venue|address|position|destination)\b|地点|地址|位置/iu,
    time: /\b(?:time|date|hour|timestamp|day)\b|时间|时刻|日期/iu,
    method: /\b(?:method|means|mechanism|technique|procedure)\b|方法|方式|手段/iu };
  if (typed[role].test(relation) && contains(relation)) return true;
  const clue = { place: /\b(?:near|beside|behind|inside|outside|under|above|opposite)\s+\w|\b(?:at|in|on|to)\s+(?:the|a|an)\s+\w|位于|旁边|上方|下方|附近|在.{1,12}(?:室|站|厅|场|台|门|楼)/iu,
    time: /\b(?:noon|midnight|yesterday|today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|\b(?:at\s+\d{1,2}(?:\s*(?:am|pm)|:\d{2})?|\d{4}-\d{2}-\d{2})\b|凌晨|中午|半夜|周[一二三四五六日]|[零一两二三四五六七八九十\d]+点/u,
    method: /\b(?:using|via|through|by means of|by\s+\w+ing|with\s+(?:a|an|the))\b|采用|利用|通过|借助/iu };
  return statement.split(/[.!?;:,。！？；：，]|\b(?:and then|then|while)\b|随后|接着/u)
    .some(clause => contains(clause) && clue[role].test(clause));
}
export function clarificationTopic(memory: Memory): string | null {
  const trace = memory.trace, label = trace?.semantics.subject?.text;
  if (!trace || !label || Buffer.byteLength(label) > 96 || normalized(label) === normalized(trace.statement)
    || !normalized(trace.statement).includes(normalized(label))) return null;
  const value = trace.semantics.value?.text;
  return value && normalized(label).includes(normalized(value)) ? null : label;
}
/** A conflict can offer a literal note label. Never infer a time of day from an opaque note name. */
export function conflictSourceLabel(memory: Memory): string | null {
  const trace = memory.trace;
  if (!trace) return null;
  const statement = trace.statement;
  const label = /(?:根据|据|引自|来自|记在|见于|按|在)[《「“]?([\p{Script=Han}\d]{1,9}?(?:日志|手记|笔记|备忘录|记录|记|簿|册))(?=[》」”中里写载称标说：:，,])/u.exec(statement)?.[1]
    ?? /(?:^|[，。；：\s《「“])([\p{Script=Han}\d]{1,9}?(?:日志|手记|笔记|备忘录|记录|记|簿|册))(?=[》」”中里称把将写标载说：:，,])/u.exec(statement)?.[1]
    ?? /(?:^|[.;:]\s*|\baccording to (?:the )?)([A-Za-z][\w-]*(?: [\w-]+){0,2} (?:log|register|ledger|notebook|report))(?=\s*[:,;—]|\s+(?:says|notes|records|lists|describes|shows)\b)/iu.exec(statement)?.[1];
  if (!label || Buffer.byteLength(label) > 72 || normalized(label) === normalized(statement)) return null;
  const value = trace.semantics.value?.text;
  return value && normalized(label).includes(normalized(value)) ? null : label;
}
export function describeEpisodeLeads(q: EpisodeQuestion, now: number, granted: readonly Memory[], hits: readonly Readonly<SourceRef>[]) {
  return Object.freeze(hits.flatMap(hit => {
    const memory = granted.find(m => key(m) === key(hit));
    if (!memory?.trace || !episodeEligible(memory, now, q)) return [];
    const trace = memory.trace, rows = citedRows(memory, trace, q.source);
    return [...new Set(rows.map(row => row.origin.percept))].map(source => Object.freeze({ ref: ref(memory), source,
      knownAtMs: observedThrough(memory, trace), validFromDay: trace.validFromDay, validToDay: trace.validToDay }));
  }));
}
function track(trace: MemoryTrace) {
  const { subject, relation } = trace.semantics;
  return subject?.kind !== 'pronoun' && subject?.text && relation
    ? JSON.stringify([normalized(subject.text), normalized(relation)]) : null;
}
function observedThrough(memory: Memory, trace: MemoryTrace): number {
  return Math.max(memory.recordedAt, ...memoryTraceRecords(trace).map(source =>
    Math.max(source.receivedAtMs, source.observedAtMs ?? 0)));
}
export function episodeEligible(memory: Memory, requestAtMs: number, q: EpisodeQuestion): boolean {
  const cut = q.knownByMs ?? requestAtMs, trace = memory.trace;
  if (cut > requestAtMs || !trace || !track(trace) || observedThrough(memory, trace) > cut
    || (q.relation !== undefined && normalized(trace.semantics.relation!) !== normalized(q.relation))) return false;
  return memoryTraceRecords(trace).some((origin, turn) => (!q.source || origin.percept === q.source)
    && (trace.version === 1 || trace.contributors.some(c => c.spans.some(s => s.turn === turn))));
}
function position(trace: MemoryTrace, day: string): Position {
  if (trace.validFromDay > day) return 'AFTER';
  return trace.validToDay !== null && trace.validToDay < day ? 'BEFORE' : 'AT';
}
function identity(origin: Origin) {
  // The same committed journal turn has both percept and dialogue locator representations.
  return JSON.stringify([origin.journalId, origin.bodyId, origin.session, origin.sequence, origin.historyIndex,
    origin.percept, origin.contentSha256]);
}
export function citedContributors({ trace, turn }: ClaimCandidate) {
  return trace.version === 1 ? trace.contributors : trace.contributors.filter(c => c.spans.some(s => s.turn === turn));
}
export function citedSpans(candidate: ClaimCandidate) {
  return citedContributors(candidate).flatMap(c => c.spans.filter(s => !('turn' in s) || s.turn === candidate.turn));
}
function quoteOpportunity(candidate: ClaimCandidate) {
  const statement = candidate.trace.statement, digest = traceTextDigest(statement);
  if (citedContributors(candidate).length !== 1) return -1;
  const spans = citedSpans(candidate);
  if (spans.some(s => s.end - s.start === statement.length && s.quoteSha256 === digest)) return 2;
  return spans.some(s => s.end - s.start > statement.length) ? 1 : 0;
}
function meaning(trace: MemoryTrace) {
  const { value, polarity, modality } = trace.semantics;
  // A missing structured value does not establish agreement between different statements.
  return canonical([value, polarity, modality, trace.semanticKind, value === null ? trace.statement : null]);
}
function citedRows(memory: Memory, trace: MemoryTrace, source: EpisodeQuestion['source']): ClaimCandidate[] {
  return memoryTraceRecords(trace).flatMap((origin, turn) => {
    const candidate = { memory, trace, origin, turn };
    return (!source || origin.percept === source) && citedContributors(candidate).length ? [candidate] : [];
  });
}

/** Up to four live grants. Use cues to identify a track, then inspect *all* its eligible alternatives.
 * Ranking and repeated publications never establish which state is true. An inaccessible or rank-omitted
 * contradiction still blocks an answer. Only retrieved neighbours may enter the counted context. */
export function planEpisodeRecall(q: EpisodeQuestion, requestAtMs: number, granted: readonly Memory[],
  hits: readonly Readonly<SourceRef>[], parsed = episodeCue(q)): Plan {
  const knownByMs = q.knownByMs ?? requestAtMs, admitted = new Set(hits.map(key)), cue = terms(parsed.reference);
  let candidateRefs: readonly Readonly<SourceRef>[] = [], distinctRecords = 0, timeline: readonly EpisodeEntry[] = [];
  let links: EpisodeContext['links'] = [], conflict = false;
  function plan(reason: Plan['reason'], target: ClaimCandidate | null = null, basis: Plan['basis'] = 'note', leadOnly = false): Plan {
    return { reason, leadOnly, target, basis, episode: Object.freeze({ knownByMs, candidateRefs: Object.freeze(candidateRefs),
      distinctRecords, timeline: Object.freeze(timeline), links: Object.freeze(links), ...(conflict ? { conflict: true as const } : {}) }) };
  }
  if (knownByMs > requestAtMs) return plan('INVALID_QUESTION');
  if (!parsed.reference) return plan('NO_GRANTED_MATCH');
  const descriptors = cueWords(parsed.reference), questionTerms = terms(parsed.request), attribute = requestedAttribute(parsed);
  const tracks = new Map<string, { score: number; subject: string; requested: number; anchored: boolean; rows: ClaimCandidate[]; supports: boolean }>();
  for (const memory of granted) {
    if (!episodeEligible(memory, requestAtMs, q)) continue;
    const trace = memory.trace!, id = track(trace)!, group = tracks.get(id) ?? {
      score: 0, subject: normalized(trace.semantics.subject!.text), requested: 0, anchored: false, rows: [], supports: false };
    if (parsed.excluded.some(piece => normalized(piece).includes(group.subject))) continue;
    const subjectWords = terms(trace.semantics.subject!.text);
    const words = terms(trace.statement + ' ' + trace.semantics.subject!.text);
    // A standalone Han noun in a cue can be the head of a compound in a note (灯 in 蓝灯).
    // Add only the queried word; splitting every compound into characters would invent overlap.
    for (const term of cue) if (/^\p{Script=Han}$/u.test(term) && normalized(trace.semantics.subject!.text).includes(term)) {
      words.add(term); subjectWords.add(term);
    }
    // Duplicating a note cannot raise its track score. Subject overlap breaks otherwise equal scene cues.
    const shared = [...cue].filter(term => words.has(term));
    const valueWords = terms((trace.semantics.value?.text ?? '') + ' ' + (trace.semantics.relation ?? ''));
    const grounded = shared.filter(term => subjectWords.has(term) || !valueWords.has(term));
    const score = grounded.length + .35 * grounded.filter(term => subjectWords.has(term)).length;
    // One shared room or adjective is enough to find a lead, not enough to identify an
    // object when the rest of the cue points elsewhere. Repeated terms count only once.
    const subjectHit = grounded.some(term => subjectWords.has(term));
    const wholeSubject = subjectHit && [...subjectWords].every(term => cue.has(term));
    const separate = grounded.some((term, i) => grounded.slice(i + 1).some(other => !term.includes(other) && !other.includes(term)));
    // Partial cues can omit descriptors. A qualifier actually supplied by the question cannot
    // disappear simply because the target is absent from this small grant.
    const relationWords = terms(trace.semantics.relation!.replace(/[_-]+/g, ' '));
    group.supports ||= supportsAttribute(trace, attribute);
    group.requested = Math.max(group.requested, [...questionTerms].filter(term => relationWords.has(term)).length);
    let explained = descriptors.length > 0 && descriptors.every(term =>
      words.has(term) || relationWords.has(term) || directional.has(term));
    if (explained) explained = spatialOrder(descriptors, trace.statement);
    if (explained && (wholeSubject || (!parsed.excluded.length && ((subjectHit && cue.size === 1) || separate)))) group.anchored = true;
    group.score = Math.max(group.score, score || (shared.length ? .1 : 0));
    group.rows.push(...citedRows(memory, trace, q.source));
    tracks.set(id, group);
  }
  const ordered = [...tracks.values()].filter(g => g.score > 0).sort((a, b) => b.score - a.score);
  if (!ordered.length) return plan('NO_GRANTED_MATCH');
  let closest = ordered.filter(g => ordered[0]!.score - g.score < 1);
  // An attribute can distinguish relations of a named subject. It cannot nominate a different subject.
  if (new Set(closest.map(g => g.subject)).size === 1 && closest.some(g => g.anchored)) {
    if (attribute.needed.length || attribute.role) {
      closest = closest.filter(g => g.supports);
      if (!closest.length) return plan('UNRECORDED_ATTRIBUTE');
    }
    const bestRelation = Math.max(...closest.map(g => g.requested));
    if (bestRelation > 0) closest = closest.filter(g => g.requested === bestRelation);
  }
  if (parsed.excluded.length && (closest.length !== 1 || !closest[0]!.anchored)) return plan('NO_GRANTED_MATCH');
  const rows = closest.flatMap(g => g.rows), retrieved = rows.filter(r => admitted.has(key(r.memory)));
  candidateRefs = [...new Map(retrieved.map(r => [key(r.memory), ref(r.memory)])).values()];
  distinctRecords = new Set(retrieved.map(r => identity(r.origin))).size;
  if (closest.length > 1 || !closest[0]!.anchored) return plan('AMBIGUOUS', null, 'note', true);
  if (!retrieved.length) return plan('NOT_RETRIEVED');

  // Return the nearest known interval on either side, and the active interval. Collapse derivations
  // from the same recorded turn, preserving genuinely different notes and conflicting alternatives.
  const previousEnd = rows.map(r => r.trace.validToDay).filter((d): d is string => d !== null && d < q.day).sort().at(-1);
  const nextStart = rows.map(r => r.trace.validFromDay).filter(d => d > q.day).sort()[0];
  const entries = new Map<string, EpisodeEntry>();
  for (const row of retrieved) {
    const p = position(row.trace, q.day), c = citedContributors(row);
    if (c.length !== 1 || (p === 'BEFORE' && row.trace.validToDay !== previousEnd)
      || (p === 'AFTER' && row.trace.validFromDay !== nextStart)) continue;
    const id = canonical([identity(row.origin), meaning(row.trace), p, row.trace.validFromDay, row.trace.validToDay]);
    if (entries.has(id)) continue;
    entries.set(id, Object.freeze({ ref: ref(row.memory), position: p, validFromDay: row.trace.validFromDay,
      validToDay: row.trace.validToDay, knownAtMs: observedThrough(row.memory, row.trace), source: row.origin.percept, operation: c[0]!.op }));
  }
  timeline = [...entries.values()].sort((a, b) => a.validFromDay.localeCompare(b.validFromDay) || a.knownAtMs - b.knownAtMs);
  // Item numbers are local to a single formation of these exact source records. Temporal adjacency,
  // equal text, and matching item numbers in a later independent publication cannot create a link.
  const sameFormation = (a: MemoryTrace, b: MemoryTrace) => a.version === b.version
    && a.formationSha256 === b.formationSha256 && canonical(memoryTraceRecords(a)) === canonical(memoryTraceRecords(b));
  const displayed = new Set(timeline.map(entry => key(entry.ref)));
  const updates = new Map<string, EpisodeContext['links'][number]>();
  for (const newer of rows) {
    const [update] = citedContributors(newer);
    if (!update || update.op === 'assert' || !update.targets.length || citedContributors(newer).length !== 1) continue;
    for (const prior of rows) {
      if (key(prior.memory) === key(newer.memory) || !sameFormation(prior.trace, newer.trace)) continue;
      const priorItems = citedContributors(prior);
      if (priorItems.length !== 1 || !update.targets.includes(priorItems[0]!.itemId)) continue;
      const change = Object.freeze({ from: ref(prior.memory), to: ref(newer.memory), operation: update.op });
      updates.set(canonical(change), change);
    }
  }
  links = [...updates.values()].filter(link => displayed.has(key(link.from)) && displayed.has(key(link.to)));
  const inWindow = rows.filter(r => position(r.trace, q.day) === 'AT');
  const currentRefs = new Set(inWindow.map(r => key(r.memory)));
  const replaced = new Set([...updates.values()].filter(link => currentRefs.has(key(link.to))).map(link => key(link.from)));
  const active = inWindow.filter(r => !replaced.has(key(r.memory)));
  if (!active.length) return plan('NO_GRANTED_MATCH');
  if (new Set(active.map(r => meaning(r.trace))).size !== 1) { conflict = true; return plan('AMBIGUOUS'); }
  const eligible = active.filter(r => admitted.has(key(r.memory)));
  if (!eligible.length) return plan('NOT_RETRIEVED');
  const described = eligible.filter(r => supportsAttribute(r.trace, attribute));
  if (!described.length) return plan('UNRECORDED_ATTRIBUTE');
  const usable = described.filter(r => citedContributors(r).length === 1);
  if (!usable.length) return plan('AMBIGUOUS');
  // Do not use recency, repetitions, or retrieved rank as corroboration. A check of literal wording
  // can resolve attribution, but cannot settle two conflicting accounts of the world.
  const choice = usable.map(row => ({ row, opportunity: quoteOpportunity(row) })).sort((a, b) =>
    b.opportunity - a.opportunity || identity(a.row.origin).localeCompare(identity(b.row.origin))
    || key(a.row.memory).localeCompare(key(b.row.memory)))[0]!;
  const t = choice.row.trace;
  const exactWording = parsed.wording || /\b(?:verbatim|exact (?:wording|words)|quote (?:it|the|its))\b|原话|原句|逐字/iu.test(parsed.request);
  const needsRead = q.basis === 'original' || (q.basis !== 'note' && (exactWording || t.semanticKind === 'inference'
    || t.semantics.modality !== 'asserted' || t.semantics.polarity === 'unknown'
    || citedContributors(choice.row).some(c => c.op !== 'assert')));
  if (needsRead && choice.opportunity === 0) return plan('NO_EXACT_QUOTE');
  return plan(null, choice.row, needsRead ? 'original' : 'note');
}

/** Use the one existing encoding of this historically visible pool. Navigation has its own result;
 * preserve the ordinary calibrated outcome and enforce the configured return limit on both lists. */
export function navigateEpisode(q: EpisodeQuestion, now: number, pool: readonly Memory[],
  ranking: MemoryHybridResult, limit: number): NativeRecallRanking {
  const byRef = new Map(ranking.ranked.map(h => [key(h.ref), h]));
  const cue = episodeCue(q), rankedRefs = ranking.ranked.map(h => h.ref);
  const full = planEpisodeRecall(q, now, pool, rankedRefs, cue);
  const preferred = new Set<string>();
  if (full.target) preferred.add(key(full.target.memory));
  for (const e of full.episode.timeline) if (e.position === 'AT') preferred.add(key(e.ref));
  for (const e of full.episode.timeline) preferred.add(key(e.ref));
  for (const r of full.episode.candidateRefs) preferred.add(key(r));
  let route: EpisodeRoute = !preferred.size ? 'NO_LEAD' : full.leadOnly ? 'CUE_LEAD_ONLY' : 'SITUATION_CUE';
  // When the ordinary policy declined the query, lexical identification and the independent
  // embedding may disagree on the topic. Neither rank can resolve that disagreement by itself.
  if (!preferred.size && cue.discovery) {
    // The first question may mention a concrete event before the user confirms an object.
    // Reuse the same ranked pool and grounded matcher, but expose only a topic for clarification.
    const probe = planEpisodeRecall(q, now, pool, rankedRefs, { ...cue, reference: cue.discovery });
    if (probe.target) preferred.add(key(probe.target.memory));
    for (const r of probe.episode.candidateRefs) preferred.add(key(r));
    if (preferred.size) route = 'CUE_LEAD_ONLY';
  }
  if (full.target && ranking.reason === 'below-threshold') {
    const targetTrack = track(full.target.trace);
    const same = pool.filter(m => m.trace && track(m.trace) === targetTrack).map(m => byRef.get(key(m))!.denseScore);
    const topic = normalized(full.target.trace.semantics.subject!.text);
    const other = pool.filter(m => m.trace?.semantics.subject && normalized(m.trace.semantics.subject.text) !== topic).map(m => byRef.get(key(m))!);
    const rival = other.sort((a, b) => b.denseScore - a.denseScore)[0];
    if (rival && rival.denseScore > Math.max(...same) + 1e-6) {
      const old = [...preferred]; preferred.clear();
      if (cue.excluded.length) route = 'NO_LEAD';
      else {
        preferred.add(key(rival.ref)); for (const id of old) preferred.add(id);
        route = 'CUE_LEAD_ONLY';
      }
    }
  }
  if (!preferred.size && full.reason !== 'UNRECORDED_ATTRIBUTE' && ranking.calibrated && (cue.reference || cue.discovery) && !cue.excluded.length) {
    // A cosine lead can prompt a clarification. Without a grounded cue it never authorizes
    // reading an original or asserting any note. A single track supplies no comparator.
    const best = new Map<string, MemoryHybridHit>();
    for (const m of pool) {
      const hit = byRef.get(key(m)), id = m.trace && track(m.trace);
      if (hit && id && hit.denseScore > (best.get(id)?.denseScore ?? -Infinity)) best.set(id, hit);
    }
    const order = [...best.values()].sort((a, b) => b.denseScore - a.denseScore);
    if (order.length >= 2 && order[0]!.denseScore > 0 && order[0]!.denseScore - order[1]!.denseScore >= .05) {
      preferred.add(key(order[0]!.ref)); route = 'SEMANTIC_LEAD_ONLY';
    }
  }
  const hits = Object.freeze([...preferred].slice(0, limit).map(k => byRef.get(k)!));
  return Object.freeze({ ...ranking, ranked: Object.freeze(ranking.ranked.slice(0, limit)),
    hits: Object.freeze(ranking.hits.slice(0, limit)), episodeNavigation: Object.freeze({ route, hits, ordinaryReason: ranking.reason }) });
}
