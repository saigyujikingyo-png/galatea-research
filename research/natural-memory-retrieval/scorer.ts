import { buildMemoryHybridIndex, rankMemoryHybrid } from '../../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridCandidate, MemoryHybridQuery, MemoryHybridHit } from '../../src/memory-hybrid-retrieval.ts';

/** Research only: same five existing E5 vectors, no re-encoding or fitted DISPATCH gate. */
export const NATURAL_MEMORY_RULE = Object.freeze({
  version: 'natural-memory-evidence/1', modelId: 'intfloat/multilingual-e5-small',
  modelRevision: '614241f622f53c4eeff9890bdc4f31cfecc418b3',
  candidateCount: 4, vectorCount: 5, dimensions: 384, tieEpsilon: 1e-12,
  minimumCosineExclusive: 0, calibrated: false,
} as const);
export type NaturalMemoryInput = Readonly<{
  model: Readonly<{ id: string; revision: string }>;
  query: MemoryHybridQuery;
  candidates: readonly MemoryHybridCandidate[];
}>;
type Slot = 'time' | 'date' | 'temporal' | 'duration' | 'count' | 'weight' | 'price' | 'place' | 'color' | 'person' | 'object';
export type EvidenceSpan = Readonly<{ slot: Slot; start: number; end: number; text: string }>;
export type NaturalMemoryResult = Readonly<{
  rule: typeof NATURAL_MEMORY_RULE; status: 'selected' | 'abstained'; reason: string;
  selectedRef: MemoryHybridHit['ref'] | null; requestedSlot: Slot | null;
  evidence: EvidenceSpan | null; ranked: readonly MemoryHybridHit[];
  knownValidity: 'inside' | 'outside' | 'unknown'; constraints: readonly string[];
  inputTextBytes: number; providedVectors: 5; additionalEmbeddings: 0;
}>;
const HOURS = /(?:\b(?:[01]?\d|2[0-3]):[0-5]\d\b|\b(?:1[0-2]|0?[1-9])(?:\s*:\s*[0-5]\d)?\s*(?:a\.?m\.?|p\.?m\.?)\b|\b(?:noon|midnight)\b|[零一二三四五六七八九十\d]{1,3}点(?:钟|半|一刻|三刻|[零一二三四五六七八九十\d]{1,3}分)?)/iu;
const DATES = /(?:\b\d{4}-\d{2}-\d{2}\b|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow|yesterday)\b|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}\b|\d{1,2}月\d{1,2}[日号]|(?:星期|周)[一二三四五六日天]|今天|明天|后天|昨天|前天)/iu;
const NUMBER = '(?:\\d+(?:\\.\\d+)?|[零一二两三四五六七八九十百千万]+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)';
const quantity = (units: string) => new RegExp(`(?<![A-Za-z0-9])${NUMBER}\\s*(?:${units})(?![A-Za-z])`, 'iu');
const DURATION = quantity('秒(?:钟)?|分钟|小时|天|周|星期|个月|年|seconds?|minutes?|hours?|days?|weeks?|months?|years?');
const WEIGHT = quantity('公斤|千克|克|吨|kg|kilograms?|g|grams?|tonnes?|pounds?|lbs?|ounces?|oz');
const PRICE = new RegExp(`(?:[￥¥$€£]\\s*${NUMBER}|${NUMBER}\\s*(?:元|块钱|人民币|美元|欧元|英镑|dollars?|euros?|pounds?))`, 'iu');
const COUNT = new RegExp(`(?:${NUMBER}\\s*(?:个|只|本|张|支|根|件|份|台|次|辆|杯|瓶|盒|双|把|盏|人|枚)|\\b${NUMBER}\\s+(?!(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|kg|kilograms?|grams?|dollars?|euros?|pounds?)\\b)[a-z]+\\b)`, 'iu');
const PLACE = /(?:位于|坐落于|放在|放进|存放在|保存在|置于|在)[^。！？!?;；\n]{1,80}|\b(?:in|at|inside|under|above|beside|behind|near|on)\s+[^.!?;\n]{1,80}/iu;
const PERSON = /(?:由|交给|找|与|和)[\p{L}·\s]{1,30}|\b(?:by|with|from)\s+[A-Z][\p{L}'-]+(?:\s+[A-Z][\p{L}'-]+)?|^[\p{L}·]{1,12}(?=负责|设计|修理|制作)|^[A-Z][\p{L}'-]+(?=\s+(?:built|designed|repaired|made|organized|painted)\b)/u;
const OBJECT = /(?:喜欢|偏爱|选择|选了|想要|需要|买了|购买|带了|带上|用的是|采用|吃的是|喝的是)[^。！？!?;；\n]{1,80}|\b(?:prefers?|likes?|chose|chooses|selected|needs?|bought|purchased|brought|uses?|wears?|ordered|drinks?)\s+[^.!?;\n]{1,80}/iu;
const COLORS = [
  ['red','红色'], ['orange','橙色'], ['yellow','黄色'], ['green','绿色'],
  ['blue','蓝色'], ['purple','violet','紫色'], ['pink','粉色','粉红色'], ['black','黑色'],
  ['white','白色'], ['gray','grey','灰色'], ['brown','棕色','褐色'], ['silver','银色'], ['gold','金色'],
] as const;
const colorsIn = (text: string) => COLORS.map((group, index) => group.some(word => /^[a-z]+$/.test(word)
  ? new RegExp(`\\b${word}\\b`, 'iu').test(text) : text.includes(word)) ? index : -1).filter(index => index >= 0);
const uncertain = /(?:不知道|不清楚|不确定|未确定|不详|尚未|可能|也许|大概|听说|据说|或许|\b(?:maybe|perhaps|unknown|uncertain|unsure|unconfirmed|probably|might|could|reportedly)\b)/iu;
const negative = /(?:不是|不在|没有|并非|未曾|不喜欢|\b(?:not|never|no|neither|without|isn't|wasn't|doesn't|didn't)\b)/iu;

function requestedSlot(text: string): Slot | null {
  if (negative.test(text) || /为什么|为何|怎么|怎样|\b(?:why|how)\b(?!\s+(?:many|much|long|heavy)\b)/iu.test(text)) return null;
  if (/多重|重量|\b(?:weight|weigh|how heavy)\b/iu.test(text)) return 'weight';
  if (/多少钱|价格|费用|\b(?:cost|price|how much)\b/iu.test(text)) return 'price';
  if (/多久|多长时间|\b(?:how long|duration)\b/iu.test(text)) return 'duration';
  if (/几点|时刻|\b(?:what time|which time|time of day)\b/iu.test(text)) return 'time';
  if (/哪天|几号|日期|星期几|周几|\b(?:what day|which day|what date|which date)\b/iu.test(text)) return 'date';
  if (/什么时候|何时|\bwhen\b/iu.test(text)) return 'temporal';
  if (/多少|几(?:个|只|张|次|盏|本|支|根|件|份|台|辆|杯|瓶|盒|双|把|人|枚)|数量|\b(?:how many|number of)\b/iu.test(text)) return 'count';
  if (/哪里|哪儿|何处|哪个(?:房间|位置|地方)|\b(?:where|which room|which building|which shelf|which location)\b/iu.test(text)) return 'place';
  if (/什么颜色|哪种颜色|\b(?:what|which) colou?r\b/iu.test(text)) return 'color';
  if (/谁|\bwho\b/iu.test(text)) return 'person';
  if (/什么|哪种|哪一种|\bwhat\b|\bwhich (?:kind|type)\b/iu.test(text)) return 'object';
  return null;
}
function findEvidence(slot: Slot, text: string): EvidenceSpan | null {
  const pattern = slot === 'time' ? HOURS : slot === 'date' ? DATES : slot === 'duration' ? DURATION
    : slot === 'count' ? COUNT : slot === 'weight' ? WEIGHT : slot === 'price' ? PRICE : slot === 'place' ? PLACE
      : slot === 'person' ? PERSON : slot === 'object' ? OBJECT : null;
  const match = slot === 'temporal' ? HOURS.exec(text) ?? DATES.exec(text) : slot === 'color'
    ? new RegExp(COLORS.flat().map(x => /^[a-z]+$/.test(x) ? `\\b${x}\\b` : x).join('|'), 'iu').exec(text) : pattern?.exec(text);
  if (!match) return null;
  // Temporal adverbials such as "at 09:30" or "在明天" are not location evidence.
  if (slot === 'place') {
    const value = match[0].replace(/^(?:位于|坐落于|放在|放进|存放在|保存在|置于|在|in\s+|at\s+|inside\s+|under\s+|above\s+|beside\s+|behind\s+|near\s+|on\s+)/iu, '').trim();
    if (HOURS.test(value) || DATES.test(value) || !value) return null;
  }
  return Object.freeze({ slot, start: match.index, end: match.index + match[0].length, text: match[0] });
}
function constraints(query: string, candidate: string): string[] {
  const missing: string[] = [], q = query.normalize('NFKC').toLowerCase(), c = candidate.normalize('NFKC').toLowerCase();
  // Only literal identifiers and explicitly named attributes; no inferred person identity or invented alias.
  const codes = q.match(/\b(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*\d)[a-z0-9]+(?:-[a-z0-9]+)*\b/giu) ?? [];
  for (const code of new Set(codes)) if (!new RegExp(`(?<![a-z0-9-])${code}(?![a-z0-9-])`, 'iu').test(c)) missing.push('identifier:' + code);
  for (const match of q.matchAll(/["“「『]([^"”」』\n]{1,64})["”」』]/gu)) if (!c.includes(match[1]!)) missing.push('quoted:' + match[1]!);
  const candidateColors = new Set(colorsIn(c));
  for (const color of colorsIn(q)) if (!candidateColors.has(color)) missing.push('color:' + COLORS[color]![0]);
  return missing;
}

export function selectNaturalMemory(input: NaturalMemoryInput): NaturalMemoryResult {
  if (input.model?.id !== NATURAL_MEMORY_RULE.modelId || input.model.revision !== NATURAL_MEMORY_RULE.modelRevision)
    throw new Error('NATURAL_MODEL_BINDING');
  if (!Array.isArray(input.candidates) || input.candidates.length !== 4 || input.query?.limit !== 1)
    throw new Error('NATURAL_FOUR_CANDIDATE_SINGLE_SELECTION');
  // The original index validates refs, finite normalized vectors, original UTF-8 limits, metadata and clocks.
  const index = buildMemoryHybridIndex(input.candidates);
  const original = rankMemoryHybrid(index, { ...input.query, limit: 4 }, { mode: 'dense', version: 2, poolKind: 'native-4' });
  const ranked = original.ranked, top = ranked[0]!;
  const candidate = input.candidates.find(x => x.ref.id === top.ref.id && x.ref.revision === top.ref.revision)!;
  const slot = requestedSlot(input.query.text), missing = constraints(input.query.text, candidate.text);
  const evidence = slot === null ? null : findEvidence(slot, candidate.text);
  const day = Math.floor(input.query.asOfMs / 86_400_000), interval = candidate.validity;
  const validity = interval == null ? 'unknown' : (interval.fromDay !== null && day < interval.fromDay)
    || (interval.throughDay !== null && day > interval.throughDay) ? 'outside' : 'inside';
  const declaredConflict = input.query.signals?.find(x => x.ref.id === top.ref.id && x.ref.revision === top.ref.revision)?.conflictSupport;
  const reason = slot === null ? 'unsupported-question' : validity === 'outside' ? 'known-outside-validity'
    : declaredConflict != null && declaredConflict > 0 ? 'declared-conflict' : missing.length ? 'explicit-constraint-missing'
      : uncertain.test(candidate.text) || negative.test(candidate.text) ? 'uncertain-or-negative-statement'
        : evidence === null ? 'answer-slot-not-observed' : top.denseScore <= NATURAL_MEMORY_RULE.minimumCosineExclusive ? 'nonpositive-similarity'
          : top.denseScore - ranked[1]!.denseScore <= NATURAL_MEMORY_RULE.tieEpsilon ? 'ambiguous-top' : 'evidence-selected';
  return Object.freeze({ rule: NATURAL_MEMORY_RULE, status: reason === 'evidence-selected' ? 'selected' : 'abstained', reason,
    selectedRef: reason === 'evidence-selected' ? top.ref : null, requestedSlot: slot, evidence,
    ranked, knownValidity: validity, constraints: Object.freeze(missing),
    inputTextBytes: Buffer.byteLength(input.query.text, 'utf8') + input.candidates.reduce((n, x) => n + Buffer.byteLength(x.text, 'utf8'), 0),
    providedVectors: 5, additionalEmbeddings: 0 });
}
