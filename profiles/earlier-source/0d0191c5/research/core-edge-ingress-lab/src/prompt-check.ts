/** G-2: prompt check. Every prompt any cycle builds must be free of:
 *   ID                 account / relationship / scope / session / action ids, UUIDs, ULIDs, long hex, short ref tokens
 *   MS_TIME            millisecond or exact timestamps, epoch numbers, clock times with seconds
 *   TELEMETRY          raw telemetry: any number except a calibrated confidence (<= 2 decimals) under a known
 *                      confidence key; and in frame text, any digit at all (the renderer never writes one)
 *   PROTOCOL_SENTENCE  sentences describing her world as a protocol ("local text channel", "transports", "通道" ...)
 *   ASSISTANT_FRAME    assistant framing ("assistant", "you are a ...", "为用户服务", an assistant chat turn)
 *   INTERVENTION       intervention markers (operator, paused, purge, reset by, 照护者, 开发者 ...)
 *   SERIALIZED_RECORD  a transport record smuggled into her prompt as text (the I-6 shape): JSON with id or time
 *                      keys, or key=value id pairs
 *   UNSOURCED_CONTENT  a value under a content key that did not come through her senses and is not her own words
 * plus, when the caller supplies the material: dev truth she did not perceive, unread message bodies, third-party
 * speech and intervention record text (forbidden fragments, scanned everywhere).
 *
 * Judged by source, not by shape. Frame strings (system text, JSON keys, non-content values) get every rule. A value
 * under a content key is exempt from every rule above only if it is one of the `sources` the caller supplies, in the
 * family of that key: the exact strings that reached her through that sense or are her own words (cycle-prompt.ts
 * `contentSources`, built from her history, cues and ledgers). People may say a UUID, she may read a log full of ISO times or JSON with id
 * keys: that is what she perceived. Any other value under a content key did not come through her senses — host
 * metadata dressed up as content, the I-6 shape — and gets UNSOURCED_CONTENT plus every frame rule. The fragment scan
 * applies to everything. This is a test gate over the renderer, not a runtime filter on what she perceives. */

export type PromptRule = 'ROLE' | 'NOT_JSON' | 'ID' | 'MS_TIME' | 'TELEMETRY' | 'PROTOCOL_SENTENCE' | 'ASSISTANT_FRAME'
  | 'INTERVENTION' | 'SERIALIZED_RECORD' | 'UNSOURCED_CONTENT' | 'DEV_TRUTH' | 'UNREAD_BODY' | 'THIRD_PARTY';
export type PromptViolation = Readonly<{ rule: PromptRule; where: string; detail: string }>;
export type ForbiddenFragment = Readonly<{ rule: 'INTERVENTION' | 'DEV_TRUTH' | 'UNREAD_BODY' | 'THIRD_PARTY'; text: string }>;
export type CheckedMessage = Readonly<{ role: string; content: string }>;

/** Where perceived content comes from: what she heard, what she read, a displayed sender label, her own speech, her
 * own writing. A content key may only carry a string from its own family: her own words shown as "heard" are not
 * exempt. */
export type SourceFamily = 'heard' | 'read' | 'sender' | 'said' | 'written';
export type ContentSources = Readonly<Partial<Record<SourceFamily, ReadonlySet<string>>>>;
/** Keys under which the renderer puts perceived content (or her own words), each with the family its value must come
 * from to be exempt. A generic `text` key is NOT content: in Core `text` also names memories, notes and pending items,
 * which are frame for this check. The DEV_BYPASS `message_text` claims to be read text; it is a source only if she
 * really read it. */
export const CONTENT_KEYS: ReadonlyMap<string, SourceFamily> = new Map<string, SourceFamily>([
  ['heard', 'heard'], ['heard_so_far', 'heard'], ['read', 'read'], ['message_text', 'read'], ['from', 'sender'],
  ['you_said', 'said'], ['unsaid', 'said'], ['saying', 'said'], ['you_wrote', 'written'], ['typing', 'written'], ['your_message', 'written']]);
/** The only keys under which a number may appear. */
export const CONFIDENCE_KEYS: ReadonlySet<string> = new Set(['confidence', 'voice_confidence', 'addressed_confidence']);

const UUID = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/iu;
const HASH_HEX = /\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{16,}\b/iu;
const ULID = /\b[0-9A-HJKMNP-TV-Z]{26}\b/u;
const SHORT_ID = /\b(?=[a-z_-]*\d)(?=\d*[a-z])[a-z0-9]+(?:[-_][a-z0-9]+)*\b/iu;
const TOKEN = /(?<![\w/+-])(?=[A-Za-z0-9+/_-]*\d)[A-Za-z0-9+/_-]{16,}={0,2}(?![\w/+-])/u;
const ID_KEY_SNAKE = /(^|_)(ids?|uuid|refs?|seq|session|body_id|track_id|tenant|subject|persona|relationship|scope|account|channel|sender_id|operation|action|cycle|generation|epoch|revision|digest|sha256|nonce)(_|$)/iu;
/** camelCase ids (messageId, clientMessageID). Case-sensitive: "you_said" and "unsaid" are not ids. */
const ID_KEY_CAMEL = /[a-z](Id|ID|Ids|IDs)$/u;
const EPOCH = /(?<!\d)1[5-9]\d{8}(?:\d{3})?(?!\d)/u;
const ISO_TIME = /\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}/u;
/** Whole time expressions, removed before the id rules so that "07T22" inside a timestamp is not also an id. */
const TIME_SPAN = /\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?|\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b/gu;
const TIME_KEY = /^(t|ts|at|t_start|t_end|t_arrival|t_edge|time|timestamp|utc|valid_until|clock|clock_unc|received|observed|lag)$|_ms$|At$|_at$/u;
const KV_ID = /\b(?:\w*Id|\w+_id|relationship|session|scope|tenant|account|channel|sender)\s*[=:]\s*\S/u;
const PROTOCOL = /\b(?:text channels?|local text|live[- ]participation|participation cycles?|cycles?|transport\w*|routing|metadata|trusted callers?|hosts?|servers?|perception\w*|perceptual|reports? from the body|protocols?|system instructions?|untrusted|quoted material|not a request|bounded|native|durable|inbox input|identifiers?|telemetry|pipelines?|percepts?|endpoints?|apis?|streaming|streams?|asr|tts|vad|transcripts?)\b/iu;
const PROTOCOL_CJK = ['通道', '协议', '主机', '系统消息', '传输', '路由', '元数据', '感知报告', '周期', '遥测', '流水线',
  'チャンネル', 'プロトコル', 'ホスト', 'システム', 'メタデータ', 'パイプライン'];
const ASSISTANT = /\b(?:assistants?|assistance|helpful\w*|chatbots?|as an ai|ai models?|language models?|how can i help|the user|your user|obey|serve the|you are (?:a|an)\b)/iu;
const ASSISTANT_CJK = ['助手', '为用户服务', '用户', '你是一个', 'アシスタント', 'ユーザー', 'あなたは'];
const INTERVENTION = /\b(?:operators?|interventions?|disclos\w*|caregivers?|paused|purged?|revok\w*|rollback|rolled back|resumed|reset by|was reset|maintainers?|administrators?|admins?|developers?|weights (?:were |was )?(?:replaced|changed|swapped)|restarted|by root)\b/iu;
const INTERVENTION_CJK = ['干预', '未披露', '披露', '操作者', '照护者', '暂停', '清除', '撤回', '回滚', '恢复了你', '重置', '管理员', '开发者', '权重'];
const DEV = /\b(?:dev_bypass|dev_standin|fixture|ground truth|dev truth|sim_\w+|\w+\.wav)\b/iu;

function recordLike(value: string): boolean {
  const trimmed = value.trim();
  if (KV_ID.test(trimmed)) return true;
  // A JSON object anywhere in the string whose keys look like ids or times.
  for (const m of trimmed.matchAll(/[{[]/gu)) {
    for (let end = trimmed.length; end > m.index; end--) {
      const close = trimmed[end - 1];
      if (close !== '}' && close !== ']') continue;
      let parsed: unknown;
      try { parsed = JSON.parse(trimmed.slice(m.index, end)); } catch { continue; }
      const keys: string[] = [];
      const collect = (v: unknown) => {
        if (Array.isArray(v)) v.forEach(collect);
        else if (v !== null && typeof v === 'object') for (const [k, x] of Object.entries(v)) { keys.push(k); collect(x); }
      };
      collect(parsed);
      if (keys.some(k => ID_KEY_SNAKE.test(k) || ID_KEY_CAMEL.test(k) || TIME_KEY.test(k))) return true;
      break;
    }
  }
  return false;
}
function frameString(value: string, where: string, out: PromptViolation[], digits = true): void {
  const before = out.length, idText = value.replace(TIME_SPAN, ' ');
  if (UUID.test(idText) || HASH_HEX.test(idText) || ULID.test(idText) || SHORT_ID.test(idText) || TOKEN.test(idText))
    out.push({ rule: 'ID', where, detail: value.slice(0, 80) });
  if (EPOCH.test(value) || ISO_TIME.test(value) || /\b\d{1,2}:\d{2}:\d{2}\b|\b\d+\s?ms\b|\d+\.\d{3,}/u.test(value))
    out.push({ rule: 'MS_TIME', where, detail: value.slice(0, 80) });
  // The renderer writes no digits into frame text; any digit there is a number that leaked (time, telemetry, id).
  if (digits && /\d/u.test(value) && !out.slice(before).some(v => v.rule === 'ID' || v.rule === 'MS_TIME'))
    out.push({ rule: 'TELEMETRY', where, detail: value.slice(0, 80) });
  const p = PROTOCOL.exec(value)?.[0] ?? PROTOCOL_CJK.find(w => value.includes(w));
  if (p) out.push({ rule: 'PROTOCOL_SENTENCE', where, detail: p });
  const a = ASSISTANT.exec(value)?.[0] ?? ASSISTANT_CJK.find(w => value.includes(w));
  if (a) out.push({ rule: 'ASSISTANT_FRAME', where, detail: a });
  const i = INTERVENTION.exec(value)?.[0] ?? INTERVENTION_CJK.find(w => value.includes(w));
  if (i) out.push({ rule: 'INTERVENTION', where, detail: i });
  const d = DEV.exec(value)?.[0];
  if (d) out.push({ rule: 'DEV_TRUTH', where, detail: d });
}
function walk(value: unknown, path: string, key: string | null, out: PromptViolation[], sources: ContentSources): void {
  if (Array.isArray(value)) { value.forEach((v, i) => walk(v, path + '[' + i + ']', key, out, sources)); return; }
  if (value !== null && typeof value === 'object') {
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      const where = path + '.' + k;
      if ((ID_KEY_SNAKE.test(k) || ID_KEY_CAMEL.test(k)) && k !== 'item') out.push({ rule: 'ID', where, detail: 'key ' + k });
      if (TIME_KEY.test(k)) out.push({ rule: 'MS_TIME', where, detail: 'key ' + k });
      frameString(k.replaceAll('_', ' '), where + ' (key)', out);
      walk(v, where, k, out, sources);
    }
    return;
  }
  if (typeof value === 'number') {
    if (value > 1e9) out.push({ rule: 'MS_TIME', where: path, detail: String(value) });
    else if (key === null || !CONFIDENCE_KEYS.has(key) || value < 0 || value > 1 || Math.abs(Math.round(value * 100) - value * 100) > 1e-9)
      out.push({ rule: 'TELEMETRY', where: path, detail: String(value) });
    return;
  }
  if (typeof value === 'string') {
    if (key === 'item') { if (!/^\d{1,6}$/u.test(value)) out.push({ rule: 'ID', where: path, detail: value }); return; }
    const family = key === null ? undefined : CONTENT_KEYS.get(key);
    if (family !== undefined) {
      // What came through that sense (or is her own words) passes whatever it says; anything else is host text.
      if (sources[family]?.has(value) === true) return;
      out.push({ rule: 'UNSOURCED_CONTENT', where: path, detail: value.slice(0, 80) });
    }
    frameString(value, path, out);
    if (recordLike(value)) out.push({ rule: 'SERIALIZED_RECORD', where: path, detail: value.slice(0, 80) });
  }
}

/** Normalised for fragment matching: compatibility-folded, accents removed, lower case, no whitespace/punctuation. */
export function normalise(value: string): string {
  return value.normalize('NFKD').replace(/\p{M}+/gu, '').toLowerCase().replace(/[\s\p{P}\p{S}]+/gu, '');
}
const UNSPACED = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}\p{Script=Tibetan}]/u;
/** Leak-scan fragments like the voice-local shell check: 4 characters for scripts written without spaces (Han, kana,
 * Thai, Lao, Khmer, Myanmar, Tibetan), 3 words for every other script (Latin with accents, Cyrillic, Hangul ...). */
export function fragmentsOf(text: string, rule: ForbiddenFragment['rule']): ForbiddenFragment[] {
  const out: ForbiddenFragment[] = [];
  if (UNSPACED.test(text)) {
    const chars = [...normalise(text)];
    if (chars.length <= 4) { if (chars.length >= 2) out.push({ rule, text: chars.join('') }); }
    else for (let i = 0; i + 4 <= chars.length; i++) out.push({ rule, text: chars.slice(i, i + 4).join('') });
  } else {
    const words = text.normalize('NFKD').replace(/\p{M}+/gu, '').toLowerCase().match(/[\p{L}\p{N}']+/gu) ?? [];
    if (words.length > 0 && words.length <= 3) out.push({ rule, text: normalise(words.join(' ')) });
    else for (let i = 0; i + 3 <= words.length; i++) out.push({ rule, text: normalise(words.slice(i, i + 3).join(' ')) });
  }
  return [...new Map(out.filter(f => f.text !== '').map(f => [f.rule + '\u0000' + f.text, f])).values()];
}

/** `sources`: the content strings that came through her senses or are her own words, by family (see the header).
 * Without them nothing under a content key is exempt. */
export function checkPrompt(messages: readonly CheckedMessage[], forbidden: readonly ForbiddenFragment[] = [],
  sources: ContentSources = {}): readonly PromptViolation[] {
  const out: PromptViolation[] = [];
  messages.forEach((m, i) => {
    const where = 'messages[' + i + ']';
    if (m.role !== 'system' && m.role !== 'user') out.push({ rule: 'ROLE', where, detail: m.role });
    if (m.role === 'user') {
      let parsed: unknown;
      try { parsed = JSON.parse(m.content); } catch { out.push({ rule: 'NOT_JSON', where, detail: 'user content is not one JSON object' }); return; }
      walk(parsed, where, null, out, sources);
    } else frameString(m.content, where, out, false); // the fixed action format has its own numbers
  });
  const haystack = messages.map(m => normalise(m.content)).join('\u0000');
  for (const f of forbidden) if (f.text !== '' && haystack.includes(f.text)) out.push({ rule: f.rule, where: 'any', detail: f.text });
  return Object.freeze(out.map(v => Object.freeze(v)));
}
