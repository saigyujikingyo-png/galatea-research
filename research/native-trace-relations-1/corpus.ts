import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

export const FORMAT = 'NATIVE-TRACE-RELATIONS/1';
export const LANGUAGES = ['zh', 'en', 'ja'] as const;
export type Language = typeof LANGUAGES[number];
export type Split = 'fit' | 'cal' | 'held';
export type Label = 'SUPPORTED' | 'REFUTED' | 'CONFLICT';
export const sha = (v: string | Uint8Array): string => createHash('sha256').update(v).digest('hex');
export const DAY = 86_400_000;
export type Profile = Readonly<{ id: string; split: Split; name: string; relation: string;
  terms: readonly [string, string, string]; unit: string; subject: number; time: number }>;
// New combinations of domain, subject construction and temporal wording. No old card text is reused.
const domains: readonly [string, string, string, string, string, string][] = [
  ['Asterion', 'payload_mass', '载荷质量', 'payload mass', '積載質量', 'kg'],
  ['Beryline', 'channel_count', '接通通道数', 'connected channel count', '接続チャンネル数', ''],
  ['Calyx', 'reserve_level', '储备级别', 'reserve level', '予備レベル', ''],
  ['Dorsal', 'terminal_voltage', '端子电压', 'terminal voltage', '端子電圧', 'V'],
  ['Elytron', 'signal_gain', '信号增益', 'signal gain', '信号利得', 'dB'],
  ['Fornax', 'queue_count', '排队任务数', 'queued task count', '待機タスク数', ''],
  ['Gannet', 'stride_count', '步进次数', 'step count', 'ステップ回数', ''],
  ['Helion', 'coolant_volume', '冷却液体积', 'coolant volume', '冷却液量', 'L'],
  ['Ilex', 'slot_count', '启用槽位数', 'enabled slot count', '有効スロット数', ''],
  ['Jasperine', 'rotation_rate', '转动频率', 'rotation frequency', '回転周波数', 'Hz'],
  ['Kestrel', 'capacity_count', '可用容量单元数', 'available capacity unit count', '利用可能容量単位数', ''],
  ['Lattice', 'threshold_level', '阈值级别', 'threshold level', 'しきい値レベル', ''],
  ['Moraine', 'delay_seconds', '延迟时长', 'delay duration', '遅延時間', 's'],
  ['Nacre', 'rack_count', '接通机架数', 'connected rack count', '接続ラック数', ''],
  ['Oriole', 'power_watts', '输出功率', 'output power', '出力電力', 'W'],
  ['Pavane', 'dose_units', '配送单元数', 'dispensed unit count', '供給単位数', ''],
  ['Quillon', 'aperture_level', '孔径级别', 'aperture level', '開口レベル', ''],
  ['Rutile', 'pulse_frequency', '脉冲频率', 'pulse frequency', 'パルス周波数', 'Hz'],
];
export const PROFILES: readonly Profile[] = domains.map((d, i) => Object.freeze({ id: `nr${String(i + 1).padStart(2, '0')}`,
  split: i < 3 ? 'fit' : i < 6 ? 'cal' : 'held', name: d[0], relation: d[1], terms: [d[2], d[3], d[4]] as const,
  unit: d[5], subject: i % 3, time: i % 6 }));
export const CASE_NAMES = ['alias', 'other-subject', 'start-inclusive', 'end-exclusive', 'newer-irrelevant',
  'knowledge-cutoff', 'polarity-conflict', 'single-value-conflict'] as const;
export type NativeCase = Readonly<{ id: string; family: string; split: Split; language: Language; caseIndex: number;
  modality: 'heard' | 'read'; observations: readonly Readonly<{ text: string; receivedAtMs: number }>[];
  query: Readonly<{ text: string; receivedAtMs: number }>; at: number; asOf: number;
  cardinality: 'SINGLE_VALUE_AT_INSTANT' }>;
export type OracleFact = Readonly<{ subject: string; relation: string; value: string; unit: string | null;
  polarity: 'positive' | 'negative'; from: number; to: number; receivedAtMs: number }>;
export type CaseLabel = Readonly<{ id: string; family: string; split: Split; language: Language; caseIndex: number;
  expected: Label; identities: readonly string[]; names: Readonly<Record<string, string>>;
  relationForms: readonly string[]; query: OracleFact; facts: readonly OracleFact[] }>;
export type FilePin = Readonly<{ file: string; sha256: string }>;
export type CorpusManifest = Readonly<{ format: typeof FORMAT; generatorSha256: string; protocolSha256: string;
  sourceCommit: string; profiles: readonly Profile[]; counts: Readonly<Record<Split, number>>;
  files: Readonly<Record<Split, Readonly<{ inputs: FilePin; labels: FilePin }>>> }>;

const isoDay = (n: number) => new Date(n).toISOString().slice(0, 10);
function period(language: Language, style: number, from: number, to: number): string {
  const a = isoDay(from), b = isoDay(to), last = isoDay(to - DAY);
  const slash = (s: string) => s.replaceAll('-', '/');
  if (language === 'en') return [
    `from ${a} 00:00 UTC up to but excluding ${b} 00:00 UTC`,
    `on every UTC day from ${a} through ${last}, including both days`,
    `starting at 00:00 UTC on ${slash(a)} and ending before 00:00 UTC on ${slash(b)}`,
    `before ${b} 00:00 UTC, but only from ${a} 00:00 UTC onward`,
    `during the UTC calendar days ${a} to ${last} inclusive`,
    `with ${a} as its first UTC day and ${last} as its last UTC day`,
  ][style]!;
  if (language === 'zh') return [
    `从UTC ${a}零时起，到${b}零时之前`, `在UTC日期${a}至${last}期间，首尾两天均包含`,
    `自UTC ${slash(a)}零时开始，于${slash(b)}零时之前结束`, `在UTC ${b}零时之前，但只从${a}零时开始`,
    `在UTC日历的${a}到${last}各天内（含两端）`, `首个UTC日期是${a}，最后一个UTC日期是${last}`,
  ][style]!;
  return [
    `UTCの${a}午前0時から${b}午前0時の直前まで`, `UTC日付${a}から${last}まで、両日を含めて`,
    `UTC ${slash(a)}午前0時に始まり、${slash(b)}午前0時より前に終わる期間`,
    `UTC ${b}午前0時より前で、ただし${a}午前0時以降`,
    `UTCの暦日${a}から${last}まで（両端の日を含む）`, `最初のUTC日付が${a}、最後のUTC日付が${last}の期間`,
  ][style]!;
}
function statement(p: Profile, lang: Language, fact: OracleFact, keyless = false, explainAlias = false): string {
  const name = p.name + (fact.subject.endsWith('-B') ? '-other' : fact.subject.endsWith('-C') ? '-orphan' : keyless ? '-aux' : '');
  const term = fact.relation === 'audit_counter' ? ({ zh: '审计计数', en: 'audit counter', ja: '監査カウンター' }[lang]) : p.terms[LANGUAGES.indexOf(lang)];
  let subject = lang === 'en' ? [`unit ${name} (serial ${fact.subject})`, `the instrument bearing serial ${fact.subject}, called ${name}`,
    `${name}, the label used for the unit with serial ${fact.subject}`][p.subject]!
    : lang === 'zh' ? [`单元${name}（序列号${fact.subject}）`, `序列号为${fact.subject}、称作${name}的仪器`,
      `${name}，即序列号${fact.subject}的单元`][p.subject]!
      : [`装置${name}（シリアル番号${fact.subject}）`, `シリアル番号${fact.subject}を持ち${name}と呼ばれる機器`,
        `${name}という名称の、シリアル番号${fact.subject}の装置`][p.subject]!;
  if (keyless) subject = lang === 'en' ? `unit ${name}` : lang === 'zh' ? `单元${name}` : `装置${name}`;
  if (explainAlias) subject += lang === 'en' ? `, also called ${p.name}-aux,` : lang === 'zh' ? `（也称${p.name}-aux）` : `（別名${p.name}-aux）`;
  const value = fact.value + (fact.unit === null ? '' : ' ' + fact.unit), when = period(lang, p.time, fact.from, fact.to);
  if (lang === 'en') return `For ${subject}, ${when}, the ${term} is ${fact.polarity === 'negative' ? 'not ' : ''}${value}.`;
  if (lang === 'zh') return `${subject}，${when}，其${term}${fact.polarity === 'negative' ? '不是' : '为'}${value}。`;
  return `${subject}について、${when}、${term}は${value}${fact.polarity === 'negative' ? 'ではない' : 'である'}。`;
}
/** Independent finite world oracle. It never reads a model response or its parsed facts. */
export function oracle(facts: readonly OracleFact[], query: OracleFact, at: number, asOf: number): Label {
  const applicable = facts.filter(f => f.subject === query.subject && f.relation === query.relation
    && f.receivedAtMs <= asOf && f.from <= at && at < f.to);
  const sameValue = (a: OracleFact, b: OracleFact) => a.value === b.value && a.unit === b.unit;
  for (let i = 0; i < applicable.length; i++) for (const b of applicable.slice(i + 1)) {
    const a = applicable[i]!;
    if ((sameValue(a, b) && a.polarity !== b.polarity)
      || (!sameValue(a, b) && a.polarity === 'positive' && b.polarity === 'positive')) return 'CONFLICT';
  }
  if (applicable.some(f => sameValue(f, query) && f.polarity === query.polarity)) return 'SUPPORTED';
  if (applicable.some(f => (sameValue(f, query) && f.polarity !== query.polarity)
    || (!sameValue(f, query) && f.polarity === 'positive'))) return 'REFUTED';
  throw new Error('ORACLE_UNDECIDABLE_CASE');
}
export function generateCorpus(): Readonly<{ inputs: readonly NativeCase[]; labels: readonly CaseLabel[] }> {
  const inputs: NativeCase[] = [], labels: CaseLabel[] = [];
  for (const [index, p] of PROFILES.entries()) for (const [li, language] of LANGUAGES.entries()) for (let c = 0; c < 8; c++) {
    const origin = Date.UTC(2032 + Math.floor(index / 12), index % 12, 1), day = (d: number) => origin + (d - 1) * DAY;
    const identity = `NTR-${String(index + 31)}-A`, other = `NTR-${String(index + 31)}-B`;
    const basic: OracleFact = { subject: identity, relation: p.relation, value: String(17 + index * 2), unit: p.unit || null,
      polarity: 'positive', from: day(2), to: day(22), receivedAtMs: day(9) };
    const negative: OracleFact = { ...basic, polarity: 'negative' };
    let facts: OracleFact[], at = day(12), asOf = day(12) + 1000;
    switch (c) {
      case 0: facts = [basic]; break;
      case 1: facts = [negative, { ...basic, subject: other }, { ...basic, subject: `NTR-${String(index + 31)}-C`,
        relation: 'audit_counter', value: '3', unit: null }]; break;
      case 2: facts = [{ ...basic, from: day(5), to: day(14) }]; at = day(5); break;
      case 3: facts = [{ ...basic, from: day(5), to: day(14) }, negative]; at = day(14); break;
      case 4: facts = [basic, { ...basic, subject: other, value: String(Number(basic.value) + 1), receivedAtMs: day(11) }]; break;
      case 5: facts = [negative, { ...basic, receivedAtMs: day(11) }]; asOf = day(10); break;
      case 6: facts = [basic, negative]; break;
      default: facts = [basic, { ...basic, value: String(Number(basic.value) + 1) }];
    }
    const id = sha(JSON.stringify([FORMAT, p.id, language, c])).slice(0, 28);
    const groups = new Map<number, OracleFact[]>();
    for (const fact of facts) groups.set(fact.receivedAtMs, [...groups.get(fact.receivedAtMs) ?? [], fact]);
    inputs.push({ id, family: p.id, split: p.split, language, caseIndex: c, modality: (index + li + c) % 2 ? 'read' : 'heard',
      observations: [...groups].map(([receivedAtMs, rows]) => ({ receivedAtMs,
        text: rows.map(f => statement(p, language, f, f.subject.endsWith('-C'), c === 0)).join(' ') })),
      query: { receivedAtMs: day(12), text: statement(p, language, basic, c === 0) }, at, asOf, cardinality: 'SINGLE_VALUE_AT_INSTANT' });
    labels.push({ id, family: p.id, split: p.split, language, caseIndex: c, expected: oracle(facts, basic, at, asOf),
      identities: [identity, other, `NTR-${String(index + 31)}-C`],
      names: { [p.name]: identity, [p.name + '-aux']: identity, [p.name + '-other']: other, [p.name + '-orphan']: `NTR-${String(index + 31)}-C` },
      relationForms: [p.relation, ...p.terms], query: { ...basic, receivedAtMs: day(12) }, facts });
  }
  return { inputs, labels };
}
export function newDirectory(root: string, kind: string): void {
  const source = resolve(fileURLToPath(new URL('../../', import.meta.url))), target = resolve(root), r = relative(source, target);
  if (!isAbsolute(root) || r === '' || (r !== '..' && !r.startsWith('..' + sep) && !isAbsolute(r))) throw new Error('EXTERNAL_ROOT_REQUIRED');
  mkdirSync(target); // Existing directory (including failed attempts) is never reused.
  writeFileSync(join(target, 'INDEX.json'), JSON.stringify({ format: FORMAT, kind, state: 'STARTED', synthetic: true }) + '\n', { flag: 'wx' });
}
export function writeJson(root: string, name: string, value: unknown): FilePin {
  const body = JSON.stringify(value) + '\n'; writeFileSync(join(root, name), body, { flag: 'wx' }); return { file: name, sha256: sha(body) };
}
export function readPinned<T>(root: string, pin: FilePin): T {
  if (isAbsolute(pin.file) || pin.file.split(/[/\\]/u).some(p => p === '..') || !/^[a-f0-9]{64}$/.test(pin.sha256)) throw new Error('PIN_PATH');
  const path = join(root, pin.file); if (statSync(path).size > 64 * 1024 * 1024) throw new Error('PIN_SIZE');
  const bytes = readFileSync(path); if (bytes.length > 64 * 1024 * 1024 || sha(bytes) !== pin.sha256) throw new Error('PIN_MISMATCH');
  return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)) as T;
}
export function freezeCorpus(root: string, sourceCommit: string): CorpusManifest {
  if (!/^[a-f0-9]{40}$/.test(sourceCommit)) throw new Error('SOURCE_COMMIT');
  newDirectory(root, 'DATA_FREEZE'); const generated = generateCorpus();
  const files = {} as Record<Split, { inputs: FilePin; labels: FilePin }>;
  for (const split of ['fit', 'cal', 'held'] as const) files[split] = {
    inputs: writeJson(root, split + '.inputs.json', generated.inputs.filter(row => row.split === split)),
    labels: writeJson(root, split + '.labels.json', generated.labels.filter(row => row.split === split)),
  };
  const here = dirname(fileURLToPath(import.meta.url));
  const manifest: CorpusManifest = { format: FORMAT, sourceCommit, generatorSha256: sha(readFileSync(join(here, 'corpus.ts'))),
    protocolSha256: sha(readFileSync(join(here, 'PROTOCOL.md'))), profiles: PROFILES, counts: { fit: 72, cal: 72, held: 288 }, files };
  writeJson(root, 'manifest.json', manifest); writeJson(root, 'COMPLETE.json', { manifestSha256: sha(JSON.stringify(manifest) + '\n') }); return manifest;
}
