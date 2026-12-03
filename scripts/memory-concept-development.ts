/** Synthetic development cards and source-only binding. No capture, fitting, models, or holdout data. */
import { createHash } from 'node:crypto';
import { existsSync, lstatSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { decodeConceptRoster, decodeConceptTargets } from './memory-concept-eval.ts';
import type { ConceptCaptureMetadata, ConceptFilePin, ConceptRoster, ConceptTargetRef, ConceptTargets } from './memory-concept-eval.ts';
import type { FactMemory, FactSpan } from '../src/memory-fact-concepts.ts';

type Split = 'fit' | 'calibration';
type Language = 'zh' | 'en' | 'ja';
type Triple = readonly [string, string, string];
type Variant = 'A' | 'B' | 'AB' | 'AP';
export type Phenomenon = 'aliases' | 'relations' | 'quantities' | 'modality' | 'time' | 'overlap' | 'pronouns' | 'no-assertion';
export type LogicalValue = Readonly<{ kind: 'symbol'; value: string }>
  | Readonly<{ kind: 'boolean'; value: boolean }>
  | Readonly<{ kind: 'quantity'; numerator: string; denominator: string; unit: Unit }>;
type Unit = 'm' | 'cm' | 'L' | 'mL' | 'count' | 'kg' | 'g' | 'klx' | 'lx';
export type LogicalFact = Readonly<{ subject: string | null; predicate: string; value: LogicalValue;
  polarity: 'positive' | 'negative'; modality: 'asserted' | 'uncertain' | 'hypothetical' | 'desired';
  time: string | null; quantification: 'one'; functional: boolean }>;
export type FactRelation = 'EQUIVALENT' | 'DISTINCT_NON_CONFLICT' | 'CONFLICT' | 'UNKNOWN';
type Dimension = 'value' | 'predicate' | 'polarity' | 'modality' | 'time' | 'request';
type Entity = Readonly<{ id: string; names: Triple; aliases: Triple; qualifiers: Triple }>;
type Card = Readonly<{ id: string; split: Split; phenomenon: Phenomenon; entities: readonly [Entity, Entity];
  p: LogicalFact | null; q: LogicalFact | null; prime: LogicalFact | null; changedDimension: Dimension;
  a: Triple; b: Triple; ap: Triple; ab?: readonly [Triple, Triple]; abFacts?: readonly [LogicalFact, LogicalFact];
  supplement?: Readonly<{ texts: Triple; pronouns: Triple; fact: LogicalFact }> }>;
const LANGUAGES: readonly Language[] = ['zh', 'en', 'ja'];
const VARIANTS: readonly Variant[] = ['A', 'B', 'AB', 'AP'];
const SYNTHETIC = 'SYNTHETIC_TEST_ONLY' as const;
function check(ok: unknown, reason: string): asserts ok { if (!ok) throw new Error('CONCEPT_DEVELOPMENT_' + reason); }
export const developmentSha256 = (v: string | Uint8Array): string => createHash('sha256').update(v).digest('hex');
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.values(value).forEach(freeze); Object.freeze(value);
  }
  return value;
}
function stable(value: unknown): string {
  if (Array.isArray(value)) return '[' + value.map(stable).join(',') + ']';
  if (value !== null && typeof value === 'object') return '{' + Object.keys(value).sort().map(k => JSON.stringify(k) + ':' + stable((value as Record<string, unknown>)[k])).join(',') + '}';
  return JSON.stringify(value);
}
const digest = (v: unknown): string => developmentSha256(stable(v));
const symbol = (value: string): LogicalValue => ({ kind: 'symbol', value });
const quantity = (numerator: string, unit: Unit, denominator = '1'): LogicalValue => ({ kind: 'quantity', numerator, denominator, unit });
const fact = (subject: string | null, predicate: string, value: LogicalValue, rest: Partial<Omit<LogicalFact, 'subject' | 'predicate' | 'value'>> = {}): LogicalFact =>
  ({ subject, predicate, value, polarity: 'positive', modality: 'asserted', time: null, quantification: 'one', functional: false, ...rest });
const entity = (id: string, names: Triple, aliases: Triple = names, qualifiers: Triple = ['', '', '']): Entity => ({ id, names, aliases, qualifiers });
const UNITS: Readonly<Record<Unit, readonly [string, bigint, bigint]>> = {
  m: ['length', 1n, 1n], cm: ['length', 1n, 100n], L: ['volume', 1n, 1n], mL: ['volume', 1n, 1000n],
  count: ['count', 1n, 1n], kg: ['mass', 1n, 1n], g: ['mass', 1n, 1000n], klx: ['illuminance', 1000n, 1n], lx: ['illuminance', 1n, 1n],
};
function equalValue(a: LogicalValue, b: LogicalValue): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === 'symbol' && b.kind === 'symbol') return a.value === b.value;
  if (a.kind === 'boolean' && b.kind === 'boolean') return a.value === b.value;
  if (a.kind !== 'quantity' || b.kind !== 'quantity') return false;
  const ua = UNITS[a.unit], ub = UNITS[b.unit];
  check(/^-?\d+$/u.test(a.numerator) && /^\d+$/u.test(a.denominator) && BigInt(a.denominator) > 0n
    && /^-?\d+$/u.test(b.numerator) && /^\d+$/u.test(b.denominator) && BigInt(b.denominator) > 0n, 'RATIONAL');
  return ua[0] === ub[0] && BigInt(a.numerator) * ua[1] * BigInt(b.denominator) * ub[2]
    === BigInt(b.numerator) * ub[1] * BigInt(a.denominator) * ua[2];
}
/** Graph truth only. Distinct values conflict only under an explicitly functional asserted slot. */
export function compareLogicalFacts(a: LogicalFact, b: LogicalFact): FactRelation {
  if (a.subject === null || b.subject === null) return 'UNKNOWN';
  if (a.subject !== b.subject || a.predicate !== b.predicate || a.time !== b.time
    || a.modality !== b.modality || a.quantification !== b.quantification) return 'DISTINCT_NON_CONFLICT';
  const same = equalValue(a.value, b.value);
  if (same && a.polarity === b.polarity) return 'EQUIVALENT';
  if (a.modality === 'asserted' && ((same && a.polarity !== b.polarity)
    || (!same && a.polarity === 'positive' && b.polarity === 'positive' && a.functional && b.functional))) return 'CONFLICT';
  return 'DISTINCT_NON_CONFLICT';
}

// Each card below is a different authored world. Templates only insert its declared primary name.
const CARDS: readonly Card[] = freeze([
  { id: 'staff-register', split: 'fit', phenomenon: 'aliases',
    entities: [entity('staff-lincheng', ['林澄', 'Lin Cheng', 'リン・チェン'], ['阿澄', 'Cheng', 'チェン']), entity('staff-linjin', ['林锦', 'Lin Jin', 'リン・ジン'])],
    p: fact('staff-lincheng', 'staff-duty', symbol('archive-desk'), { functional: true }), q: fact('staff-linjin', 'staff-duty', symbol('garden-desk'), { functional: true }),
    prime: fact('staff-lincheng', 'staff-duty', symbol('maps-desk'), { functional: true }), changedDimension: 'value',
    a: ['{0}负责档案登记。', '{0} staffs the archive desk.', '{0}は文書受付を担当する。'],
    b: ['{1}负责花园登记。', '{1} staffs the garden desk.', '{1}は庭園受付を担当する。'],
    ap: ['{0}负责地图登记。', '{0} staffs the maps desk.', '{0}は地図受付を担当する。'] },
  { id: 'club-badges', split: 'fit', phenomenon: 'aliases',
    entities: [entity('club-qiu-a', ['秋野', 'Akino', '秋野'], undefined, ['围棋社的', 'Go-club member ', '囲碁部員の']), entity('club-qiu-b', ['秋野', 'Akino', '秋野'], undefined, ['合唱社的', 'Choir member ', '合唱部員の'])],
    p: fact('club-qiu-a', 'badge-emblem', symbol('cedar'), { functional: true }), q: fact('club-qiu-b', 'badge-emblem', symbol('heron'), { functional: true }),
    prime: fact('club-qiu-a', 'badge-emblem', symbol('fox'), { functional: true }), changedDimension: 'value',
    a: ['{0}的徽章印有杉树。', '{0} has a cedar on the badge.', '{0}のバッジには杉の絵がある。'],
    b: ['{1}的徽章印有白鹭。', '{1} has a heron on the badge.', '{1}のバッジにはサギの絵がある。'],
    ap: ['{0}的徽章印有狐狸。', '{0} has a fox on the badge.', '{0}のバッジにはキツネの絵がある。'] },
  { id: 'night-roster', split: 'fit', phenomenon: 'aliases',
    entities: [entity('roster-tian', ['田舟', 'Tian Zhou', 'ティエン・ジョウ'], ['小舟', 'Zhou', 'ジョウ']), entity('roster-shen', ['沈榆', 'Shen Yu', 'シェン・ユー'])],
    p: fact('roster-tian', 'patrol-sector', symbol('canal-lock'), { functional: true }), q: fact('roster-shen', 'patrol-sector', symbol('reed-bank'), { functional: true }),
    prime: fact('roster-tian', 'patrol-sector', symbol('stone-steps'), { functional: true }), changedDimension: 'value',
    a: ['{0}巡查运河闸口。', '{0} patrols the canal lock.', '{0}は運河の水門を巡回する。'],
    b: ['{1}巡查芦苇岸。', '{1} patrols the reed bank.', '{1}は葦の岸辺を巡回する。'],
    ap: ['{0}巡查石阶。', '{0} patrols the stone steps.', '{0}は石段を巡回する。'] },
  { id: 'camera-work', split: 'fit', phenomenon: 'relations',
    entities: [entity('camera-mihe', ['米禾', 'Mi He', 'ミー・ホー']), entity('camera-fanglu', ['方露', 'Fang Lu', 'ファン・ルー'])],
    p: fact('camera-mihe', 'repaired', symbol('bronze-camera')), q: fact('camera-fanglu', 'polished', symbol('silver-tripod')),
    prime: fact('camera-mihe', 'photographed', symbol('bronze-camera')), changedDimension: 'predicate',
    a: ['{0}修好了青铜相机。', '{0} repaired the bronze camera.', '{0}は青銅のカメラを修理した。'],
    b: ['{1}擦亮了银色三脚架。', '{1} polished the silver tripod.', '{1}は銀色の三脚を磨いた。'],
    ap: ['{0}拍摄了青铜相机。', '{0} photographed the bronze camera.', '{0}は青銅のカメラを撮影した。'] },
  { id: 'bridge-plan', split: 'fit', phenomenon: 'relations',
    entities: [entity('bridge-wei', ['魏岑', 'Wei Cen', 'ウェイ・ツェン']), entity('bridge-du', ['杜柏', 'Du Bai', 'ドゥー・バイ'])],
    p: fact('bridge-wei', 'designed', symbol('bamboo-bridge')), q: fact('bridge-du', 'surveyed', symbol('quartz-path')),
    prime: fact('bridge-wei', 'inspected', symbol('bamboo-bridge')), changedDimension: 'predicate',
    a: ['{0}设计了竹桥。', '{0} designed the bamboo bridge.', '{0}は竹の橋を設計した。'],
    b: ['{1}测绘了石英小径。', '{1} surveyed the quartz path.', '{1}は石英の小道を測量した。'],
    ap: ['{0}检查了竹桥。', '{0} inspected the bamboo bridge.', '{0}は竹の橋を点検した。'] },
  { id: 'parcel-room', split: 'fit', phenomenon: 'relations',
    entities: [entity('parcel-su', ['苏柠', 'Su Ning', 'スー・ニン']), entity('parcel-he', ['何葵', 'He Kui', 'ホー・クイ'])],
    p: fact('parcel-su', 'packed', symbol('ceramic-flute')), q: fact('parcel-he', 'wrapped', symbol('linen-lantern')),
    prime: fact('parcel-su', 'dispatched', symbol('ceramic-flute')), changedDimension: 'predicate',
    a: ['{0}装箱了陶笛。', '{0} packed the ceramic flute.', '{0}は陶笛を箱に詰めた。'],
    b: ['{1}包好了亚麻灯笼。', '{1} wrapped the linen lantern.', '{1}は麻の提灯を包んだ。'],
    ap: ['{0}寄出了陶笛。', '{0} dispatched the ceramic flute.', '{0}は陶笛を発送した。'] },
  { id: 'ribbon-length', split: 'fit', phenomenon: 'quantities',
    entities: [entity('ribbon-amber', ['琥珀带', 'Amber ribbon', '琥珀リボン']), entity('ribbon-lilac', ['丁香带', 'Lilac ribbon', 'ライラックリボン'])],
    p: fact('ribbon-amber', 'cut-length', quantity('1', 'm'), { functional: true }), q: fact('ribbon-lilac', 'cut-length', quantity('240', 'cm'), { functional: true }),
    prime: fact('ribbon-amber', 'cut-length', quantity('101', 'cm'), { functional: true }), changedDimension: 'value',
    a: ['{0}的长度是1米。', '{0} is 1 metre long.', '{0}の長さは1メートルだ。'],
    b: ['{1}的长度是240厘米。', '{1} is 240 centimetres long.', '{1}の長さは240センチメートルだ。'],
    ap: ['{0}的长度是101厘米。', '{0} is 101 centimetres long.', '{0}の長さは101センチメートルだ。'],
    ab: [['{0}的长度是100厘米。', '{0} is 100 centimetres long.', '{0}の長さは100センチメートルだ。'], ['{1}的长度是2.4米。', '{1} is 2.4 metres long.', '{1}の長さは2.4メートルだ。']],
    abFacts: [fact('ribbon-amber', 'cut-length', quantity('100', 'cm'), { functional: true }), fact('ribbon-lilac', 'cut-length', quantity('24', 'm', '10'), { functional: true })] },
  { id: 'pitcher-volume', split: 'fit', phenomenon: 'quantities',
    entities: [entity('pitcher-mica', ['云母壶', 'Mica pitcher', '雲母ピッチャー']), entity('pitcher-ochre', ['赭石壶', 'Ochre pitcher', '黄土ピッチャー'])],
    p: fact('pitcher-mica', 'filled-volume', quantity('1', 'L'), { functional: true }), q: fact('pitcher-ochre', 'filled-volume', quantity('750', 'mL'), { functional: true }),
    prime: fact('pitcher-mica', 'filled-volume', quantity('1001', 'mL'), { functional: true }), changedDimension: 'value',
    a: ['{0}装有1升水。', '{0} contains 1 litre of water.', '{0}には水が1リットル入っている。'],
    b: ['{1}装有750毫升水。', '{1} contains 750 millilitres of water.', '{1}には水が750ミリリットル入っている。'],
    ap: ['{0}装有1001毫升水。', '{0} contains 1001 millilitres of water.', '{0}には水が1001ミリリットル入っている。'],
    ab: [['{0}装有1000毫升水。', '{0} contains 1000 millilitres of water.', '{0}には水が1000ミリリットル入っている。'], ['{1}装有0.75升水。', '{1} contains 0.75 litres of water.', '{1}には水が0.75リットル入っている。']],
    abFacts: [fact('pitcher-mica', 'filled-volume', quantity('1000', 'mL'), { functional: true }), fact('pitcher-ochre', 'filled-volume', quantity('3', 'L', '4'), { functional: true })] },
  { id: 'drawer-count', split: 'fit', phenomenon: 'quantities',
    entities: [entity('drawer-pine', ['松木抽屉', 'Pine drawer', '松の引き出し']), entity('drawer-elm', ['榆木抽屉', 'Elm drawer', '楡の引き出し'])],
    p: fact('drawer-pine', 'button-count', quantity('18', 'count'), { functional: true }), q: fact('drawer-elm', 'button-count', quantity('27', 'count'), { functional: true }),
    prime: fact('drawer-pine', 'button-count', quantity('19', 'count'), { functional: true }), changedDimension: 'value',
    a: ['{0}里有18枚纽扣。', '{0} holds 18 buttons.', '{0}にはボタンが18個ある。'],
    b: ['{1}里有27枚纽扣。', '{1} holds 27 buttons.', '{1}にはボタンが27個ある。'],
    ap: ['{0}里有19枚纽扣。', '{0} holds 19 buttons.', '{0}にはボタンが19個ある。'] },
  { id: 'gate-state', split: 'fit', phenomenon: 'modality',
    entities: [entity('gate-reed', ['苇门', 'Reed gate', '葦門']), entity('gate-cloud', ['云门', 'Cloud gate', '雲門'])],
    p: fact('gate-reed', 'latched', symbol('shut')), q: fact('gate-cloud', 'latched', symbol('shut')),
    prime: fact('gate-reed', 'latched', symbol('shut'), { polarity: 'negative' }), changedDimension: 'polarity',
    a: ['{0}已经上闩。', '{0} is latched shut.', '{0}には掛け金が掛かっている。'],
    b: ['{1}已经上闩。', '{1} is latched shut.', '{1}には掛け金が掛かっている。'],
    ap: ['{0}没有上闩。', '{0} is not latched shut.', '{0}には掛け金が掛かっていない。'] },
  { id: 'ferry-plan', split: 'fit', phenomenon: 'modality',
    entities: [entity('ferry-yun', ['云岚', 'Yun Lan', 'ユン・ラン']), entity('ferry-li', ['李棠', 'Li Tang', 'リー・タン'])],
    p: fact('ferry-yun', 'boards', symbol('dawn-ferry')), q: fact('ferry-li', 'boards', symbol('island-ferry')),
    prime: fact('ferry-yun', 'boards', symbol('dawn-ferry'), { modality: 'uncertain' }), changedDimension: 'modality',
    a: ['{0}乘坐晨曦渡船。', '{0} takes the Dawn ferry.', '{0}はドーン号の渡し船に乗る。'],
    b: ['{1}乘坐海岛渡船。', '{1} takes the Island ferry.', '{1}はアイランド号の渡し船に乗る。'],
    ap: ['{0}可能乘坐晨曦渡船。', '{0} may take the Dawn ferry.', '{0}はドーン号の渡し船に乗るかもしれない。'] },
  { id: 'kiln-wish', split: 'fit', phenomenon: 'modality',
    entities: [entity('kiln-cai', ['蔡萤', 'Cai Ying', 'ツァイ・イン']), entity('kiln-wu', ['吴栩', 'Wu Xu', 'ウー・シュー'])],
    p: fact('kiln-cai', 'fires', symbol('teal-bowl')), q: fact('kiln-wu', 'fires', symbol('ivory-vase')),
    prime: fact('kiln-cai', 'fires', symbol('teal-bowl'), { modality: 'desired' }), changedDimension: 'modality',
    a: ['{0}烧制了青碗。', '{0} fired the teal bowl.', '{0}は青緑の鉢を焼いた。'],
    b: ['{1}烧制了象牙色花瓶。', '{1} fired the ivory vase.', '{1}は象牙色の花瓶を焼いた。'],
    ap: ['{0}希望烧制青碗。', '{0} wishes to fire the teal bowl.', '{0}は青緑の鉢を焼きたいと思っている。'] },
  { id: 'train-departure', split: 'fit', phenomenon: 'time',
    entities: [entity('train-lotus', ['莲号', 'Lotus train', '蓮号']), entity('train-moss', ['苔号', 'Moss train', '苔号'])],
    p: fact('train-lotus', 'departs', symbol('east-platform'), { time: '2031-02-11T08:20:00Z' }), q: fact('train-moss', 'departs', symbol('west-platform'), { time: '2031-02-11T09:40:00Z' }),
    prime: fact('train-lotus', 'departs', symbol('east-platform'), { time: '2031-02-11T08:21:00Z' }), changedDimension: 'time',
    a: ['{0}于2031-02-11 08:20 UTC从东站台出发。', '{0} departs the east platform at 08:20 UTC on 2031-02-11.', '{0}は2031-02-11の08:20 UTCに東ホームを出発する。'],
    b: ['{1}于2031-02-11 09:40 UTC从西站台出发。', '{1} departs the west platform at 09:40 UTC on 2031-02-11.', '{1}は2031-02-11の09:40 UTCに西ホームを出発する。'],
    ap: ['{0}于2031-02-11 08:21 UTC从东站台出发。', '{0} departs the east platform at 08:21 UTC on 2031-02-11.', '{0}は2031-02-11の08:21 UTCに東ホームを出発する。'] },
  { id: 'consultation-slot', split: 'fit', phenomenon: 'time',
    entities: [entity('visit-yan', ['颜芷', 'Yan Zhi', 'イェン・ジー']), entity('visit-bai', ['白茵', 'Bai Yin', 'バイ・イン'])],
    p: fact('visit-yan', 'consultation', symbol('hearing-check'), { time: '2032-03-17T10:00:00Z' }), q: fact('visit-bai', 'consultation', symbol('sight-check'), { time: '2032-03-18T11:00:00Z' }),
    prime: fact('visit-yan', 'consultation', symbol('hearing-check'), { time: '2032-03-19T10:00:00Z' }), changedDimension: 'time',
    a: ['{0}在2032-03-17 10:00 UTC做听力检查。', '{0} has a hearing check at 10:00 UTC on 2032-03-17.', '{0}は2032-03-17の10:00 UTCに聴力検査を受ける。'],
    b: ['{1}在2032-03-18 11:00 UTC做视力检查。', '{1} has a sight check at 11:00 UTC on 2032-03-18.', '{1}は2032-03-18の11:00 UTCに視力検査を受ける。'],
    ap: ['{0}在2032-03-19 10:00 UTC做听力检查。', '{0} has a hearing check at 10:00 UTC on 2032-03-19.', '{0}は2032-03-19の10:00 UTCに聴力検査を受ける。'] },
  { id: 'studio-session', split: 'fit', phenomenon: 'time',
    entities: [entity('session-ren', ['任茜', 'Ren Qian', 'レン・チェン']), entity('session-luo', ['罗荻', 'Luo Di', 'ルオ・ディー'])],
    p: fact('session-ren', 'rehearses', symbol('harp-score'), { time: '2033-04-05T14:15:00Z' }), q: fact('session-luo', 'rehearses', symbol('oboe-score'), { time: '2033-04-06T15:30:00Z' }),
    prime: fact('session-ren', 'rehearses', symbol('harp-score'), { time: '2033-04-05T14:45:00Z' }), changedDimension: 'time',
    a: ['{0}于2033-04-05 14:15 UTC排练竖琴曲。', '{0} rehearses the harp score at 14:15 UTC on 2033-04-05.', '{0}は2033-04-05の14:15 UTCにハープ曲を練習する。'],
    b: ['{1}于2033-04-06 15:30 UTC排练双簧管曲。', '{1} rehearses the oboe score at 15:30 UTC on 2033-04-06.', '{1}は2033-04-06の15:30 UTCにオーボエ曲を練習する。'],
    ap: ['{0}于2033-04-05 14:45 UTC排练竖琴曲。', '{0} rehearses the harp score at 14:45 UTC on 2033-04-05.', '{0}は2033-04-05の14:45 UTCにハープ曲を練習する。'] },
  { id: 'glasshouse-jobs', split: 'fit', phenomenon: 'overlap',
    entities: [entity('glasshouse-fen', ['芬萝', 'Fen Luo', 'フェン・ルオ']), entity('glasshouse-mu', ['沐杉', 'Mu Shan', 'ムー・シャン'])],
    p: fact('glasshouse-fen', 'waters', symbol('orchid-bed')), q: fact('glasshouse-mu', 'labels', symbol('fern-tray')),
    prime: fact('glasshouse-fen', 'waters', symbol('cactus-bed')), changedDimension: 'value',
    a: ['{0}浇灌兰花苗床。', '{0} waters the orchid bed.', '{0}は蘭の苗床に水をやる。'],
    b: ['{1}给蕨类托盘贴标签。', '{1} labels the fern tray.', '{1}はシダのトレーにラベルを付ける。'],
    ap: ['{0}浇灌仙人掌苗床。', '{0} waters the cactus bed.', '{0}はサボテンの苗床に水をやる。'] },
  { id: 'market-purchases', split: 'fit', phenomenon: 'overlap',
    entities: [entity('market-jing', ['景遥', 'Jing Yao', 'ジン・ヤオ']), entity('market-yue', ['岳芹', 'Yue Qin', 'ユエ・チン'])],
    p: fact('market-jing', 'buys', symbol('saffron')), q: fact('market-yue', 'sells', symbol('walnuts')),
    prime: fact('market-jing', 'buys', symbol('cardamom')), changedDimension: 'value',
    a: ['{0}购买藏红花。', '{0} buys saffron.', '{0}はサフランを買う。'],
    b: ['{1}出售核桃。', '{1} sells walnuts.', '{1}はクルミを売る。'],
    ap: ['{0}购买小豆蔻。', '{0} buys cardamom.', '{0}はカルダモンを買う。'] },
  { id: 'museum-carts', split: 'fit', phenomenon: 'overlap',
    entities: [entity('cart-dune', ['沙丘车🚋', 'Dune cart🚋', '砂丘カート🚋']), entity('cart-tide', ['潮汐车', 'Tide cart', '潮汐カート'])],
    p: fact('cart-dune', 'carries', symbol('basalt-sample')), q: fact('cart-tide', 'displays', symbol('coral-replica')),
    prime: fact('cart-dune', 'carries', symbol('pumice-sample')), changedDimension: 'value',
    a: ['{0}载着玄武岩样本。', '{0} carries a basalt sample.', '{0}は玄武岩の標本を運ぶ。'],
    b: ['{1}陈列珊瑚复制品。', '{1} displays a coral replica.', '{1}はサンゴの複製を展示する。'],
    ap: ['{0}载着浮石样本。', '{0} carries a pumice sample.', '{0}は軽石の標本を運ぶ。'] },
  { id: 'tournament-notes', split: 'fit', phenomenon: 'pronouns',
    entities: [entity('match-gao', ['高衡', 'Gao Heng', 'ガオ・ホン']), entity('match-zhou', ['周朗', 'Zhou Lang', 'ジョウ・ラン'])],
    p: fact('match-gao', 'registers-for', symbol('chess-match')), q: fact('match-zhou', 'registers-for', symbol('draughts-match')),
    prime: fact('match-gao', 'registers-for', symbol('fencing-match')), changedDimension: 'value',
    a: ['{0}报名参加国际象棋赛。', '{0} registers for the chess match.', '{0}はチェス大会に申し込む。'],
    b: ['{1}报名参加跳棋赛。', '{1} registers for the draughts match.', '{1}はチェッカー大会に申し込む。'],
    ap: ['{0}报名参加击剑赛。', '{0} registers for the fencing match.', '{0}はフェンシング大会に申し込む。'],
    supplement: { texts: ['{u}获了奖。', '{u} won a prize.', '{u}が賞を取った。'], pronouns: ['他', 'He', '彼'], fact: fact(null, 'wins', symbol('prize')) } },
  { id: 'hiking-notes', split: 'fit', phenomenon: 'pronouns',
    entities: [entity('hike-han', ['韩越', 'Han Yue', 'ハン・ユエ']), entity('hike-zheng', ['郑松', 'Zheng Song', 'ジョン・ソン'])],
    p: fact('hike-han', 'packs-for-walk', symbol('compass')), q: fact('hike-zheng', 'packs-for-walk', symbol('raincoat')),
    prime: fact('hike-han', 'packs-for-walk', symbol('binoculars')), changedDimension: 'value',
    a: ['{0}为徒步装好指南针。', '{0} packs a compass for the walk.', '{0}は徒歩旅行のためにコンパスを詰める。'],
    b: ['{1}为徒步装好雨衣。', '{1} packs a raincoat for the walk.', '{1}は徒歩旅行のために雨具を詰める。'],
    ap: ['{0}为徒步装好望远镜。', '{0} packs binoculars for the walk.', '{0}は徒歩旅行のために双眼鏡を詰める。'],
    supplement: { texts: ['{u}迷了路。', '{u} lost the way.', '{u}が道に迷った。'], pronouns: ['他', 'He', '彼'], fact: fact(null, 'loses-way', { kind: 'boolean', value: true }) } },
  { id: 'reading-notes', split: 'fit', phenomenon: 'pronouns',
    entities: [entity('read-fu', ['傅逸', 'Fu Yi', 'フー・イー']), entity('read-xiao', ['肖墨', 'Xiao Mo', 'シャオ・モー'])],
    p: fact('read-fu', 'borrows', symbol('atlas')), q: fact('read-xiao', 'returns', symbol('poetry-anthology')),
    prime: fact('read-fu', 'borrows', symbol('field-guide')), changedDimension: 'value',
    a: ['{0}借走了地图集。', '{0} borrowed the atlas.', '{0}は地図帳を借りた。'],
    b: ['{1}归还了诗集。', '{1} returned the poetry anthology.', '{1}は詩集を返却した。'],
    ap: ['{0}借走了野外指南。', '{0} borrowed the field guide.', '{0}は野外ガイドを借りた。'],
    supplement: { texts: ['{u}笑了。', '{u} smiled.', '{u}が笑った。'], pronouns: ['他', 'He', '彼'], fact: fact(null, 'smiles', { kind: 'boolean', value: true }) } },
  { id: 'clock-questions', split: 'fit', phenomenon: 'no-assertion',
    entities: [entity('clock-ruby', ['红玉钟', 'Ruby clock', '紅玉時計']), entity('clock-jade', ['翡翠钟', 'Jade clock', '翡翠時計'])],
    p: null, q: null, prime: null, changedDimension: 'request',
    a: ['{0}需要上发条吗？', 'Does {0} need winding?', '{0}はねじを巻く必要がありますか。'],
    b: ['请查询{1}的制造年代。', 'Please find the manufacture year of {1}.', '{1}の製造年を調べてください。'],
    ap: ['{0}需要校时吗？', 'Does {0} need setting?', '{0}は時刻を合わせる必要がありますか。'] },
  { id: 'costume-requests', split: 'fit', phenomenon: 'no-assertion',
    entities: [entity('costume-iris', ['鸢尾戏服', 'Iris costume', 'アイリス衣装']), entity('costume-aster', ['紫菀戏服', 'Aster costume', 'アスター衣装'])],
    p: null, q: null, prime: null, changedDimension: 'request',
    a: ['请核对{0}的尺寸。', 'Please check the size of {0}.', '{0}のサイズを確認してください。'],
    b: ['{1}能租借吗？', 'Can {1} be hired?', '{1}は借りられますか。'],
    ap: ['请核对{0}的材质。', 'Please check the fabric of {0}.', '{0}の生地を確認してください。'] },
  { id: 'seed-questions', split: 'fit', phenomenon: 'no-assertion',
    entities: [entity('seed-sorrel', ['酸模种子包', 'Sorrel seed packet', 'スイバ種子袋']), entity('seed-anise', ['茴香种子包', 'Anise seed packet', 'アニス種子袋'])],
    p: null, q: null, prime: null, changedDimension: 'request',
    a: ['{0}适合春播吗？', 'Is {0} suitable for spring sowing?', '{0}は春まきに適していますか。'],
    b: ['请查找{1}的保存条件。', 'Please find the storage conditions for {1}.', '{1}の保存条件を調べてください。'],
    ap: ['{0}适合秋播吗？', 'Is {0} suitable for autumn sowing?', '{0}は秋まきに適していますか。'] },
  { id: 'visitor-codes', split: 'calibration', phenomenon: 'aliases',
    entities: [entity('visitor-lan', ['蓝汐', 'Lan Xi', 'ラン・シー'], ['汐汐', 'Xixi', 'シーシー']), entity('visitor-pei', ['裴霜', 'Pei Shuang', 'ペイ・シュアン'])],
    p: fact('visitor-lan', 'visitor-code', symbol('VX-47'), { functional: true }), q: fact('visitor-pei', 'visitor-code', symbol('VY-63'), { functional: true }),
    prime: fact('visitor-lan', 'visitor-code', symbol('VZ-82'), { functional: true }), changedDimension: 'value',
    a: ['{0}的访客代码是VX-47。', '{0} has visitor code VX-47.', '{0}の訪問者コードはVX-47だ。'],
    b: ['{1}的访客代码是VY-63。', '{1} has visitor code VY-63.', '{1}の訪問者コードはVY-63だ。'],
    ap: ['{0}的访客代码是VZ-82。', '{0} has visitor code VZ-82.', '{0}の訪問者コードはVZ-82だ。'] },
  { id: 'book-authors', split: 'calibration', phenomenon: 'aliases',
    entities: [entity('author-hoshi-a', ['星浦', 'Hoshiura', '星浦'], undefined, ['北城作家', 'North-city author ', '北市の作家']), entity('author-hoshi-b', ['星浦', 'Hoshiura', '星浦'], undefined, ['南城作家', 'South-city author ', '南市の作家'])],
    p: fact('author-hoshi-a', 'authored', symbol('winter-window')), q: fact('author-hoshi-b', 'authored', symbol('summer-stair')),
    prime: fact('author-hoshi-a', 'authored', symbol('autumn-courtyard')), changedDimension: 'value',
    a: ['{0}写了《冬窗》。', '{0} wrote Winter Window.', '{0}は『冬の窓』を書いた。'],
    b: ['{1}写了《夏阶》。', '{1} wrote Summer Stair.', '{1}は『夏の階段』を書いた。'],
    ap: ['{0}写了《秋院》。', '{0} wrote Autumn Courtyard.', '{0}は『秋の庭』を書いた。'] },
  { id: 'sample-mass', split: 'calibration', phenomenon: 'quantities',
    entities: [entity('mass-cobalt', ['钴蓝砝码', 'Cobalt weight', 'コバルト分銅']), entity('mass-sienna', ['棕红砝码', 'Sienna weight', 'シエナ分銅'])],
    p: fact('mass-cobalt', 'measured-mass', quantity('17', 'kg', '10'), { functional: true }), q: fact('mass-sienna', 'measured-mass', quantity('2300', 'g'), { functional: true }),
    prime: fact('mass-cobalt', 'measured-mass', quantity('1710', 'g'), { functional: true }), changedDimension: 'value',
    a: ['{0}的质量是1.7千克。', '{0} has a mass of 1.7 kilograms.', '{0}の質量は1.7キログラムだ。'],
    b: ['{1}的质量是2300克。', '{1} has a mass of 2300 grams.', '{1}の質量は2300グラムだ。'],
    ap: ['{0}的质量是1710克。', '{0} has a mass of 1710 grams.', '{0}の質量は1710グラムだ。'],
    ab: [['{0}的质量是1700克。', '{0} has a mass of 1700 grams.', '{0}の質量は1700グラムだ。'], ['{1}的质量是2.3千克。', '{1} has a mass of 2.3 kilograms.', '{1}の質量は2.3キログラムだ。']],
    abFacts: [fact('mass-cobalt', 'measured-mass', quantity('1700', 'g'), { functional: true }), fact('mass-sienna', 'measured-mass', quantity('23', 'kg', '10'), { functional: true })] },
  { id: 'desk-illuminance', split: 'calibration', phenomenon: 'quantities',
    entities: [entity('light-opal', ['蛋白石桌', 'Opal desk', 'オパール机']), entity('light-agate', ['玛瑙桌', 'Agate desk', '瑪瑙机'])],
    p: fact('light-opal', 'surface-illuminance', quantity('2', 'klx'), { functional: true }), q: fact('light-agate', 'surface-illuminance', quantity('3600', 'lx'), { functional: true }),
    prime: fact('light-opal', 'surface-illuminance', quantity('2001', 'lx'), { functional: true }), changedDimension: 'value',
    a: ['{0}表面的照度是2千勒克斯。', '{0} has a surface illuminance of 2 kilolux.', '{0}の表面照度は2キロルクスだ。'],
    b: ['{1}表面的照度是3600勒克斯。', '{1} has a surface illuminance of 3600 lux.', '{1}の表面照度は3600ルクスだ。'],
    ap: ['{0}表面的照度是2001勒克斯。', '{0} has a surface illuminance of 2001 lux.', '{0}の表面照度は2001ルクスだ。'],
    ab: [['{0}表面的照度是2000勒克斯。', '{0} has a surface illuminance of 2000 lux.', '{0}の表面照度は2000ルクスだ。'], ['{1}表面的照度是3.6千勒克斯。', '{1} has a surface illuminance of 3.6 kilolux.', '{1}の表面照度は3.6キロルクスだ。']],
    abFacts: [fact('light-opal', 'surface-illuminance', quantity('2000', 'lx'), { functional: true }), fact('light-agate', 'surface-illuminance', quantity('36', 'klx', '10'), { functional: true })] },
  { id: 'permit-validity', split: 'calibration', phenomenon: 'modality',
    entities: [entity('permit-wren', ['鹪鹩证', 'Wren permit', 'ミソサザイ許可証']), entity('permit-finch', ['雀证', 'Finch permit', 'フィンチ許可証'])],
    p: fact('permit-wren', 'valid-for-entry', symbol('vault-access')), q: fact('permit-finch', 'valid-for-entry', symbol('tower-access')),
    prime: fact('permit-wren', 'valid-for-entry', symbol('vault-access'), { polarity: 'negative' }), changedDimension: 'polarity',
    a: ['{0}可用于进入地窖。', '{0} is valid for vault entry.', '{0}は地下室への入室に有効だ。'],
    b: ['{1}可用于进入高塔。', '{1} is valid for tower entry.', '{1}は塔への入場に有効だ。'],
    ap: ['{0}不可用于进入地窖。', '{0} is not valid for vault entry.', '{0}は地下室への入室には無効だ。'] },
  { id: 'mineral-certainty', split: 'calibration', phenomenon: 'modality',
    entities: [entity('mineral-rust', ['锈色标本', 'Rust specimen', '錆色標本']), entity('mineral-pearl', ['珍珠色标本', 'Pearl specimen', '真珠色標本'])],
    p: fact('mineral-rust', 'contains-mineral', symbol('magnetite')), q: fact('mineral-pearl', 'contains-mineral', symbol('gypsum')),
    prime: fact('mineral-rust', 'contains-mineral', symbol('magnetite'), { modality: 'uncertain' }), changedDimension: 'modality',
    a: ['{0}含有磁铁矿。', '{0} contains magnetite.', '{0}には磁鉄鉱が含まれる。'],
    b: ['{1}含有石膏。', '{1} contains gypsum.', '{1}には石膏が含まれる。'],
    ap: ['{0}可能含有磁铁矿。', '{0} may contain magnetite.', '{0}には磁鉄鉱が含まれるかもしれない。'] },
  { id: 'ticket-expiry', split: 'calibration', phenomenon: 'time',
    entities: [entity('ticket-comet', ['彗星票', 'Comet ticket', '彗星券']), entity('ticket-meteor', ['流星票', 'Meteor ticket', '流星券'])],
    p: fact('ticket-comet', 'expires', symbol('admission'), { time: '2041-06-09T18:00:00Z' }), q: fact('ticket-meteor', 'expires', symbol('journey'), { time: '2041-06-10T19:00:00Z' }),
    prime: fact('ticket-comet', 'expires', symbol('admission'), { time: '2041-06-09T18:05:00Z' }), changedDimension: 'time',
    a: ['{0}的入场资格于2041-06-09 18:00 UTC到期。', '{0} expires for admission at 18:00 UTC on 2041-06-09.', '{0}の入場資格は2041-06-09の18:00 UTCに失効する。'],
    b: ['{1}的乘车资格于2041-06-10 19:00 UTC到期。', '{1} expires for travel at 19:00 UTC on 2041-06-10.', '{1}の乗車資格は2041-06-10の19:00 UTCに失効する。'],
    ap: ['{0}的入场资格于2041-06-09 18:05 UTC到期。', '{0} expires for admission at 18:05 UTC on 2041-06-09.', '{0}の入場資格は2041-06-09の18:05 UTCに失効する。'] },
  { id: 'sensor-recording', split: 'calibration', phenomenon: 'time',
    entities: [entity('sensor-marsh', ['沼泽仪', 'Marsh sensor', '湿原センサー']), entity('sensor-ridge', ['山脊仪', 'Ridge sensor', '尾根センサー'])],
    p: fact('sensor-marsh', 'recorded-signal', symbol('fog-pulse'), { time: '2042-07-21T04:12:00Z' }), q: fact('sensor-ridge', 'recorded-signal', symbol('gust-pulse'), { time: '2042-07-22T05:13:00Z' }),
    prime: fact('sensor-marsh', 'recorded-signal', symbol('fog-pulse'), { time: '2042-07-21T04:14:00Z' }), changedDimension: 'time',
    a: ['{0}于2042-07-21 04:12 UTC记录到雾脉冲。', '{0} recorded a fog pulse at 04:12 UTC on 2042-07-21.', '{0}は2042-07-21の04:12 UTCに霧パルスを記録した。'],
    b: ['{1}于2042-07-22 05:13 UTC记录到阵风脉冲。', '{1} recorded a gust pulse at 05:13 UTC on 2042-07-22.', '{1}は2042-07-22の05:13 UTCに突風パルスを記録した。'],
    ap: ['{0}于2042-07-21 04:14 UTC记录到雾脉冲。', '{0} recorded a fog pulse at 04:14 UTC on 2042-07-21.', '{0}は2042-07-21の04:14 UTCに霧パルスを記録した。'] },
  { id: 'sculpture-record', split: 'calibration', phenomenon: 'relations',
    entities: [entity('sculpt-qi', ['齐朔', 'Qi Shuo', 'チー・シュオ']), entity('sculpt-lu', ['陆翎', 'Lu Ling', 'ルー・リン'])],
    p: fact('sculpt-qi', 'sculpted', symbol('alabaster-owl')), q: fact('sculpt-lu', 'engraved', symbol('copper-seal')),
    prime: fact('sculpt-qi', 'insured', symbol('alabaster-owl')), changedDimension: 'predicate',
    a: ['{0}雕刻了雪花石膏猫头鹰。', '{0} sculpted the alabaster owl.', '{0}は雪花石膏のフクロウを彫刻した。'],
    b: ['{1}刻制了铜印章。', '{1} engraved the copper seal.', '{1}は銅の印章を彫った。'],
    ap: ['{0}为雪花石膏猫头鹰投保。', '{0} insured the alabaster owl.', '{0}は雪花石膏のフクロウに保険を掛けた。'] },
  { id: 'workshop-products', split: 'calibration', phenomenon: 'overlap',
    entities: [entity('workshop-tong', ['童杏', 'Tong Xing', 'トン・シン']), entity('workshop-zhu', ['祝绫', 'Zhu Ling', 'ジュー・リン'])],
    p: fact('workshop-tong', 'bakes', symbol('rye-loaf')), q: fact('workshop-zhu', 'weaves', symbol('hemp-mat')),
    prime: fact('workshop-tong', 'bakes', symbol('oat-biscuit')), changedDimension: 'value',
    a: ['{0}烘烤黑麦面包。', '{0} bakes a rye loaf.', '{0}はライ麦パンを焼く。'],
    b: ['{1}编织大麻纤维垫。', '{1} weaves a hemp mat.', '{1}は麻のマットを織る。'],
    ap: ['{0}烘烤燕麦饼干。', '{0} bakes an oat biscuit.', '{0}はオート麦クッキーを焼く。'] },
  { id: 'harbour-signals', split: 'calibration', phenomenon: 'pronouns',
    entities: [entity('signal-kong', ['孔岳', 'Kong Yue', 'コン・ユエ']), entity('signal-zhao', ['赵衡', 'Zhao Heng', 'ジャオ・ホン'])],
    p: fact('signal-kong', 'hoists', symbol('violet-pennant')), q: fact('signal-zhao', 'sounds', symbol('harbour-horn')),
    prime: fact('signal-kong', 'hoists', symbol('scarlet-pennant')), changedDimension: 'value',
    a: ['{0}升起紫色三角旗。', '{0} hoists the violet pennant.', '{0}は紫の三角旗を掲げる。'],
    b: ['{1}鸣响港口号角。', '{1} sounds the harbour horn.', '{1}は港の角笛を鳴らす。'],
    ap: ['{0}升起猩红色三角旗。', '{0} hoists the scarlet pennant.', '{0}は緋色の三角旗を掲げる。'],
    supplement: { texts: ['{u}挥了手。', '{u} waved.', '{u}が手を振った。'], pronouns: ['他', 'He', '彼'], fact: fact(null, 'waves', { kind: 'boolean', value: true }) } },
  { id: 'star-chart-requests', split: 'calibration', phenomenon: 'no-assertion',
    entities: [entity('chart-nova', ['新星图', 'Nova chart', '新星図']), entity('chart-nebula', ['星云图', 'Nebula chart', '星雲図'])],
    p: null, q: null, prime: null, changedDimension: 'request',
    a: ['请查询{0}的观测范围。', 'Please find the observation range of {0}.', '{0}の観測範囲を調べてください。'],
    b: ['{1}包含南天吗？', 'Does {1} include the southern sky?', '{1}には南天が含まれますか。'],
    ap: ['请查询{0}的出版地点。', 'Please find the publication place of {0}.', '{0}の出版地を調べてください。'] },
]);

export const DEVELOPMENT_SELECTION = freeze({
  version: 1, seeds: { fit: 0xC0611001, calibration: 0xC0611002 },
  permutation: 'xorshift32(13,17,5), rejection-sampled Fisher-Yates descending; family order only',
  scheduling: 'A,B,AB,AP outer; zh,en,ja next; permuted families inner; fixed-width opaque memory IDs',
  entities: 'Every unordered pair of all 15 predetermined primary mentions in each family; graph entity equality only',
  concepts: 'calibration factful worlds: A_zh P and B_zh Q fixed prototypes; other 13 primary atoms are queries; P-prime always null',
  matching: 'Exact approved spans/context, one actual match, injective per memory and kind; no score, semantics, repair, filtering, or candidate replacement',
  placeholders: ['__unmatched_0', '__unmatched_1', '__unmatched_2', '__unmatched_3', '__unmatched_4'],
  sourceCaps: { utf16: 256, utf8Bytes: 768, facts: 4, mentions: 4 },
  sharedAcrossSplits: ['grammar', 'logical symbols', 'exact base-unit algebra', 'administrative asOf'],
  actualNativeTokens: 'NOT_MEASURED', actualE5Truncation: 'NOT_MEASURED', additionalModelCalls: 0,
  ceilings: {
    perRaw: { memories: 4, inputTokens: 8192, outputTokens: 4096 },
    fit: { rawCalls: 72, inputTokens: 589824, outputTokens: 294912, newPassages: 2304, encodeCalls: 576 },
    calibration: { rawCalls: 36, inputTokens: 294912, outputTokens: 147456, newPassages: 1152, encodeCalls: 288 },
    ownerHeldHoldout: { rawCalls: 36, inputTokens: 294912, outputTokens: 147456, newPassages: 1152, encodeCalls: 288 },
    formal: { rawCalls: 509, inputTokens: 4169728, outputTokens: 2084864, newPassages: 16264, encodeCalls: 4066 },
    encoding: 'Each actual E5 call includes query plus at most four passages; discard query vector',
  },
});
type Slice = Readonly<{ span: FactSpan; sha256: string }>;
export type DevelopmentAnchor = Readonly<{ id: string; split: Split; family: string; memoryId: string; revision: 1;
  language: Language; variant: Variant; kind: 'fact' | 'mention'; entity: string; logical: LogicalFact | null;
  spans: readonly Slice[]; contexts: readonly Slice[] }>;
type PlannedPair = Readonly<{ targetId: string; family: string; left: string; right: string; sameEntity: boolean }>;
type PlannedQuery = Readonly<{ targetId: string; family: string; query: string;
  candidates: readonly Readonly<{ concept: string; anchor: string }>[]; expectedConcept: string | null }>;
type PlannedMemory = Readonly<{ memoryId: string; sourceUtf8Sha256: string; expectedFacts: readonly LogicalFact[];
  supplementaryFacts: readonly LogicalFact[]; supplementaryMentions: readonly Readonly<{ span: FactSpan; truth: 'UNKNOWN' }>[] }>;
export type ConceptDevelopmentPlan = Readonly<{ format: 'memory-concept-development-v1'; asOf: number;
  declaration: readonly Card[]; selection: typeof DEVELOPMENT_SELECTION; labelDeclarationSha256: string; selectionRuleSha256: string;
  rosters: Readonly<Record<Split, ConceptRoster>>; memories: readonly PlannedMemory[]; anchors: readonly DevelopmentAnchor[];
  entityPairs: Readonly<Record<Split, readonly PlannedPair[]>>; conceptCalibration: readonly PlannedQuery[] }>;

type NamePart = Readonly<{ qualifier: string; name: string }>;
type RenderedClause = Readonly<{ text: string; name: FactSpan; nounPhrase: FactSpan; clause: FactSpan; bareClause: FactSpan }>;
/** Append segments; never search source text for a possibly repeated name. Offset is UTF-16. */
export function renderDevelopmentClause(template: string, marker: string, part: NamePart, offset = 0): RenderedClause {
  check(Number.isSafeInteger(offset) && offset >= 0 && part.name.length > 0 && template.split(marker).length === 2, 'CLAUSE_MARKER');
  const [before, after] = template.split(marker);
  check(before !== undefined && after !== undefined && /[。！？.!?]$/u.test(after), 'CLAUSE_PUNCTUATION');
  let text = before;
  const npStart = offset + text.length; text += part.qualifier;
  const nameStart = offset + text.length; text += part.name;
  const nameEnd = offset + text.length, npEnd = nameEnd; text += after;
  return { text, name: [nameStart, nameEnd], nounPhrase: [npStart, npEnd],
    clause: [offset, offset + text.length], bareClause: [offset, offset + text.length - 1] };
}
function safeBoundary(text: string, n: number): boolean {
  return n === 0 || n === text.length || !(text.charCodeAt(n - 1) >= 0xd800 && text.charCodeAt(n - 1) <= 0xdbff
    && text.charCodeAt(n) >= 0xdc00 && text.charCodeAt(n) <= 0xdfff);
}
function slices(text: string, spans: readonly FactSpan[]): Slice[] {
  const unique = [...new Map(spans.map(span => [span.join(':'), span])).values()];
  return unique.map(span => {
    check(span[0] >= 0 && span[1] > span[0] && span[1] <= text.length && safeBoundary(text, span[0]) && safeBoundary(text, span[1]), 'SPAN_BOUNDARY');
    return { span, sha256: developmentSha256(text.slice(...span)) };
  });
}
function permute<T>(input: readonly T[], seed: number): T[] {
  let state = seed >>> 0;
  const next = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return state >>> 0; };
  const out = [...input];
  for (let i = out.length - 1; i > 0; i--) {
    const bound = i + 1, limit = Math.floor(0x100000000 / bound) * bound;
    let r = next(); while (r >= limit) r = next();
    const j = r % bound; [out[i], out[j]] = [out[j]!, out[i]!];
  }
  return out;
}
function verifyCards(): void {
  check(CARDS.length === 36 && new Set(CARDS.map(c => c.id)).size === 36, 'CARDS');
  const pool = (split: Split, select: (c: Card) => readonly string[]): Set<string> => new Set(CARDS.filter(c => c.split === split).flatMap(select));
  const disjoint = (select: (c: Card) => readonly string[]) => {
    const fit = pool('fit', select); check([...pool('calibration', select)].every(v => !fit.has(v)), 'CONTENT_LEAK');
  };
  disjoint(c => c.entities.flatMap(e => [e.id, ...e.names, ...e.aliases]));
  disjoint(c => [c.p, c.q, c.prime, c.supplement?.fact].flatMap(f => f ? [f.predicate] : []));
  disjoint(c => [c.p, c.q, c.prime, ...(c.abFacts ?? []), c.supplement?.fact].flatMap(f => f && f.value.kind !== 'boolean' ? [stable(f.value)] : []));
  disjoint(c => [c.p, c.q, c.prime].flatMap(f => f?.time ? [f.time] : []));
  for (const c of CARDS) {
    check(c.entities[0].id !== c.entities[1].id, 'ENTITY_ID');
    if (c.p === null) { check(c.q === null && c.prime === null && c.phenomenon === 'no-assertion' && !c.supplement, 'NO_ASSERTION'); continue; }
    check(c.q !== null && c.prime !== null && c.p.subject === c.entities[0].id && c.q.subject === c.entities[1].id, 'GRAPH_SUBJECT');
    const changed = (Object.keys(c.p) as (keyof LogicalFact)[]).filter(k => stable(c.p![k]) !== stable(c.prime![k]));
    check(changed.length === 1 && changed[0] === c.changedDimension && compareLogicalFacts(c.p, c.prime) !== 'EQUIVALENT', 'PRIME_DIMENSION');
    check(c.prime.subject === c.p.subject, 'PRIMARY_CERTAINTY');
    if (c.abFacts) check(compareLogicalFacts(c.p, c.abFacts[0]) === 'EQUIVALENT' && compareLogicalFacts(c.q, c.abFacts[1]) === 'EQUIVALENT', 'AB_GRAPH');
    if (c.supplement) check(c.supplement.fact.subject === null, 'PRONOUN_UNKNOWN');
  }
  const phenomena: readonly Phenomenon[] = ['aliases', 'relations', 'quantities', 'modality', 'time', 'overlap', 'pronouns', 'no-assertion'];
  for (const p of phenomena) {
    check(CARDS.filter(c => c.split === 'fit' && c.phenomenon === p).length === 3, 'FIT_PHENOMENA');
    check(CARDS.filter(c => c.split === 'calibration' && c.phenomenon === p).length === (['aliases', 'quantities', 'modality', 'time'].includes(p) ? 2 : 1), 'CAL_PHENOMENA');
  }
}
/** Deterministic source generation. All labels, candidates and approved slices exist before capture. */
export function generateConceptDevelopment(input: Readonly<{ asOf: number }>): Readonly<{ rosters: ConceptDevelopmentPlan['rosters']; plan: ConceptDevelopmentPlan }> {
  check(Number.isSafeInteger(input.asOf) && input.asOf > 0, 'AS_OF'); verifyCards();
  const anchors: DevelopmentAnchor[] = [], memories: PlannedMemory[] = [];
  const rosters = {} as Record<Split, ConceptRoster>;
  for (const split of ['fit', 'calibration'] as const) {
    const seed = DEVELOPMENT_SELECTION.seeds[split], cards = permute(CARDS.filter(c => c.split === split), seed);
    const rows: { family: string; memory: FactMemory }[] = [];
    for (const [vi, variant] of VARIANTS.entries()) for (const [li, language] of LANGUAGES.entries()) for (const [ci, card] of cards.entries()) {
      const ordinal = (vi * 3 + li) * cards.length + ci;
      const memoryId = 'dm' + (split === 'fit' ? '1' : '2') + '-' + ordinal.toString().padStart(6, '0');
      const primary = variant === 'B' ? [{ entityIndex: 1 as const, template: card.b, logical: card.q }]
        : variant === 'AB' ? [{ entityIndex: 0 as const, template: card.ab?.[0] ?? card.a, logical: card.abFacts?.[0] ?? card.p },
          { entityIndex: 1 as const, template: card.ab?.[1] ?? card.b, logical: card.abFacts?.[1] ?? card.q }]
        : [{ entityIndex: 0 as const, template: variant === 'A' ? card.a : card.ap, logical: variant === 'A' ? card.p : card.prime }];
      let originalText = '';
      const rendered: { clause: RenderedClause; entity: Entity; logical: LogicalFact | null }[] = [];
      for (const p of primary) {
        if (originalText.length > 0) originalText += ' ';
        const e = card.entities[p.entityIndex], name = (variant === 'AB' ? e.aliases : e.names)[li]!;
        const clause = renderDevelopmentClause(p.template[li]!, '{' + p.entityIndex + '}', { qualifier: e.qualifiers[li]!, name }, originalText.length);
        originalText += clause.text; rendered.push({ clause, entity: e, logical: p.logical });
      }
      const supplementaryFacts: LogicalFact[] = [], supplementaryMentions: { span: FactSpan; truth: 'UNKNOWN' }[] = [];
      if (variant === 'AB' && card.supplement) {
        originalText += ' ';
        const s = renderDevelopmentClause(card.supplement.texts[li]!, '{u}', { qualifier: '', name: card.supplement.pronouns[li]! }, originalText.length);
        originalText += s.text; supplementaryFacts.push(card.supplement.fact); supplementaryMentions.push({ span: s.name, truth: 'UNKNOWN' });
      }
      const expectedFacts = rendered.flatMap(r => r.logical === null ? [] : [r.logical]);
      check(originalText.length <= DEVELOPMENT_SELECTION.sourceCaps.utf16 && Buffer.byteLength(originalText, 'utf8') <= DEVELOPMENT_SELECTION.sourceCaps.utf8Bytes
        && expectedFacts.length + supplementaryFacts.length <= 4 && rendered.length + supplementaryMentions.length <= 4, 'SOURCE_CAP');
      check(Buffer.from(originalText, 'utf8').toString('utf8') === originalText, 'SOURCE_UTF8');
      const memory: FactMemory = { memoryId, revision: 1,
        rootEventRefs: [{ id: 'publication-' + developmentSha256('publication/' + seed + '/' + ordinal).slice(0, 24), revision: 1 }],
        originalText, language, observedAt: input.asOf - 1, validFrom: input.asOf - 1, validTo: null, revoked: false };
      rows.push({ family: card.id, memory });
      memories.push({ memoryId, sourceUtf8Sha256: developmentSha256(originalText), expectedFacts, supplementaryFacts, supplementaryMentions });
      for (const [i, r] of rendered.entries()) {
        const base = { split, family: card.id, memoryId, revision: 1 as const, language, variant, entity: r.entity.id, logical: r.logical };
        const contexts = slices(originalText, [r.clause.clause, r.clause.bareClause, [0, originalText.length]]);
        anchors.push({ ...base, id: memoryId + ':mention:' + i, kind: 'mention', spans: slices(originalText, [r.clause.name, r.clause.nounPhrase]), contexts });
        if (r.logical !== null) anchors.push({ ...base, id: memoryId + ':fact:' + i, kind: 'fact', spans: slices(originalText, [r.clause.clause, r.clause.bareClause]), contexts: [] });
      }
    }
    rosters[split] = decodeConceptRoster(rows, split);
  }
  const entityPairs: Record<Split, PlannedPair[]> = { fit: [], calibration: [] }, conceptCalibration: PlannedQuery[] = [];
  for (const card of CARDS) {
    const mentions = anchors.filter(a => a.family === card.id && a.kind === 'mention');
    check(mentions.length === 15, 'MENTION_DENOMINATOR');
    for (let i = 0; i < mentions.length; i++) for (let j = i + 1; j < mentions.length; j++) {
      const left = mentions[i]!, right = mentions[j]!;
      entityPairs[card.split].push({ targetId: 'entity:' + card.id + ':' + i + ':' + j, family: card.id, left: left.id, right: right.id, sameEntity: left.entity === right.entity });
    }
    if (card.split !== 'calibration' || card.p === null) continue;
    const atoms = anchors.filter(a => a.family === card.id && a.kind === 'fact');
    const p = atoms.find(a => a.variant === 'A' && a.language === 'zh')!, q = atoms.find(a => a.variant === 'B' && a.language === 'zh')!;
    check(atoms.length === 15 && p && q, 'CONCEPT_DENOMINATOR');
    const candidates = [{ concept: 'graph:' + card.id + ':P', anchor: p.id }, { concept: 'graph:' + card.id + ':Q', anchor: q.id }];
    for (const query of atoms.filter(a => a.id !== p.id && a.id !== q.id)) {
      const positive = [p, q].map((a, i) => compareLogicalFacts(query.logical!, a.logical!) === 'EQUIVALENT' ? candidates[i]!.concept : null).filter(c => c !== null);
      check(positive.length <= 1 && (query.variant !== 'AP' || positive.length === 0), 'CONCEPT_TRUTH');
      conceptCalibration.push({ targetId: 'concept:' + query.id, family: card.id, query: query.id, candidates, expectedConcept: positive[0] ?? null });
    }
  }
  check(entityPairs.fit.length === 2520 && entityPairs.calibration.length === 1260 && conceptCalibration.length === 143
    && conceptCalibration.filter(q => q.expectedConcept !== null).length === 110, 'TARGET_DENOMINATOR');
  const plan: ConceptDevelopmentPlan = { format: 'memory-concept-development-v1', asOf: input.asOf, declaration: CARDS, selection: DEVELOPMENT_SELECTION,
    labelDeclarationSha256: digest(CARDS), selectionRuleSha256: digest(DEVELOPMENT_SELECTION), rosters, memories, anchors, entityPairs, conceptCalibration };
  return freeze({ rosters, plan });
}

export type DevelopmentCoverage = Readonly<{ anchors: Readonly<{ total: number; matched: number; unmatched: number }>;
  entityFit: Readonly<{ total: number; matched: number; unmatched: number }>;
  entityCalibration: Readonly<{ total: number; matched: number; unmatched: number }>;
  conceptCalibration: Readonly<{ total: number; matched: number; unmatched: number }> }>;
function sameSpan(a: FactSpan, b: FactSpan): boolean { return a[0] === b[0] && a[1] === b[1]; }
function verifyMetadata(plan: ConceptDevelopmentPlan, metadata: ConceptCaptureMetadata, split: Split): void {
  check(metadata.cohort === split && metadata.asOf === plan.asOf && metadata.roster.cohort === split
    && /^[a-f0-9]{64}$/u.test(metadata.indexSha256) && /^[a-f0-9]{40}$/u.test(metadata.sourceCommit), 'METADATA_BINDING');
  check(stable(metadata.roster) === stable(plan.rosters[split]), 'SOURCE_ROSTER');
  const roster = plan.rosters[split].rows;
  check(metadata.rows.length === roster.length && new Set(metadata.rows.map(r => r.memoryId)).size === roster.length
    && metadata.outcomes.length === roster.length && new Set(metadata.outcomes.map(o => o.memoryId)).size === roster.length, 'METADATA_COVERAGE');
  for (const { memory } of roster) {
    const row = metadata.rows.find(r => r.memoryId === memory.memoryId), outcome = metadata.outcomes.find(o => o.memoryId === memory.memoryId);
    check(row && row.revision === memory.revision && outcome && ['COMPLETE', 'INCOMPLETE', 'UNKNOWN', 'NOT_RUN'].includes(outcome.status)
      && row.facts.length <= 4 && row.mentions.length <= 4, 'METADATA_ROW');
    // This seam accepts verified projection only; unavailable rows cannot carry usable IDs.
    check(outcome.status === 'COMPLETE' || (row.facts.length === 0 && row.mentions.length === 0), 'UNAVAILABLE_ITEMS');
    for (const item of [...row.facts, ...row.mentions]) {
      check(typeof item.id === 'string' && item.id.trim().length > 0 && item.id.length <= 32, 'ITEM_ID');
      slices(memory.originalText, [item.span]);
    }
    for (const item of row.mentions) { slices(memory.originalText, [item.context]); check(item.span[0] >= item.context[0] && item.span[1] <= item.context[1], 'MENTION_CONTEXT'); }
  }
}
/** Pure seam: callers supply C-validated metadata. Production CLI always calls C's native reader. */
export function bindConceptDevelopment(plan: ConceptDevelopmentPlan, fit: ConceptCaptureMetadata, calibration: ConceptCaptureMetadata): Readonly<{ targets: ConceptTargets; coverage: DevelopmentCoverage }> {
  const expected = generateConceptDevelopment({ asOf: plan.asOf }).plan;
  check(stable(plan) === stable(expected), 'PLAN_CHANGED');
  check(fit.mode === calibration.mode && ['E5', SYNTHETIC].includes(fit.mode) && fit.sourceCommit === calibration.sourceCommit, 'CAPTURE_MODE_SOURCE');
  verifyMetadata(plan, fit, 'fit'); verifyMetadata(plan, calibration, 'calibration');
  const metadata = { fit, calibration }, resolved = new Map<string, ConceptTargetRef>(), matched = new Set<string>();
  const group = new Map<string, DevelopmentAnchor[]>();
  for (const anchor of plan.anchors) {
    const key = anchor.memoryId + ':' + anchor.kind;
    const list = group.get(key) ?? []; list.push(anchor); group.set(key, list);
  }
  for (const anchors of group.values()) {
    const first = anchors[0]!, row = metadata[first.split].rows.find(r => r.memoryId === first.memoryId)!;
    const items: readonly Readonly<{ id: string; span: FactSpan; context?: FactSpan }>[] = first.kind === 'fact' ? row.facts : row.mentions;
    const source = plan.rosters[first.split].rows.find(r => r.memory.memoryId === first.memoryId)!.memory;
    check(developmentSha256(source.originalText) === plan.memories.find(m => m.memoryId === source.memoryId)!.sourceUtf8Sha256, 'SOURCE_HASH');
    const absent = DEVELOPMENT_SELECTION.placeholders.find(id => items.every(item => item.id !== id));
    check(absent !== undefined, 'PLACEHOLDER_PIGEONHOLE');
    const candidates = anchors.map(anchor => items.filter(item => anchor.spans.some(s => sameSpan(s.span, item.span))
      && (anchor.kind === 'fact' || (item.context !== undefined && anchor.contexts.some(c => sameSpan(c.span, item.context!))))));
    for (const [index, anchor] of anchors.entries()) {
      const choices = candidates[index]!, choice = choices.length === 1 ? choices[0] : undefined;
      const injective = choice && candidates.every((list, i) => i === index || list.every(item => item.id !== choice.id));
      if (choice && injective) {
        const passage = anchor.kind === 'fact' ? anchor.spans.find(s => sameSpan(s.span, choice.span))!
          : anchor.contexts.find(c => sameSpan(c.span, choice.context!))!;
        resolved.set(anchor.id, { memoryId: anchor.memoryId, revision: anchor.revision, itemId: choice.id, span: choice.span, passageSha256: passage.sha256 });
        matched.add(anchor.id);
      } else {
        const span = anchor.spans[0]!, passage = anchor.kind === 'fact' ? span : anchor.contexts[0]!;
        resolved.set(anchor.id, { memoryId: anchor.memoryId, revision: anchor.revision, itemId: absent, span: span.span, passageSha256: passage.sha256 });
      }
    }
  }
  const ref = (id: string) => { const r = resolved.get(id); check(r, 'ANCHOR_REFERENCE'); return r; };
  const pairs = (split: Split) => plan.entityPairs[split].map(p => ({ ...p, left: ref(p.left), right: ref(p.right) }));
  const targets = decodeConceptTargets({ version: 1, labelDeclarationSha256: plan.labelDeclarationSha256, selectionRuleSha256: plan.selectionRuleSha256,
    fitCaptureIndexSha256: fit.indexSha256, calibrationCaptureIndexSha256: calibration.indexSha256,
    fitFamilies: plan.declaration.filter(c => c.split === 'fit').map(c => c.id).sort(), calibrationFamilies: plan.declaration.filter(c => c.split === 'calibration').map(c => c.id).sort(),
    entityPairs: { fit: pairs('fit'), calibration: pairs('calibration') },
    conceptCalibration: plan.conceptCalibration.map(q => ({ targetId: q.targetId, family: q.family, query: ref(q.query),
      candidates: q.candidates.map(c => ({ concept: c.concept, ref: ref(c.anchor) })), expectedConcept: q.expectedConcept })) });
  const count = (all: readonly boolean[]) => ({ total: all.length, matched: all.filter(Boolean).length, unmatched: all.filter(v => !v).length });
  return freeze({ targets, coverage: { anchors: count(plan.anchors.map(a => matched.has(a.id))),
    entityFit: count(plan.entityPairs.fit.map(p => matched.has(p.left) && matched.has(p.right))),
    entityCalibration: count(plan.entityPairs.calibration.map(p => matched.has(p.left) && matched.has(p.right))),
    conceptCalibration: count(plan.conceptCalibration.map(q => matched.has(q.query) && q.candidates.every(c => matched.has(c.anchor)))) } });
}

const SOURCE_ROOT = resolve(fileURLToPath(new URL('../', import.meta.url)));
function absoluteExternal(path: string): string {
  check(isAbsolute(path), 'ABSOLUTE_PATH'); const p = resolve(path), rel = relative(SOURCE_ROOT, p);
  check((rel.startsWith('..' + sep) || isAbsolute(rel)) && !p.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part))
    && (process.platform !== 'win32' || /^D:[/\\]/iu.test(p)), 'EXTERNAL_PATH'); return p;
}
function noLinks(path: string): void {
  for (let p = path; ; p = dirname(p)) {
    check(!lstatSync(p).isSymbolicLink(), 'LINK_PATH');
    const real = realpathSync(p); check(process.platform === 'win32' ? real.toLowerCase() === p.toLowerCase() : real === p, 'LINK_PATH');
    if (dirname(p) === p) break;
  }
}
function readPin(pin: ConceptFilePin): Uint8Array {
  const path = absoluteExternal(pin.path); noLinks(path);
  const stat = lstatSync(path); check(stat.isFile() && stat.size <= 16 * 1024 * 1024 && /^[a-f0-9]{64}$/u.test(pin.sha256), 'PIN');
  const bytes = readFileSync(path); check(developmentSha256(bytes) === pin.sha256, 'PIN_HASH'); return bytes;
}
function writeFresh(output: string, artifacts: Readonly<Record<string, string>>, scope: string): void {
  const directory = absoluteExternal(output); check(!existsSync(directory), 'OUTPUT_EXISTS'); noLinks(dirname(directory));
  const manifest = { format: 'memory-concept-development-artifacts-v1', scope, status: 'HASH_DECLARATIONS_VERIFY_ALL_FILES',
    additionalModelCalls: 0, actualNativeTokens: 'NOT_MEASURED', artifacts: Object.entries(artifacts).map(([path, text]) => ({ path, sha256: developmentSha256(text), bytes: Buffer.byteLength(text) })) };
  mkdirSync(directory);
  writeFileSync(join(directory, 'INDEX.json'), stable(manifest) + '\n', { flag: 'wx' }); // INDEX first, including expected hashes.
  for (const [name, text] of Object.entries(artifacts)) writeFileSync(join(directory, name), text, { flag: 'wx' });
}
/** Only generate and bind. Every path explicit; no network, discovery, capture, derive, or fit command. */
export async function runMemoryConceptDevelopment(argv: readonly string[]): Promise<number> {
  try {
    const [command, ...tail] = argv; check(command === 'generate' || command === 'bind', 'COMMAND');
    check(tail.length % 2 === 0, 'ARGUMENTS');
    const args = new Map<string, string>();
    for (let i = 0; i < tail.length; i += 2) { const key = tail[i]!, value = tail[i + 1]!; check(key.startsWith('--') && !args.has(key), 'ARGUMENTS'); args.set(key, value); }
    const required = command === 'generate' ? ['--as-of', '--out-dir']
      : ['--plan', '--plan-sha256', '--fit-index', '--fit-sha256', '--calibration-index', '--calibration-sha256', '--source-commit', '--out-dir'];
    check(args.size === required.length && required.every(k => args.has(k)), 'ARGUMENTS');
    if (command === 'generate') {
      check(/^\d+$/u.test(args.get('--as-of')!), 'AS_OF'); const generated = generateConceptDevelopment({ asOf: Number(args.get('--as-of')) });
      writeFresh(args.get('--out-dir')!, { 'fit.jsonl': generated.rosters.fit.rows.map(r => JSON.stringify(r)).join('\n') + '\n',
        'calibration.jsonl': generated.rosters.calibration.rows.map(r => JSON.stringify(r)).join('\n') + '\n', 'plan.json': stable(generated.plan) + '\n' }, 'SYNTHETIC_DECLARATIONS_NOT_DATASET_ACCEPTANCE');
    } else {
      const sourceCommit = args.get('--source-commit')!; check(/^[a-f0-9]{40}$/u.test(sourceCommit), 'SOURCE_COMMIT');
      const plan = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(readPin({ path: args.get('--plan')!, sha256: args.get('--plan-sha256')! }))) as ConceptDevelopmentPlan;
      check(stable(plan) === stable(generateConceptDevelopment({ asOf: plan.asOf }).plan), 'PLAN_CHANGED');
      // C's original E5 loader performs admission. Never import or fall back to the synthetic reader here.
      const { readConceptCaptureMetadata } = await import('./memory-concept-eval.ts');
      const fit = readConceptCaptureMetadata({ pin: { path: absoluteExternal(args.get('--fit-index')!), sha256: args.get('--fit-sha256')! }, sourceCommit, asOf: plan.asOf });
      const calibration = readConceptCaptureMetadata({ pin: { path: absoluteExternal(args.get('--calibration-index')!), sha256: args.get('--calibration-sha256')! }, sourceCommit, asOf: plan.asOf });
      const bound = bindConceptDevelopment(plan, fit, calibration);
      writeFresh(args.get('--out-dir')!, { 'targets.json': stable(bound.targets) + '\n', 'coverage.json': stable(bound.coverage) + '\n' }, 'C_VALIDATED_METADATA_BINDING_ONLY');
    }
    return 0;
  } catch (error) { console.error(error instanceof Error ? error.message : 'CONCEPT_DEVELOPMENT_ERROR'); return 1; }
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) process.exitCode = await runMemoryConceptDevelopment(process.argv.slice(2));
