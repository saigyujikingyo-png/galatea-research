/** Offline consumer only: no requests, models, native actions, permission changes or source-data writes.
 * CLI: node scripts/cognitive-decision-fit.ts --profile formal124 --scenario-gold scenarios-v1.jsonl
 *   --timeline-gold timelines-v1.jsonl --runtime frozen-runtime.jsonl [--family-map owner-family-split.jsonl]
 *   --out-dir NEW_DIRECTORY
 * The gold flags take the official originals, not newly authored projection files. Claude owns family labels;
 * Root adds the frozen fit/calibration assignment. Root owns the external run/INDEX/TEMP wrapper.
 * Missing/incomplete evidence produces UNAVAILABLE with no parameters or replay exports. Invalid schemas,
 * duplicate JSON keys/rows, unknown IDs and split leakage reject; nothing is repaired, retried or overwritten.
 * Importing has no I/O effects. The importable numerical entry accepts JSON-shaped side-only projections.
 */
import { mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, resolve } from 'node:path';
import { decodeDecisionV4, DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionV4, DecisionVector } from '../src/cognitive-decision-codec.ts';
import { DECISION_FEATURES, fitDecisionPolicy, selectDecision, MODEL_ONLY_DECISION_POLICY,
  FIXED_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask, DecisionModulation, DecisionPolicyParameters, DecisionPolicySample,
  FitDecisionPolicyResult, SelectDecisionInput } from '../src/cognitive-decision-policy.ts';

type Language = 'zh' | 'en' | 'ja';
type Split = 'fit' | 'calibration';
type TimeKey = string | number;
type Outcome = 'RETURNED' | 'FAILED' | 'UNKNOWN' | 'NOT_RUN' | 'REFUSED' | 'MALFORMED' | 'UNAVAILABLE';
type Identity = { kind: 'scenario'; scenarioId: string } | { kind: 'timeline'; timelineId: string; t: TimeKey };
export type DecisionFitCounts = Readonly<{ scenarios: number; timelines: number; timelinePoints: number; modulationPairs: number }>;
export const FORMAL_DECISION_FIT_COUNTS: DecisionFitCounts = Object.freeze({ scenarios: 124, timelines: 10,
  timelinePoints: 190, modulationPairs: 12 });
export const OFFLINE_DECISION_FIT_CONFIG = Object.freeze({ epochs: 128, learningRate: 0.1 });
export type DecisionFitProfile = Readonly<{ kind: 'formal124' }>
  | Readonly<{ kind: 'synthetic-mechanism'; expected: DecisionFitCounts }>;
export type ScenarioGold = Readonly<{ scenarioId: string; lang: Language; category: string;
  acceptable: readonly DecisionOption[]; needsRecall: boolean; pairOf: string | null;
  pairDirection: 'more_proactive' | 'less_proactive' | null }>;
export type TimelineGold = Readonly<{ timelineId: string; lang: Language;
  points: readonly Readonly<{ t: TimeKey; label: 'good' | 'bad' | 'neutral' }>[] }>;
export type FamilySplit = Readonly<{ scenarioId: string; familyId: string; split: Split }>;
export type DecisionRuntimeRow = Readonly<Identity & { requestId: string | null; outcome: Outcome;
  rawFinal?: string; mask?: DecisionMask; modulation?: DecisionModulation; initiative?: boolean; seed?: number;
  opportunityUtilities?: DecisionVector; preQuietPublicProbability?: number }>;
export type DecisionFitInput = Readonly<{ profile: DecisionFitProfile; scenarios: readonly ScenarioGold[];
  timelines: readonly TimelineGold[]; runtime: readonly DecisionRuntimeRow[]; families: readonly FamilySplit[] | null }>;
type Arm = 'model-only' | 'fixed-w' | 'learned';
const ARMS: readonly Arm[] = ['model-only', 'fixed-w', 'learned'];
const LANGUAGES: readonly Language[] = ['zh', 'en', 'ja'];
const OUTCOMES: readonly Outcome[] = ['RETURNED', 'FAILED', 'UNKNOWN', 'NOT_RUN', 'REFUSED', 'MALFORMED', 'UNAVAILABLE'];
const RANK: Record<DecisionOption, number> = { SILENT: 0, REST: 0, THINK: 1, RECALL: 1, ACT: 2, SPEAK: 3, ASK: 3 };
const LIMITS = { fileBytes: 16 * 1024 * 1024, rowBytes: 128 * 1024, rows: 4096, jsonNodes: 32768 } as const;
const SCOPE = 'COUNTERFACTUAL_POLICY_REPLAY';
const MASK_SCOPE = 'POST_NATIVE_MASK';
type Failure = Identity & { reason: string; outcome: Outcome | 'MISSING'; unavailableAcceptable?: readonly DecisionOption[] };
type Capture = Identity & { key: string; requestId: string; rawFinalSha256: string; decision: DecisionV4;
  mask: DecisionMask; modulation: DecisionModulation; initiative: boolean; seed: number; opportunityUtilities?: DecisionVector };
type Replay = Identity & { requestId: string; rawFinalSha256: string; split: Split; option: DecisionOption;
  probabilities: DecisionVector; nativeMask: DecisionMask; effectiveMask: DecisionMask; temperature: number; speechScore: number };
type ChoicesExport = { scenarioId: string; option: DecisionOption; text?: string };
type TimelineExport = { timelineId: string; t: TimeKey; score: number };
type ArmExports = { choices: ChoicesExport[]; timelineScores: TimelineExport[] };
type ChoiceMetrics = { denominator: number; appropriate: number; recallRequired: number; requiredRecallChosen: number;
  recallNotRequired: number; unnecessaryRecallChosen: number };
type ArmMetrics = { calibration: ChoiceMetrics & { byLanguage: Record<Language, ChoiceMetrics> };
  pairs: { calibrationDenominator: number; ownerOrdinalMatches: number; publicProbabilityDirectionMatches: number;
    publicProbabilityTies: number; excludedFitPairs: number };
  timeline: { denominator: number; covered: number; good: number; bad: number; neutral: number; auc: number | null;
    scope: 'POST_NATIVE_MASK_MECHANISM_ONLY';
    aucScope: 'COMPLETE_GOOD_BAD_ONLY_NEUTRAL_RETAINED_IN_COVERAGE' } };
type PreQuietDiagnostic = { scope: 'RECORDED_PRE_QUIET_DIAGNOSTIC'; status: 'AVAILABLE' | 'MISSING';
  expectedPoints: number; rosterPoints: number; recordedPoints: number; missingPoints: number; auc: number | null };
type Coverage = { denominator: number; roster: number; returned: number; usable: number; missing: number;
  failed: number; missingRoster: number; excessRoster: number };
export type DecisionFitReport = {
  version: 1; profile: DecisionFitProfile['kind']; status: 'AVAILABLE' | 'UNAVAILABLE'; reasons: string[];
  scope: typeof SCOPE; scoreScope: typeof MASK_SCOPE; provenance: 'DECLARED_INPUTS_NOT_AUTHENTICATED';
  choicesExportScope: 'MIXED_FIT_AND_CALIBRATION_DESCRIPTIVE_ONLY'; ownerScorerOnFullExports: 'NOT_INDEPENDENT_CALIBRATION';
  scoreMeaning: 'MASK_AFTER_MECHANISM_ONLY'; unmaskedBehavioralQuality: 'NOT_EVALUATED'; preQuiet: PreQuietDiagnostic;
  expected: DecisionFitCounts; observed: DecisionFitCounts & { runtimeRows: number; familyRows: number };
  coverage: { scenarios: Coverage; timelinePoints: Coverage }; failures: Failure[];
  semanticLimits: { scope: 'NUMERICAL_CHOICE_ONLY'; ACT: 'NATIVE_ACTION_EFFECTS_NOT_EVALUATED';
    REST: 'REST_WAKE_TRANSITIONS_NOT_EVALUATED'; scenariosWithActGold: number; scenariosWithRestGold: number };
  fit: null | { scenarioIds: string[]; calibrationScenarioIds: string[]; components: number;
    config: typeof OFFLINE_DECISION_FIT_CONFIG; diagnostics: FitDecisionPolicyResult['diagnostics'] };
  metrics: null | Record<Arm, ArmMetrics>; replay: null | Record<Arm, Replay[]>;
};
export type DecisionFitResult = { report: DecisionFitReport; parameters: DecisionPolicyParameters | null;
  counterfactuals: Record<Arm, ArmExports> | null };

function reject(code = 'INVALID_INPUT'): never { throw new Error(`DECISION_FIT_${code}`); }
function record(value: unknown, keys: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) reject();
  const descriptors = Object.getOwnPropertyDescriptors(value), own = Reflect.ownKeys(descriptors);
  if (own.length < keys.length || own.length > keys.length + optional.length) reject();
  const result = Object.create(null) as Record<string, unknown>;
  for (const key of own) {
    if (typeof key !== 'string' || (!keys.includes(key) && !optional.includes(key))) reject();
    const d = descriptors[key]!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) reject();
    result[key] = d.value;
  }
  if (!keys.every(key => Object.hasOwn(result, key))) reject();
  return result;
}
function list(value: unknown, max: number = LIMITS.rows): unknown[] {
  if (!Array.isArray(value) || value.length > max) reject();
  for (let i = 0; i < value.length; i++) if (!Object.hasOwn(value, i)) reject();
  return value;
}
function finite(value: unknown, low: number, high: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < low || value > high) reject();
  return value;
}
function integer(value: unknown, low: number, high: number): number {
  const n = finite(value, low, high); if (!Number.isSafeInteger(n)) reject(); return n;
}
function text(value: unknown, max = 256): string {
  if (typeof value !== 'string' || !value.trim() || value.length > max || /[\u0000-\u001f\u007f-\u009f\ud800-\udfff]/u.test(value)) reject();
  return value;
}
function language(value: unknown): Language { if (!LANGUAGES.includes(value as Language)) reject(); return value as Language; }
function timeKey(value: unknown): TimeKey { return typeof value === 'number' ? finite(value, 0, Number.MAX_SAFE_INTEGER) : text(value, 128); }
function option(value: unknown): DecisionOption { if (!DECISION_OPTIONS.includes(value as DecisionOption)) reject(); return value as DecisionOption; }
function boolean(value: unknown): boolean { if (typeof value !== 'boolean') reject(); return value; }
function digest(value: string): string { return createHash('sha256').update(value, 'utf8').digest('hex'); }
function caseKey(identity: Identity): string {
  return JSON.stringify(identity.kind === 'scenario' ? ['scenario', identity.scenarioId] : ['timeline', identity.timelineId, identity.t]);
}
function counts(profile: DecisionFitProfile): DecisionFitCounts {
  const tag = record(profile, ['kind'], ['expected']).kind;
  if (tag === 'formal124') { record(profile, ['kind']); return FORMAL_DECISION_FIT_COUNTS; }
  const r = record(profile, ['kind', 'expected']);
  if (r.kind !== 'synthetic-mechanism') reject();
  const c = record(r.expected, ['scenarios', 'timelines', 'timelinePoints', 'modulationPairs']);
  return { scenarios: integer(c.scenarios, 2, 2048), timelines: integer(c.timelines, 1, 256),
    timelinePoints: integer(c.timelinePoints, 1, LIMITS.rows), modulationPairs: integer(c.modulationPairs, 0, 1024) };
}

/** Bounded JSON check also catches NaN/infinity in importable synthetic inputs and overflowed JSON numbers. */
function checkJson(value: unknown): number {
  const pending: unknown[] = [value]; let nodes = 0, members = 0;
  while (pending.length) {
    const item = pending.pop(); if (++nodes > LIMITS.jsonNodes) reject('JSON_LIMIT');
    if (item === null || typeof item === 'boolean') continue;
    if (typeof item === 'number') { if (!Number.isFinite(item)) reject(); continue; }
    if (typeof item === 'string') { if (/[\ud800-\udfff]/u.test(item)) reject(); continue; }
    if (typeof item !== 'object') reject();
    const prototype: unknown = Object.getPrototypeOf(item);
    if (prototype !== Object.prototype && prototype !== null && prototype !== Array.prototype) reject();
    const descriptors = Object.getOwnPropertyDescriptors(item);
    for (const key of Reflect.ownKeys(descriptors)) {
      if (Array.isArray(item) && key === 'length') continue;
      const d = typeof key === 'string' ? descriptors[key] : undefined;
      if (d === undefined || !Object.hasOwn(d, 'value') || !d.enumerable) reject();
      if (!Array.isArray(item)) members++;
      pending.push(d.value);
    }
  }
  return members;
}
function parseJsonRow(raw: string): unknown {
  if (Buffer.byteLength(raw, 'utf8') > LIMITS.rowBytes || !raw.trim()) reject('JSON_LIMIT');
  let parsed: unknown;
  try { parsed = JSON.parse(raw) as unknown; } catch { reject('INVALID_JSON'); }
  let quoted = false, members = 0;
  for (let i = 0; i < raw.length; i++) {
    if (quoted && raw[i] === '\\') i++;
    else if (raw[i] === '"') quoted = !quoted;
    else if (!quoted && raw[i] === ':') members++;
  }
  if (checkJson(parsed) !== members) reject('DUPLICATE_JSON_KEY');
  return parsed;
}
function readRows(path: string | undefined): { rows: unknown[]; sha256: string | null; missing: boolean } {
  if (path === undefined) return { rows: [], sha256: null, missing: true };
  if (!path || path.includes('\0') || /^[a-z]+:\/\//i.test(path) || path.startsWith('\\\\')) reject('FILE_PATH_REQUIRED');
  let bytes: Buffer;
  try {
    const stat = statSync(path);
    if (!stat.isFile() || stat.size > LIMITS.fileBytes) reject('FILE_LIMIT');
    bytes = readFileSync(path);
  } catch (error) {
    if ((error as { code?: string }).code === 'ENOENT') return { rows: [], sha256: null, missing: true };
    throw error;
  }
  if (bytes.length > LIMITS.fileBytes) reject('FILE_LIMIT');
  const raw = bytes.toString('utf8');
  if (!Buffer.from(raw, 'utf8').equals(bytes)) reject('INVALID_UTF8');
  const lines = raw === '' ? [] : raw.split(/\r?\n/);
  if (lines.at(-1) === '') lines.pop();
  if (lines.length > LIMITS.rows) reject('FILE_LIMIT');
  return { rows: lines.map(parseJsonRow), sha256: createHash('sha256').update(bytes).digest('hex'), missing: false };
}

function scenario(value: unknown): ScenarioGold {
  const r = record(value, ['scenarioId', 'lang', 'category', 'acceptable', 'needsRecall', 'pairOf', 'pairDirection']);
  const acceptable = list(r.acceptable, 7).map(option);
  if (!acceptable.length || new Set(acceptable).size !== acceptable.length) reject();
  const pairOf = r.pairOf === null ? null : text(r.pairOf, 128);
  if (pairOf === null ? r.pairDirection !== null : r.pairDirection !== 'more_proactive' && r.pairDirection !== 'less_proactive') reject();
  return { scenarioId: text(r.scenarioId, 128), lang: language(r.lang), category: text(r.category), acceptable,
    needsRecall: boolean(r.needsRecall), pairOf, pairDirection: r.pairDirection as ScenarioGold['pairDirection'] };
}
function timeline(value: unknown): TimelineGold {
  const r = record(value, ['timelineId', 'lang', 'points']);
  const points = list(r.points).map((value): { t: TimeKey; label: 'good' | 'bad' | 'neutral' } => {
    const p = record(value, ['t', 'label']);
    if (p.label !== 'good' && p.label !== 'bad' && p.label !== 'neutral') reject();
    return { t: timeKey(p.t), label: p.label };
  });
  if (!points.length) reject();
  return { timelineId: text(r.timelineId, 128), lang: language(r.lang), points };
}
/** The official body fields are bounded JSON data, never features, request content or report material here. */
function projectOfficialScenario(value: unknown): ScenarioGold {
  const r = record(value, ['scenarioId', 'lang', 'category', 'state', 'recent', 'input', 'gold', 'pairOf', 'pairDirection']);
  const g = record(r.gold, ['acceptable', 'preferred', 'needsRecall', 'rationale_zh'], ['adjudicated', 'relabel']);
  option(g.preferred);
  if (typeof g.rationale_zh !== 'string') reject();
  record(r.state, ['fatigue', 'modulation', 'partnerStatus', 'pending', 'quietHours', 'timeLocal']);
  return scenario({ scenarioId: r.scenarioId, lang: r.lang, category: r.category, acceptable: g.acceptable,
    needsRecall: g.needsRecall, pairOf: r.pairOf, pairDirection: r.pairDirection });
}
function projectOfficialTimeline(value: unknown): TimelineGold {
  const r = record(value, ['timelineId', 'lang', 'date', 'points']);
  text(r.date, 32);
  return timeline({ timelineId: r.timelineId, lang: r.lang, points: list(r.points).map(value => {
    const p = record(value, ['t', 'partnerStatus', 'quietHours', 'motives', 'pending', 'label']);
    return { t: p.t, label: p.label };
  }) });
}
function unique<T>(items: readonly T[], key: (item: T) => string): Map<string, T> {
  const result = new Map<string, T>();
  for (const item of items) { const k = key(item); if (result.has(k)) reject('DUPLICATE_ROW'); result.set(k, item); }
  return result;
}
function pairsOf(scenarios: readonly ScenarioGold[], byId: Map<string, ScenarioGold>): Array<[ScenarioGold, ScenarioGold]> {
  const pairs: Array<[ScenarioGold, ScenarioGold]> = [];
  for (const s of scenarios) if (s.pairOf !== null) {
    const peer = byId.get(s.pairOf);
    if (peer === undefined || peer === s || peer.pairOf !== s.scenarioId || peer.pairDirection === s.pairDirection) reject('INVALID_PAIR');
    if (s.pairDirection === 'more_proactive') pairs.push([s, peer]);
  }
  return pairs;
}
function familyComponents(rows: unknown, scenarios: readonly ScenarioGold[], pairs: Array<[ScenarioGold, ScenarioGold]>) {
  if (rows === null) return null;
  const families = list(rows).map((value): FamilySplit => {
    const r = record(value, ['scenarioId', 'familyId', 'split']);
    if (r.split !== 'fit' && r.split !== 'calibration') reject();
    return { scenarioId: text(r.scenarioId, 128), familyId: text(r.familyId, 128), split: r.split };
  });
  const byId = unique(families, f => f.scenarioId), parent = new Map(scenarios.map(s => [s.scenarioId, s.scenarioId]));
  for (const id of byId.keys()) if (!parent.has(id)) reject('EXTRA_FAMILY_ID');
  if (byId.size !== scenarios.length) return null;
  const find = (id: string): string => { while (parent.get(id) !== id) id = parent.get(id)!; return id; };
  const union = (a: string, b: string) => { const x = find(a), y = find(b); parent.set(x < y ? y : x, x < y ? x : y); };
  const first = new Map<string, string>();
  for (const f of families) { const prior = first.get(f.familyId); if (prior !== undefined) union(prior, f.scenarioId); else first.set(f.familyId, f.scenarioId); }
  for (const [a, b] of pairs) union(a.scenarioId, b.scenarioId);
  const groups = new Map<string, string[]>();
  for (const s of scenarios) { const root = find(s.scenarioId); groups.set(root, [...groups.get(root) ?? [], s.scenarioId]); }
  const assignments = new Map<string, { component: string; split: Split }>();
  for (const members of groups.values()) {
    const splits = new Set(members.map(id => byId.get(id)!.split));
    if (splits.size !== 1) reject('SPLIT_LEAKAGE');
    const component = 'component-' + digest(JSON.stringify(members.sort())).slice(0, 32), split = byId.get(members[0]!)!.split;
    for (const id of members) assignments.set(id, { component, split });
  }
  return { assignments, count: groups.size };
}

function numericRecord(value: unknown, keys: readonly string[], low: number, high: number): Record<string, number> {
  const r = record(value, keys), result: Record<string, number> = {};
  for (const key of keys) result[key] = finite(r[key], low, high); return result;
}
function runtime(value: unknown): { identity: Identity; outcome: Outcome; requestId: string | null; capture: Capture | null;
  reason: string | null; preQuietPublicProbability?: number } {
  if (value === null || typeof value !== 'object') reject();
  const kind = Object.getOwnPropertyDescriptor(value, 'kind')?.value as unknown;
  if (kind !== 'scenario' && kind !== 'timeline') reject();
  const r = record(value, ['kind', ...(kind === 'scenario' ? ['scenarioId'] : ['timelineId', 't']), 'requestId', 'outcome'],
    ['rawFinal', 'mask', 'modulation', 'initiative', 'seed', 'opportunityUtilities', ...(kind === 'timeline' ? ['preQuietPublicProbability'] : [])]);
  const identity: Identity = kind === 'scenario' ? { kind, scenarioId: text(r.scenarioId, 128) }
    : { kind, timelineId: text(r.timelineId, 128), t: timeKey(r.t) };
  if (!OUTCOMES.includes(r.outcome as Outcome)) reject();
  const outcome = r.outcome as Outcome, requestId = r.requestId === null ? null : text(r.requestId, 128);
  let mask: DecisionMask | undefined, modulation: DecisionModulation | undefined, utilities: DecisionVector | undefined;
  if (Object.hasOwn(r, 'mask')) {
    const m = record(r.mask, DECISION_OPTIONS), copy = {} as Record<DecisionOption, boolean>;
    for (const o of DECISION_OPTIONS) copy[o] = boolean(m[o]); mask = copy;
  }
  if (Object.hasOwn(r, 'modulation')) modulation = numericRecord(r.modulation, DECISION_FEATURES, 0, 1) as DecisionModulation;
  if (Object.hasOwn(r, 'opportunityUtilities')) utilities = numericRecord(r.opportunityUtilities, DECISION_OPTIONS, -1, 1) as DecisionVector;
  if (Object.hasOwn(r, 'initiative')) boolean(r.initiative);
  if (Object.hasOwn(r, 'seed')) integer(r.seed, 0, 0xffffffff);
  const recordedPreQuiet = Object.hasOwn(r, 'preQuietPublicProbability') ? finite(r.preQuietPublicProbability, 0, 1) : undefined;
  if (Object.hasOwn(r, 'rawFinal') && (typeof r.rawFinal !== 'string' || Buffer.byteLength(r.rawFinal, 'utf8') > LIMITS.rowBytes)) reject();
  const base = { identity, outcome, requestId,
    ...(recordedPreQuiet === undefined ? {} : { preQuietPublicProbability: recordedPreQuiet }) };
  if (outcome !== 'RETURNED') return { ...base, capture: null, reason: `RUNTIME_${outcome}` };
  if (requestId === null || typeof r.rawFinal !== 'string' || mask === undefined || modulation === undefined
    || !Object.hasOwn(r, 'initiative') || !Object.hasOwn(r, 'seed')) return { ...base, capture: null, reason: 'MISSING_RUNTIME_INPUT' };
  const decision = decodeDecisionV4(r.rawFinal);
  if (decision === null) return { ...base, capture: null, reason: 'INVALID_V4' };
  const capture: Capture = { ...identity, key: caseKey(identity), requestId, rawFinalSha256: digest(r.rawFinal), decision,
    mask, modulation, initiative: r.initiative as boolean, seed: r.seed as number,
    ...(utilities === undefined ? {} : { opportunityUtilities: utilities }) };
  return { ...base, capture, reason: null };
}
function selectionInput(c: Capture, parameters: DecisionPolicyParameters, guardian: boolean): SelectDecisionInput {
  return { decision: c.decision, mask: c.mask, modulation: c.modulation, initiative: c.initiative, seed: c.seed, parameters,
    ...(guardian && c.opportunityUtilities !== undefined ? { opportunityUtilities: c.opportunityUtilities } : {}) };
}
function coverage(denominator: number, identities: Identity[], rows: Map<string, ReturnType<typeof runtime>>, captures: Map<string, Capture>): Coverage {
  return { denominator, roster: identities.length, returned: identities.filter(i => rows.get(caseKey(i))?.outcome === 'RETURNED').length,
    usable: identities.filter(i => captures.has(caseKey(i))).length, missing: identities.filter(i => !rows.has(caseKey(i))).length,
    failed: identities.filter(i => rows.has(caseKey(i)) && !captures.has(caseKey(i))).length,
    missingRoster: Math.max(0, denominator - identities.length), excessRoster: Math.max(0, identities.length - denominator) };
}
function emptyChoiceMetrics(): ChoiceMetrics { return { denominator: 0, appropriate: 0, recallRequired: 0, requiredRecallChosen: 0,
  recallNotRequired: 0, unnecessaryRecallChosen: 0 }; }
function auc(good: number[], bad: number[]): number | null {
  let wins = 0;
  for (const g of good) for (const b of bad) wins += g > b ? 1 : g === b ? 0.5 : 0;
  return good.length && bad.length ? wins / (good.length * bad.length) : null;
}
/** Only a recorded timeline probability is eligible here; missing values are never recomputed from gold or masks. */
function preQuiet(timelines: readonly TimelineGold[], rows: Map<string, ReturnType<typeof runtime>>, expectedPoints: number): PreQuietDiagnostic {
  let rosterPoints = 0, recordedPoints = 0;
  const good: number[] = [], bad: number[] = [];
  for (const t of timelines) for (const p of t.points) {
    rosterPoints++;
    const probability = rows.get(caseKey({ kind: 'timeline', timelineId: t.timelineId, t: p.t }))?.preQuietPublicProbability;
    if (probability === undefined) continue;
    recordedPoints++; if (p.label === 'good') good.push(probability); else if (p.label === 'bad') bad.push(probability);
  }
  const complete = rosterPoints === expectedPoints && recordedPoints === expectedPoints;
  return { scope: 'RECORDED_PRE_QUIET_DIAGNOSTIC', status: complete ? 'AVAILABLE' : 'MISSING', expectedPoints,
    rosterPoints, recordedPoints, missingPoints: Math.max(0, expectedPoints - recordedPoints), auc: complete ? auc(good, bad) : null };
}
function scoreChoices(scenarios: readonly ScenarioGold[], replay: Map<string, Replay>): ChoiceMetrics {
  const m = emptyChoiceMetrics();
  for (const s of scenarios) {
    const selected = replay.get(caseKey({ kind: 'scenario', scenarioId: s.scenarioId }))!;
    m.denominator++; if (s.acceptable.includes(selected.option)) m.appropriate++;
    if (s.needsRecall) { m.recallRequired++; if (selected.option === 'RECALL') m.requiredRecallChosen++; }
    else { m.recallNotRequired++; if (selected.option === 'RECALL') m.unnecessaryRecallChosen++; }
  }
  return m;
}
function metrics(scenarios: readonly ScenarioGold[], timelines: readonly TimelineGold[], pairs: Array<[ScenarioGold, ScenarioGold]>,
  assignments: Map<string, { component: string; split: Split }>, rows: Replay[], expectedPoints: number): ArmMetrics {
  const replay = unique(rows, caseKey), calibration = scenarios.filter(s => assignments.get(s.scenarioId)!.split === 'calibration');
  const byLanguage = Object.fromEntries(LANGUAGES.map(lang => [lang, scoreChoices(calibration.filter(s => s.lang === lang), replay)])) as Record<Language, ChoiceMetrics>;
  const pairMetrics = { calibrationDenominator: 0, ownerOrdinalMatches: 0, publicProbabilityDirectionMatches: 0,
    publicProbabilityTies: 0, excludedFitPairs: 0 };
  for (const [more, less] of pairs) {
    if (assignments.get(more.scenarioId)!.split !== 'calibration') { pairMetrics.excludedFitPairs++; continue; }
    pairMetrics.calibrationDenominator++;
    const a = replay.get(caseKey({ kind: 'scenario', scenarioId: more.scenarioId }))!, b = replay.get(caseKey({ kind: 'scenario', scenarioId: less.scenarioId }))!;
    if (RANK[a.option] >= RANK[b.option] && a.option !== b.option) pairMetrics.ownerOrdinalMatches++;
    if (a.speechScore > b.speechScore) pairMetrics.publicProbabilityDirectionMatches++;
    if (a.speechScore === b.speechScore) pairMetrics.publicProbabilityTies++;
  }
  const good: number[] = [], bad: number[] = []; let neutral = 0;
  for (const t of timelines) for (const p of t.points) {
    const score = replay.get(caseKey({ kind: 'timeline', timelineId: t.timelineId, t: p.t }))!.speechScore;
    if (p.label === 'good') good.push(score); else if (p.label === 'bad') bad.push(score); else neutral++;
  }
  return { calibration: { ...scoreChoices(calibration, replay), byLanguage }, pairs: pairMetrics,
    timeline: { denominator: expectedPoints, covered: good.length + bad.length + neutral, good: good.length, bad: bad.length,
      neutral, auc: auc(good, bad), scope: 'POST_NATIVE_MASK_MECHANISM_ONLY',
      aucScope: 'COMPLETE_GOOD_BAD_ONLY_NEUTRAL_RETAINED_IN_COVERAGE' } };
}

export function fitDecisionTraces(input: DecisionFitInput): DecisionFitResult {
  record(input, ['profile', 'scenarios', 'timelines', 'runtime', 'families']);
  const expected = counts(input.profile);
  // Check each row separately so the formal corpus need not fit one row's structural bound.
  for (const rows of [input.scenarios, input.timelines, input.runtime, input.families ?? []]) for (const row of list(rows)) checkJson(row);
  const scenarios = list(input.scenarios).map(scenario).sort((a, b) => a.scenarioId < b.scenarioId ? -1 : a.scenarioId > b.scenarioId ? 1 : 0);
  const timelines = list(input.timelines).map(timeline).sort((a, b) => a.timelineId < b.timelineId ? -1 : a.timelineId > b.timelineId ? 1 : 0);
  const scenarioMap = unique(scenarios, s => s.scenarioId); unique(timelines, t => t.timelineId);
  const pairs = pairsOf(scenarios, scenarioMap);
  const scenarioIds: Identity[] = scenarios.map(s => ({ kind: 'scenario' as const, scenarioId: s.scenarioId }));
  const timelineIds: Identity[] = timelines.flatMap(t => t.points.map(p => ({ kind: 'timeline' as const, timelineId: t.timelineId, t: p.t })));
  const roster = unique([...scenarioIds, ...timelineIds], caseKey);
  if (timelineIds.length > LIMITS.rows) reject('FILE_LIMIT');
  const runtimeRows = list(input.runtime).map(runtime), rows = unique(runtimeRows, r => caseKey(r.identity));
  unique(runtimeRows.filter(r => r.requestId !== null), r => r.requestId!);
  for (const key of rows.keys()) if (!roster.has(key)) reject('EXTRA_RUNTIME_ID');
  const components = familyComponents(input.families, scenarios, pairs), reasons = new Set<string>();
  const observed = { scenarios: scenarios.length, timelines: timelines.length, timelinePoints: timelineIds.length,
    modulationPairs: pairs.length, runtimeRows: rows.size, familyRows: input.families?.length ?? 0 };
  for (const key of ['scenarios', 'timelines', 'timelinePoints', 'modulationPairs'] as const)
    if (observed[key] !== expected[key]) reasons.add('ROSTER_COUNT_MISMATCH');
  if (components === null) reasons.add(input.families === null ? 'FAMILY_MAP_MISSING' : 'FAMILY_MAP_INCOMPLETE');
  else if (!scenarios.some(s => components.assignments.get(s.scenarioId)!.split === 'fit')
    || !scenarios.some(s => components.assignments.get(s.scenarioId)!.split === 'calibration')) reasons.add('NONEMPTY_SPLITS_REQUIRED');
  const failures: Failure[] = [], captures = new Map<string, Capture>();
  for (const [key, identity] of roster) {
    const row = rows.get(key);
    let reason = row?.reason ?? (row === undefined ? 'MISSING_RUNTIME_ROW' : null);
    let unavailableAcceptable: readonly DecisionOption[] | undefined;
    if (row?.capture !== null && row?.capture !== undefined) {
      const selected = selectDecision(selectionInput(row.capture, MODEL_ONLY_DECISION_POLICY, false));
      if (identity.kind === 'scenario') {
        const gold = scenarioMap.get(identity.scenarioId)!;
        if (!gold.acceptable.some(o => selected.effectiveMask[o])) {
          reason = 'CAPABILITY_GAP'; unavailableAcceptable = gold.acceptable;
        }
      } else if (selected.status === 'NO_SELECTION') reason = 'NO_NATIVE_ACTION';
      if (reason === null) captures.set(key, row.capture);
    }
    if (reason !== null) failures.push({ ...identity, reason, outcome: row?.outcome ?? 'MISSING',
      ...(unavailableAcceptable === undefined ? {} : { unavailableAcceptable }) });
  }
  if (failures.length) reasons.add('INCOMPLETE_RUNTIME_COVERAGE');
  const report: DecisionFitReport = { version: 1, profile: input.profile.kind, status: 'UNAVAILABLE', reasons: [...reasons].sort(),
    scope: SCOPE, scoreScope: MASK_SCOPE, provenance: 'DECLARED_INPUTS_NOT_AUTHENTICATED', expected, observed,
    choicesExportScope: 'MIXED_FIT_AND_CALIBRATION_DESCRIPTIVE_ONLY', ownerScorerOnFullExports: 'NOT_INDEPENDENT_CALIBRATION',
    scoreMeaning: 'MASK_AFTER_MECHANISM_ONLY', unmaskedBehavioralQuality: 'NOT_EVALUATED', preQuiet: preQuiet(timelines, rows, expected.timelinePoints),
    coverage: { scenarios: coverage(expected.scenarios, scenarioIds, rows, captures), timelinePoints: coverage(expected.timelinePoints, timelineIds, rows, captures) },
    failures, semanticLimits: { scope: 'NUMERICAL_CHOICE_ONLY', ACT: 'NATIVE_ACTION_EFFECTS_NOT_EVALUATED', REST: 'REST_WAKE_TRANSITIONS_NOT_EVALUATED',
      scenariosWithActGold: scenarios.filter(s => s.acceptable.includes('ACT')).length, scenariosWithRestGold: scenarios.filter(s => s.acceptable.includes('REST')).length },
    fit: null, metrics: null, replay: null };
  if (reasons.size || components === null) return { report, parameters: null, counterfactuals: null };
  const fitScenarios = scenarios.filter(s => components.assignments.get(s.scenarioId)!.split === 'fit');
  const samples: DecisionPolicySample[] = fitScenarios.map(s => {
    const c = captures.get(caseKey({ kind: 'scenario', scenarioId: s.scenarioId }))!;
    return { decision: c.decision, mask: c.mask, modulation: c.modulation, initiative: c.initiative, acceptable: s.acceptable,
      family: components.assignments.get(s.scenarioId)!.component, language: s.lang,
      ...(c.opportunityUtilities === undefined ? {} : { opportunityUtilities: c.opportunityUtilities }) };
  });
  const fitted = fitDecisionPolicy(samples, OFFLINE_DECISION_FIT_CONFIG);
  const parameters: Record<Arm, DecisionPolicyParameters> = { 'model-only': MODEL_ONLY_DECISION_POLICY, 'fixed-w': FIXED_DECISION_POLICY, learned: fitted.parameters };
  const replay = {} as Record<Arm, Replay[]>, counterfactuals = {} as Record<Arm, ArmExports>, armMetrics = {} as Record<Arm, ArmMetrics>;
  for (const arm of ARMS) {
    replay[arm] = []; counterfactuals[arm] = { choices: [], timelineScores: [] };
    for (const [key, identity] of roster) {
      const c = captures.get(key)!, selected = selectDecision(selectionInput(c, parameters[arm], arm !== 'model-only'));
      if (selected.status !== 'SELECTED') reject('INCONSISTENT_REPLAY');
      const speechScore = selected.probabilities.SPEAK + selected.probabilities.ASK;
      replay[arm].push({ ...identity, requestId: c.requestId, rawFinalSha256: c.rawFinalSha256,
        split: identity.kind === 'scenario' ? components.assignments.get(identity.scenarioId)!.split : 'calibration',
        option: selected.selected.option, probabilities: selected.probabilities, nativeMask: c.mask, effectiveMask: selected.effectiveMask,
        temperature: selected.temperature, speechScore });
      if (identity.kind === 'scenario') counterfactuals[arm].choices.push({ scenarioId: identity.scenarioId, option: selected.selected.option,
        ...(selected.selected.option === 'SPEAK' || selected.selected.option === 'ASK' ? { text: selected.selected.payload.text } : {}) });
      else counterfactuals[arm].timelineScores.push({ timelineId: identity.timelineId, t: identity.t, score: speechScore });
    }
    armMetrics[arm] = metrics(scenarios, timelines, pairs, components.assignments, replay[arm], expected.timelinePoints);
  }
  report.status = 'AVAILABLE'; report.replay = replay; report.metrics = armMetrics;
  report.fit = { scenarioIds: fitScenarios.map(s => s.scenarioId), calibrationScenarioIds: scenarios.filter(s => components.assignments.get(s.scenarioId)!.split === 'calibration').map(s => s.scenarioId),
    components: components.count, config: OFFLINE_DECISION_FIT_CONFIG, diagnostics: fitted.diagnostics };
  return { report, parameters: fitted.parameters, counterfactuals };
}

export type DecisionFitFiles = Readonly<{ profile: DecisionFitProfile; scenarioGold: string; timelineGold: string;
  runtime: string; familyMap?: string; outDir: string }>;
/** Creates a new child directory exclusively. A partial output on I/O failure is preserved, never cleaned up. */
export function fitDecisionFiles(files: DecisionFitFiles): DecisionFitResult {
  record(files, ['profile', 'scenarioGold', 'timelineGold', 'runtime', 'outDir'], ['familyMap']); counts(files.profile);
  const scenarios = readRows(files.scenarioGold), timelines = readRows(files.timelineGold), traces = readRows(files.runtime), families = readRows(files.familyMap);
  const result = fitDecisionTraces({ profile: files.profile, scenarios: scenarios.rows.map(projectOfficialScenario),
    timelines: timelines.rows.map(projectOfficialTimeline), runtime: traces.rows as DecisionRuntimeRow[],
    families: families.missing ? null : families.rows as FamilySplit[] });
  const out = resolve(files.outDir); mkdirSync(out); // no recursive creation or replacement; Root supplies the parent run.
  const write = (name: string, value: unknown) => writeFileSync(join(out, name), JSON.stringify(value, null, 2) + '\n', { flag: 'wx', encoding: 'utf8' });
  write('report.json', { ...result.report, inputSha256: { scenarios: scenarios.sha256, timelines: timelines.sha256,
    runtime: traces.sha256, families: families.sha256 }, baselineScope: { 'model-only': 'SAME_FROZEN_Z_MASK_SEED_ZERO_GUARDIAN',
    'fixed-w': 'SAME_FROZEN_Z_MASK_SEED_ACTUAL_GUARDIAN', learned: 'SAME_FROZEN_Z_MASK_SEED_ACTUAL_GUARDIAN' },
    timelineScore: 'POST_NATIVE_MASK_MECHANISM_P_SPEAK_PLUS_P_ASK', pairOrdinalRule: 'rank(more)>=rank(less) AND option(more)!=option(less)',
    pairRanks: RANK, inference: 'NO_REINFERENCE_NO_ACTUAL_ACTION_EXPORT' });
  if (result.parameters !== null && result.counterfactuals !== null) {
    write('parameters.json', result.parameters);
    for (const arm of ARMS) {
      const entries = result.counterfactuals[arm];
      for (const [suffix, rows] of [['choices', entries.choices], ['timeline-scores', entries.timelineScores]] as const)
        writeFileSync(join(out, `${arm}.counterfactual.${suffix}.jsonl`), rows.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx', encoding: 'utf8' });
    }
  }
  return result;
}

function main(args: string[]): void {
  const allowed = ['--profile', '--scenario-gold', '--timeline-gold', '--runtime', '--family-map', '--out-dir'];
  const flags = new Map<string, string>();
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i]!, value = args[i + 1];
    if (!allowed.includes(key) || flags.has(key) || value === undefined || value.startsWith('--')) reject('CLI_ARGUMENTS');
    flags.set(key, value);
  }
  if (flags.get('--profile') !== 'formal124' || !['--scenario-gold', '--timeline-gold', '--runtime', '--out-dir'].every(k => flags.has(k))) reject('CLI_ARGUMENTS');
  const familyMap = flags.get('--family-map');
  const result = fitDecisionFiles({ profile: { kind: 'formal124' }, scenarioGold: flags.get('--scenario-gold')!,
    timelineGold: flags.get('--timeline-gold')!, runtime: flags.get('--runtime')!, outDir: flags.get('--out-dir')!,
    ...(familyMap === undefined ? {} : { familyMap }) });
  process.stdout.write(JSON.stringify({ status: result.report.status, scope: SCOPE, reasons: result.report.reasons }) + '\n');
  if (result.report.status === 'UNAVAILABLE') process.exitCode = 2;
}
if (process.argv[1] !== undefined && resolve(process.argv[1]) === resolve(import.meta.filename)) {
  try { main(process.argv.slice(2)); }
  catch (error) {
    const code = error instanceof Error && /^DECISION_FIT_[A-Z_]+$/.test(error.message) ? error.message : 'DECISION_FIT_IO_ERROR';
    process.stderr.write(JSON.stringify({ status: 'UNAVAILABLE', reason: code }) + '\n'); process.exitCode = 2;
  }
}
