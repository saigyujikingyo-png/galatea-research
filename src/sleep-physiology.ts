import { createHash } from 'node:crypto';
/** Two-process engineered sleep drive. These parameters model this program's
 * activity/recovery, not measured human physiology or machine health. No timer,
 * power transition, model call or training permission is owned here. */
export type SleepPhase = 'AWAKE' | 'LIGHT' | 'DEEP' | 'DREAM';
export type SleepPhysiologyConfig = Readonly<{
  wakeTauMs: number; sleepTauMs: number; circadianPeriodMs: number; circadianAmplitude: number;
  sleepThreshold: number; wakeThreshold: number; minimumSleepMs: number; maximumSleepMs: number;
  v2?: SleepPhysiologyV2Config;
}>;
export type SleepPhysiologyView = Readonly<{
  semantics: 'ENGINEERED_TWO_PROCESS_SLEEP_DRIVE'; atMs: number; phase: SleepPhase;
  pressure: number; circadianPhase: number; circadianDrive: number; drive: number;
  sleepElapsedMs: number; recommendation: 'CONSIDER_SLEEP' | 'CONSIDER_WAKE' | 'NONE';
  v2?: SleepPhysiologyV2View;
}>;
/** Numerical continuity only; never a pending night, grant, receipt or restored phase. */
export type SleepPhysiologyContinuity = Readonly<{ pressure: number; circadianPhase: number;
  v2?: SleepPhysiologyV2Continuity }>;
const finite = (n: number, lo: number, hi: number) => {
  if (!Number.isFinite(n) || n < lo || n > hi) throw new Error('SLEEP_PHYSIOLOGY_INPUT'); return n;
};
const phaseValue = (p: SleepPhase) => {
  if (!['AWAKE', 'LIGHT', 'DEEP', 'DREAM'].includes(p)) throw new Error('SLEEP_PHYSIOLOGY_PHASE'); return p;
};
/** Capture one existing owner's numerical readout for a decision; it is not a sleep command. */
export function captureSleepPhysiologyView(v: SleepPhysiologyView): SleepPhysiologyView {
  if (v.semantics !== 'ENGINEERED_TWO_PROCESS_SLEEP_DRIVE'
    || !['CONSIDER_SLEEP', 'CONSIDER_WAKE', 'NONE'].includes(v.recommendation))
    throw new Error('SLEEP_PHYSIOLOGY_INPUT');
  return Object.freeze({ semantics: v.semantics, atMs: finite(v.atMs, 0, Number.MAX_SAFE_INTEGER),
    phase: phaseValue(v.phase), pressure: finite(v.pressure, 0, 1),
    circadianPhase: finite(v.circadianPhase, 0, 1), circadianDrive: finite(v.circadianDrive, -1, 1),
    drive: finite(v.drive, 0, 1), sleepElapsedMs: finite(v.sleepElapsedMs, 0, Number.MAX_SAFE_INTEGER),
    recommendation: v.recommendation, ...(v.v2 === undefined ? {} : { v2: captureV2View(v.v2, v.atMs) }) });
}
/** Only these present-tense scalars may accompany tentative hearing. The dated remainder
 * stays in the original final action context. Input is the owner's captured physiology. */
export function splitWakingSleepState(view: SleepPhysiologyView, now: number) {
  if (view.phase !== 'AWAKE' || (view.v2 !== undefined && view.v2.state !== 'AWAKE')
    || view.atMs > now || now - view.atMs >= 8000) return null;
  const { semantics, phase, recommendation, pressure, ...detail } = view;
  return Object.freeze({ message: Object.freeze({ role: 'user' as const,
    content: JSON.stringify({ sleep: { semantics, phase, recommendation, pressure } }) }), detail: Object.freeze(detail) });
}
export function captureSleepPhysiologyConfig(c: SleepPhysiologyConfig): SleepPhysiologyConfig {
  const config = Object.freeze({ wakeTauMs: finite(c.wakeTauMs, 1, 365 * 86400000),
    sleepTauMs: finite(c.sleepTauMs, 1, 365 * 86400000), circadianPeriodMs: finite(c.circadianPeriodMs, 1, 365 * 86400000),
    circadianAmplitude: finite(c.circadianAmplitude, 0, 1), sleepThreshold: finite(c.sleepThreshold, 0, 1),
    wakeThreshold: finite(c.wakeThreshold, 0, 1), minimumSleepMs: finite(c.minimumSleepMs, 0, 7 * 86400000),
    maximumSleepMs: finite(c.maximumSleepMs, 1, 7 * 86400000),
    ...(c.v2 === undefined ? {} : { v2: captureV2Config(c.v2) }) });
  if (config.wakeThreshold >= config.sleepThreshold || config.minimumSleepMs >= config.maximumSleepMs)
    throw new Error('SLEEP_PHYSIOLOGY_THRESHOLDS');
  return config;
}
export function createSleepPhysiology(config: SleepPhysiologyConfig,
  initial: SleepPhysiologyContinuity & Readonly<{ atMs: number }>, identity?: SleepPhysiologyIdentity): SleepPhysiology {
  const c = captureSleepPhysiologyConfig(config);
  if (c.v2 !== undefined) return createV2(c, initial, identity);
  let atMs = finite(initial.atMs, 0, Number.MAX_SAFE_INTEGER);
  let pressure = finite(initial.pressure, 0, 1), position = finite(initial.circadianPhase, 0, 1);
  let phase: SleepPhase = 'AWAKE', sleepStart: number | null = null;
  function view(): SleepPhysiologyView {
    const circadianDrive = c.circadianAmplitude * Math.cos(2 * Math.PI * position);
    const drive = Math.max(0, Math.min(1, pressure + circadianDrive));
    const sleepElapsedMs = sleepStart === null ? 0 : atMs - sleepStart;
    const recommendation = phase === 'AWAKE' ? (drive >= c.sleepThreshold ? 'CONSIDER_SLEEP' : 'NONE')
      : sleepElapsedMs >= c.maximumSleepMs || (sleepElapsedMs >= c.minimumSleepMs && drive <= c.wakeThreshold)
        ? 'CONSIDER_WAKE' : 'NONE';
    return Object.freeze({ semantics: 'ENGINEERED_TWO_PROCESS_SLEEP_DRIVE', atMs, phase, pressure,
      circadianPhase: position, circadianDrive, drive, sleepElapsedMs, recommendation });
  }
  function advanceTo(nextMs: number): SleepPhysiologyView {
    finite(nextMs, atMs, Number.MAX_SAFE_INTEGER);
    const elapsed = nextMs - atMs;
    // Exact exponential evolution makes unchanged-mode query splitting invariant.
    pressure = phase === 'AWAKE' ? 1 - (1 - pressure) * Math.exp(-elapsed / c.wakeTauMs)
      : pressure * Math.exp(-elapsed / c.sleepTauMs);
    position = ((position + (elapsed % c.circadianPeriodMs) / c.circadianPeriodMs) % 1 + 1) % 1;
    atMs = nextMs; return view();
  }
  return Object.freeze({
    advanceTo,
    setPhase(next: SleepPhase, nextMs: number): SleepPhysiologyView {
      phaseValue(next); advanceTo(nextMs);
      if (phase === 'AWAKE' && next !== 'AWAKE') sleepStart = atMs;
      if (next === 'AWAKE') sleepStart = null;
      phase = next; return view();
    },
    snapshot: view,
    continuity: (): SleepPhysiologyContinuity => Object.freeze({ pressure, circadianPhase: position }),
  });
}
export type SleepPhysiology = Readonly<{
  advanceTo(nextMs: number, input?: SleepPhysiologyInterval): SleepPhysiologyView;
  setPhase(next: SleepPhase, nextMs: number): SleepPhysiologyView;
  snapshot(): SleepPhysiologyView;
  continuity(): SleepPhysiologyContinuity;
  setSleepState?(state: PhysiologicalSleepState, nextMs: number): SleepPhysiologyView;
  setRestorationEligible?(eligible: boolean, nextMs: number): SleepPhysiologyView;
}>;

export type PhysiologicalSleepState = 'AWAKE' | 'ENTERING' | 'ASLEEP' | 'WAKING';
export type PhysiologicalPhase = 'AWAKE' | 'LIGHT' | 'DEEP' | 'REPLAY';
export type SleepPhysiologyIdentity = Readonly<{ ownerEpoch: string; clockDomain: string }>;
export const SLEEP_FATIGUE_COST_PROFILE = 'fatigue-integral-v1' as const;
/** One measured cumulative window, in seconds of the original residual F.
 * A new epoch starts a new window; these values never reconstruct offline time. */
export type SleepFatigueIntegral = Readonly<SleepPhysiologyIdentity & {
  profile: typeof SLEEP_FATIGUE_COST_PROFILE; configDigest: string;
  fromMs: number; throughMs: number; integralSeconds: number | null;
}>;
export type SleepPhysiologyV2Config = Readonly<{
  profile: 'PHYSIOLOGY_V2'; fatigueWorkTauMs: number; fatigueIdleTauMs: number; fatigueSleepTauMs: number;
  fatigueCostProfile?: typeof SLEEP_FATIGUE_COST_PROFILE;
  criticalPressure: number; criticalDwellMs: number; reentryDelayMs: number;
  stages: Readonly<{ lightMs: number; deepMs: number; replayMs: number }>;
  recovery: Readonly<{ light: number; deep: number; replay: number }>;
}>;
/** The producer must cover this entire interval. A current busy bit is not interval coverage. */
export type SleepPhysiologyInterval = Readonly<{ fromMs: number; toMs: number; activityDuty: number | null;
  light: Readonly<{ lux: number; observedAtMs: number; maxAgeMs: number;
    source: 'MEASURED' | 'DECLARED_SYNTHETIC' }> | null }>;
export type SleepEpisodeSummary = Readonly<{ clockDomain: string; enteredAtMs: number; wokeAtMs: number;
  durationMs: number; restorationMs: number; quality: number | null }>;
/** A new owner restores numerical history, never an old phase, operation or authority.
 * Historical awakePressureCostSeconds is awake-equivalent pressure integrated over
 * every nonrestorative interval, including sleep holds; it is not awake duration. */
export type SleepPhysiologyV2Continuity = Readonly<{ fatigue: number | null; awakeElapsedMs: number | null;
  awakePressureCostSeconds: number; lastSleep: SleepEpisodeSummary | null; fatigueIntegral?: SleepFatigueIntegral }>;
export const SLEEP_P16_FIELDS = Object.freeze(['sleepPressure', 'activityFatigue', 'circadianSin', 'circadianCos',
  'activityDuty', 'lastSleepQuality', 'awakeElapsedSeconds', 'sleepElapsedSeconds', 'phaseProgress',
  'restorationEligibleSeconds', 'ambientLightLux', 'lastSleepDurationSeconds',
  'phaseAwake', 'phaseLight', 'phaseDeep', 'phaseReplay'] as const);
export type SleepP16Sample = Readonly<SleepPhysiologyIdentity & { sourceVersion: 'core-physiology/1';
  configDigest: string; sampleSeq: number; atMs: number; values: readonly number[]; known: readonly boolean[] }>;
export type SleepPhysiologyV2View = Readonly<{ profile: 'PHYSIOLOGY_V2'; state: PhysiologicalSleepState;
  phase: PhysiologicalPhase; phaseElapsedMs: number; phaseDurationMs: number; cycleIndex: number;
  restorationEligible: boolean; awakePressureCostSeconds: number; criticalSinceMs: number | null;
  fatigueIntegral?: SleepFatigueIntegral;
  mustSleep: boolean; lightSource: 'MEASURED' | 'DECLARED_SYNTHETIC' | null;
  lastSleep: SleepEpisodeSummary | null; p16: SleepP16Sample }>;
const maxTime = Number.MAX_SAFE_INTEGER;
const label = (s: string) => { if (typeof s !== 'string' || !s || s.length > 256) throw new Error('SLEEP_PHYSIOLOGY_ID'); return s; };
function captureV2Config(c: SleepPhysiologyV2Config): SleepPhysiologyV2Config {
  if (c.profile !== 'PHYSIOLOGY_V2' || (c.fatigueCostProfile !== undefined
    && c.fatigueCostProfile !== SLEEP_FATIGUE_COST_PROFILE)) throw new Error('SLEEP_PHYSIOLOGY_PROFILE');
  return Object.freeze({ profile: c.profile, fatigueWorkTauMs: finite(c.fatigueWorkTauMs, 1, 365 * 86400000),
    fatigueIdleTauMs: finite(c.fatigueIdleTauMs, 1, 365 * 86400000), fatigueSleepTauMs: finite(c.fatigueSleepTauMs, 1, 365 * 86400000),
    criticalPressure: finite(c.criticalPressure, 0, 1), criticalDwellMs: finite(c.criticalDwellMs, 0, 86400000),
    reentryDelayMs: finite(c.reentryDelayMs, 0, 86400000),
    stages: Object.freeze({ lightMs: finite(c.stages.lightMs, 1, 86400000), deepMs: finite(c.stages.deepMs, 1, 86400000),
      replayMs: finite(c.stages.replayMs, 1, 86400000) }),
    recovery: Object.freeze({ light: finite(c.recovery.light, 0, 100), deep: finite(c.recovery.deep, 0, 100),
      replay: finite(c.recovery.replay, 0, 100) }),
    ...(c.fatigueCostProfile === undefined ? {} : { fatigueCostProfile: c.fatigueCostProfile }) });
}
function captureSummary(s: SleepEpisodeSummary | null): SleepEpisodeSummary | null {
  if (s === null) return null;
  const enteredAtMs = finite(s.enteredAtMs, 0, maxTime), wokeAtMs = finite(s.wokeAtMs, enteredAtMs, maxTime);
  const durationMs = finite(s.durationMs, 0, maxTime), restorationMs = finite(s.restorationMs, 0, durationMs);
  if (durationMs !== wokeAtMs - enteredAtMs || (s.quality !== null && (durationMs === 0 || s.quality !== restorationMs / durationMs)))
    throw new Error('SLEEP_PHYSIOLOGY_HISTORY');
  return Object.freeze({ clockDomain: label(s.clockDomain), enteredAtMs, wokeAtMs, durationMs, restorationMs,
    quality: s.quality === null ? null : finite(s.quality, 0, 1) });
}
function captureFatigueIntegral(v: SleepFatigueIntegral): SleepFatigueIntegral {
  if (v.profile !== SLEEP_FATIGUE_COST_PROFILE || !/^[a-f0-9]{64}$/.test(v.configDigest))
    throw new Error('SLEEP_FATIGUE_INTEGRAL');
  const fromMs = finite(v.fromMs, 0, maxTime), throughMs = finite(v.throughMs, fromMs, maxTime);
  return Object.freeze({ profile: v.profile, ownerEpoch: label(v.ownerEpoch), clockDomain: label(v.clockDomain),
    configDigest: v.configDigest, fromMs, throughMs,
    integralSeconds: v.integralSeconds === null ? null : finite(v.integralSeconds, 0, maxTime) });
}
/** Subtract only two measurements from the same owner/window. Unknown stays null. */
export function readSleepFatigueIntegralMs(before: SleepPhysiologyView, after: SleepPhysiologyView): number | null {
  const a = captureSleepPhysiologyView(before).v2?.fatigueIntegral;
  const b = captureSleepPhysiologyView(after).v2?.fatigueIntegral;
  if (a === undefined || b === undefined || a.ownerEpoch !== b.ownerEpoch || a.clockDomain !== b.clockDomain
    || a.configDigest !== b.configDigest || a.fromMs !== b.fromMs || b.throughMs < a.throughMs)
    throw new Error('SLEEP_FATIGUE_INTEGRAL_WINDOW');
  if (a.integralSeconds === null || b.integralSeconds === null) return null;
  return finite((b.integralSeconds - a.integralSeconds) * 1000, 0, maxTime);
}
function captureV2View(v: SleepPhysiologyV2View, atMs: number): SleepPhysiologyV2View {
  if (v.profile !== 'PHYSIOLOGY_V2' || !['AWAKE', 'ENTERING', 'ASLEEP', 'WAKING'].includes(v.state)
    || !['AWAKE', 'LIGHT', 'DEEP', 'REPLAY'].includes(v.phase) || typeof v.restorationEligible !== 'boolean'
    || typeof v.mustSleep !== 'boolean' || ![null, 'MEASURED', 'DECLARED_SYNTHETIC'].includes(v.lightSource))
    throw new Error('SLEEP_PHYSIOLOGY_VIEW');
  const p = v.p16;
  if (p.sourceVersion !== 'core-physiology/1' || p.atMs !== atMs || !/^[a-f0-9]{64}$/.test(p.configDigest)
    || !Number.isSafeInteger(p.sampleSeq) || p.sampleSeq < 0 || p.values.length !== 16 || p.known.length !== 16
    || p.known.some(x => typeof x !== 'boolean') || p.values.some((x, i) => !Number.isFinite(x) || (!p.known[i] && x !== 0)))
    throw new Error('SLEEP_PHYSIOLOGY_P16');
  const fatigueIntegral = v.fatigueIntegral === undefined ? undefined : captureFatigueIntegral(v.fatigueIntegral);
  if (fatigueIntegral !== undefined && (fatigueIntegral.throughMs !== atMs
    || fatigueIntegral.ownerEpoch !== p.ownerEpoch || fatigueIntegral.clockDomain !== p.clockDomain
    || fatigueIntegral.configDigest !== p.configDigest
    || (!p.known[1] && fatigueIntegral.integralSeconds !== null))) throw new Error('SLEEP_FATIGUE_INTEGRAL_WINDOW');
  return Object.freeze({ profile: v.profile, state: v.state, phase: v.phase,
    phaseElapsedMs: finite(v.phaseElapsedMs, 0, maxTime), phaseDurationMs: finite(v.phaseDurationMs, 0, maxTime),
    cycleIndex: finite(v.cycleIndex, 0, maxTime), restorationEligible: v.restorationEligible,
    awakePressureCostSeconds: finite(v.awakePressureCostSeconds, 0, maxTime),
    criticalSinceMs: v.criticalSinceMs === null ? null : finite(v.criticalSinceMs, 0, atMs),
    ...(fatigueIntegral === undefined ? {} : { fatigueIntegral }), mustSleep: v.mustSleep,
    lightSource: v.lightSource, lastSleep: captureSummary(v.lastSleep), p16: Object.freeze({
      sourceVersion: p.sourceVersion, configDigest: p.configDigest, ownerEpoch: label(p.ownerEpoch), clockDomain: label(p.clockDomain),
      sampleSeq: p.sampleSeq, atMs, values: Object.freeze([...p.values]), known: Object.freeze([...p.known]) }) });
}
function createV2(c: SleepPhysiologyConfig, initial: SleepPhysiologyContinuity & { atMs: number }, identity?: SleepPhysiologyIdentity): SleepPhysiology {
  const v = c.v2!, ownerEpoch = label(identity?.ownerEpoch ?? ''), clockDomain = label(identity?.clockDomain ?? '');
  if (v.criticalPressure < c.sleepThreshold) throw new Error('SLEEP_PHYSIOLOGY_CRITICAL_THRESHOLD');
  const configDigest = createHash('sha256').update(JSON.stringify(c)).digest('hex');
  let atMs = finite(initial.atMs, 0, maxTime), pressure = finite(initial.pressure, 0, 1), position = finite(initial.circadianPhase, 0, 1);
  let fatigue = initial.v2?.fatigue == null ? null : finite(initial.v2.fatigue, 0, 1);
  let awakeElapsed = initial.v2?.awakeElapsedMs == null ? null : finite(initial.v2.awakeElapsedMs, 0, maxTime);
  let awakeCost = finite(initial.v2?.awakePressureCostSeconds ?? 0, 0, maxTime), lastSleep = captureSummary(initial.v2?.lastSleep ?? null);
  const measureFatigue = v.fatigueCostProfile === SLEEP_FATIGUE_COST_PROFILE;
  let fatigueFromMs = atMs, fatigueCostSeconds: number | null = fatigue === null ? null : 0;
  if (measureFatigue && initial.v2?.fatigueIntegral !== undefined) {
    const previous = captureFatigueIntegral(initial.v2.fatigueIntegral);
    if (previous.ownerEpoch === ownerEpoch) {
      if (previous.clockDomain !== clockDomain || previous.configDigest !== configDigest || previous.throughMs !== atMs)
        throw new Error('SLEEP_FATIGUE_INTEGRAL_CONTINUITY');
      fatigueFromMs = previous.fromMs; fatigueCostSeconds = fatigue === null ? null : previous.integralSeconds;
    }
    // Different epoch: retain numerical F but start a new explicit measurement at atMs.
  }
  const fatigueMeasurement = (): SleepFatigueIntegral => Object.freeze({ profile: SLEEP_FATIGUE_COST_PROFILE,
    ownerEpoch, clockDomain, configDigest, fromMs: fatigueFromMs, throughMs: atMs, integralSeconds: fatigueCostSeconds });
  let state: PhysiologicalSleepState = 'AWAKE', phase: PhysiologicalPhase = 'AWAKE', phaseElapsed = 0, cycleIndex = 0;
  let episodeStart: number | null = null, restorationMs = 0, eligible = false, qualityKnown = true, sampleSeq = 0, activity: number | null = null;
  let light: SleepPhysiologyInterval['light'] = null, criticalSince: number | null = pressure >= v.criticalPressure ? atMs : null;
  let reentryAt = atMs;
  const duration = () => phase === 'LIGHT' ? v.stages.lightMs : phase === 'DEEP' ? v.stages.deepMs : phase === 'REPLAY' ? v.stages.replayMs : 0;
  const nextPhase = () => { phase = phase === 'LIGHT' ? 'DEEP' : phase === 'DEEP' ? 'REPLAY' : 'LIGHT'; if (phase === 'LIGHT') cycleIndex++; phaseElapsed = 0; };
  function view(): SleepPhysiologyView {
    const circadianDrive = c.circadianAmplitude * Math.cos(2 * Math.PI * position), drive = Math.max(0, Math.min(1, pressure + circadianDrive));
    const sleepElapsedMs = episodeStart === null ? 0 : atMs - episodeStart;
    const recommendation = state === 'AWAKE' ? (drive >= c.sleepThreshold ? 'CONSIDER_SLEEP' : 'NONE')
      : sleepElapsedMs >= c.maximumSleepMs || (sleepElapsedMs >= c.minimumSleepMs && drive <= c.wakeThreshold) ? 'CONSIDER_WAKE' : 'NONE';
    const freshLight = light !== null && atMs >= light.observedAtMs && atMs - light.observedAtMs <= light.maxAgeMs ? light : null;
    const values = [pressure, fatigue ?? 0, Math.sin(2 * Math.PI * position), Math.cos(2 * Math.PI * position), activity ?? 0,
      lastSleep?.quality ?? 0, state === 'AWAKE' || state === 'ENTERING' ? (awakeElapsed ?? 0) / 1000 : 0,
      sleepElapsedMs / 1000, phase === 'AWAKE' ? 0 : phaseElapsed / duration(), restorationMs / 1000,
      freshLight?.lux ?? 0, (lastSleep?.durationMs ?? 0) / 1000,
      ...(['AWAKE', 'LIGHT', 'DEEP', 'REPLAY'] as const).map(p => Number(phase === p))];
    const known = [true, fatigue !== null, true, true, activity !== null, lastSleep?.quality != null,
      !(state === 'AWAKE' || state === 'ENTERING') || awakeElapsed !== null, true, true, true, freshLight !== null, lastSleep !== null,
      true, true, true, true];
    return Object.freeze({ semantics: 'ENGINEERED_TWO_PROCESS_SLEEP_DRIVE', atMs, phase: phase === 'REPLAY' ? 'DREAM' : phase,
      pressure, circadianPhase: position, circadianDrive, drive, sleepElapsedMs, recommendation,
      v2: Object.freeze({ profile: 'PHYSIOLOGY_V2', state, phase, phaseElapsedMs: phaseElapsed, phaseDurationMs: duration(), cycleIndex,
        restorationEligible: eligible, awakePressureCostSeconds: awakeCost, criticalSinceMs: criticalSince,
        ...(measureFatigue ? { fatigueIntegral: fatigueMeasurement() } : {}),
        mustSleep: state === 'AWAKE' && criticalSince !== null && atMs >= reentryAt && atMs - criticalSince >= v.criticalDwellMs,
        lightSource: freshLight?.source ?? null, lastSleep, p16: Object.freeze({ sourceVersion: 'core-physiology/1',
          ownerEpoch, clockDomain, configDigest, sampleSeq, atMs, values: Object.freeze(values), known: Object.freeze(known) }) }) });
  }
  function advanceTo(nextMs: number, input?: SleepPhysiologyInterval): SleepPhysiologyView {
    finite(nextMs, atMs, maxTime);
    const elapsed = nextMs - atMs;
    // Validate the complete observation before any state mutation.
    let observedActivity: number | null = null, observedLight: SleepPhysiologyInterval['light'] | undefined;
    if (input !== undefined) {
      if (input.fromMs !== atMs || input.toMs !== nextMs) throw new Error('SLEEP_PHYSIOLOGY_COVERAGE');
      observedActivity = input.activityDuty === null ? null : finite(input.activityDuty, 0, 1);
      observedLight = input.light === null ? null : Object.freeze({ lux: finite(input.light.lux, 0, 1e9),
        observedAtMs: finite(input.light.observedAtMs, 0, nextMs), maxAgeMs: finite(input.light.maxAgeMs, 0, 86400000), source: input.light.source });
      if (observedLight !== null && !['MEASURED', 'DECLARED_SYNTHETIC'].includes(observedLight.source)) throw new Error('SLEEP_PHYSIOLOGY_LIGHT');
    }
    if (elapsed === 0) return view();
    activity = observedActivity; if (observedLight !== undefined) light = observedLight;
    let fatigueAreaMs: number | null = null;
    // Actual sleep owns the phase clock; unsettled learning work only removes restoration.
    // Cancelling ENTERING leaves phase AWAKE and must not start a sleep cycle.
    const asleep = (state === 'ASLEEP' || state === 'WAKING') && phase !== 'AWAKE';
    if (asleep) {
      let left = elapsed;
      while (left > 0) {
        // Skip complete cycles analytically; large clock steps cannot create unbounded tick work.
        const cycleMs = v.stages.lightMs + v.stages.deepMs + v.stages.replayMs;
        if (phase === 'LIGHT' && phaseElapsed === 0 && left >= cycleMs) {
          const cycles = Math.floor(left / cycleMs);
          if (eligible) pressure *= Math.exp(-cycles * (v.stages.lightMs * v.recovery.light + v.stages.deepMs * v.recovery.deep + v.stages.replayMs * v.recovery.replay) / c.sleepTauMs);
          cycleIndex += cycles; left -= cycles * cycleMs; continue;
        }
        const step = Math.min(left, duration() - phaseElapsed), gain = phase === 'LIGHT' ? v.recovery.light : phase === 'DEEP' ? v.recovery.deep : v.recovery.replay;
        if (eligible) pressure *= Math.exp(-step * gain / c.sleepTauMs);
        phaseElapsed += step; left -= step;
        if (phaseElapsed === duration()) nextPhase();
      }
    }
    if (asleep && eligible) {
      restorationMs = Math.min(restorationMs + elapsed, nextMs - episodeStart!);
      if (fatigue !== null) {
        if (measureFatigue && input !== undefined && activity !== null)
          fatigueAreaMs = fatigue * v.fatigueSleepTauMs * -Math.expm1(-elapsed / v.fatigueSleepTauMs);
        fatigue *= Math.exp(-elapsed / v.fatigueSleepTauMs);
      }
    } else {
      const before = pressure;
      pressure = 1 - (1 - pressure) * Math.exp(-elapsed / c.wakeTauMs);
      // Pressure still rises during a sleep hold; a mode label cannot waive its cost.
      awakeCost += (elapsed - (1 - before) * c.wakeTauMs * -Math.expm1(-elapsed / c.wakeTauMs)) / 1000;
      if ((state === 'AWAKE' || state === 'ENTERING') && awakeElapsed !== null) awakeElapsed += elapsed;
      if (activity === null) fatigue = null;
      else if (fatigue !== null) {
        const up = activity / v.fatigueWorkTauMs, down = (1 - activity) / v.fatigueIdleTauMs, rate = up + down;
        if (measureFatigue)
          fatigueAreaMs = up / rate * elapsed + (fatigue - up / rate) * -Math.expm1(-rate * elapsed) / rate;
        fatigue = up / rate + (fatigue - up / rate) * Math.exp(-rate * elapsed);
      }
      if (criticalSince === null && pressure >= v.criticalPressure && (v.criticalPressure < 1 || before === 1)) criticalSince = before >= v.criticalPressure ? atMs
        : atMs - c.wakeTauMs * Math.log((1 - v.criticalPressure) / (1 - before));
    }
    if (measureFatigue) {
      // Clipping only bounds roundoff in the analytic area to the physical [0,dt] range.
      fatigueCostSeconds = fatigueCostSeconds === null || fatigueAreaMs === null ? null
        : fatigueCostSeconds + Math.max(0, Math.min(elapsed, fatigueAreaMs)) / 1000;
    }
    if (pressure < v.criticalPressure) criticalSince = null;
    position = ((position + (elapsed % c.circadianPeriodMs) / c.circadianPeriodMs) % 1 + 1) % 1;
    atMs = nextMs; sampleSeq++; return view();
  }
  function setSleepState(next: PhysiologicalSleepState, nextMs: number): SleepPhysiologyView {
    if (!['AWAKE', 'ENTERING', 'ASLEEP', 'WAKING'].includes(next)) throw new Error('SLEEP_PHYSIOLOGY_STATE');
    if ((next === 'ENTERING' && state !== 'AWAKE' && state !== 'ENTERING')
      || (next === 'ASLEEP' && state !== 'ENTERING' && state !== 'ASLEEP')
      || (next === 'WAKING' && state === 'AWAKE')) throw new Error('SLEEP_PHYSIOLOGY_TRANSITION');
    advanceTo(nextMs); if (state === next) return view();
    if (next === 'ENTERING') { if (state !== 'AWAKE') throw new Error('SLEEP_PHYSIOLOGY_TRANSITION'); eligible = false; }
    if (next === 'ASLEEP') {
      if (state !== 'ENTERING') throw new Error('SLEEP_PHYSIOLOGY_TRANSITION');
      episodeStart = atMs; restorationMs = 0; qualityKnown = true; phase = 'LIGHT'; phaseElapsed = 0; cycleIndex = 0; awakeElapsed = 0; eligible = true;
    }
    if (next === 'WAKING' && state === 'AWAKE') throw new Error('SLEEP_PHYSIOLOGY_TRANSITION');
    if (next === 'AWAKE') {
      if (episodeStart !== null) {
        const durationMs = atMs - episodeStart;
        lastSleep = Object.freeze({ clockDomain, enteredAtMs: episodeStart, wokeAtMs: atMs, durationMs, restorationMs,
          quality: durationMs > 0 && qualityKnown ? restorationMs / durationMs : null });
        awakeElapsed = 0;
      }
      phase = 'AWAKE'; phaseElapsed = 0; cycleIndex = 0; episodeStart = null; restorationMs = 0; eligible = false;
      reentryAt = atMs + v.reentryDelayMs; criticalSince = pressure >= v.criticalPressure ? atMs : null;
    }
    state = next; sampleSeq++; return view();
  }
  return Object.freeze({ advanceTo, snapshot: view, setSleepState,
    setRestorationEligible(next: boolean, nextMs: number) {
      if (typeof next !== 'boolean') throw new Error('SLEEP_PHYSIOLOGY_ELIGIBILITY');
      advanceTo(nextMs); const actual = next && phase !== 'AWAKE' && (state === 'ASLEEP' || state === 'WAKING');
      if (!actual && phase !== 'AWAKE') qualityKnown = false;
      if (eligible !== actual) { eligible = actual; sampleSeq++; } return view();
    },
    setPhase() { throw new Error('SLEEP_PHYSIOLOGY_AUTOMATIC_PHASE'); },
    continuity: () => Object.freeze({ pressure, circadianPhase: position, v2: Object.freeze({ fatigue,
      awakeElapsedMs: phase === 'AWAKE' ? awakeElapsed : 0, awakePressureCostSeconds: awakeCost, lastSleep,
      ...(measureFatigue ? { fatigueIntegral: fatigueMeasurement() } : {}) }) }),
  });
}
