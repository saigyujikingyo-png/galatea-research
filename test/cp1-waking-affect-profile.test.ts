import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { BODY_SUMMARY_UNITS } from '../src/edge-body-summary.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { selectDecision } from '../src/cognitive-decision-policy.ts';
import { projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { LIVE_AFFECT_NEUTRAL_MODULATION as neutral } from '../src/affect-live-state.ts';
import { nativeEventForN2 } from '../src/affect-feature-input.ts';
import { startLiveNetworkN2, readLiveNetworkN2, readLiveNetworkN2Hidden } from '../src/affect-live-network-n2.ts';
import { wakingAffectFixture as fixtureSpec, wakingPhysiology as sleep } from './fixtures/waking-physiology.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import { loadWakingAffectProfile, withWakingAffectProfile, WAKING_AFFECT_POLICY } from '../examples/cp1-waking-affect-profile.ts';
import type { WakingAffectProfile } from '../examples/cp1-waking-affect-profile.ts';
import { renderWakingAffectModule } from '../scripts/render-cp1-waking-affect.ts';

const hash = (b: Uint8Array) => createHash('sha256').update(b).digest('hex');
function root(t: TestContext) {
  const path = mkdtempSync(join(tmpdir(), 'waking-affect-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + path); return path;
}
function baseConfig(path: string, fatigue = .2): Cp1LocalBindingsConfig {
  const run = join(path, 'run'); mkdirSync(run);
  return { ...cp1BodyFixtureConfig(path, run), sleep: sleep(fatigue) };
}
test('explicit composition preserves the existing subject; disabled dense features are recorded, never relabelled', t => {
  const path = root(t), profile = loadWakingAffectProfile(fixtureSpec(path));
  const base = { ...baseConfig(path), selfContext: true as const, decisionWire: 'first-clause-v1' as const,
    speechPreparation: true as const, promptLayout: 'stable-prefix' as const,
    voiceModulation: { version: 'affect-voice-v1' as const, ttlMs: 1000 } };
  const before = JSON.stringify(base), goal = () => null;
  const derived = withWakingAffectProfile(base, profile, goal);
  assert.equal(JSON.stringify(base), before);
  for (const key of Object.keys(base) as (keyof typeof base)[])
    if (!['decision', 'perception', 'observationVersion'].includes(key)) assert.equal(derived[key], base[key], key);
  for (const key of Object.keys(base.perception) as (keyof typeof base.perception)[])
    assert.equal(derived.perception[key], base.perception[key], key);
  assert.equal(derived.perception.affectFeatures?.mode, 'record');
  assert.equal(derived.cognition?.actionValueV2?.weights, profile.value);
  assert.equal(derived.cognition?.actionValueV2?.goal, goal);
  assert.equal(derived.decision.affect?.mode, 'network-n2');
  if (derived.decision.affect?.mode !== 'network-n2') assert.fail('N2_REQUIRED');
  assert.equal(derived.decision.affect.usePredictedModulation, false);
  assert.deepEqual(Object.keys(derived.decision.affect).sort(), ['manifestPath', 'mode', 'usePredictedModulation', 'weightsPath', 'weightsSha256']);
  assert.deepEqual(derived.decision.modulation, neutral);
  assert.deepEqual(profile.coverage.groups, ['native19', 'B12', 'D6', 'E64', 'T15', 'P16']);
  assert.equal(profile.coverage.e64Connected, false);
});
test('existing dense perception, missing physiology and active networks are explicit preparation conflicts', t => {
  const path = root(t), profile = loadWakingAffectProfile(fixtureSpec(path)), base = baseConfig(path);
  assert.throws(() => withWakingAffectProfile({ ...base, perception: { ...base.perception, affectFeatures: { mode: 'perception' } } }, profile, () => null), /DENSE_INPUT_COMPATIBILITY/);
  const { sleep: _sleep, ...noSleep } = base;
  assert.throws(() => withWakingAffectProfile(noSleep, profile, () => null), /PHYSIOLOGY_OWNER_REQUIRED/);
  const derived = withWakingAffectProfile(base, profile, () => null);
  assert.throws(() => withWakingAffectProfile(derived, profile, () => null), /ALREADY_ENABLED/);
  const recorded = { ...base, perception: { ...base.perception, affectFeatures: { mode: 'record' as const } } };
  assert.equal(withWakingAffectProfile(recorded, profile, () => null).perception, recorded.perception);
});
test('both manifests/weights and the exact backbone pairing are checked before candidate construction', t => {
  const path = root(t), spec = fixtureSpec(path);
  assert.throws(() => loadWakingAffectProfile({ ...spec, network: { ...spec.network, manifestSha256: '0'.repeat(64) } }), /ARTIFACT_HASH/);
  assert.throws(() => loadWakingAffectProfile({ ...spec, network: { ...spec.network, weightsSha256: '0'.repeat(64) } }), /ARTIFACT_HASH/);
  if (spec.kind !== 'physiology-value') assert.fail('FIXTURE');
  const m = JSON.parse(readFileSync(spec.value.manifestPath, 'utf8')); m.backbone.manifestSha256 = '1'.repeat(64);
  const changed = Buffer.from(JSON.stringify(m)); writeFileSync(spec.value.manifestPath, changed);
  assert.throws(() => loadWakingAffectProfile({ ...spec, value: { ...spec.value, manifestSha256: hash(changed) } }), /BACKBONE_BINDING/);
});
test('renderer produces an importable opt-in adapter without constructing an instance', async t => {
  const path = root(t), spec = fixtureSpec(path), output = join(path, 'candidate.mjs');
  writeFileSync(output, renderWakingAffectModule(spec));
  const module = await import(pathToFileURL(output).href);
  assert.equal(typeof module.applyTo, 'function');
  assert.equal(module.neuralCoverage.forecastModulation, false);
  const base = baseConfig(path), derived = module.applyTo(base, () => null);
  assert.equal(derived.sleep, base.sleep); assert.equal(readdirSync(base.runDirectory).length, 0);
});

function supplied(name: string): WakingAffectProfile {
  const path = process.env[name], expected = process.env[name + '_SHA256'];
  assert(path && expected, 'Both original spec path and SHA are required');
  const bytes = readFileSync(path); assert.equal(hash(bytes), expected);
  return loadWakingAffectProfile(JSON.parse(bytes.toString('utf8')));
}
const external = process.env.WAKING_AFFECT_SPEC !== undefined;
// The native Host sees one scripted response per new instance. The final scores
// are fixed before the artifact run: REST=.01, SPEAK=0, SILENT=-4. This deliberately
// near-boundary software test is not an efficacy or real-model quality comparison.
const wire: DecisionV5 = { version: 5, z: { THINK: -4, RECALL: 3, SPEAK: 0, ASK: -4, ACT: 4, REST: .01, SILENT: -4 },
  payloads: { SPEAK: { mode: 'SAY', say: 'SYNTHETIC_AFFECT_SOFTWARE_CHECK' }, RECALL: { query: 'synthetic unavailable' }, ACT: { action: 'READ', item: 't999' } } };
async function hostRun(t: TestContext, profile: WakingAffectProfile, mode: 'learned' | 'no-value' | 'unavailable', fatigue: number) {
  let bindings: ReturnType<typeof createCp1LocalBindings> | undefined;
  const path = root(t), base = baseConfig(path, fatigue);
  const prepared = withWakingAffectProfile(base, profile, () => bindings?.perception.currentTaskGoal?.() ?? null);
  const { actionValueV2: _q, ...noValue } = prepared.cognition!;
  const affect = prepared.decision.affect!;
  if (affect.mode !== 'network-n2') assert.fail('EXPECTED_N2');
  const config: Cp1LocalBindingsConfig = { ...prepared,
    ...(mode === 'no-value' ? { cognition: noValue } : {}),
    ...(mode === 'unavailable' ? { decision: { ...prepared.decision, affect: { ...affect, weightsPath: join(path, 'intentionally-absent.f32') } } } : {}) };
  // Only the tokenizer subprocess result is synthetic, explicitly not real tokenization.
  const counter = t.mock.method(childProcess, 'spawnSync', ((_cmd: unknown, _args: unknown, options: { input: string }) => {
    assert.equal(_cmd, config.tokenizer.pythonPath);
    const r = JSON.parse(options.input), stdout = JSON.stringify({ tokens: r.messages.length, messagesSha256: r.messagesSha256 });
    return { pid: 0, output: [null, stdout, ''], stdout, stderr: '', status: 0, signal: null };
  }) as typeof childProcess.spawnSync); syncBuiltinESMExports();
  const previousFetch = globalThis.fetch; let calls = 0;
  const reply = profile.acousticReadout === undefined ? wire : { ...wire,
    payloads: { ...wire.payloads, ASK: { mode: 'SAY', say: 'Which sound?', purpose: 'clarify_input' } } };
  globalThis.fetch = async () => { calls++; return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
    message: { role: 'assistant', content: JSON.stringify(reply) } }] }), { headers: { 'content-type': 'application/json' } }); };
  let driver: ReturnType<typeof createPerceptualDriver> | undefined;
  try {
    bindings = createCp1LocalBindings(config, { send: () => 'not_sent' });
    assert.equal(bindings.perception.currentTaskGoal?.() ?? null, null);
    const results: CognitiveCycleResult[] = [], errors: string[] = [];
    driver = createPerceptualDriver(bindings, { onResult: (_id, r) => results.push(r), onError: e => errors.push(e.code) });
    let seq = 0; const common = () => ({ iface: 'edge-perception/0.3', body_id: base.perception.body.body_id, session: 'synthetic', seq: ++seq });
    assert.equal(driver.receive({ ...common(), kind: 'link_echo', nonce: driver.probe().nonce, clocks: { 'edge-mono': 100 } }).outcome, 'ADMITTED');
    const measure = profile.acousticReadout !== undefined;
    // Each synthetic exposure lies wholly after the link handshake and ends before receipt.
    if (measure) await new Promise(resolve => setTimeout(resolve, 90));
    const start = measure ? 100.030 : 100, end = measure ? 100.055 : 100;
    if (profile.acousticObservation !== undefined) {
      const weights = profile.acousticObservation.weights;
      assert.equal(driver.receive({ ...common(), iface: 'edge-perception/0.5', kind: 'affect_features', clock: 'edge-mono',
        t_start: measure ? 100.008 : 99, t_end: measure ? 100.020 : 100, sourceRef: null, groups: { D6: { values: [.45, 0, .2, .4, 0, 0],
          mask: [true, true, true, true, false, true], sourceVersion: weights.sourceVersions.D6,
          measurement: { sourceEpoch: 'synthetic-D6', sampleSeq: 1 } } } }).outcome, 'ADMITTED');
    }
    const values: Record<string, unknown> = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k => [k, { unknown: 'unsupported' }]));
    values.cpu_load = { value: .3, n: 30 };
    assert.equal(driver.receive({ ...common(), iface: 'edge-perception/0.4', kind: 'body_summary', clock: 'edge-mono',
      t_start: 70, t_end: 100, t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2',
      source: base.perception.interoception!.source, values, unreadable_limits: [] }).outcome, 'ADMITTED');
    assert.equal(driver.receive({ ...common(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: null },
      t_start: start, t_end: end, clock: 'edge-mono', clock_unc: 0, valid_until: null, stage: 'final', segment: 1,
      content: 'Synthetic controlled input.', confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [],
      track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
    if (profile.acousticReadout !== undefined) {
      const source = { body_id: base.perception.body.body_id, session: 'synthetic', seq };
      assert.equal(driver.receive({ ...common(), iface: 'edge-perception/0.5', kind: 'affect_features', clock: 'edge-mono',
        t_start: start, t_end: end, sourceRef: source, groups: { B12: {
          values: [1.6, 2.7, 2.1, 1.25, -24.3, 0, 19.3, 1.17, 1.728, .9, 0, 0],
          mask: [true, true, true, true, true, false, true, true, true, true, true, false],
          sourceVersion: profile.acousticObservation!.weights.sourceVersions.B12,
          measurement: { sourceEpoch: 'synthetic-B12', sampleSeq: 1 } } } }).outcome, 'ADMITTED');
    }
    await driver.idle(); assert.deepEqual(errors, []); assert.equal(calls, 1); assert.equal(results.length, 1);
    const trace = results[0]!.observation?.diagnostic?.decision; assert(trace);
    assert.equal(trace.mask.ACT, false); assert.equal(trace.mask.RECALL, false);
    const p = bindings.sleep!.snapshot().physiology.v2!.p16;
    assert.equal(p.sourceVersion, 'core-physiology/1'); assert.equal(p.values[1], fatigue);
    assert.equal(bindings.sleep!.snapshot().failed, null);
    const logs = join(base.runDirectory, readdirSync(base.runDirectory).find(n => n.startsWith('cp1-observations-'))!);
    const rows = readFileSync(logs, 'utf8').trim().split('\n').map(line => JSON.parse(line));
    if (profile.acousticObservation !== undefined) {
      const shadow = rows.filter(r => r.phase === 'ACOUSTIC_OBSERVATION').map(r => r.acoustic);
      assert.equal(shadow.length, profile.acousticReadout === undefined ? 1 : 2);
      assert.equal(shadow[0].weightsSha256, profile.acousticObservation.weights.sha256);
      assert.equal(shadow[0].mode, 'live'); assert.equal(shadow[0].samples[0].status, 'new');
    }
    if (profile.nativeForecast !== undefined) {
      const choice = rows.find(r => r.phase === 'HOST_RETURN').result.observation.decisionTrace;
      assert.deepEqual(choice.nativeForecast, trace.nativeForecast);
      assert.deepEqual(choice.acousticChoice, trace.acousticChoice);
      assert.equal(choice.affect.usePredictedModulation, false);
      assert.deepEqual(choice.affect.modulation, neutral);
    }
    const actual = { mode, fatigue, weightsSha256: profile.backbone.sha256, valueSha256: profile.value?.sha256,
      calls, tokenizer: 'SYNTHETIC_COUNT_NOT_ACTUAL_TOKENIZER', trace, p16: p, start: rows[0],
      hostReturn: rows.find(r => r.phase === 'HOST_RETURN') };
    writeFileSync(join(path, 'actual-host.json'), JSON.stringify(actual, null, 2));
    t.diagnostic('SYNTHETIC_AFFECT_HOST: ' + JSON.stringify(actual));
    return trace;
  } finally { await driver?.close(); globalThis.fetch = previousFetch; counter.mock.restore(); syncBuiltinESMExports(); }
}

test('portable analytic fixture reaches the original CP1/Host through synthetic ingress and normal binding', async t => {
  const profile = loadWakingAffectProfile(fixtureSpec(root(t)));
  const trace = await hostRun(t, profile, 'learned', .8);
  assert.equal(trace.actionValueV2?.source, 'learned-candidate-value');
  assert.equal(trace.actionValueV2?.weightsSha256, profile.value?.sha256);
  assert.equal(trace.actionValueV2?.values?.task, null);
  assert.deepEqual(trace.modulation, neutral);
  assert.equal(trace.selection.selected?.option, 'REST');
  for (const option of DECISION_OPTIONS) {
    assert.equal(trace.actionValueV2?.values?.combined[option], 0);
    assert.equal(trace.selection.biases[option], 0);
  }
  t.diagnostic('ANALYTIC_FIXTURE_ONLY: no trained or accepted artifact claim');
});

test('assembled waking profile applies supervised native event modulation beside the original body value and trained sound readout',
  { skip: process.env.WAKING_FIELD09_SPEC === undefined }, async t => {
    const profile = supplied('WAKING_FIELD09_SPEC');
    assert.equal(profile.coverage.forecastModulation, true);
    const actual = await hostRun(t, profile, 'learned', .8);
    assert.equal(actual.nativeForecast?.weightsSha256, profile.nativeForecast!.sha256);
    assert.equal(actual.nativeForecast?.status, 'applied');
    assert.equal(actual.nativeForecast?.eventCount, 1);
    assert.deepEqual(actual.modulation, actual.nativeForecast.modulation);
    assert.notDeepEqual(actual.modulation, neutral);
    assert.equal(actual.actionValueV2?.source, 'learned-candidate-value');
    assert.equal(actual.affect?.usePredictedModulation, false);
    assert.equal(actual.acousticChoice?.status, 'applied');
    assert.notEqual(actual.acousticChoice.appliedUtility, 0);
  });

test('original Host still consumes the pinned P16/value pair while an independent trained acoustic observer runs',
  { skip: process.env.ACOUSTIC_N2_CHECK === undefined }, async t => {
    const bytes = readFileSync(process.env.ACOUSTIC_N2_CHECK!);
    assert.equal(hash(bytes), process.env.ACOUSTIC_N2_CHECK_SHA256);
    const check = JSON.parse(bytes.toString('utf8'));
    const profile = loadWakingAffectProfile({ ...check.primary, acousticInput: { target: 'observation', network: check.network, maxAgeMs: 2000 } });
    const trace = await hostRun(t, profile, 'learned', .8);
    assert.equal(trace.affect?.fallback, null); assert.equal(trace.affect?.weightsSha256, profile.backbone.sha256);
    assert.equal(trace.actionValueV2?.source, 'learned-candidate-value'); assert.equal(trace.actionValueV2?.weightsSha256, profile.value!.sha256);
    assert.deepEqual(trace.modulation, neutral); assert.notEqual(profile.backbone.sha256, check.network.weightsSha256);
});
test('pinned physiology artifact supplies bounded original Host biases and neutral unavailable fallback', { skip: !external }, async t => {
  const profile = supplied('WAKING_AFFECT_SPEC'); assert.equal(profile.spec.kind, 'physiology-value');
  const active = await hostRun(t, profile, 'learned', .8);
  const control = await hostRun(t, profile, 'no-value', .8);
  const unavailable = await hostRun(t, profile, 'unavailable', .8);
  const low = await hostRun(t, profile, 'learned', .1);
  assert.equal(active.actionValueV2?.source, 'learned-candidate-value');
  assert.equal(active.actionValueV2?.values?.task, null);
  assert.equal(active.affect?.fallback, null);
  assert.deepEqual(active.modulation, neutral);
  assert.equal(control.actionValueV2, undefined);
  assert.equal(control.selection.selected?.option, 'REST');
  assert.equal(active.actionValueV2?.weightsSha256, profile.value?.sha256);
  const values = active.actionValueV2?.values; assert(values);
  assert(DECISION_OPTIONS.some(option => values.combined[option] !== 0));
  assert.notDeepEqual(active.selection.probabilities, control.selection.probabilities);
  assert.equal(unavailable.actionValueV2?.source, 'unavailable');
  assert.equal(unavailable.actionValueV2?.values, null);
  assert.equal(unavailable.selection.selected?.option, control.selection.selected?.option);
  assert.notDeepEqual(active.actionValueV2?.values, low.actionValueV2?.values);
  for (const trace of [active, low]) for (const option of DECISION_OPTIONS) assert(Math.abs(trace.selection.biases[option]) <= .25);
  const paired = selectDecision({ decision: projectDecisionV5(wire), mask: active.mask, modulation: neutral,
    initiative: active.initiative, seed: active.seed, parameters: WAKING_AFFECT_POLICY });
  assert.equal(paired.selected?.option, control.selection.selected?.option);
  const withValue = selectDecision({ decision: projectDecisionV5(wire), mask: active.mask, modulation: neutral,
    initiative: active.initiative, seed: active.seed, parameters: WAKING_AFFECT_POLICY, opportunityUtilities: values.combined });
  assert.equal(active.selection.selected?.option, withValue.selected?.option);
  for (const option of DECISION_OPTIONS) {
    assert.equal(active.selection.biases[option], withValue.biases[option]);
    assert.equal(active.selection.probabilities[option], withValue.probabilities[option]);
  }
  // Keep the original scores/weights. Whether this particular margin is crossed
  // is a recorded outcome, not a reason to tune a software acceptance threshold.
  t.diagnostic('PINNED_CHOICE_CONTRAST: ' + JSON.stringify({ originalScores: wire.z,
    learned: active.selection.selected?.option, control: control.selection.selected?.option,
    choiceChanged: active.selection.selected?.option !== control.selection.selected?.option,
    originalSpeakRestMargin: wire.z.REST - wire.z.SPEAK,
    learnedSpeakRestBiasDifference: active.selection.biases.SPEAK - active.selection.biases.REST,
    qualityAccepted: false }));
});

test('pinned prior forecast control responds to original native inputs, remains bounded, and numeric fallback cannot rearm',
  { skip: process.env.WAKING_FORECAST_SPEC === undefined }, t => {
  const p = supplied('WAKING_FORECAST_SPEC'); assert.equal(p.spec.kind, 'forecast');
  const initial = startLiveNetworkN2(p.backbone, 0), events = [nativeEventForN2({ kind: 'addressed', tMs: 1000 })];
  const driven = readLiveNetworkN2(p.backbone, initial, 1000, events), quiet = readLiveNetworkN2(p.backbone, initial, 1000, []);
  assert.notDeepEqual(driven.session.hidden, quiet.session.hidden);
  for (const value of Object.values(driven.modulation)) assert(value >= .3 && value <= .7);
  const wrong = { ...events[0]!, groups: { native19: { ...events[0]!.groups.native19!, sourceVersion: 'synthetic-wrong-source' } } };
  const failed = readLiveNetworkN2(p.backbone, driven.session, 1000, [wrong]);
  assert.equal(failed.session.mode, 'fallback'); assert.deepEqual(failed.modulation, neutral);
  assert.equal(readLiveNetworkN2Hidden(p.backbone, readLiveNetworkN2(p.backbone, failed.session, 2000, []).session), null);
  t.diagnostic('PINNED_FORECAST_CONTROL: ' + JSON.stringify({ sha256: p.backbone.sha256, modulation: driven.modulation, fallback: failed.session.fallback }));
});
