import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createAcousticChoiceModulator, currentAcousticChoice } from '../src/affect-acoustic-choice.ts';
import type { AcousticChoicePort } from '../src/affect-acoustic-choice.ts';
import { createAcousticContourReadout } from '../src/affect-acoustic-contour.ts';
import type { AcousticObservationRead } from '../src/affect-acoustic-input.ts';
import { loadWakingAffectProfile } from '../examples/cp1-waking-affect-profile.ts';
import { loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { captureCognitiveCycleConfig, createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveDecisionTrace, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { captureNativePerceptualLink, createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../src/perceptual-cycle.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

const sha = (b: Uint8Array) => createHash('sha256').update(b).digest('hex');
const body = { body_id: 'synthetic-acoustic', label: 'Synthetic body' }, session = 'synthetic-session', clockName = 'edge-mono';
const mask = Object.fromEntries(DECISION_OPTIONS.map(k => [k, true])) as DecisionMask;
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const z = Object.fromEntries(DECISION_OPTIONS.map(k => [k, k === 'ASK' ? -.01 : k === 'SILENT' ? 0 : -4]));
const ask = { ASK: { mode: 'SAY', say: 'Which one?', purpose: 'clarify_input' } };

type Primary = ReturnType<typeof loadWakingAffectProfile>;
function decision(owner: PerceptualCycle, port?: AcousticChoicePort, primary?: Primary) {
  const self = createSubjectSelfModelCore({ identity: { coreId: 'acoustic-choice', primaryLanguage: 'en', facts: [],
    scopeIdentity: { tenantId: 'synthetic', subjectId: 'synthetic', personaId: 'synthetic', relationshipId: 'synthetic' } } });
  const native = createCognitiveCycleRuntime(captureCognitiveCycleConfig({
    self: () => self.context({ kind: 'identity' }), perception: owner.port, diagnostics: { maxBytes: 65536, version: 'V2' },
    context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536, tokenizerId: 'synthetic', countMessages: () => 1 },
    decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 17,
      read: () => ({ initiative: false, modulation, opportunityUtilities: { ASK: .12, SPEAK: .04, REST: .03, SILENT: .12, ACT: 0, RECALL: 0, THINK: .01 } }),
      ...(primary === undefined ? {} : { affect: { mode: 'network-n2' as const, weights: primary.backbone, usePredictedModulation: false as const } }),
      ...(port === undefined ? {} : { acousticChoice: port }) },
    ...(primary?.value ? { actionValueV2: { weights: primary.value, goal: () => null } } : {}),
  }));
  const sources: CognitiveNativeSources = { run: { id: 'run', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
    asOf: 1000, refs: [], dependencyRefs: [], memories: [], current: () => true, timeCurrent: () => true,
    complete() { throw Error('unexpected recall'); } };
  return () => {
    const view = owner.port.capture();
    const prepared = native.prepare({ requestId: 'choice', sources, perception: view, readMail: false, callsRemaining: 8,
      currentInput: null, think: null, body: null, protocolMessages: [{ role: 'system', content: 'Synthetic.' }] });
    return { prepared, choose(allowed = mask, payloads: object = ask) {
      const observed: { decision: CognitiveDecisionTrace | null } = { decision: null };
      const selected = native.choose(JSON.stringify({ version: 5, z, payloads }), prepared, allowed, false, observed, view);
      assert.equal(selected?.status, 'SELECTED'); assert(observed.decision);
      return observed.decision;
    } };
  };
}

test('only the trained readout file and an original current numerical sample can change ASK', t => {
  assert.throws(() => createAcousticChoiceModulator(Buffer.from('{}'), .2, () => 100), /ACOUSTIC_CHOICE_HEAD/);
  assert.throws(() => createAcousticChoiceModulator(Buffer.from('{}'), NaN, () => 100), /ACOUSTIC_CHOICE_CONFIG/);
  const fake = { evidence: { utility: 1 }, current() { throw Error('must not call a foreign handle'); } } as never;
  assert.equal(currentAcousticChoice(fake), null);
  const owner = createPerceptualCycle({ instanceDirectory: mkdtempSync(join(tmpdir(), 'choice-absence-')), journalId: 'choice',
    observationVersion: 'V2', body, send: () => 'not_sent' });
  t.after(() => owner.close());
  const off = decision(owner)().choose(), forged = decision(owner, { read: () => fake })().choose();
  const missing = decision(owner, { read() { throw Error('lost optional observer'); } })().choose();
  assert.equal(off.acousticChoice, undefined);
  for (const original of [forged, missing]) {
    assert.deepEqual(original.acousticChoice, { status: 'unavailable', evidence: null, appliedUtility: 0 });
    assert.deepEqual(original.selection, off.selection); assert.deepEqual(original.opportunityUtilities, off.opportunityUtilities);
  }
});

const assetSpec = process.env.ACOUSTIC_CHOICE_SPEC;
function assets() {
  assert(assetSpec);
  const spec = JSON.parse(readFileSync(assetSpec, 'utf8'));
  const manifest = readFileSync(spec.manifest), bytes = readFileSync(spec.weights);
  assert.equal(sha(manifest), '0858a84992aa42de60e8ff67f2f84df75e71568b2bfd5e87c896c729cc7d4435');
  const weights = loadLiveNetworkN2(JSON.parse(manifest.toString('utf8')), bytes, 'b8e46cea3845868d0791d116983dfd5e156962ed6c9bb72e2bf40bb819343f8b');
  return { weights, head: readFileSync(spec.head) };
}
type Arm = 'aligned' | 'zero' | 'shift';
function sessionWithSources(t: TestContext, files: ReturnType<typeof assets>, arm: Arm, primary?: Primary, enableChoice = true) {
  const clock = createManualLiveChoiceClock(1000), choice = createAcousticChoiceModulator(files.head, .2, () => clock.read() * 1000);
  const contour = createAcousticContourReadout(), observations: AcousticObservationRead[] = [];
  let awake = true, seq = 0, sample = 0;
  let lastContour: ReturnType<typeof contour.read> = null;
  const owner = createPerceptualCycle({ instanceDirectory: mkdtempSync(join(tmpdir(), 'native-acoustic-choice-')), journalId: 'choice',
    observationVersion: 'V2', body, clock: clock.sample, monotonic: clock.sample, affectFeatures: { mode: 'record' },
    ...(primary === undefined ? {} : { affectNetwork: 'n2' as const, physiology: true as const, taskFeedback: true as const }),
    acousticObservation: { weights: files.weights, maxAgeMs: 1000, ...(arm === 'zero' ? { valueControl: 'zero-scaled-v1' } : {}) },
    acousticObservationSink(read, sleeping, wakeMs) {
      observations.push(read);
      const link = captureNativePerceptualLink(owner.port);
      lastContour = sleeping ? null : contour.read(read, wakeMs);
      choice.observe(read, lastContour, () => awake && !!link && link.session === read.session && link.generation === read.generation && link.current());
    }, send: () => 'not_sent' });
  t.after(() => owner.close());
  const ref = (n: number) => ({ body_id: body.body_id, session, seq: n });
  const send = (r: object) => assert.equal(owner.receive(r).outcome, 'ADMITTED');
  send({ ...ref(++seq), iface: 'edge-perception/0.3', kind: 'link_echo', nonce: owner.probe().nonce, clocks: { [clockName]: 100 } });
  function packet(slot: number, direction: number, missing = false) {
    const begin = 100 + 4 * slot;
    for (const [i, relativeEnd] of [.192, 1.728, 2.624].entries()) {
      const end = begin + relativeEnd, last = i === 2, start = end - (last ? 1.728 : .032);
      clock.advanceTo(900 + end + .045);
      if (last) send({ ...ref(++seq), iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' },
        label_ns: 'synthetic', calib: {}, t_start: start, t_end: end, clock: clockName, clock_unc: 0, valid_until: null, stage: 'final',
        segment: seq, content: 'Same synthetic phrase.', confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [],
        track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null });
      const group = last ? 'B12' : 'D6', source = last ? ref(seq) : null;
      const values = last ? [direction * 1.6, 2.7, direction * 2.1, direction * 1.25, -24.3, 0, 19.3, 1.17, 1.728, .9, 0, 0]
        : i === 0 ? [.5, 0, 0, 0, 0, 0] : [.51, 0, .59, -.71, -.09, 0];
      const valid = last ? [true, true, !missing, true, true, false, true, true, true, true, true, false]
        : i === 0 ? [true, true, false, false, false, false] : Array(6).fill(true);
      if (missing && last) values[2] = 0;
      send({ ...ref(++seq), iface: 'edge-perception/0.5', kind: 'affect_features', sourceRef: source, clock: clockName,
        t_start: start, t_end: end, groups: { [group]: { sourceVersion: files.weights.sourceVersions[group],
          values, mask: valid, measurement: { sourceEpoch: 'synthetic-' + group, sampleSeq: ++sample } } } });
    }
  }
  return { clock, choice, observations, packet, owner, prepare: decision(owner, enableChoice ? { read: choice.read } : undefined, primary),
    baseline: decision(owner), lastContour: () => lastContour,
    loseAwakeLifetime() { awake = false; }, restoreAwakeLifetime() { awake = true; } };
}

test('trained head changes only eligible ASK on the normal decision at equal sound, zero and prior-slot budgets', { skip: !assetSpec }, t => {
  const files = assets(), signs = [-1, -1, 1, -1, 1, 1, 1, -1];
  const arms = (['aligned', 'zero', 'shift'] as const).map(arm => {
    const f = sessionWithSources(t, files, arm), rows = [];
    f.packet(0, -1); // same prior cue; the lag arm never observes a future packet.
    for (const [i, sign] of signs.entries()) {
      f.packet(i + 1, arm === 'shift' ? signs[i - 1] ?? -1 : sign);
      const op = f.prepare(), base = f.baseline(), observed = op.choose(), off = base.choose(), x = observed.acousticChoice;
      assert(x?.evidence && x.status === 'applied');
      const numerical = f.observations.at(-1)!;
      assert.equal(numerical.samples[0]!.group, 'B12');
      const head = JSON.parse(files.head.toString('utf8')).heads.aligned;
      const raw = numerical.topHidden.reduce((a, v, j) => a + ((v - head.mean[j]) / head.std[j]) * head.w[j], 0) + head.bias;
      assert.equal(x.evidence.logit, raw);
      assert.deepEqual(observed.modulation, off.modulation); assert.deepEqual(op.prepared.messages, base.prepared.messages);
      for (const option of DECISION_OPTIONS.filter(k => k !== 'ASK')) assert.equal(observed.selection.biases[option], off.selection.biases[option]);
      assert.equal(x.appliedUtility, observed.opportunityUtilities!.ASK - off.opportunityUtilities!.ASK);
      assert(Math.abs(observed.selection.biases.ASK - off.selection.biases.ASK) <= .050000000001);
      const masked = op.choose({ ...mask, ASK: false }), absent = op.choose(mask, {});
      for (const r of [masked, absent]) {
        assert.equal(r.acousticChoice?.status, 'ineligible'); assert.equal(r.acousticChoice?.appliedUtility, 0);
        assert.equal(r.selection.effectiveMask.ASK, false); assert.notEqual(r.selection.selected?.option, 'ASK');
      }
      rows.push({ logit: raw, score: z.ASK! + observed.selection.biases.ASK, selected: observed.selection.selected?.option,
        offScore: z.ASK! + off.selection.biases.ASK, off: off.selection.selected?.option });
    }
    assert.equal(f.observations.length, (signs.length + 1) * 3);
    return { arm, rows, forwards: f.observations.length };
  });
  assert(arms[0]!.rows.some(r => r.selected !== r.off));
  assert(arms[0]!.rows.some((r, i) => r.selected !== arms[1]!.rows[i]!.selected));
  assert(arms[0]!.rows.some((r, i) => r.selected !== arms[2]!.rows[i]!.selected));
  t.diagnostic('ACOUSTIC_CHOICE_MATCHED ' + JSON.stringify(arms));
});

test('expiry, a later sample, an unknown pitch and revoked waking period preserve existing scores', { skip: !assetSpec }, t => {
  const f = sessionWithSources(t, assets(), 'aligned');
  f.packet(0, 1);
  const prepared = f.prepare(), held = f.choice.read();
  assert(held); assert.equal(prepared.choose().acousticChoice?.status, 'applied');
  // The original source is gone at the exact exclusive validity boundary even if the model reply is late.
  f.clock.advanceTo(held.evidence.validUntilMs / 1000);
  assert.equal(prepared.choose().acousticChoice?.status, 'unavailable');
  f.packet(1, 1); const before = f.prepare();
  f.packet(2, -1); assert.equal(before.choose().acousticChoice?.status, 'unavailable');
  const next = f.prepare(); f.loseAwakeLifetime();
  assert.equal(next.choose().acousticChoice?.status, 'unavailable');
  f.restoreAwakeLifetime(); assert.equal(next.choose().acousticChoice?.status, 'unavailable');
  f.packet(3, 1); assert(f.choice.read());
  f.packet(4, 1, true); assert.equal(f.choice.read(), null);
  f.packet(5, 1); const cleared = f.prepare();
  const observation = f.observations.at(-1)!, contour = f.lastContour(), existing = f.choice.read();
  f.choice.observe(observation, contour, () => true);
  assert.equal(f.choice.read(), existing);
  f.choice.clear();
  f.choice.observe(observation, contour, () => true);
  assert.equal(f.choice.read(), null);
  assert.equal(cleared.choose().acousticChoice?.appliedUtility, 0);
});
const primarySpec = process.env.ACOUSTIC_CHOICE_PRIMARY;
test('the trained physiological backbone and task value remain active when acoustic choice is enabled', { skip: !assetSpec || !primarySpec }, t => {
  const files = assets(), primary = loadWakingAffectProfile(JSON.parse(readFileSync(primarySpec!, 'utf8')));
  assert.equal(primary.backbone.sha256, 'f1e9ea45af7a0dc67635c4c487fab62125397d7610ecc200fde1d708566580c4');
  assert.equal(primary.value?.sha256, '37eaaba45988dbf272c760893a181dd87b44fac144cd9df71a807daf90a4a792');
  const [off, on] = [false, true].map(enabled => {
    const f = sessionWithSources(t, files, 'aligned', primary, enabled);
    assert.equal(f.owner.observePhysiology!({ sourceVersion: 'core-physiology/1', ownerEpoch: 'physical-fixture',
      clockDomain: 'synthetic-mono', configDigest: 'a'.repeat(64), atMs: f.clock.read() * 1000, sampleSeq: 1,
      values: [.2, .4, 0, 1, .1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], known: Array(16).fill(true) }), 'APPLIED');
    f.packet(0, -1); f.packet(1, 1);
    return f.prepare().choose();
  });
  assert(off && on);
  assert.equal(off.affect?.weightsSha256, primary.backbone.sha256); assert.equal(off.affect?.usePredictedModulation, false);
  assert.equal(off.actionValueV2?.source, 'learned-candidate-value');
  assert.equal(off.actionValueV2?.weightsSha256, primary.value!.sha256);
  assert.deepEqual(on.actionValueV2, off.actionValueV2);
  assert.deepEqual(on.affect?.predictions, off.affect?.predictions); assert.deepEqual(on.modulation, off.modulation);
  assert.equal(on.acousticChoice?.status, 'applied'); assert.equal(off.acousticChoice, undefined);
  assert.notEqual(on.opportunityUtilities?.ASK, off.opportunityUtilities?.ASK);
  for (const opt of DECISION_OPTIONS.filter(k => k !== 'ASK'))
    assert.equal(on.opportunityUtilities?.[opt], off.opportunityUtilities?.[opt]);
});
