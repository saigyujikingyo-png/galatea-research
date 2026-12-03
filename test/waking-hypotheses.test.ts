import test from 'node:test';
import assert from 'node:assert/strict';
import { BoundedTiming, CategoricalCue, EvidenceGains, WakingHypotheses } from '../research/response-preparation/waking-hypotheses.ts';
import { createPreparationTurn, createSelfProjection, IntentForecast } from '../research/response-preparation/response-preparation.ts';

const prior = { greet: .4, ask: .4, close: .2 };
const alternatives = (greet: number, ask: number, close: number) => [
  { intent: 'greet', mass: greet }, { intent: 'ask', mass: ask }, { intent: 'close', mass: close }];
const near = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);

test('mutually exclusive interpretations of the same intent merge, while revised ASR replaces old evidence', () => {
  const h = new WakingHypotheses(prior);
  h.observe('auditory', 1, 10, [...alternatives(.3, .25, .05), { intent: 'greet', mass: .4 }]);
  near(h.probabilities(10).greet!, .7);
  const revised = alternatives(.03, .92, .05);
  assert(h.observe('auditory', 2, 20, revised));
  near(h.probabilities(20).ask!, .92);
  assert.equal(h.observe('auditory', 2, 20, alternatives(1, 0, 0)), false);
  assert.equal(h.observe('auditory', 1, 21, alternatives(1, 0, 0)), false);
  near(h.probabilities(20).ask!, .92);
  assert.throws(() => h.observe('body', 1, 5, alternatives(0, 0, 0)));
});

test('conditionally independent evidence combines once per channel and decays to nonuniform base rates', () => {
  const h = new WakingHypotheses(prior, 100);
  h.observe('auditory', 1, 0, alternatives(.2, .6, .2));
  h.observe('visual', 1, 0, alternatives(.2, .6, .2));
  near(h.probabilities(0).ask!, .9 / 1.2);
  near(h.probabilities(100).ask!, .6);
  near(h.probabilities(10000).ask!, .4);
  h.observe('body', 1, 10001, alternatives(.98, .01, .01));
  near(h.probabilities(10000).ask!, .4);
});

test('separately labelled positive and contrary cues calibrate in opposite directions within the fixed range', () => {
  const gains = new EvidenceGains(.35);
  for (let index = 0; index < 80; index++) {
    const h = new WakingHypotheses(prior, 1000, gains.snapshot());
    h.observe('auditory', 1, 0, alternatives(.9, .08, .02));
    h.observe('visual', 1, 0, alternatives(.08, .9, .02));
    gains.update(h.scoreGradient('greet', 0), .1);
  }
  assert.deepEqual(gains.snapshot(), { auditory: 1.35, visual: .65, body: 1 });
  const h = new WakingHypotheses(prior);
  assert.throws(() => h.scoreGradient('draft-only', 0));
});

test('service-time calibration keeps its prior, and censored short observations cannot make it faster', () => {
  const t = new BoundedTiming(100, .4);
  t.observe(40, false); near(t.estimateMs, 100);
  t.observe(120, false); near(t.estimateMs, 105);
  for (let i = 0; i < 40; i++) t.observe(10000, true);
  near(t.estimateMs, 140);
  for (let i = 0; i < 40; i++) t.observe(0, true);
  near(t.estimateMs, 60);
});

test('the actual serial engine checks the remaining time after a slow first job', async () => {
  let now = 0;
  const forecast = new IntentForecast(['greet', 'ask']); forecast.learn('greet', ['hello']); forecast.learn('ask', ['what']);
  const probe = createSelfProjection(); const work: string[] = [];
  const turn = createPreparationTurn({ requestId: 'test', targetKey: 'synthetic', forecast, now: () => now,
    readState: probe.read, budgetMs: 80, ttlMs: 200, computePrice: 0,
    listening: { cutoffMs: 65, current: () => ({ text: 'hello', probabilities: { greet: .7, ask: .3 } }),
      estimatedMs: b => b.estimatedPreparationMs, recordCost: () => {} },
    prepareDraft: async req => { work.push(req.intent); now += 52; return { targetKey: 'synthetic', tokens: [1] }; } });
  await turn.prepare({ text: 'hello', features: ['hello'], observedAtMs: 0 }, ['greet','ask'].map(intent =>
    ({ intent, anticipatedInput: intent, dependencies: [], estimatedSavedMs: 60, estimatedPreparationMs: 25 })));
  assert.deepEqual(work, ['greet']);
  assert.equal(turn.take({ text: 'what', features: ['what'], dependencies: [] }), null);
});

test('independent categorical readings stay neutral and informative readings survive separate calibration', () => {
  const names = ['greet','ask','close'];
  const signal = new CategoricalCue(names), nullCue = new CategoricalCue(names);
  for (let i = 0; i < 15; i++) for (const truth of names) {
    signal.observeConfirmed(truth, truth);
    for (const cue of names) nullCue.observeConfirmed(truth, cue);
  }
  for (const row of nullCue.alternatives('ask', prior)) near(row.mass, prior[row.intent as keyof typeof prior]);
  assert(nullCue.associationProbability < .05 && signal.associationProbability > .99);
  assert(signal.alternatives('ask',prior).find(e => e.intent === 'ask')!.mass > .90);
  assert.throws(() => signal.observeConfirmed('unlabelled','ask'));
});
