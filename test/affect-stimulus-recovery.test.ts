import assert from 'node:assert/strict';
import test from 'node:test';
import { AFFECT_RECOVERY_TIMING as T, advanceStimulusRecovery as step, createStimulusRecovery as create } from '../src/affect-stimulus-recovery.ts';
import type { AffectStimulusSample, AffectStimulusRecoveryState } from '../src/affect-stimulus-recovery.ts';

const epoch = 'voice:synthetic';
function sound(seq: number, until: number, contour = 1, drive = .8, reflex = false): AffectStimulusSample {
  return { sourceEpoch: epoch, sampleSeq: seq, validUntilMs: until, contour, drive, reflex };
}
function near(a: number, b: number, tolerance = 1e-11): void {
  assert.ok(Math.abs(a - b) <= tolerance, `${a} differs from ${b} by ${Math.abs(a-b)}`);
}
function equalDynamics(a: AffectStimulusRecoveryState, b: AffectStimulusRecoveryState): void {
  near(a.excess, b.excess); near(a.mood, b.mood);
  a.traces.forEach((v, i) => near(v, b.traces[i]!));
}

test('unforced nonzero temperament is an exact fixed point and a held stimulus ends at its own bound', () => {
  for (const baseline of [Math.tanh(.8), -.74, 0, 1, -1]) {
    const original = create(baseline, 5, epoch);
    assert.equal(step(original, 500_000).level, baseline);
    const quiet = step(original, 5, sound(1, 510, .72, 0));
    assert.equal(step(quiet.state, 500_000).level, baseline);
    const first = step(original, 15, sound(1, 10_000, .72, baseline > 0 ? -1 : 1));
    assert.equal(first.level, baseline);
    const peak = step(first.state, 1015);
    assert.notEqual(peak.level, baseline); assert.equal(peak.state.held, null);
    assert(peak.level >= -1 && peak.level <= 1);
    // A driven exponential converges continuously; the unforced fixed point above is exact.
    near(step(peak.state, 500_000).level, baseline, 1e-12);
    assert.equal(original.excess, 0);
  }
});

test('1, 10 and 100 Hz observations and intermediate passive reads integrate the same ten seconds', () => {
  function integrate(interval: number, poll: boolean) {
    let s = create(.61, 0, epoch);
    for (let at = 0, seq = 0; at < 10_000; at += interval, seq++) {
      const firstHalf = at < 5000;
      s = step(s, at, sound(seq, at + interval, firstHalf ? .63 : -.4, firstHalf ? -.74 : .91)).state;
      if (poll) s = step(s, at + .39 * interval).state;
    }
    return step(s, 10_000).state;
  }
  const slow = integrate(1000, false);
  for (const interval of [100, 10]) equalDynamics(slow, integrate(interval, true));
  assert(slow.traces[0] > 0 && slow.traces[1] > 0 && slow.traces[2] > 0);
});

test('closed form agrees with direct integration of the stated differential equations', () => {
  const contour = .64, drive = -.82, baseline = -.34, weights = [0, 1 - contour, contour];
  const y = [0, 0, 0, 0, 0]; // excess, slow mood, three stimulus traces
  function derivative(v: number[]) {
    const h = v.slice(2), mood = v[1]!;
    const gain = (1 + T.moodDepth * mood) * (1 - T.attenuation * h.reduce((a,x,i) => a+x*weights[i]!,0));
    const target = drive * (1 - Math.sign(drive)*baseline) / (1 + T.moodDepth) * gain;
    return [(target-v[0]!) / T.levelMs, (drive-mood) / T.moodMs,
      ...h.map((x,i) => Math.abs(drive)*weights[i]!*(1-x)/T.buildMs - x/T.recoverMs)];
  }
  for (let i=0; i<900; i++) {
    const a = derivative(y), b = derivative(y.map((v,j) => v+a[j]!/2));
    const d = derivative(y.map((v,j) => v+b[j]!/2)), e = derivative(y.map((v,j) => v+d[j]!));
    for(let j=0; j<y.length; j++) y[j]! += (a[j]!+2*b[j]!+2*d[j]!+e[j]!)/6;
  }
  const initiated = step(create(baseline,0,epoch),0,sound(1,1000,contour,drive));
  const actual = step(initiated.state,900);
  [actual.state.excess,actual.state.mood,...actual.state.traces].forEach((v,i) => near(v,y[i]!));
});

test('repeated ordinary prosody weakens specifically and recovers after quiet while fixed reflex always has unit gain', () => {
  let state = create(.22,0,epoch);
  const first = step(state,0,sound(0,400));
  assert.equal(first.gain,1);
  for(let i=0;i<14;i++) state = step(state,i*500,sound(i,i*500+400)).state;
  const at=7000;
  const probe=(c:number,reflex=false)=>step(state,at,sound(14,at+400,c,.8,reflex));
  const repeated=probe(1), nearby=probe(.82), other=probe(-1), urgent=probe(1,true);
  assert(repeated.gain < .77 * first.gain);assert(nearby.gain>repeated.gain);assert(other.gain>nearby.gain);
  assert.equal(urgent.gain,1);
  const urgentEnd=step(urgent.state,at+400).state;
  assert(urgentEnd.traces[2]! < urgent.state.traces[2]!);
  const recovered=step(repeated.state,at+60_000,sound(15,at+60_400));
  near(recovered.gain,first.gain,.001);
  near(recovered.level,.22,1e-12);
});

test('missing, expired, delayed and repeated packets cannot create new exposure; confirmed silence stops a held signal', () => {
  const initial=create(.3,0,epoch), a=step(initial,10,sound(6,300));
  assert.equal(a.status,'NEW');
  const dup=step(a.state,40,sound(6,990,-1));assert.equal(dup.status,'DUPLICATE');
  assert.equal(dup.state.held?.validUntilMs,300);assert.equal(dup.state.held?.contour,1);
  assert.equal(step(dup.state,20,sound(8,700)).status,'STALE');
  const wrong=step(dup.state,45,{...sound(1000,900),sourceEpoch:'prior'});assert.equal(wrong.status,'WRONG_EPOCH');
  assert.equal(wrong.state.highSeq,6);
  const bad=step(wrong.state,100,sound(8,80));assert.equal(bad.status,'EXPIRED');
  assert.equal(step(bad.state,102,sound(8,900)).status,'DUPLICATE');
  const quiet=step(a.state,100,sound(7,300,0,0));
  assert(step(quiet.state,250).level < step(a.state,250).level);
  equalDynamics(step(bad.state,300).state,step(a.state,300).state);
  assert.equal(step(bad.state,300).state.held,null);
  assert.throws(()=>step(initial,NaN));
  assert.throws(()=>step(initial,0,sound(1,200,2)));
});

test('input strength survives normalization and both signs stay within the temperament headroom',()=>{
  for(const polarity of [-1,1]){
    const start=create(.66,0,epoch);
    const response=(magnitude:number)=>{
      const opening=step(start,0,sound(1,450,-.2,polarity*magnitude));
      return step(opening.state,430).level-.66;
    };
    assert(Math.abs(response(1))>2*Math.abs(response(.3)));
    assert.equal(Math.sign(response(.8)),polarity);
    let s=start;
    for(let i=0;i<200;i++){
      s=step(s,500*i,sound(i,500*i+500,.13,polarity)).state;
      assert(s.baseline+s.excess<=1 && s.baseline+s.excess>=-1);
    }
  }
});
