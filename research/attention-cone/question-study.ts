import { choose, randomStream } from './allocation.ts';
import { proposeInspection } from './inspection.ts';
import { prepareMotionCloud, selectMotionGaze } from './motion-cloud.ts';

const rng = randomStream(6259487), episodes = 2048, absence = .12;
const frame = { width: 640, height: 480, t: 10.3 };
const makeStats = () => ({ episodes: 0, looks: 0, visible: 0, inCrop: 0, inCropDetected: 0, detections: 0, noMatch: 0,
  falseAbsent: 0, realizedBits: 0 });
type Stats = ReturnType<typeof makeStats>;
const all = { coverage: makeStats(), inspect: makeStats(), abstain: makeStats() };
const shared = { coverage: makeStats(), inspect: makeStats() };
function record(s: Stats, action: number | null, truth: number, missing: boolean, p: number[],
  mask: readonly (readonly number[])[], likelihood: number[][], physical: number) {
  s.episodes++; s.visible += Number(!missing); s.noMatch += Number(missing);
  if (action === null) return;
  s.looks++;
  const inCrop = !missing && mask[action]![truth] === 1;
  const rates = likelihood[action]!, detected = physical < rates[truth]!;
  s.inCrop += Number(inCrop); s.inCropDetected += Number(inCrop && detected);
  s.detections += Number(detected); s.falseAbsent += Number(missing && detected);
  const chance = rates.reduce((sum, r, i) => sum + p[i]! * (detected ? r : 1-r), 0);
  s.realizedBits += Math.log2((detected ? rates[truth]! : 1-rates[truth]!) / chance);
}
for (let i = 0; i < episodes; i++) {
  const angle = 2*Math.PI*rng(), step = .035+.17*rng(), x = .4+.2*rng(), y = .4+.2*rng();
  const dx = step*Math.cos(angle), dy = step*Math.sin(angle);
  const past = [-2,-1,0].map(k => ({x:x+k*dx, y:y+k*dy, t:10+.30*k}));
  const cloud = prepareMotionCloud(past, frame, null, false)!;
  const p = [...cloud.probabilities.map(mass => (1-absence)*mass), absence];
  const likelihood = cloud.coverage.map(mask => [...mask.map(inView => inView ? .85 : .10), .10]);
  const covering = selectMotionGaze(cloud);
  const cover = cloud.centres.findIndex(pt => pt.x === covering.x && pt.y === covering.y);
  const question = proposeInspection(p, likelihood, .10);
  const inspect = question?.action ?? null;
  // Only now reveal a source state and an independently sampled observation for evaluation.
  const truth = choose(p, rng()), missing = truth === p.length-1, measured = rng();
  record(all.coverage,cover,truth,missing,p,cloud.coverage,likelihood,measured);
  record(all.inspect,inspect,truth,missing,p,cloud.coverage,likelihood,measured);
  record(all.abstain,null,truth,missing,p,cloud.coverage,likelihood,measured);
  if (inspect !== null) {
    record(shared.coverage,cover,truth,missing,p,cloud.coverage,likelihood,measured);
    record(shared.inspect,inspect,truth,missing,p,cloud.coverage,likelihood,measured);
  }
}
process.stdout.write(JSON.stringify({ synthetic: true, episodes, noAnswerPrior: absence, all, shared })+'\n');
