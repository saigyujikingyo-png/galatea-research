/** Dynamic attention in a measured 2D camera space. Geometry allocates work separately from belief. */
import { REINSPECTION_MAX_AGE_MS, suggestReinspection } from '../../src/visual-reinspection.ts';
import type { ScreenSample } from '../../src/visual-reinspection.ts';
import { visualCrop } from '../../src/visual-glance-contract.ts';
import type { Frame, Point } from './motion-cloud.ts';
import { allocate, privateBudgets } from './allocation.ts';
import type { Rng } from './allocation.ts';

export type Geometry = 'straight' | 'bend' | 'neutral';
export type Envelope = Readonly<{ centre: Point; heading: number; along: number; across: number; bend: number }>;
type Motion = { last: ScreenSample; speed: number; heading: number; turn: number; error: number };
export type Track = Readonly<{ samples: readonly ScreenSample[]; motion: Motion; evidence: readonly number[] }>;
type Gaussian = Readonly<{ centre: Point; heading: number; along: number; across: number; mass: number }>;
export type Forecast = Readonly<{ envelope: Envelope; components: readonly Gaussian[]; geometry: Geometry; original: Point }>;
const initial = [.23, .22, .16, .16, .12, .11];
const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x));
const distance = (a: Point, b: Point) => Math.hypot(a.x-b.x, a.y-b.y);
const unit = (angle: number) => ({x: Math.cos(angle), y: Math.sin(angle)});

function trackMotion(samples: readonly ScreenSample[]): Motion {
  const last = samples.at(-1)!;
  let heading = 0, speed = 0, turn = 0, error = 0, previousDt = 0;
  for (let i = 1; i < samples.length; i++) {
    const a = samples[i-1]!, b = samples[i]!, dt = b.t-a.t;
    const speedNow = distance(a,b) / dt;
    const direction = speedNow > .015 ? Math.atan2(b.y-a.y, b.x-a.x) : heading;
    if (i > 1) {
      const predicted = { x: a.x+speed*dt*Math.cos(heading), y: a.y+speed*dt*Math.sin(heading) };
      error = .5 * error + .5 * Math.min(.16, distance(predicted,b));
      if (Math.min(speed, speedNow) > .035) {
        const delta = Math.atan2(Math.sin(direction-heading), Math.cos(direction-heading));
        const measured = clamp(2*delta/(dt+previousDt), -5, 5);
        turn = i === 2 ? measured : .40*turn+.60*measured;
      } else turn *= .5;
    }
    heading = direction; speed = Math.min(1.3,speedNow); previousDt = dt;
  }
  return { last, speed, heading:heading+turn*previousDt/2, turn, error };
}

/** Integrate velocity over a turn, with the straight limit included. */
function advance(m: Motion, ahead: number, rate: number, speedFactor = 1): Point {
  const halfAngle = rate*ahead/2;
  const chord = m.speed*speedFactor*ahead*(Math.abs(halfAngle) < 1e-6 ? 1 : Math.sin(halfAngle)/halfAngle);
  const axis = unit(m.heading+halfAngle);
  return { x:m.last.x+chord*axis.x, y:m.last.y+chord*axis.y };
}
function centres(m: Motion, ahead: number) {
  return [advance(m,ahead,0), advance(m,ahead,m.turn), advance(m,ahead,3.2), advance(m,ahead,-3.2),
    advance(m,ahead,0,0), advance(m,ahead,0,-.65)];
}
function age(mass: readonly number[], seconds: number) {
  const keep = 2**(-seconds/.75);
  return mass.map((p,i) => keep*p+(1-keep)*initial[i]!);
}
function observe(mass: readonly number[], means: readonly Point[], direct: Point, sigma: number, clutter: number) {
  const norm = 1/(2*Math.PI*sigma*sigma);
  const value = mass.map((p,i) => p*(clutter+(1-clutter)*norm*Math.exp(-.5*(distance(means[i]!,direct)/sigma)**2)));
  const sum = value.reduce((a,b) => a+b,0);
  return value.map(p => p/sum);
}

/** The owner supplies direct exposures from one identity and epoch. No caller action or random draw enters this update. */
export function prepareTrack(samples: readonly ScreenSample[], cameraMoving: boolean): Track | null {
  if (cameraMoving || samples.length < 2) return null;
  const recent = samples.slice(-8);
  for (const [i,s] of recent.entries()) {
    if (![s.x,s.y,s.t].every(Number.isFinite) || s.x < 0 || s.x > 1 || s.y < 0 || s.y > 1) return null;
    if (i > 0) {
      const dt = s.t-recent[i-1]!.t;
      if (dt < .025 || dt > .75) return null;
    }
  }
  let evidence = [...initial];
  for (let i = 2; i < recent.length; i++) {
    const previous = trackMotion(recent.slice(0,i)), actual = recent[i]!, dt = actual.t-previous.last.t;
    evidence = observe(age(evidence,dt),centres(previous,dt),actual,.014+.04*dt,.10);
  }
  return { samples:recent, motion:trackMotion(recent), evidence };
}
function section(m: Motion, h: number, mode: Geometry, focus: number): Envelope {
  if (mode !== 'bend') return { centre:advance(m,h,0), heading:m.heading, along:.13, across:.085, bend:0 };
  const radius = .085+.11*h+1.8*m.error;
  const stretch = 1+focus*.75*Math.min(1,m.speed/.35);
  return { centre:advance(m,h,m.turn), heading:m.heading+m.turn*h, along:radius*stretch, across:radius/stretch,
    bend:focus*clamp(m.turn*h*.55,-.85,.85) };
}

/** Unit-square coordinates are used for the examples. Screen direction only has meaning for a bound camera. */
export function forecast(track: Track, frame: Frame, cue: ScreenSample | null, mode: Geometry,
  updateDensity: boolean, focus = .75): Forecast | null {
  const m = track.motion, h = frame.t-m.last.t;
  if (!Number.isFinite(h) || h < 0 || h*1000 > REINSPECTION_MAX_AGE_MS || !Number.isFinite(focus) || focus < 0 || focus > 1) return null;
  const original = suggestReinspection(track.samples,frame);
  if (!original) return null;
  const means = centres(m,h);
  let mass = updateDensity ? age(track.evidence,h) : [...initial];
  if (updateDensity && cue && cue.t > m.last.t && cue.t <= frame.t && Number.isFinite(cue.x) && Number.isFinite(cue.y)) {
    const dt = cue.t-m.last.t;
    const atCue = observe(age(track.evidence,dt),centres(m,dt),cue,.065,.40);
    mass = age(atCue,frame.t-cue.t);
  }
  const turns = [0,m.turn,3.2,-3.2,0,0];
  const components = means.map((centre,i) => ({
    centre, heading:m.heading+h*turns[i]!, along:.018+.040*h+.7*m.error, across:.014+.030*h+.6*m.error, mass:mass[i]!,
  }));
  return { envelope:section(m,h,mode,focus), components, geometry:mode, original:original.gaze };
}

function local(p:Point, centre:Point, heading:number) {
  const x=p.x-centre.x, y=p.y-centre.y, axis=unit(heading);
  return { u:x*axis.x+y*axis.y, v:-x*axis.y+y*axis.x };
}
/** v -> v - bend*u^2 is a unit-Jacobian shear in standardized local coordinates. */
export function attentionKernel(envelope:Envelope,p:Point): number {
  const co = local(p,envelope.centre,envelope.heading);
  const u=co.u/envelope.along, v=co.v/envelope.across-envelope.bend*u*u;
  return Math.exp(-.5*(u*u+v*v));
}
export function densityAt(f:Forecast,p:Point): number {
  return f.components.reduce((sum,g) => {
    const {u,v}=local(p,g.centre,g.heading);
    return sum+g.mass*Math.exp(-.5*((u/g.along)**2+(v/g.across)**2))/(2*Math.PI*g.along*g.across);
  },0);
}

const offsets=[[0,0,.5],[2,0,.125],[-2,0,.125],[0,2,.125],[0,-2,.125]] as const;

/** Five moment-matching quadrature points per moving state, used by both attention consumers. */
function quadrature(g:Gaussian, f:Forecast) {
  const axis=unit(g.heading);
  return offsets.map(([u,v,w]) => {
    const location={x:g.centre.x+u*g.along*axis.x-v*g.across*axis.y,y:g.centre.y+u*g.along*axis.y+v*g.across*axis.x};
    const mask=f.geometry==='neutral' ? 1 : attentionKernel(f.envelope,location);
    return {location,mass:g.mass*w,attendedMass:g.mass*w*mask};
  });
}

/** Distribute a finite internal budget. Repeated visits can permit private expansion without supplying an observation. */
export function planFieldRehearsal(f:Forecast, budget:number, rng:Rng) {
  const p=f.components.map(g=>g.mass);
  const weights=f.components.map(g=>quadrature(g,f).reduce((sum,point)=>sum+point.attendedMass,0));
  const visits=allocate(weights.some(w=>w>0) ? weights : p,budget,'residual',rng);
  return { visits, privateSteps:privateBudgets(p,visits,0) };
}

/** Pick one existing-size crop for the specified purpose. */
export function gazeForField(f:Forecast, frame:Pick<Frame,'width'|'height'>, goal:'focus'|'reacquire' = 'focus') {
  const points: { location:Point; mass:number; attendedMass:number }[] = [];
  const gazes: Point[] = [f.original,...f.components.map(g=>g.centre)];
  for (const [i,g] of f.components.entries()) {
    for (const earlier of f.components.slice(0,i)) {
      gazes.push({x:(g.centre.x+earlier.centre.x)/2,y:(g.centre.y+earlier.centre.y)/2});
    }
    points.push(...quadrature(g,f));
  }
  let best=f.original, bestScore=-1, bestAttended=-1, bestDistance=Infinity;
  for (const candidate of gazes) {
    const gaze={x:clamp(candidate.x,0,1),y:clamp(candidate.y,0,1),zoom:4 as const};
    const crop=visualCrop(frame.width,frame.height,gaze);
    let coverage=0, attended=0;
    for (const point of points) {
      const x=point.location.x*(frame.width-1), y=point.location.y*(frame.height-1);
      if (x>=crop.x && x<crop.x+crop.width && y>=crop.y && y<crop.y+crop.height) {
        coverage+=point.mass;
        attended+=point.attendedMass;
      }
    }
    // A deliberate search ranks predicted coverage first. In a tie, keep the current direction of attention.
    const score=goal==='reacquire' ? coverage : attended;
    const d=distance(gaze,f.original), tie=Math.abs(score-bestScore)<=1e-12;
    const preferDirection=attended>bestAttended+1e-12 ||
      (Math.abs(attended-bestAttended)<=1e-12 && d<bestDistance);
    if (score>bestScore+1e-12 || (tie && preferDirection)) {
      best=gaze; bestScore=score; bestAttended=attended; bestDistance=d;
    }
  }
  return {x:best.x,y:best.y,zoom:4 as const};
}
