/** Trusted CP1 assembly of the original measured Body owner and control engine.
 * No sensor, health estimate, model request or sleep decision is manufactured here. */
import type { BodyLoadState } from './body-load-dynamics.ts';
import type { BodyChoiceContextConfig } from './body-choice-context.ts';
import type { CognitiveBodyControlConfig } from './cognitive-cycle-runtime.ts';
import type { CoreBodyControlAdvance } from './core-body-control.ts';
import type { NativeEdgeBodyState } from './perceptual-cycle.ts';
import { processClock } from './passive-time.ts';

export type Cp1BodyConfig = Readonly<{
  choiceChannelId: string;
  inputs: readonly Readonly<{ channelId: string; direction: 'increasing' | 'decreasing' }>[];
  profile: CognitiveBodyControlConfig['profile']; numerics: CognitiveBodyControlConfig['numerics'];
  /** Declared engineering initial conditions, never inferred from an absent sample. */
  initial: Omit<BodyLoadState, 'atSeconds'>;
}>;
export function assembleCp1Body(native: NativeEdgeBodyState, bodyId: string, input: Cp1BodyConfig) {
  const c = structuredClone(input), channel = native.channels.find(x => x.id === c.choiceChannelId);
  if (!channel || c.inputs.length === 0) throw new Error('CP1_BODY_CONFIG');
  const inputs = c.inputs.map(x => {
    const channel = native.channels.find(ch => ch.id === x.channelId);
    if (!channel || !['increasing','decreasing'].includes(x.direction)) throw new Error('CP1_BODY_CONFIG');
    return Object.freeze({ channel, direction: x.direction });
  });
  const bodyChoice: BodyChoiceContextConfig = Object.freeze({ purpose:'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE',
    owner:native.owner, expected:native.expected, channel, clock:processClock });
  const cognitive: CognitiveBodyControlConfig = Object.freeze({ inputs:Object.freeze(inputs), profile:c.profile,
    numerics:c.numerics, initialState:{...c.initial,atSeconds:0}, startAtFirstSample:true,
    linkBody:{bodyId,deviceId:native.expected.deviceId},send:native.send });
  let atMs:number|null=null;
  function synchronize(host:Readonly<{advanceBodyControl(i:Readonly<{fromMs:number;toMs:number}>):CoreBodyControlAdvance}>):CoreBodyControlAdvance {
    const snapshot=native.owner.snapshot();
    const unavailable=(reason:string):CoreBodyControlAdvance=>({status:'unavailable',reason,state:null});
    if(atMs===null){
      if(native.read().sourceStatus!=='observed'||inputs.some(x=>snapshot.channels.find(r=>r.channel.id===x.channel.id)?.validity!=='VALID_AT_AS_OF'))
        return unavailable('awaiting-first-body-sample');
      const start=snapshot.asOfMonotonicMs;
      const initial=host.advanceBodyControl({fromMs:start,toMs:start});
      if(initial.status!=='advanced')return initial;
      atMs=start;
    }
    const now=processClock();
    const result=host.advanceBodyControl({fromMs:atMs,toMs:now});
    if(result.status==='advanced')atMs=now;
    return result;
  }
  return Object.freeze({bodyChoice,cognitive,synchronize});
}
