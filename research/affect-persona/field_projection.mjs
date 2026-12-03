import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { loadLiveNetwork, readLiveNetwork, startLiveNetwork } from '../../src/affect-live-network.ts';
import { fitExpressionDirections, expressionCoordinates } from '../../src/affect-expression-directions.ts';
import { createWakingNativeForecast } from '../../src/waking-native-forecast.ts';

const [manifestFile,weightsFile,output] = process.argv.slice(2);
const raw = readFileSync(weightsFile), digest = createHash('sha256').update(raw).digest('hex');
const w=loadLiveNetwork(JSON.parse(readFileSync(manifestFile,'utf8')),raw,digest), basis=fitExpressionDirections(w);
assert(basis);
const counters={current:[0,0],inverse:[0,0],permutedCoordinates:[0,0]};
let seed=96731;
const rnd=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32;};
const kinds=['not_found','addressed','failed','interrupted','startle','own_speech'];
for(let family=0;family<54;family++){
  const events=[];let end=0;
  for(let j=0;j<1+family%7;j++){end+=Math.floor(450+8300*rnd());
    events.push({kind:kinds[Math.floor(kinds.length*rnd())],tMs:end});}
  const prev=readLiveNetwork(w,startLiveNetwork(w,0),end,events).session;
  end+=Math.floor(250+3000*rnd());
  const states=['own_speech','addressed','interrupted'].map(kind=>readLiveNetwork(w,prev,end,[{kind,tMs:end}]).session);
  for(const [arm,transform] of Object.entries({current:h=>h,inverse:h=>h.map(x=>-x),
    permutedCoordinates:h=>h.map((_,i)=>h[(5*i+3)%h.length])})){
    const coords=states.map(s=>expressionCoordinates(basis,transform(s.hidden)));
    if(coords[1][0]>coords[0][0])counters[arm][0]++;
    if(coords[2][1]>coords[1][1])counters[arm][1]++;
  }
}
const make=()=>createWakingNativeForecast({weights:w,wake:()=>({sinceMs:0,generation:1,current:()=>true}),expressionDirections:true});
const owner=make();const elapsed=[];
const event=(kind,at)=>{owner.consume({events:[{kind,tMs:at}],asOfMs:at,overflow:false});
  const p=owner.capture(at)?.expression?.(at); return p??null;};
for(let i=1;i<=8;i++) elapsed.push(event('addressed',i*1500));
const unexpected=event('interrupted',13000);
const quiet=owner.capture(700000)?.expression?.(700000)??null;
const recovered=event('addressed',701000);
const strength=p=>Math.hypot(p?.rate??0,p?.energy??0);
const amplitude=elapsed.map(strength);
assert(quiet===null && amplitude[0]>0 && amplitude[7]<amplitude[0] && strength(recovered)>amplitude[7]);
const result={weightsSha256:digest,hidden:w.hidden,testFamilies:54,counts:counters,fitMatchedPairsPerAxis:12,
  basisCorrelation:basis.cross/Math.sqrt(basis.addressedNorm*basis.interruptedNorm),
  controlledOutcome:'same committed words, relative rate and energy; human meaning is unmeasured',
  repeatedAddressed:elapsed,firstMagnitude:amplitude[0],lastMagnitude:amplitude[7],unexpected,quiet,recovered,
  recoveredMagnitude:strength(recovered)};
writeFileSync(output,JSON.stringify(result,null,2)+'\n',{flag:'wx'});console.log(JSON.stringify(result));
