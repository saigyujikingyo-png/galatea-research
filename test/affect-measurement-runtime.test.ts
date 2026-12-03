import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Weights } from '../src/affect-live-network-n2.ts';
import { collectNativeLoopScene } from '../research/affect-live-n2/native-loop.ts';
import type { NativeLoopScenario, NativeLoopStep } from '../research/affect-live-n2/native-loop.ts';
const START=1_000_000;
function weights(): LiveNetworkN2Weights {
 const shape={hidden:1,projection:1,layers:1 as const,gainMode:'fixed' as const};
 const layout=liveNetworkN2TensorLayout(shape),last=layout.at(-1)!;
 const bytes=Buffer.alloc(4*(last.offset+last.length));
 for(const x of layout){
  if(x.name.endsWith('tauMs'))bytes.writeFloatLE(30000,x.offset*4);
  if(x.name==='layers.0.bias_ih')bytes.writeFloatLE(Math.atanh(.8),(x.offset+2)*4);
  if(x.name==='heads.weight')for(let i=0;i<x.length;i++)bytes.writeFloatLE(2,(x.offset+i)*4);
 }
 const sha=createHash('sha256').update(bytes).digest('hex');
 return loadLiveNetworkN2({format:'affect-live-n2',...shape,measurementProfile:'source-sample-v1',weightsSha256:sha,
  sourceVersions:{native19:'core-native19/1',B12:'synthetic-B12',D6:'synthetic-D6',E64:'disabled'},e64Binding:null},bytes,sha);
}
const decide=(at:number,id:string):NativeLoopStep=>({kind:'decide',id,atMs:START+at,
 decision:{version:5,z:{THINK:-4,RECALL:-4,SPEAK:-4,ASK:-4,ACT:-4,REST:-4,SILENT:4},payloads:{}},
 outcome:{dispatch:'handed_over',playbackStartAfterMs:null,terminalAfterMs:null,terminal:null}});
const sample=(at:number,id:string,sampleSeq:number):NativeLoopStep=>({kind:'features',id,atMs:START+at,
 sampleStartMs:START+1000,sampleEndMs:START+1000,sourceHeardId:null,
 groups:{D6:{values:Array<number>(6).fill(.2),mask:Array<boolean>(6).fill(true),sourceVersion:'synthetic-D6',
 measurement:{sourceEpoch:'synthetic-producer',sampleSeq}}}});
async function run(t:TestContext,name:string,extra:readonly NativeLoopStep[]=[],w=weights()){
 const directory=join(mkdtempSync(join(tmpdir(),'measurement-runtime-')),name);
 t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
 const scene:NativeLoopScenario={format:'affect-native-loop/1',sceneId:name,familyId:'synthetic-measurement',split:'train',
 startMs:START,endMs:START+5000,schedule:[{kind:'heard',id:'heard',atMs:START+500,sampleStartMs:START+400,sampleEndMs:START+500,text:'SYNTHETIC'},sample(1000,'first',1),decide(2000,'one'),...extra,decide(4000,'two')]};
 return collectNativeLoopScene(scene,{directory,arm:{mode:'n2',weights:w}});
}
function trace(r:Awaited<ReturnType<typeof run>>,index:number){return r.decisions[index]!.result.observation!.diagnostic!.decision!.affect!;}
test('actual original Host selects the loaded measurement profile; cached retransmission equals quiet decay',async t=>{
 const quiet=await run(t,'quiet'),cached=await run(t,'cached',[sample(3000,'cached',1)]);
 for(const r of [quiet,cached]){
  assert.equal(r.receipt.nativeCalls,2);assert.equal(r.receipt.actualSends,0);
  assert(r.decisions.every(d=>d.result.observation!.selectedOption==='SILENT'));
  assert.equal(trace(r,0).source,'network');assert.equal(trace(r,1).source,'network');
  assert.equal(trace(r,0).fallback,null);assert.equal(trace(r,1).fallback,null);
 }
 assert.deepEqual(trace(cached,0).predictions,trace(quiet,0).predictions);
 assert.deepEqual(trace(cached,1).predictions,trace(quiet,1).predictions);
});
test('a genuinely new measurement with equal numeric values still advances the original Host network',async t=>{
 const quiet=await run(t,'quiet-new'),next=await run(t,'new',[sample(3000,'next',2)]);
 assert.equal(trace(next,1).source,'network');assert.notDeepEqual(trace(next,1).predictions,trace(quiet,1).predictions);
});
test('a forged n2 handle cannot expose a measurement-profile getter before native identity validation',async t=>{
 let reads=0;const w=Object.defineProperty({},'measurementProfile',{get(){reads++;throw Error('MUST_NOT_READ');}}) as LiveNetworkN2Weights;
 const r=await run(t,'forged',[],w);assert.equal(reads,0);assert.equal(trace(r,0).source,'neutral');assert.equal(trace(r,0).weightsSha256,null);
});
