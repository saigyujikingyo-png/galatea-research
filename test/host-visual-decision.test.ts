import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import { spawnSync } from 'node:child_process';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { COGNITIVE_DECISION_V5, COGNITIVE_DECISION_V5_RESPONSE_FORMAT } from '../src/cognitive-effector-decision.ts';
import { bindCognitiveCycleHttpBudget, captureCognitiveCycleSetupConfig, createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { createPersistentExactCounter } from '../src/cp1-token-counter.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { RAW_IMAGE_INPUT_PROFILE } from '../src/raw-image-content.ts';
import { COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT } from '../src/visual-glance-decision.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { actionValueV2TensorLayout, loadActionValueV2 } from '../src/cognitive-action-value-v2.ts';
import { emptySlots, until, WHO } from './fixtures/text-instance-launcher-child.ts';

const B='synthetic-visual-body', S='synthetic-session', C='synthetic-camera-clock';
const neutral={explorationTemperature:.5,proactiveThreshold:.5,restBias:.5,verbosity:.5,riskAversion:.5};
const wire=(option:DecisionOption,payloads:Record<string,unknown>={})=>JSON.stringify({version:5,
  z:Object.fromEntries(DECISION_OPTIONS.map(o=>[o,o===option?4:-4])),payloads});
const sha=(v:string|Uint8Array)=>createHash('sha256').update(v).digest('hex');
function jpeg(w=384,h=216){return 'data:image/jpeg;base64,'+Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,
  255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');}

// Synthetic text counts only; the image path uses the original stdlib child and local /tokenize protocol.
// No official tokenizer/model, pixel decoder, camera or social peer is contacted by this fixture.
function mockTextWorker(t:TestContext){const Original=workerThreads.Worker;
  class TextWorker extends Original{constructor(filename:string|URL,options?:WorkerOptions){
    const text=String(filename).endsWith('/token-counter.mjs');
    super(text?`const{parentPort,workerData}=require('node:worker_threads');const state=new Int32Array(workerData.control);
parentPort.on('message',m=>{if(m.kind==='close'){parentPort.close();return;}Atomics.store(state,1,31);Atomics.store(state,2,m.id);Atomics.store(state,0,1);Atomics.notify(state,0);});`:filename,
      text?{eval:true,workerData:options?.workerData,resourceLimits:{maxOldGenerationSizeMb:16}}:options);
  }}
  const mock=t.mock.method(workerThreads,'Worker',TextWorker);syncBuiltinESMExports();
  t.after(()=>{mock.mock.restore();syncBuiltinESMExports();});
}
async function tokenServer(t:TestContext){const worker=new workerThreads.Worker(`const{parentPort}=require('node:worker_threads');const http=require('node:http'),crypto=require('node:crypto');let seen=[];
const server=http.createServer((req,res)=>{let raw='';req.on('data',b=>raw+=b);req.on('end',()=>{const r=JSON.parse(raw);seen.push({path:req.url,model:r.model,kwargs:r.chat_template_kwargs,
sha:crypto.createHash('sha256').update(JSON.stringify(r.messages)).digest('hex')});res.setHeader('Content-Type','application/json');res.end(JSON.stringify({count:20,tokens:Array.from({length:20},(_,i)=>i),max_model_len:16384,token_strs:null}));});});
parentPort.on('message',m=>{if(m==='read')parentPort.postMessage(seen);else if(m==='close')server.close(()=>parentPort.close());});server.listen(0,'127.0.0.1',()=>parentPort.postMessage(server.address().port));`,
  {eval:true,resourceLimits:{maxOldGenerationSizeMb:16}});
  const port=await new Promise<number>((resolve,reject)=>{worker.once('message',resolve);worker.once('error',reject);});
  t.after(async()=>{const exit=new Promise<void>(resolve=>worker.once('exit',()=>resolve()));worker.postMessage('close');await exit;});
  return {endpoint:`http://127.0.0.1:${port}/tokenize`,read:()=>new Promise<{path:string;model:string;kwargs:unknown;sha:string}[]>(resolve=>{worker.once('message',resolve);worker.postMessage('read');})};
}
function valuePair(physiology=true){const shape={hidden:1,projection:1,layers:1 as const,gainMode:'fixed' as const,
    ...(physiology?{physiologyProfile:'P16-v1' as const}:{}),visualProfile:'V12-frame-v1' as const};
  const layout=liveNetworkN2TensorLayout(shape),bytes=Buffer.alloc(4*layout.reduce((n,x)=>n+x.length,0));
  for(const x of layout)for(let i=0;i<x.length;i++)bytes.writeFloatLE(x.name.endsWith('.tauMs')?60000:x.name==='groups.V12.weight'&&i===0?1:x.name==='layers.0.weight_ih'&&i>=2?1:!physiology&&x.name==='heads.weight'?2:0,4*(x.offset+i));
  const manifest={format:'affect-live-n2',...shape,measurementProfile:'source-sample-v1',...(physiology?{physiologyMaxAgeMs:30000}:{}),weightsSha256:sha(bytes),e64Binding:null,
    sourceVersions:{native19:'core-native19/1',B12:'disabled-B12',D6:'disabled-D6',E64:'disabled-E64',...(physiology?{P16:'core-physiology/1'}:{}),V12:'edge-visual-features/1'}};
  const backbone=loadLiveNetworkN2(manifest,bytes,sha(bytes));if(!physiology)return{backbone,value:null};
  const profile='future-goals-20m-v1' as const,vl=actionValueV2TensorLayout(1,1,profile),vb=Buffer.alloc(4*vl.reduce((n,x)=>n+x.length,0));
  vb.writeFloatLE(.9,4*vl.find(x=>x.name==='out.bias')!.offset);
  const options=['SPEAK','ACT','REST','SILENT'];
  const value=loadActionValueV2({format:'cognitive-action-value-v2',hidden:1,bottleneck:1,goalSchema:'task-goal4-v1',candidateProfile:'act-kind-v1',
    taskTarget:{kind:'same-goal-monte-carlo',halfLifeMs:60000,targetScale:1},physiologyTarget:{kind:'continuous-physiology-v1',halfLifeMs:1200000,horizonMs:2400000,targetScale:2},
    supportedTaskOptions:options,supportedPhysiologyOptions:options,continuationTaskProfile:profile,supportedContinuationOptions:options,
    backbone:{format:'affect-live-n2',weightsSha256:sha(bytes),manifestSha256:sha(JSON.stringify(manifest)),physiologyProfile:'P16-v1'},weightsSha256:sha(vb)},vb,sha(vb));
  return {backbone,value};
}
type Options={visual?:boolean;eyes?:'open'|'closed';counter?:'off'|'medium'|'high'|'missing'|'wrapped';mismatch?:'model'|'endpoint'|'profile';
  thinking?:'off'|'high';attenuate?:boolean;values?:boolean;visualOnly?:boolean;expire?:boolean};
async function fixture(t:TestContext,options:Options={}){
  const root=mkdtempSync(join(tmpdir(),'host-visual-'));mkdirSync(join(root,'journal'));
  writeFileSync(join(root,'INDEX.json'),JSON.stringify({synthetic:true,modelCalls:0,media:false,retained:true}));t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+root);
  const edge=createManualLiveChoiceClock(100),wall=createManualLiveChoiceClock(100000),mono=createManualLiveChoiceClock(1000);
  const sent:EffectorCommand[]=[],posts:string[]=[],replies:string[]=[];let retained=0,seq=1,selfReads=0;
  const visual=options.visual!==false;
  const perception=createPerceptualCycle({instanceDirectory:join(root,'journal'),journalId:'visual-host-journal',body:{body_id:B,label:'Synthetic body'},
    clock:edge.read,monotonic:edge.read,observationVersion:'V2',affectNetwork:'n2',physiology:true,
    eyes:{clock:C,motion_threshold:{value:.1,source:'synthetic'}},...(visual?{visualGlance:{version:'visual-glance/2' as const,reflex:'REPORT_ONLY' as const}}:{}),
    send(command){sent.push(command);return 'handed_over';}});
  assert.equal(perception.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:B,session:S,seq:seq++,nonce:perception.probe().nonce,clocks:{[C]:100}}).outcome,'ADMITTED');
  assert.equal(perception.receive({iface:'edge-perception/0.4',kind:'sensory_status',sense:'camera',body_id:B,session:S,seq:seq++,state:options.eyes??'open',frame_ready:true,
    action:null,nonce:null,why:null,t:100,clock:C}).outcome,'ADMITTED');
  const authority=LocalSqliteAuthority.create({directory:join(root,'authority'),authorityId:'visual-authority',custodyDomain:'synthetic-custody'});
  const vault=AnchoredVault.create({directory:join(root,'vault'),vaultId:'visual-vault',identity:'synthetic-visual',storageDomain:'synthetic-store',authority,keys:generateKeySet()},16,{clock:{wall:wall.read,monotonic:mono.read}});
  const scope=vault.store.ensureScope(WHO),run=vault.store.beginRun(vault.store.scope(scope.id));
  const memory=createLinuxMemoryAdmission({minimumAvailableBytes:1024,maxSampleAgeMs:1000},{platform:'linux',clock:mono.read,readMeminfo:()=> 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n'});
  const server=await tokenServer(t);mockTextWorker(t);
  const launcher = process.env.CP1_IMAGE_COUNTER_PYTHON ?? (process.platform === 'win32' ? 'python' : 'python3');
  const probe = spawnSync(launcher, ['-I', '-B', '-c',
    'import json, platform, sys; print(json.dumps([sys.executable, platform.python_version()]))'],
    { encoding: 'utf8', timeout: 5000, windowsHide: true });
  assert.equal(probe.status, 0);
  // Reuse the probed interpreter when the image worker starts with its minimal environment.
  const [pythonPath, pythonVersion] = JSON.parse(probe.stdout) as [string, string];
  assert.ok(isAbsolute(pythonPath));
  const counter=createPersistentExactCounter({pythonPath,assetRoot:'unused-synthetic-text-worker',runtime:{python:pythonVersion,tokenizers:'unused',jinja2:'unused',markupsafe:'unused'}},
    options.counter==='high'?'high':options.counter==='medium'?'medium':'off',options.counter==='missing'?{}:{imageTokenization:{endpoint:options.mismatch==='endpoint'?'http://127.0.0.1:1/tokenize':server.endpoint,
      model:options.mismatch==='model'?'other-model':'synthetic-visual',maxModelLen:16384,timeoutMs:3000}});
  const http:RawTextHttpConfig={endpoint:server.endpoint.replace('/tokenize','/v1/chat/completions'),model:'synthetic-visual',protocol:'openai-chat-completions',maxTokens:256,
    requestRecipe:{kind:'nemotron-3.5-vllm-text-v1',thinking:options.thinking??'off',temperature:0,topP:1},...(options.mismatch==='profile'?{}:{imageInputProfile:RAW_IMAGE_INPUT_PROFILE})};
  const raw=createRawTextHttpPortWithDiagnostics(http,{fetch:(async(_url,init)=>{posts.push(String(init?.body));assert(replies.length);return new Response(JSON.stringify({choices:[{index:0,message:{role:'assistant',content:replies.shift()},finish_reason:'stop'}]}),{headers:{'content-type':'application/json'}});}) as typeof fetch}).port;
  const worker=createAnchoredLiveChoiceWorker({vault,raw,memory,limits:{total:16,hourly:16,daily:16},clock:mono.read});
  const service=createChatHttpService({publicOrigin:'https://visual.synthetic.invalid',sender:{id:'synthetic-sender',displayName:'Synthetic'},channel:{id:'synthetic-channel',displayName:'Synthetic'},clock:{wall:wall.read,monotonic:mono.read}});
  const self=createSubjectSelfModelCore({identity:{coreId:'visual-self',scopeIdentity:WHO,primaryLanguage:'en',facts:[]}}),pair=options.values||options.visualOnly?valuePair(!options.visualOnly):null;
  const initial:CognitiveCycleConfig={context:{strategy:'structured',maxInputTokens:16384,maxMessageBytes:131072,tokenizerId:'synthetic-text-and-original-image-protocol',
    countMessages:options.counter==='wrapped'?messages=>counter.countMessages(messages):counter.countMessages},self:()=>{selfReads++;if(options.expire&&selfReads===1)edge.advanceTo(106);return self.context({kind:'identity'});},
    perception:perception.port,situated:{version:'situated-v1',channels:{voice:true,text:true},declared:[]},...(visual?{visualGlance:true}:{}),
    diagnostics:{version:'V2',maxBytes:131072},decision:{parameters:{...MODEL_ONLY_DECISION_POLICY,selection:'top'},seed:11,
      read:()=>({modulation:neutral,initiative:false}),...(pair===null?{}:{affect:{mode:'network-n2',weights:pair.backbone,usePredictedModulation:false}})},
    ...(pair?.value==null?{}:{actionValueV2:{weights:pair.value,goal:()=>({id:'synthetic-goal',revision:0,values:[1,0,1,0]})}}),
    commitments:{read:()=>[],current:()=>true,retain:()=>{retained++;}},
    ...(options.attenuate?{metacognition:{model:{version:'cognitive-current-raw-paired-v1',confidence:{schema:'memory-confidence-query-v1',scope:'native-4',centers:[.5,.5,.5,.5,.5],coefficients:null,trainingFamilies:[],labeledRows:0,unknownLabels:0},
      loss:{unsupported:1,abstain:.25},baseline:{model:http.model,maxTokens:256,requestRecipe:http.requestRecipe!},trainingFamilies:[],
      arms:[{arm:{id:'synthetic-off-64',maxTokens:64,thinking:'off'},gain:{coefficients:[1,...Array(16).fill(0)],scale:1},
        costDifference:{calls:null,tokens:null,latencyMs:null},costCounts:{calls:0,tokens:0,latencyMs:0},pairs:1,identifiedPairs:1}]},costWeights:{calls:0,tokens:0,latencyMs:0},perCallTokenCap:256}}:{})};
  const bound=bindCognitiveCycleHttpBudget(initial,http);
  // Original launcher does these copies/self substitution; private counter provenance must survive them.
  const config={...captureCognitiveCycleSetupConfig(bound),self:initial.self} as CognitiveCycleConfig;
  const host=createAnchoredPublishedMemoryLiveDeliveryHost({worker,run,identity:WHO,service,route:{lease:'visual-route',senderId:'synthetic-sender',channelId:'synthetic-channel',decide:true,takeInput:true,express:true},
    contextGrant:{purpose:'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',refs:[],read:true,choiceUse:true,disclosure:'BOUND_ROUTE'},timeoutMs:8000,clock:mono.read,cognitiveCycle:config});
  t.after(async()=>{host.close();perception.close();service.owner.close();memory.close();vault.close();authority.close();await counter.close();});
  const addFrame=()=>{const dispatch=perception.port.commit({requestId:'preexisting-original-look',snapshot:perception.port.capture(),action:{kind:'visual',action:{action:'LOOK'}},selectedOption:'ACT',validateBeforeSend:()=>true});
    assert.equal(dispatch.commands[0]?.kind,'LOOK');const command=sent.at(-1) as VisualCommand,crop=visualCrop(640,480,command.gaze);
    assert.equal(perception.receive({iface:'visual-glance/2',kind:'look_result',body_id:B,session:S,seq:seq++,action:command.action,nonce:command.nonce,status:'seen',why:null,t:100,clock:C,gaze:command.gaze,
      frame:{source:'synthetic',sourceEpoch:'capture-epoch',sampleSeq:1,t:100,clock:C,width:640,height:480},crop,
      features:{sourceVersion:'edge-visual-features/1',sourceEpoch:'capture-epoch',sampleSeq:1,values:[.8,0,.2,0,.5,.3,.1,-.5,.5,0,0,crop.width*crop.height/(640*480)],
        known:[true,false,true,false,true,true,true,true,true,true,true,true]},lightReference:null,
      images:[{type:'image_url',image_url:{url:jpeg()}},{type:'image_url',image_url:{url:jpeg(448,448)}}]}).outcome,'ADMITTED');};
  const sources:CognitiveNativeSources={run,asOf:100000,refs:[],dependencyRefs:[],memories:[],current:()=>true,timeCurrent:()=>true,complete:()=>{throw Error('UNUSED');}};
  return {root,host,config,perception,posts,sent,server,counter,raw,addFrame,sources,get retained(){return retained;},
    async call(id:string,answer=wire('SILENT')){replies.push(answer);const result=await host.considerCognitive({requestId:id,selection:host.select(emptySlots())});await until(()=>!host.snapshot().actualPending);return result;}};
}

test('real Host visual ACT dispatches original LOOK, never RETAIN; unsupported Q subtype is unavailable for the whole call',async t=>{
  const f=await fixture(t,{values:true});const before=await f.call('ordinary-before-look');assert.equal(before.kind,'SELECTED');
  assert.equal(before.observation?.diagnostic?.decision?.actionValueV2?.source,'learned-candidate-value');
  const result=await f.call('look',wire('ACT',{ACT:{action:'LOOK',gaze:{x:.5,y:.5,zoom:2}}}));
  assert.equal(result.kind,'SELECTED');assert.equal(result.kind==='SELECTED'&&result.option,'ACT');assert.equal(f.sent.at(-1)?.kind,'look');assert.equal(f.retained,0);
  const trace=result.observation?.diagnostic?.decision;assert.equal(trace?.mask.ACT,true);assert.equal(trace?.actionValueV2?.source,'unavailable');assert.equal(trace?.actionValueV2?.values,null);assert.deepEqual(trace?.actionValueV2?.candidates,[]);
  assert.equal(f.posts.length,2);assert.equal(JSON.stringify(JSON.parse(f.posts[1]!).response_format),JSON.stringify(COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT));
});

test('native unavailable action is masked and legacy no-opt-in retains original prompt/schema',async t=>{
  const blocked=await fixture(t,{eyes:'closed'});const result=await blocked.call('blocked-look',wire('ACT',{ACT:{action:'LOOK'}}));
  assert.equal(result.observation?.diagnostic?.decision?.mask.ACT,false);assert.equal(blocked.sent.length,0);assert.equal(blocked.retained,0);
  const old=await fixture(t,{visual:false});const plain=await old.call('old-silent');assert.equal(plain.kind,'SELECTED');
  const body=JSON.parse(old.posts[0]!);assert.equal(body.messages[0].content,COGNITIVE_DECISION_V5);assert.equal(JSON.stringify(body.response_format),JSON.stringify(COGNITIVE_DECISION_V5_RESPONSE_FORMAT));
  assert.equal(body.messages.some((m:{content:unknown})=>typeof m.content!=='string'),false);
});

test('same native frame enters exactly one original main request, exact effective-thinking count and image-safe diagnostics',async t=>{
  const f=await fixture(t,{thinking:'high',counter:'off',attenuate:true});f.addFrame();
  const first=await f.call('image-once');assert.equal(first.kind,'SELECTED');assert.equal(f.posts.length,1);
  const body=JSON.parse(f.posts[0]!),pair=body.messages.filter((m:{content:unknown})=>typeof m.content!=='string');assert.equal(pair.length,1);assert.equal(pair[0].content.length,3);
  assert(body.messages.some((m:{content:unknown})=>typeof m.content==='string'&&m.content.includes('this moment carries one panorama')));
  assert.equal(body.max_tokens,64);assert.deepEqual(body.chat_template_kwargs,{enable_thinking:false,medium_effort:false});
  const counted=await f.server.read();assert.equal(counted.length,1);assert.equal(counted[0]!.sha,sha(JSON.stringify(body.messages)));
  assert.deepEqual(counted[0]!.kwargs,body.chat_template_kwargs);assert.equal(first.observation?.currentRawEffort?.application,'OBSERVED_POST');
  const raw=first.observation?.diagnostic?.raw;assert.equal(raw?.actualBodyUtf8,null);assert.equal(raw?.actualBodyUtf8Sha256,sha(f.posts[0]!));
  assert.equal(raw?.actualBodyUtf8Bytes,Buffer.byteLength(f.posts[0]!));assert.equal(raw?.imageInput?.images.length,2);assert.equal(raw?.actualRequestRecipe?.maxTokens,64);
  assert.equal(first.observation?.diagnostic?.context?.tokenUsage.maxInputTokens,16320);assert.equal(JSON.stringify(first).includes('data:image'),false);
  const second=await f.call('after-image');assert.equal(second.kind,'SELECTED');assert.equal(JSON.parse(f.posts[1]!).messages.some((m:{content:unknown})=>typeof m.content!=='string'),false);
  assert.equal((await f.server.read()).length,1);assert.equal(f.posts.length,2);
  assert(JSON.parse(f.posts[1]!).messages.some((m:{content:unknown})=>typeof m.content==='string'&&m.content.includes('this moment contains no picture')));
  for(const file of readdirSync(join(f.root,'journal')))if(file.endsWith('.ndjson'))assert.equal(readFileSync(join(f.root,'journal',file),'utf8').includes('data:image'),false);
});

test('same-service/model/effective-thinking and original counter identity are required before any image POST',async t=>{
  const cases:Options[]=[{counter:'high',thinking:'high',attenuate:true},{mismatch:'model'},{mismatch:'endpoint'},{mismatch:'profile'},{counter:'missing'},{counter:'wrapped'}];
  for(const [i,options]of cases.entries())await t.test('refuse-'+i,async st=>{const f=await fixture(st,options);f.addFrame();const result=await f.call('refused-pair');
    assert.notEqual(result.kind,'SELECTED');assert.equal(f.posts.length,0);assert.equal((await f.server.read()).length,0);assert.equal(f.counter.missAttempts(),0);assert.equal(f.retained,0);
  });
});

test('capture then self callback expiry rejects a promised pair before take, preserving the original Host deadline',async t=>{
  const f=await fixture(t,{expire:true});f.addFrame();const result=await f.call('expired-pair');assert.notEqual(result.kind,'SELECTED');assert.equal(f.posts.length,0);
  assert.equal(f.sent.length,1,'only the prior original LOOK, no action from the refused call');
});

test('call-terminal release drops image-bearing prepared RAM context while retaining its numerical receipt',async t=>{
  const f=await fixture(t);f.addFrame();const runtime=createCognitiveCycleRuntime(f.config);
  try{const prepared=runtime.prepare({requestId:'synthetic-prepare',sources:f.sources,protocolMessages:[],currentInput:null,think:null,body:null,readMail:false,callsRemaining:1,
      situatedAuthority:{allowInput:true,allowOutput:true,hasPreviousNote:false},perception:f.perception.port.capture()});
    assert(prepared.messages.some(m=>typeof m.content!=='string'));const usage=prepared.context.tokenUsage;
    runtime.releaseVisualInput(prepared);runtime.releaseVisualInput(prepared);
    assert(prepared.messages.every(m=>typeof m.content==='string'));assert.equal(JSON.stringify(prepared.context).includes('base64'),false);assert.deepEqual(prepared.context.tokenUsage,usage);
  }finally{runtime.dispose();}
});
test('V12 alone binds the original continuous owner and consumes an admitted frame once before the same Host capture',async t=>{
  const f=await fixture(t,{visualOnly:true});
  const before=await f.call('visual-only-before'),b=before.observation?.diagnostic?.decision?.affect;
  assert.equal(before.kind,'SELECTED');assert.equal(b?.source,'network');assert.equal(b?.eventCount,0);
  f.addFrame();const after=await f.call('visual-only-after'),a=after.observation?.diagnostic?.decision?.affect;
  assert.equal(after.kind,'SELECTED');assert.equal(a?.source,'network');assert.equal(a?.fallback,null);assert.equal(a?.eventCount,1);
  assert(a?.predictions&&b?.predictions);assert(a.predictions[0]!>b.predictions[0]!);
  const repeated=await f.call('visual-only-query'),r=repeated.observation?.diagnostic?.decision?.affect;
  assert.equal(r?.eventCount,0,'eventCount is this capture cut, not a cumulative counter');assert.deepEqual(r?.predictions,a.predictions);assert.equal(f.posts.length,3);
});
