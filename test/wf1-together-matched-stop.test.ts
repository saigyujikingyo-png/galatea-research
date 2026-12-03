import test from 'node:test';
import assert from 'node:assert/strict';
import { canonical,hash } from '../src/wf1-json.ts';
import { providerBody,TeacherProvider } from '../src/wf1-provider.ts';
import { ENDPOINTS,MODELS } from '../src/wf1-types.ts';
import type { Operation,Provider,RequestBinding } from '../src/wf1-types.ts';
import type { ArtifactPort } from '../src/wf1-storage.ts';
import { pilotBinding,pilotBody,pilotPayload,validatePilotEnvelopeExtras } from '../src/wf2-together-pilot.ts';
import { unitBinding,unitBody,unitPayload } from '../src/wf2-unit-pilot.ts';
import { pilotBinding as corpusBinding,pilotBody as corpusBody } from '../src/corpus-teacher-types.ts';
import { auditBinding,auditBody,FACTORY_BASELINE,FACTORY_BASELINE_DIGEST,QA_TARGET_BASELINE,QA_TARGET_BASELINE_DIGEST } from '../src/corpus-qa-types.ts';
import { corpusResponseDisposition } from '../src/corpus-response-policy.ts';

// Public synthetic wire data only. No real response values, source rows or credentials.
const final='{"status":"synthetic"}',rubric={version:'CorpusQualityRubric/0.1',instructions:'synthetic',criteria:[{id:'c',criterion:'synthetic'}]};
const baseline={factoryBaseline:FACTORY_BASELINE,baselineDigest:FACTORY_BASELINE_DIGEST,auditTargetBaseline:QA_TARGET_BASELINE,auditTargetBaselineDigest:QA_TARGET_BASELINE_DIGEST};
type Route={name:string;provider:Provider;body:string;contract?:{operation:Operation;binding:RequestBinding}};
function auditRoute(provider:Provider,version:'CorpusQualityAudit/0.1'|'CorpusQualityAudit/0.2'):Route {
  const operation=provider==='together'?'review':'rubric',pair={prompt:'synthetic question',response:'synthetic response'};
  const data=operation==='rubric'?{...baseline,currentApprovedObjective:'synthetic objective'}:{...baseline,rubric,rubricDigest:hash(canonical(rubric)),items:[{caseId:'case-0',inputDigest:hash(canonical(pair)),...pair}]};
  return {name:provider+' '+version,provider,body:auditBody(operation,0,data,version),contract:{operation,binding:auditBinding(operation,0,version)}};
}
function togetherRoutes():Route[] {
  const operation='candidate',provider='together';
  return [
    auditRoute(provider,'CorpusQualityAudit/0.2'),auditRoute(provider,'CorpusQualityAudit/0.1'),
    {name:'pilot',provider,body:pilotBody(provider,pilotPayload(operation,{}),operation),contract:{operation,binding:pilotBinding(provider,operation)}},
    {name:'unit',provider,body:unitBody(provider,unitPayload(operation,{}),operation,0),contract:{operation,binding:unitBinding(provider,operation,0)}},
    {name:'corpus',provider,body:corpusBody(operation,0,{unit:{ordinal:0,unitId:'synthetic-unit',task:'synthetic task',rubric:'synthetic rubric'}}),contract:{operation,binding:corpusBinding(operation,0)}}
  ];
}
type WireOptions={extra?:string;usage?:'known'|'missing'|'null';model?:string;finish?:string|null;content?:string|null;message?:Record<string,unknown>};
function wire(provider:Provider,{extra=',"matched_stop":42',usage='known',model=MODELS[provider],finish='stop',content=final,message={}}:WireOptions={}):string {
  const choice='{"index":0,"message":'+JSON.stringify({role:'assistant',content,...message})+',"finish_reason":'+JSON.stringify(finish)+extra+'}';
  return '{"id":"synthetic","model":'+JSON.stringify(model)+',"choices":['+choice+']'+(usage==='known'?',"usage":{"prompt_tokens":20,"completion_tokens":30,"total_tokens":50}':usage==='null'?',"usage":null':'')+'}';
}
async function submit(raw:string,route=auditRoute('together','CorpusQualityAudit/0.2')) {
  const memory=new Map<string,Buffer>();
  const port:ArtifactPort={put(kind,value){const bytes=Buffer.from(value),id='synthetic-'+memory.size;memory.set(id,bytes);return {id,kind,partition:'train',bytes:bytes.length+28,digest:hash(bytes)};},read(ref){return memory.get(ref.id)!;}};
  let calls=0,sends=0;
  const provider=new TeacherProvider({deepseek:'synthetic-only',together:'synthetic-only'},{fetch:async(url,init)=>{calls++;assert.equal(url,route.contract?.binding.endpoint??ENDPOINTS[route.provider]);assert.equal(init?.body,route.body);return new Response(raw,{headers:{'content-type':'application/json'}});}});
  const result=await provider.submit(route.provider,route.body,port,new AbortController().signal,send=>{sends++;return send();},route.contract);
  assert.equal(calls,1);assert.equal(sends,1);assert.ok(result.rawRef);assert.equal(port.read(result.rawRef).toString(),raw);
  return {result,port};
}

test('observed Together matched_stop is raw-only on every existing bound Together protocol',async()=>{
  for(const route of togetherRoutes())for(const extra of ['',',"matched_stop":42',',"matched_stop":null',',"matched_stop":-9007199254740991',',"matched_stop":-42',',"matched_stop":0',',"matched_stop":9007199254740991']){
    const {result,port}=await submit(wire('together',{extra}),route),label=route.name+extra;
    assert.equal(result.responseFailureCode,'NONE',label);assert.equal(result.outcome,'COMPLETED',label);assert.equal(result.finishReason,'stop',label);
    assert.equal(result.returnedModel,MODELS.together,label);assert.deepEqual(result.usage,{input:20,completion:30,reasoning:null},label);assert.equal(result.usageParseCode,'VALID',label);
    assert.ok(result.finalRef,label);assert.equal(port.read(result.finalRef).toString(),final,label);assert.equal(result.argumentsRef,null,label);assert.equal(Object.hasOwn(result,'matched_stop'),false,label);
  }
});

test('Together matched_stop rejects unsupported types, lexical numbers and unknown fields',async()=>{
  for(const value of [null,-Number.MAX_SAFE_INTEGER,-42,0,42,Number.MAX_SAFE_INTEGER])assert.doesNotThrow(()=>validatePilotEnvelopeExtras({},{matched_stop:value}));
  for(const value of ['42','stop',true,false,{},[],0.5,-0,Infinity,NaN,Number.MAX_SAFE_INTEGER+1,-Number.MAX_SAFE_INTEGER-1])assert.throws(()=>validatePilotEnvelopeExtras({},{matched_stop:value}),{code:'WF1_NUMBER'});
  const invalid:[string,string][]=[];
  for(const value of ['"42"','"stop"','true','false','{}','[]'])invalid.push([',"matched_stop":'+value,'ENVELOPE_REJECTED']);
  for(const value of ['0.5','-0','1e2','9007199254740992','-9007199254740992'])invalid.push([',"matched_stop":'+value,'ENVELOPE_WF1_NUMBER']);
  invalid.push([',"matched_stop":42,"unrecognized_stop":null','ENVELOPE_REJECTED'],[',"matched_stop":42,"matched_stop":null','ENVELOPE_WF1_DUPLICATE_KEY']);
  for(const [extra,code] of invalid){const {result}=await submit(wire('together',{extra}));assert.equal(result.outcome,'FAILED',extra);assert.equal(result.responseFailureCode,code,extra);assert.equal(result.finalRef,null,extra);}
});

test('Together matched_stop never extends DeepSeek or unbound legacy responses',async()=>{
  const routes=[auditRoute('deepseek','CorpusQualityAudit/0.1'),auditRoute('deepseek','CorpusQualityAudit/0.2'),...(['deepseek','together'] as const).map(provider=>({name:'legacy '+provider,provider,body:providerBody(provider,{synthetic:true})}))];
  for(const route of routes){const valid=await submit(wire(route.provider,{extra:''}),route);assert.equal(valid.result.outcome,'COMPLETED',route.name);
    for(const extra of [',"matched_stop":42',',"matched_stop":null']){const {result}=await submit(wire(route.provider,{extra}),route);assert.equal(result.outcome,'FAILED',route.name+extra);assert.equal(result.responseFailureCode,'ENVELOPE_REJECTED',route.name+extra);assert.equal(result.finalRef,null);}}
});

test('Together matched_stop cannot substitute for identity, finish, final JSON, tools or refusal checks',async()=>{
  const cases:[string,WireOptions,string,string][]=[
    ['model',{model:'wrong-model'},'FAILED','MODEL_IDENTITY'],['length',{finish:'length'},'INCOMPLETE_OUTPUT','INCOMPLETE_FINAL'],['no finish',{finish:null},'INCOMPLETE_OUTPUT','INCOMPLETE_FINAL'],
    ['empty',{content:''},'INCOMPLETE_OUTPUT','INCOMPLETE_FINAL'],['no content',{content:null},'INCOMPLETE_OUTPUT','INCOMPLETE_FINAL'],['refusal',{message:{refusal:'synthetic refusal'}},'INCOMPLETE_OUTPUT','INCOMPLETE_FINAL'],
    ['tool',{message:{tool_calls:[{id:'synthetic'}]}},'INCOMPLETE_OUTPUT','INCOMPLETE_FINAL'],['function',{message:{function_call:{name:'synthetic'}}},'INCOMPLETE_OUTPUT','INCOMPLETE_FINAL'],
    ['bad JSON',{content:'{bad'},'FAILED','FINAL_NATIVE_JSON_INVALID'],['array',{content:'[]'},'FAILED','FINAL_ROOT_NOT_OBJECT']
  ];
  for(const [name,options,outcome,code] of cases){const {result,port}=await submit(wire('together',options));assert.equal(result.outcome,outcome,name);assert.equal(result.responseFailureCode,code,name);assert.notEqual(corpusResponseDisposition(result,'together',port).kind,'CONTENT',name);}
});

test('Together matched_stop preserves raw proof of missing/null usage without relaxing usage rules',async()=>{
  for(const usage of ['missing','null'] as const)for(const extra of [',"matched_stop":null',',"matched_stop":-42',',"matched_stop":42']){
    const {result,port}=await submit(wire('together',{usage,extra}));assert.equal(result.outcome,'COMPLETED');assert.equal(result.usage,null);assert.equal(result.usageParseCode,'MISSING_OR_NULL');
    assert.deepEqual(corpusResponseDisposition(result,'together',port),{kind:'CONTENT',usageStatus:'UNREPORTED'});
  }
  // Independently exercise the raw-proof boundary, even if a caller supplies a completed diagnostic.
  const {result,port}=await submit(wire('together',{usage:'missing',extra:''}));
  for(const extra of [',"matched_stop":"42"',',"matched_stop":true',',"matched_stop":{}',',"matched_stop":[]',',"matched_stop":0.5',',"matched_stop":-0',',"matched_stop":1e2',',"matched_stop":9007199254740992',',"matched_stop":42,"unknown":null']){
    const rawRef=port.put('provider-raw',wire('together',{usage:'missing',extra}));assert.deepEqual(corpusResponseDisposition({...result,rawRef},'together',port),{kind:'ISOLATE',code:'USAGE_INVALID'},extra);
  }
  const presentRaw=port.put('provider-raw',wire('together'));
  assert.deepEqual(corpusResponseDisposition({...result,rawRef:presentRaw},'together',port),{kind:'ISOLATE',code:'USAGE_INVALID'});
  const deepseek=await submit(wire('deepseek',{usage:'missing',extra:''}),auditRoute('deepseek','CorpusQualityAudit/0.2'));
  const rawRef=deepseek.port.put('provider-raw',wire('deepseek',{usage:'missing'}));assert.deepEqual(corpusResponseDisposition({...deepseek.result,rawRef},'deepseek',deepseek.port),{kind:'ISOLATE',code:'USAGE_INVALID'});
});
