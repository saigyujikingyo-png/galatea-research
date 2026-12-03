import test from 'node:test';
import assert from 'node:assert/strict';
import { canonical,copyJson,hash } from '../src/wf1-json.ts';
import { deterministicTeachingAuditBinding } from '../src/teaching-cycle-host-bindings.ts';
import type { TeachingAuditTemplate } from '../src/teaching-cycle-host-bindings.ts';
import { FACTORY_BASELINE_DIGEST,QA_TARGET_BASELINE_DIGEST,QA_V2_PROFILE_DIGEST,STUDENT_TARGET_DIGEST,requireAuditAdmission,validateAuditSelection } from '../src/corpus-qa-types.ts';
import type { AuditAdmission,AuditSelection,QaPurposeManifest,QaRoute,SelectionEntry } from '../src/corpus-qa-types.ts';
import type { ScopedRef } from '../src/corpus-production-types.ts';

const syntheticDigest=hash('SYNTHETIC selection metadata only');
const ref=():ScopedRef=>({bucket:'meta',ref:{id:'00000000-0000-4000-8000-000000000000',kind:'synthetic',partition:'train',bytes:28,digest:syntheticDigest}});
function selection(rows:number):AuditSelection{
  const entries:SelectionEntry[]=Array.from({length:rows},(_,i)=>{const rowDigest=hash('SYNTHETIC row '+i);return {
    caseId:'case-'+i,sourceRowRef:ref(),rowDigest,candidateRef:ref(),candidateDigest:syntheticDigest,
    unit:{ordinal:i,unitId:'unit-'+i,poolId:'pool',familyId:'family',sourceId:'source',roots:['root'],split:'train',rightsDigest:syntheticDigest},tokenReceiptRef:ref(),
    measurement:{version:'CorpusTokenMeasurement/0.1',status:'LOCAL_PINNED_EXACT',rowDigest,tokenizerProfileDigest:syntheticDigest,studentInputTokens:'1',studentLossTokens:'1',fullTokens:'2',inputIdsDigest:syntheticDigest,fullIdsDigest:syntheticDigest,lossMaskDigest:syntheticDigest,lossPolicy:'ASSISTANT_SUFFIX_WITH_TEMPLATE_TERMINATOR',officialPipelineParity:'NOT_VALIDATED',actualTrainerParity:'NOT_RUN',trainingReady:false}};});
  const populationDigest=hash(canonical(entries.map(e=>({unitId:e.unit.unitId,rowDigest:e.rowDigest})).sort((a,b)=>a.unitId<b.unitId?-1:a.unitId>b.unitId?1:0)));
  const orderKey=(e:SelectionEntry)=>hash(syntheticDigest+'\n'+populationDigest+'\n'+e.rowDigest);
  entries.sort((a,b)=>orderKey(a)<orderKey(b)?-1:orderKey(a)>orderKey(b)?1:0);
  return {version:'CorpusQualitySelection/0.1',source:{jobId:'synthetic-source',specDigest:syntheticDigest,buildDigest:syntheticDigest,profileDigest:syntheticDigest,committedHead:syntheticDigest,ledgerFileDigest:syntheticDigest,authorityFileDigest:syntheticDigest,exportRef:ref(),exportDigest:syntheticDigest,registryDigest:syntheticDigest,purposeDigest:syntheticDigest,tokenizerProfileDigest:syntheticDigest,parentGrantIds:[]},entries,scope:'SELECTED_ELIGIBLE_ONLY',providerReaudit:'NOT_PERFORMED',excludedContentRead:false,ordering:{algorithm:'SHA256_SEED_POPULATION_ROW',seed:syntheticDigest},populationDigest};
}
function fixture(){
  const coordinator:QaRoute={provider:'deepseek',model:'deepseek-flash',service:'deepseek-official-api',accountType:'api',accountRef:'synthetic-deepseek'},reviewer:QaRoute={provider:'together',model:'openai/gpt-oss-120b',service:'together-serverless-api',accountType:'api',accountRef:'synthetic-together'};
  const purposes:QaPurposeManifest={version:'CorpusQualityPurposes/0.1',revision:'synthetic',grants:([['curriculum',coordinator],['training',coordinator],['review',reviewer],['training',reviewer]] as const).map(([purpose,route])=>({grantId:route.provider+'-'+purpose,route,purpose,decision:'ALLOW',termsEvidence:{ref:'synthetic',version:'synthetic',digest:syntheticDigest},parentGrantIds:[]}))};
  const template:TeachingAuditTemplate={version:'CorpusQualityAudit/0.2',execution:{concurrency:4},auditId:'synthetic-audit',buildDigest:syntheticDigest,profileDigest:QA_V2_PROFILE_DIGEST,objectiveDigest:syntheticDigest,baselineDigest:FACTORY_BASELINE_DIGEST,auditTargetBaselineDigest:QA_TARGET_BASELINE_DIGEST,studentTargetDigest:STUDENT_TARGET_DIGEST,storageBindingDigest:syntheticDigest,authorityRevision:1,runtimeId:'synthetic-runtime',createdAt:1000,expiresAt:2000,coordinator,reviewer,prices:{deepseek:null,together:null}};
  let calls=0,allowed=true;const observed:AuditSelection[]=[];
  const bind=deterministicTeachingAuditBinding(template,value=>{calls++;observed.push(value);return {readGrant:{version:'CorpusArchiveReadGrant/0.1',grantId:'synthetic-selection',revision:1,selectionDigest:hash(canonical(value)),purposeDigest:hash(canonical(purposes)),sourcePurposeDigest:syntheticDigest,readAllowed:true,retainAllowed:true,validFrom:1000,expiresAt:2000,scope:'SELECTED_ELIGIBLE_ONLY'},purposes,sourceAllowed:allowed,retainAllowed:true} satisfies AuditAdmission;});
  return {bind,template,observed,get calls(){return calls;},deny(){allowed=false;}};
}

for(const rows of [16,175,192])test('deterministic audit binding accepts '+rows+' legal selection rows without the generic whole-object budget',()=>{
  const input=selection(rows),f=fixture();assert.equal(validateAuditSelection(input).entries.length,rows);
  if(rows>128){assert.ok(Buffer.byteLength(canonical(input))>262144);assert.throws(()=>copyJson(input),{code:'WF1_JSON_LIMIT'});}
  const bound=f.bind(input);assert.equal(bound.spec.rowCount,rows);assert.equal(bound.spec.selectionDigest,hash(canonical(input)));assert.equal(bound.spec.populationDigest,input.populationDigest);assert.equal(f.calls,1);
  requireAuditAdmission(bound.spec,bound.admission(),1500);assert.equal(f.calls,2);
});

test('selection row bound and closed source, row and ordering validation precede admission',()=>{
  const bad=[selection(193),selection(16),selection(16),selection(16),selection(16)];
  Object.assign(bad[1]!.source,{unexpected:true});bad[2]!.entries[0]!.measurement.rowDigest=hash('SYNTHETIC mismatch');bad[3]!.entries.reverse();Object.assign(bad[4]!,{unexpected:true});
  for(const input of bad){const f=fixture();assert.throws(()=>f.bind(input));assert.equal(f.calls,0);}
});

for(const location of ['top','array','element'] as const)test('selection '+location+' proxy is rejected without invoking traps',()=>{
  const input=selection(16),f=fixture();let effects=0;
  const handlers:ProxyHandler<object>={get(){effects++;throw Error('get trap');},ownKeys(){effects++;throw Error('keys trap');},getOwnPropertyDescriptor(){effects++;throw Error('descriptor trap');},getPrototypeOf(){effects++;throw Error('prototype trap');}};
  let target=input;
  if(location==='top')target=new Proxy<AuditSelection>(input,handlers);
  if(location==='array')input.entries=new Proxy<SelectionEntry[]>(input.entries,handlers);
  if(location==='element')input.entries[0]=new Proxy<SelectionEntry>(input.entries[0]!,handlers);
  assert.throws(()=>f.bind(target),{code:'WF1_SHAPE'});assert.equal(effects,0);assert.equal(f.calls,0);
});

for(const location of ['top','array','element'] as const)test('selection '+location+' accessor is rejected without invoking it',()=>{
  const input=selection(16),f=fixture();let effects=0;
  const [target,key]=location==='top'?[input,'entries']:location==='array'?[input.entries,'0']:[input.entries[0]!,'caseId'];
  Object.defineProperty(target,key,{enumerable:true,get(){effects++;throw Error('accessor invoked');}});
  assert.throws(()=>f.bind(input),{code:'WF1_FIELDS'});assert.equal(effects,0);assert.equal(f.calls,0);
});

test('selection arrays retain dense plain data-only requirements',()=>{
  const sparse=selection(16),extra=selection(16),hidden=selection(16),derived=selection(16);
  Reflect.deleteProperty(sparse.entries,'0');Object.defineProperty(extra.entries,Symbol('extra'),{value:true});Object.defineProperty(hidden.entries,'0',{value:hidden.entries[0],enumerable:false});Object.setPrototypeOf(derived.entries,Object.create(Array.prototype));
  for(const input of [sparse,extra,hidden,derived]){const f=fixture();assert.throws(()=>f.bind(input));assert.equal(f.calls,0);}
});

test('binding snapshots selection and template while rechecking current admission',()=>{
  const input=selection(192),before=canonical(input),f=fixture(),bound=f.bind(input),specBefore=canonical(bound.spec);
  input.source.jobId='changed';input.entries[0]!.unit.roots[0]='changed';input.ordering.seed=hash('changed');f.template.runtimeId='changed';f.observed[0]!.source.jobId='callback-mutated';
  const admission=bound.admission();assert.equal(canonical(f.observed[1]),before);assert.equal(canonical(bound.spec),specBefore);requireAuditAdmission(bound.spec,admission,1500);
  admission.readGrant.readAllowed=false;assert.equal(bound.admission().readGrant.readAllowed,true);
  f.deny();assert.throws(()=>requireAuditAdmission(bound.spec,bound.admission(),1500),{code:'CQA_ADMISSION'});
  assert.throws(()=>requireAuditAdmission(bound.spec,bound.admission(),2000),{code:'CQA_ADMISSION'});
});
