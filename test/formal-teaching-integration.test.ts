import test from 'node:test';
import assert from 'node:assert/strict';
import { ProductionStore } from '../src/corpus-production-store.ts';
import { QualityAuditStore } from '../src/corpus-qa-store.ts';

test('existing stores expose an actual formal dispatch path without accepting a public success writer',()=>{
 assert.equal(typeof (ProductionStore.prototype as any).runFormalGeneration,'function');
 assert.equal(typeof (QualityAuditStore.prototype as any).runFormalAudit,'function');
});

import { formalFixture,syntheticFormalTransport } from './formal-teaching-fixture.ts';
import { runFormalTeachingCycle,verifyFormalTeachingCycle } from '../src/formal-teaching-runner.ts';

test('four real cases travel through durable once, incoming, three blind roles and verifier-first QA',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{const result=await runFormalTeachingCycle({...f,transport:n.transport});assert.equal(n.sends,4);assert.equal(result.authentication,'PINNED_HOST_EVENT_CHAIN');assert.deepEqual(result.aggregates.map(a=>a.disposition),['PASS','PASS','PASS','PASS']);assert.equal(result.aggregates[0]!.verifier!.status,'VERIFIED');assert.ok(result.aggregates.every(a=>a.factualTruth==='UNKNOWN'&&!a.trainingReady&&!a.exportEligible&&!a.receiverEligible));assert.deepEqual(result.transportLanes,['SYNTHETIC_FIXTURE']);
 assert.equal(f.production.snapshot()!.attempts[0]!.incoming!.durableOnce,'NOT_BOUND');assert.equal(f.cycle.snapshot()!.leases.length,4);
 const again=await runFormalTeachingCycle({...f,transport:n.transport});assert.deepEqual(again,result);assert.equal(n.sends,4);
 for(const {role,body}of n.bodies.filter(v=>v.role!=='main')){const payload=JSON.parse(body.messages[1].content).payload;assert.deepEqual(Object.keys(payload).sort(),['approvedContext','items','objective','rubric','rubricDigest']);assert.ok(!JSON.stringify(payload).includes('deepseek'));assert.ok(!JSON.stringify(payload).includes('reasoning'));assert.equal(payload.rubric,f.group.rubrics[role as keyof typeof f.group.rubrics]);}
 }finally{f.close();}
});

import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { existsSync,readFileSync,writeFileSync,mkdtempSync,renameSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import { canonical,hash } from '../src/wf1-json.ts';
import { CorpusResourceScheduler } from '../src/corpus-resource-scheduler.ts';
import { FormalTeacherTransport } from '../src/formal-teacher-transport.ts';
import { aggregateFormalCase,formalGenerationRequest,formalCandidates,formalReviewRequest,checkFormalAdmission,FORMAL_REVIEW_ROLES,validateFormalGroup,validateFormalProductionSpec,validateFormalAuditSpec } from '../src/formal-teaching-types.ts';
import { HostAuthority,createArtifactBroker } from '../src/wf1-storage.ts';
import { validateQaPurposes } from '../src/corpus-qa-types.ts';
const worker=fileURLToPath(new URL('./fixtures/formal-teaching-worker.mjs',import.meta.url));
function stageProduction(f:ReturnType<typeof formalFixture>){f.cycle.initialize(f.plan);f.cycle.apply('STAGE',{childId:'formal-child',expected:'PENDING',stage:'PRODUCTION',selectionRef:null,auditSpecDigest:null,indexRef:null,descriptorRef:null,indexDigest:null,code:null});return new CorpusResourceScheduler(f.cycle,f.owner).execution('formal-child',()=>{f.production.check();});}
function cold(path:string){const child=spawnSync(process.execPath,[worker,'verify',path],{encoding:'utf8',windowsHide:true,timeout:60000});assert.equal(child.status,0,child.stderr);return JSON.parse(child.stdout);}

test('international route admission rejects old group and producer/QA bindings without a replay',()=>{
 const f=formalFixture();try{
  const group={...f.group,profileDigest:'e56247a1ddb8ae27f89797682095f19aafd8b3e71eaab6157a07e92716bfbb6d'},production={...f.productionOptions.spec,profileDigest:'79e1958421c0452e0f9c258114e3743c1c734b35d561232bb8177c51cd5cd912',contract:group,contractDigest:hash(canonical(group))};
  assert.throws(()=>validateFormalGroup(group),{code:'FTG_PROFILE'});assert.throws(()=>validateFormalProductionSpec(production),{code:'FTG_PROFILE'});
  const {jobId,...common}=production,audit={...common,version:'CorpusQualityAudit/0.3',profileDigest:'afa24938481cf5617a8ebe1f350c52493a94dfabec4c616a9f8391ba232c6fe1',auditId:'historical-synthetic-audit',source:{jobId,specDigest:hash(canonical(production)),committedHead:hash('historical-head'),incomingDigest:hash('historical-incoming')}};assert.throws(()=>validateFormalAuditSpec(audit),{code:'FTG_PROFILE'});
  assert.throws(()=>new ProductionStore({...f.productionOptions,spec:production,mode:'resume'}),{code:'FTG_PROFILE'});assert.equal(f.production.snapshot(),null);assert.equal(f.cycle.snapshot(),null);
 }finally{f.close();}
});

test('fresh-process cold check authenticates pinned chains but cannot restore live transport authority',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{const result=await runFormalTeachingCycle({...f,transport:n.transport}),path=f.persist();f.close();const verified=cold(path);assert.deepEqual(verified.result,result);assert.equal(verified.liveCapabilityRestored,false);assert.equal(n.sends,4);
 }finally{f.close();}
});

test('formal stores reject public success events, copied executions, and runtime spec/snapshot mutation',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{
 for(const change of [()=>{(f.production as any).spec={version:'CorpusProduction/0.2'};},()=>{(f.production.spec as any).version='CorpusProduction/0.2';},()=>{f.production.spec.contract.cases[0]!.applicability.emotion.applicable=false;},()=>{(f.cycle as any).mode='inspect';},()=>{(FORMAL_REVIEW_ROLES as any).pop();}])assert.throws(change,TypeError);
 for(const kind of ['INIT','SOURCE','CONSUME','SETTLE','ITEM','FINISH'])assert.throws(()=>f.production.apply(kind as any,{result:{outcome:'VALIDATED'}}),{code:'FTG_PRIVATE_WRITER'});
 const execution=stageProduction(f);for(const fake of [{...execution},{}])await assert.rejects(f.production.runFormalGeneration({transport:n.transport,execution:fake as any}),{code:'FTG_EXECUTION_IDENTITY'});
 await f.production.runFormalGeneration({transport:n.transport,execution});const snapshot=f.production.snapshot()!;snapshot.spec.contract.rubrics.emotion='changed';snapshot.attempts[0]!.incoming=null;assert.ok(f.production.formalSource().state.attempts[0]!.incoming);assert.notEqual(f.production.spec.contract.rubrics.emotion,'changed');
 const q=f.openAudit();try{for(const kind of ['INIT','SOURCE','OPINION','AGGREGATE','SETTLE','FINISH'])assert.throws(()=>q.apply(kind as any,{}),{code:'FTG_PRIVATE_WRITER'});assert.throws(()=>{(q.spec as any).version='CorpusQualityAudit/0.2';},TypeError);assert.throws(()=>q.selection(),{code:'FTG_PRIVATE_SOURCE'});}finally{q.close();}assert.equal(n.sends,1);
 }finally{f.close();}
});

test('a genuine result from before CONSUME with identical request cannot substitute for this dispatch',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{const request=formalGenerationRequest(f.production.spec),port=createArtifactBroker(mkdtempSync(join(tmpdir(),'formal-prior-synthetic-')),'synthetic-old',Buffer.alloc(32,9)).train;
 const prior=await n.transport.submit(request,{artifacts:port,signal:new AbortController().signal,decodeFinal:v=>{formalCandidates(v,f.group);return true;},authorizeSend:send=>send(),registerNativeCompletion:()=>{}});assert.equal(prior.outcome,'VALIDATED');let overridden=0;n.transport.submit=async()=>{overridden++;return prior;};
 const execution=stageProduction(f);await f.production.runFormalGeneration({transport:n.transport,execution});assert.equal(overridden,0);assert.equal(n.sends,2);assert.notEqual(f.production.snapshot()!.attempts[0]!.result!.finalRef!.id,prior.finalRef!.id);
 }finally{f.close();}
});

for(const variant of ['unsupported','missing','contradicted','projection-mismatch','na-disagreement','role-reject','malformed','rate-limit'] as const)test('all roles cannot bless '+variant,async()=>{
 const f=formalFixture(undefined,'resume',g=>{if(variant==='unsupported')g.cases[0]!.verifier!.spec={verifier:'synthetic.unsupported',input:{}};if(variant==='projection-mismatch')g.cases[0]!.verifier!.expected={numerator:'3',denominator:'1'};if(variant==='na-disagreement')g.cases[0]!.applicability.emotion={applicable:false,reason:'Frozen objective has no emotional target'};}),n=syntheticFormalTransport((role,v)=>{if(role==='main'&&variant==='missing')v.items[0].target='';if(role==='main'&&variant==='contradicted')v.items[0].target=canonical({numerator:'3',denominator:'1'});if(role==='emotion'&&variant==='na-disagreement')v.items[0].reason='changed after output';if(role==='emotion'&&variant==='role-reject')v.items[0].disposition='REJECT';if(role==='emotion'&&variant==='malformed')v.items[0].unexpected=true;if(role==='chinese'&&variant==='rate-limit')return new Response('synthetic 429',{status:429,headers:{'retry-after':'1'}});});
 try{const result=await runFormalTeachingCycle({...f,transport:n.transport});assert.equal(n.sends,4);assert.equal(result.aggregates[0]!.disposition,['contradicted','projection-mismatch','role-reject'].includes(variant)?'REJECT':'HOLD');assert.equal(result.aggregates[0]!.factualTruth,'UNKNOWN');if(variant==='malformed'||variant==='rate-limit')assert.ok(result.aggregates.every(a=>a.disposition==='HOLD'));if(variant==='rate-limit'){assert.ok(n.bodies.find(v=>v.role==='independent-reviewer').at-n.bodies.find(v=>v.role==='chinese').at>=1000);assert.deepEqual(f.cycle.snapshot()!.cooldowns.map(c=>[c.provider,c.accountRef]),[['dashscope','synthetic-shared']]);assert.equal(f.cycle.snapshot()!.leases.filter(l=>l.request.provider==='dashscope').length,2);}
 const before=n.sends;await runFormalTeachingCycle({...f,transport:n.transport});assert.equal(n.sends,before);
 }finally{f.close();}
});

test('matching predeclared N/A is retained as an opinion; no-verifier cases retain UNKNOWN truth',async()=>{
 const f=formalFixture(undefined,'resume',g=>{g.cases[1]!.applicability.emotion={applicable:false,reason:'No emotional objective in this case'};}),n=syntheticFormalTransport();try{const result=await runFormalTeachingCycle({...f,transport:n.transport});assert.equal(result.aggregates[1]!.disposition,'PASS');assert.equal(result.aggregates[1]!.verifier,null);const q=f.openAudit();try{assert.equal(q.snapshot()!.items[1]!.roles.emotion.opinion!.disposition,'N/A');}finally{q.close();}}finally{f.close();}
});

for(const window of ['generation-consumed','generation-settle','generation-project','review-settle','review-project','review-aggregate'] as const)test('actual process exit at '+window+' never replays consumed work',async()=>{
 const exited=spawnSync(process.execPath,[worker,'crash',window],{encoding:'utf8',windowsHide:true,timeout:60000});assert.equal(exited.status,17,exited.stderr);const path=exited.stdout.trim(),f=formalFixture(path),n=syntheticFormalTransport();try{
 const scheduler=new CorpusResourceScheduler(f.cycle,f.owner);for(const l of f.cycle.snapshot()!.leases.filter(l=>l.local==='HELD'))await scheduler.reclaim(l.id,async owner=>({version:'TeachingLocalReclaim/0.1',owner,processExited:true,workersExited:true,resourcesReclaimed:true,observedAt:Date.now()}));
 if(window==='generation-consumed'||window==='generation-settle'){await assert.rejects(runFormalTeachingCycle({...f,transport:n.transport}),{code:'FTG_SOURCE_STATE'});assert.equal(n.sends,0);const a=f.production.snapshot()!.attempts[0]!;assert.equal(a.recovery,'RECOVERY_UNKNOWN');assert.equal(a.incoming,null);assert.ok(f.production.snapshot()!.items.every(i=>i.status==='QUARANTINED'));}
 else{const result=await runFormalTeachingCycle({...f,transport:n.transport});assert.equal(n.sends,window==='generation-project'?3:window==='review-aggregate'?0:2);assert.ok(result.aggregates.every(a=>a.disposition===(window==='review-settle'?'HOLD':'PASS')));const qa=f.openAudit();try{assert.equal(qa.snapshot()!.attempts.length,3);if(window==='review-settle')assert.equal(qa.snapshot()!.items[0]!.roles.emotion.status,'RECOVERY_UNKNOWN');}finally{qa.close();}const latest=f.persist();f.close();assert.deepEqual(cold(latest).result,result);}
 }finally{f.close();}
});

test('current permission revocation latches source closed even after restoration',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{await f.production.runFormalGeneration({transport:n.transport,execution:stageProduction(f)});f.admission.retainAllowed=false;assert.throws(()=>f.production.formalSource(),{code:'FTG_RIGHTS'});f.admission.retainAllowed=true;assert.throws(()=>f.production.formalSource(),{code:'CPR_CLOSED'});assert.equal(n.sends,1);}finally{f.close();}
});

test('rights revoked inside a real response callback cannot commit successful source or send a review',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport(role=>{if(role==='main')f.admission.sourceAllowed=false;});try{await assert.rejects(runFormalTeachingCycle({...f,transport:n.transport}));assert.equal(n.sends,1);f.close();f.admission.sourceAllowed=true;const path=f.persist(),restored=formalFixture(path);try{assert.equal(restored.production.snapshot()!.attempts[0]!.incoming,null);assert.equal(restored.production.snapshot()!.attempts[0]!.settledAt,null);}finally{restored.close();}}finally{f.close();}
});

test('purpose extension retains old rejection, DENY/UNKNOWN, parent revocation and cycle checks',()=>{
 const f=formalFixture();try{assert.throws(()=>validateQaPurposes(f.admission.purposes));const old={...f.admission.purposes,version:'CorpusQualityPurposes/0.1'};assert.throws(()=>validateQaPurposes(old));for(const variant of ['DENY','UNKNOWN','cycle','parent'] as const){const a=structuredClone(f.admission);if(variant==='cycle')a.purposes.grants[0]!.parentGrantIds=[a.purposes.grants[0]!.grantId];else if(variant==='parent'){const parent={...a.purposes.grants[0]!,grantId:'parent',decision:'DENY' as const,purpose:'review' as const};a.purposes.grants.push(parent);a.purposes.grants[0]!.parentGrantIds=['parent'];}else a.purposes.grants[0]!.decision=variant;const spec={...f.production.spec,purposeDigest:hash(canonical(a.purposes))};assert.throws(()=>checkFormalAdmission(spec,a),{code:'FTG_PURPOSE'});}
 }finally{f.close();}
});

test('tampered incoming and SQLite projections are rejected by pinned cold inspection',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{await runFormalTeachingCycle({...f,transport:n.transport});const receipt=f.production.snapshot()!.attempts[0]!.incoming!,path=f.persist();f.close();const artifact=join(f.roots.production,'objects','meta',receipt.artifact.partition+'-'+receipt.artifact.id+'.bin'),bytes=readFileSync(artifact);bytes[bytes.length-1]=bytes[bytes.length-1]!^1;writeFileSync(artifact,bytes);const restored=formalFixture(path,'inspect');try{assert.throws(()=>restored.openAudit());}finally{restored.close();}
 }finally{f.close();}
 const g=formalFixture(),m=syntheticFormalTransport();try{await runFormalTeachingCycle({...g,transport:m.transport});const path=g.persist();g.close();const db=new DatabaseSync(join(g.roots.qa,'corpus-qa.sqlite'));try{const row=db.prepare('SELECT id,data FROM cases LIMIT 1').get()!,data=JSON.parse(String(row.data));data.aggregate.trainingReady=true;db.prepare('UPDATE cases SET data=? WHERE id=?').run(canonical(data),row.id as string);}finally{db.close();}const restored=formalFixture(path,'inspect');try{assert.throws(()=>restored.openAudit(),{code:'FTG_PROJECTION'});}finally{restored.close();}}finally{g.close();}
});

test('pending native request remains occupied after local abort and never becomes incoming or replayable',async()=>{
 const f=formalFixture(),controller=new AbortController();let resolveFetch!:(r:Response)=>void,started!:()=>void,sends=0;const begun=new Promise<void>(r=>{started=r;});const transport=new FormalTeacherTransport({deepseek:{accountRef:'synthetic-main',key:'SYNTHETIC'}},{fetch:async()=>{sends++;started();return new Promise<Response>(r=>{resolveFetch=r;});}});
 try{const execution=stageProduction(f),work=f.production.runFormalGeneration({transport,execution,signal:controller.signal});await begun;controller.abort();const result=await work;assert.equal(result.attempts[0]!.result!.outcome,'SUBMIT_UNKNOWN');assert.equal(result.attempts[0]!.incoming,null);assert.equal(transport.nativeOperationSettled,false);assert.equal(f.cycle.snapshot()!.leases[0]!.local,'HELD');assert.equal(f.cycle.snapshot()!.leases[0]!.remote,'UNKNOWN');assert.throws(()=>f.production.formalSource(),{code:'FTG_SOURCE_STATE'});resolveFetch(new Response('SYNTHETIC late response'));for(let i=0;i<10&&!transport.nativeOperationSettled;i++)await new Promise<void>(r=>setImmediate(r));assert.equal(transport.nativeOperationSettled,true);assert.equal(f.cycle.snapshot()!.leases[0]!.local,'HELD','native completion does not invent an exact-owner reclamation event');await f.production.runFormalGeneration({transport,execution});assert.equal(sends,1);
 }finally{f.close();}
});

test('close during incoming output write leaves only an orphan, never successful SETTLE',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();const port=f.production.port.bind(f.production);f.production.port=bucket=>{const p=port(bucket);if(bucket!=='meta')return p;return {read:p.read,put:(kind,bytes)=>{const r=p.put(kind,bytes);if(kind==='formal-candidate-incoming')f.production.close();return r;}};};
 try{await assert.rejects(f.production.runFormalGeneration({transport:n.transport,execution:stageProduction(f)}));assert.equal(n.sends,1);const path=f.persist();f.close();const restored=formalFixture(path);try{const a=restored.production.snapshot()!.attempts[0]!;assert.equal(a.settledAt,null);assert.equal(a.incoming,null);}finally{restored.close();}}finally{f.close();}
});

test('review result identity rejects copies, cross-instance results, and request drift; failure is latched',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{await f.production.runFormalGeneration({transport:n.transport,execution:stageProduction(f)});const q=f.openAudit();try{const request=formalReviewRequest(q.spec,'emotion',f.production.formalSource().candidates),p=createArtifactBroker(mkdtempSync(join(tmpdir(),'formal-review-synthetic-')),'synthetic-review',Buffer.alloc(32,8)).train,result=await n.transport.submit(request,{artifacts:p,signal:new AbortController().signal,decodeFinal:()=>true,authorizeSend:send=>send(),registerNativeCompletion:()=>{}});assert.equal(result.outcome,'VALIDATED');
 for(const fake of [{...result},JSON.parse(JSON.stringify(result)),new Proxy(result,{})])assert.throws(()=>n.transport.withValidatedReview(fake as any,request,()=>{},()=>{}),{code:'FCI_RESULT_IDENTITY'});assert.throws(()=>new FormalTeacherTransport({}).withValidatedReview(result,request,()=>{},()=>{}),{code:'FCI_RESULT_IDENTITY'});const wrong=formalReviewRequest(q.spec,'chinese',f.production.formalSource().candidates);assert.throws(()=>n.transport.withValidatedReview(result,wrong,()=>{},()=>{}),{code:'FCI_RESULT_IDENTITY'});
 assert.throws(()=>n.transport.withValidatedReview(result,request,()=>Promise.resolve() as any,()=>{}),{code:'FCI_CURRENT_RIGHTS'});assert.throws(()=>n.transport.withValidatedReview(result,request,()=>{},()=>{}),{code:'FCI_RESULT_IDENTITY'});
 }finally{q.close();}}finally{f.close();}
});

test('formal execution rejects Promise gates and wrong stage/spec binding before CONSUME',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{stageProduction(f);const scheduler=new CorpusResourceScheduler(f.cycle,f.owner),asyncGate=scheduler.execution('formal-child',async()=>{});await assert.rejects(f.production.runFormalGeneration({transport:n.transport,execution:asyncGate}),{code:'FTG_CURRENT_CHECK'});await assert.rejects(f.production.runFormalGeneration({transport:n.transport,execution:asyncGate}),{code:'FTG_EXECUTION_CLOSED'});assert.equal(n.sends,0);assert.equal(f.production.snapshot(),null);
 f.cycle.apply('STAGE',{childId:'formal-child',expected:'PRODUCTION',stage:'QA',selectionRef:null,auditSpecDigest:null,indexRef:null,descriptorRef:null,indexDigest:null,code:null});const wrong=scheduler.execution('formal-child',()=>{});await assert.rejects(f.production.runFormalGeneration({transport:n.transport,execution:wrong}),{code:'FTG_EXECUTION_BINDING'});assert.equal(n.sends,0);
 }finally{f.close();}
});

test('source tamper and HostAuthority revocation permanently fence existing formal readers',async()=>{
 for(const variant of ['artifact','authority'] as const){const f=formalFixture(),n=syntheticFormalTransport();try{await f.production.runFormalGeneration({transport:n.transport,execution:stageProduction(f)});const receipt=f.production.snapshot()!.attempts[0]!.incoming!,path=variant==='artifact'?join(f.roots.production,'objects','meta',receipt.artifact.partition+'-'+receipt.artifact.id+'.bin'):f.productionOptions.authorityPath,original=readFileSync(path);
 if(variant==='artifact'){const changed=Buffer.from(original);changed[changed.length-1]=changed[changed.length-1]!^1;writeFileSync(path,changed);}else{const changed=JSON.parse(original.toString());changed.status='REVOKED';writeFileSync(path,canonical(changed));}assert.throws(()=>f.production.formalSource());writeFileSync(path,original);assert.throws(()=>f.production.formalSource(),{code:'CPR_CLOSED'});
 }finally{f.close();}}
});

test('frozen case lineage refuses cross-family roots and mutable source-family relabeling',()=>{
 for(const mutate of [(g:any)=>{g.cases[1].roots=g.cases[0].roots;},(g:any)=>{g.cases[0].sourceFamily='qwen';},(g:any)=>{g.cases[1].familyId=g.cases[0].familyId;g.cases[1].split='dev';}])assert.throws(()=>formalFixture(undefined,'resume',mutate),{code:'FTG_LINEAGE'});
});

test('a genuine pre-consume review of the same body cannot be spliced into a new durable role slot',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{await f.production.runFormalGeneration({transport:n.transport,execution:stageProduction(f)});const qa=f.openAudit(),request=formalReviewRequest(qa.spec,'emotion',f.production.formalSource().candidates);const port=createArtifactBroker(mkdtempSync(join(tmpdir(),'formal-old-review-synthetic-')),'synthetic-old-review',Buffer.alloc(32,7)).train;
 const prior=await n.transport.submit(request,{artifacts:port,signal:new AbortController().signal,decodeFinal:()=>true,authorizeSend:send=>send(),registerNativeCompletion:()=>{}});assert.equal(prior.outcome,'VALIDATED');let intercepted=0;n.transport.submit=async()=>{intercepted++;return prior;};const result=await runFormalTeachingCycle({...f,openAudit:()=>qa,transport:n.transport});assert.equal(result.aggregates.length,4);assert.equal(intercepted,0);assert.equal(n.sends,5);const q=f.openAudit();try{assert.notEqual(q.snapshot()!.attempts[0]!.result!.finalRef!.id,prior.finalRef!.id);}finally{q.close();}
 }finally{f.close();}
});

test('wrong frozen parent build is rejected before dispatch and before cold source reads',async()=>{
 const f=formalFixture(undefined,'resume',undefined,s=>{s.buildDigest=hash('SYNTHETIC wrong parent build');}),n=syntheticFormalTransport();try{await assert.rejects(runFormalTeachingCycle({...f,transport:n.transport}),{code:'FTG_BUILD'});assert.equal(n.sends,0);assert.throws(()=>verifyFormalTeachingCycle(f.cycle,f.production,{} as any),{code:'FTG_BUILD'});}finally{f.close();}
});

test('parent pause at final opinion write cannot leave any aggregate or FINISH after an acknowledged pause',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport(),controller=new HostAuthority(f.cycleOptions.authorityPath,f.cycle.spec.cycleId);let pauseAck=false,pauseBusy=false;
 try{await assert.rejects(runFormalTeachingCycle({...f,transport:n.transport,openAudit:()=>{const q=f.openAudit(),put=q.put.bind(q);q.put=(bucket,kind,bytes)=>{if(kind==='corpus-qa-event'){const e=JSON.parse(String(bytes));if(e.kind==='PROJECT'&&e.data.role==='independent-reviewer'){try{controller.control('PAUSED');pauseAck=true;}catch(error){pauseBusy=(error as {code:string}).code==='WF1_HOST_BUSY';throw error;}}}return put(bucket,kind,bytes);};return q;}}));assert.ok(pauseAck||pauseBusy);assert.equal(n.sends,4);
 const qa=f.openAudit();try{const state=qa.snapshot()!;assert.ok(state.items.every(i=>i.aggregate===null));assert.equal(state.status,'ACTIVE');const db=new DatabaseSync(join(f.roots.qa,'corpus-qa.sqlite'),{readOnly:true});try{const kinds=db.prepare('SELECT ref FROM events ORDER BY sequence').all().map(row=>JSON.parse(qa.read(JSON.parse(String(row.ref))).toString()).kind);assert.ok(!kinds.includes('AGGREGATE'));assert.ok(!kinds.includes('FINISH'));}finally{db.close();}}finally{qa.close();}
 assert.equal(JSON.parse(readFileSync(f.cycleOptions.authorityPath,'utf8')).status,pauseAck?'PAUSED':'ACTIVE');
 }finally{f.close();}
});

test('the frozen independent role cannot be declared inapplicable before generation',()=>{
 const n=syntheticFormalTransport();assert.throws(()=>formalFixture(undefined,'resume',g=>{g.cases[0]!.applicability['independent-reviewer']={applicable:false,reason:'SYNTHETIC attempt to remove the independent gate'};}),{code:'FTG_APPLICABILITY'});assert.equal(n.sends,0);
});

test('an empty applicable pass set cannot turn three matching N/A opinions into formal PASS',()=>{
 const f=formalFixture();try{const c=structuredClone(f.group.cases[1]!),slots={} as any;for(const role of FORMAL_REVIEW_ROLES){c.applicability[role]={applicable:false,reason:'SYNTHETIC not applicable'};slots[role]={status:'OPINION',attemptId:'synthetic',opinion:{caseId:c.caseId,inputDigest:hash('input'),rubricDigest:hash('rubric'),disposition:'N/A',reason:c.applicability[role].reason,notes:''}};}
 assert.equal(aggregateFormalCase(c,{caseId:c.caseId,prompt:'SYNTHETIC',response:'SYNTHETIC',target:''},slots).disposition,'HOLD');}finally{f.close();}
});

test('an acknowledged parent pause after HTTP dispatch prevents durable PASS and final aggregate events',async()=>{
 const f=formalFixture(),controller=new HostAuthority(f.cycleOptions.authorityPath,f.cycle.spec.cycleId);let acknowledged=false;const n=syntheticFormalTransport(async role=>{if(role==='independent-reviewer'){await new Promise<void>(r=>setImmediate(r));controller.control('PAUSED');acknowledged=true;}});
 try{await assert.rejects(runFormalTeachingCycle({...f,transport:n.transport}));assert.equal(acknowledged,true);assert.equal(n.sends,4);const q=f.openAudit();try{assert.equal(q.snapshot()!.status,'ACTIVE');assert.ok(q.snapshot()!.items.every(i=>i.aggregate===null));assert.equal(q.snapshot()!.attempts.find(a=>a.role==='independent-reviewer')!.settledAt,null);}finally{q.close();}assert.equal(JSON.parse(readFileSync(f.cycleOptions.authorityPath,'utf8')).status,'PAUSED');}finally{f.close();}
});

test('registered execution send/commit methods cannot be replaced or copied into a success writer',async()=>{
 const f=formalFixture(),n=syntheticFormalTransport();try{const execution=stageProduction(f);for(const action of [async()=>{},(run:()=>void)=>{run();run();}]){assert.throws(()=>{(execution as any).authorizeCommit=action;},TypeError);assert.throws(()=>Object.defineProperty(execution,'authorizeCommit',{value:action}),TypeError);await assert.rejects(f.production.runFormalGeneration({transport:n.transport,execution:{...execution,authorizeCommit:action} as any}),{code:'FTG_EXECUTION_IDENTITY'});}let replaced=0;(f.cycle as any).authorizeSend=async(action:()=>void)=>{replaced++;action();action();};await f.production.runFormalGeneration({transport:n.transport,execution});assert.equal(replaced,0);assert.equal(n.sends,1);assert.equal(f.production.snapshot()!.attempts.length,1);
 }finally{f.close();}
});

test('recovery fixtures refuse to recreate missing QA authority for an existing or partially written job',async()=>{
 for(const state of ['database','partial'] as const){const f=formalFixture(),n=syntheticFormalTransport();try{await f.production.runFormalGeneration({transport:n.transport,execution:stageProduction(f)});const authority=join(f.base,'qa-authority.json');if(state==='database'){const q=f.openAudit();q.close();renameSync(authority,authority+'.preserved');}else writeFileSync(join(f.roots.qa,'synthetic-partial-marker'),'SYNTHETIC partial creation');const path=f.persist();f.close();const restored=formalFixture(path);try{assert.throws(()=>restored.openAudit(),/Missing pinned authority/);assert.equal(existsSync(authority),false);}finally{restored.close();}}finally{f.close();}}
});
