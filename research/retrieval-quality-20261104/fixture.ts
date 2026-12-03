import { performance } from 'node:perf_hooks';
import { isDeepStrictEqual } from 'node:util';
import { MemoryStore } from '../../src/store.ts';
import { RetrievalService } from '../../src/retrieval.ts';
import { CoreError } from '../../src/validation.ts';
import type { SourceRef } from '../../src/contracts.ts';
import type { ConsumerRetrievalSnapshot } from '../../src/retrieval-types.ts';
import { byteSize, check } from './types.ts';
import type { ArmResult, Config, Method, Panel, Ranked, Visible } from './types.ts';
import { buildIndex, rank } from './rank.ts';
import { pack } from './output.ts';

export function createFixture(panel:Panel) {
  let wall=100_000;
  const store=new MemoryStore(':memory:',{schemaVersion:2,clock:{wall:()=>wall,monotonic:()=>0}});
  try{
    const scope=store.ensureScope({tenantId:'synthetic-new-retrieval',subjectId:'invented-subject',personaId:panel.id,relationshipId:'research'});
    const evidence=(text:string)=>({speakerId:'invented-subject',speakerRole:'subject' as const,mode:'self_report' as const,
      selectedText:text,occurredAt:null});
    const event=(key:string,text:string):SourceRef=>{wall++;const accepted=store.acceptEvent(scope,{source:'synthetic',eventKey:key,evidence:evidence(text)});return {id:accepted.id,revision:accepted.revision};};
    const publish=(root:SourceRef,statement:string)=>{
      wall++;
      const job=store.beginJob(scope,[root]),lease=store.claimLease(scope,job.id);
      store.propose(scope,job.id,lease.token,{kind:'claim',statement,basis:'self_report',validFrom:null,validTo:null});
      return {id:store.publish(scope,job.id,lease.token).id,revision:1};
    };
    const oldRoot=event('corrected',panel.corrected.oldStatement),oldMemory=publish(oldRoot,panel.corrected.oldStatement);
    wall++;
    const correctedRoot=store.reviseEvent(scope,oldRoot,evidence(panel.episodes[panel.corrected.episode]!.statements.join('\n')));
    const withdrawnRoot=event('withdrawn',panel.withdrawn.statement),withdrawnMemory=publish(withdrawnRoot,panel.withdrawn.statement);
    wall++;store.revoke(scope,withdrawnRoot);
    const roots:SourceRef[]=[],refs:SourceRef[]=[],expected:Visible[]=[];
    for(const [i,episode] of panel.episodes.entries()){
      const root=i===panel.corrected.episode?correctedRoot:event(episode.key,episode.statements.join('\n'));
      roots.push(root);
      for(const statement of episode.statements){
        const ref=publish(root,statement);refs.push(ref);expected.push({ref,statement,rootEventRefs:[root]});
      }
    }
    wall+=1000;
    const handle=store.registerConsumer('new-quality-consumer',scope,'retrieval-refs-v1');
    const snapshot=store.consumerRetrievalSnapshot(handle);
    const fixture={store,scope,handle,refs,roots,expected,baseline:snapshot,retired:[oldMemory,withdrawnMemory],
      setWall:(next:number)=>{wall=next;},wall:()=>wall,close:()=>store.close()};
    validatePool(fixture,snapshot);
    const created=refs.map(ref=>snapshot.selected.find(item=>item.memory.id===ref.id)!.memory.recordedAt);
    check(created.every((value,i)=>i===0||value>created[i-1]!),'PUBLICATION_TIME_TIE');
    return fixture;
  }catch(error){store.close();throw error;}
}
export type Fixture=ReturnType<typeof createFixture>;
const identity=(snapshot:ConsumerRetrievalSnapshot)=>{
  const {readAsOf:_,...consumer}=snapshot.consumer;
  return {authority:snapshot.authority,consumer,selected:snapshot.selected};
};
export function validatePool(fixture:Fixture,snapshot:ConsumerRetrievalSnapshot):void{
  check(snapshot.selected.length===fixture.refs.length&&new Set(fixture.refs.map(r=>r.id)).size===fixture.refs.length,'POOL_MISMATCH');
  for(const [ordinal,ref] of fixture.refs.entries()){
    const item=snapshot.selected.find(item=>item.memory.id===ref.id&&item.memory.revision===ref.revision);
    check(item,'POOL_MISMATCH');
    check(isDeepStrictEqual({ref,statement:item.memory.statement,rootEventRefs:item.rootEventRefs},fixture.expected[ordinal]),'POOL_MISMATCH');
  }
  check(isDeepStrictEqual(identity(snapshot),identity(fixture.baseline))&&snapshot.asOf>=fixture.baseline.asOf&&
    snapshot.consumer.readAsOf>=fixture.baseline.consumer.readAsOf,'AUTHORITY_CHANGED');
}
export function createEngines(fixture:Fixture,config:Config){
  let start=performance.now();const service=new RetrievalService(fixture.store);
  const binding=service.bind({epoch:{id:fixture.scope.id,generation:fixture.scope.generation,consentRevision:fixture.scope.consentRevision},publishedRefs:fixture.refs}),projection=service.refresh(binding);
  const ar0BuildMs=performance.now()-start;
  start=performance.now();const index=buildIndex(fixture.expected.map(item=>item.statement),config);
  return {service,binding,index,cost:{ar0BuildMs,tfidfBuildMs:performance.now()-start,
    ar0Projection:projection.counts,tfidfIndexBytes:index.serializedBytes,tfidfFeatures:index.features,tfidfPostings:index.postings,
    statementBytes:fixture.expected.reduce((sum,item)=>sum+Buffer.byteLength(item.statement,'utf8'),0),
    snapshotSerializedBytes:byteSize(fixture.baseline),snapshotChargedBytes:fixture.baseline.counts.bytes}};
}
export type Engines=ReturnType<typeof createEngines>;

export function compareArm(f:Fixture,e:Engines,method:Method,query:string,config:Config,afterRanking?:()=>void):ArmResult{
  const started=performance.now(),milliseconds={preGate:0,rankingApi:0,nativeResolve:0,postGate:0,pack:0,total:0};
  let stage='input',ranked:Ranked[]=[];
  try{
    check(typeof query==='string'&&query.length>0&&query.length<=config.maxQueryCodeUnits&&!query.includes('\0')&&query.trim().length>0,'QUERY_INPUT');
    stage='pre';let t=performance.now();
    const before=f.store.consumerRetrievalSnapshot(f.handle);validatePool(f,before);milliseconds.preGate=performance.now()-t;
    stage='rank';t=performance.now();let resolve:undefined|(()=>void);
    const ordinal=(id:string,revision:number)=>{
      const value=f.refs.findIndex(ref=>ref.id===id&&ref.revision===revision);check(value>=0,'POOL_MISMATCH');return value;
    };
    if(method==='fts'){
      ranked=f.store.search(f.scope,query,100).map(item=>({ordinal:ordinal(item.id,item.revision)}));
    }else if(method==='ar0'){
      const candidate=e.service.query(e.binding,{text:query,limit:32}).candidate;
      resolve=()=>{ranked=e.service.resolve(e.binding,candidate).hits.map(hit=>({ordinal:ordinal(hit.memory.id,hit.memory.revision),kind:hit.kind}));};
    }else ranked=rank(e.index,query,config);
    milliseconds.rankingApi=performance.now()-t;
    afterRanking?.(); // Separate mechanism fixtures only; formal runner never supplies this seam.
    if(resolve){stage='resolve';t=performance.now();resolve();milliseconds.nativeResolve=performance.now()-t;}
    stage='post';t=performance.now();
    const current=f.store.consumerRetrievalSnapshot(f.handle);validatePool(f,current);
    check(current.asOf>=before.asOf&&current.consumer.readAsOf>=before.consumer.readAsOf&&
      isDeepStrictEqual(identity(before),identity(current)),'AUTHORITY_CHANGED');
    milliseconds.postGate=performance.now()-t;
    stage='pack';t=performance.now();const packed=pack(f.expected,ranked,config);
    milliseconds.pack=performance.now()-t;milliseconds.total=performance.now()-started;
    return {method,ranked,...packed,milliseconds};
  }catch(error){
    milliseconds.total=performance.now()-started;
    const message=error instanceof CoreError?error.code:error instanceof Error?error.message:'UNKNOWN_THROW';
    const authority=stage==='pre'||stage==='post'||stage==='resolve'||message==='POOL_MISMATCH'||
      (error instanceof CoreError&&message!=='INVALID_INPUT');
    return {method,state:authority?'AUTHORITY_REFUSED':'INPUT_OR_ALGORITHM_ERROR',ranked:[],delivered:[],visible:[],
      visibleBytes:2,candidateBytes:2,budgetStopped:false,error:message,milliseconds};
  }
}