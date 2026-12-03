import { FormalTeacherTransport,readFormalGenerationSource } from './formal-teacher-transport.ts';
import { retainFormalCandidate,inspectFormalCandidate } from './formal-candidate-intake.ts';
import { corpusTransportCompletion } from './corpus-response-policy.ts';
import { formalTeacherAccount,validateFormalTeacherRequest } from './formal-teacher-routes.ts';
import { decodeFormalTeacherResponse } from './formal-teacher-response.ts';
import { teachingCycleBuildDigest } from './teaching-cycle-build.ts';
import { requireFormalExecution } from './corpus-resource-scheduler.ts';
import { requireFormalResultBinding,checkRetainedFormalResult,checkFormalAdmission,freezeFormal,formalCandidates,formalGenerationRequest,freshFormalAttempt,reduceFormalProduction,validateFormalProductionSpec } from './formal-teaching-types.ts';
import type { FormalProductionSpec,FormalProductionState,FormalAdmission,FormalEvent } from './formal-teaching-types.ts';
import type { CorpusExecution,CorpusExecutionLease } from './corpus-execution.ts';
import type { FormalCandidateReceipt } from './formal-candidate-intake.ts';
import { existsSync,fsyncSync,lstatSync,mkdirSync,openSync,closeSync,readFileSync,readdirSync,writeFileSync,statSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { artifactRef } from './wf1-contract.ts';
import { canonical,copyJson,hash,id,integer,shape,stop } from './wf1-json.ts';
import { createArtifactBroker,HostAuthority } from './wf1-storage.ts';
import type { ArtifactPort } from './wf1-storage.ts';
import { requireTrainingBinding } from './wf2-training-root.ts';
import { attemptReservation,productionAttemptPending,parseProductionJson,PRODUCTION,requirePurposes,validateProductionRegistry,validateProductionSpec,validatePurposes,worstCalls } from './corpus-production-types.ts';
import type { Attempt,Item,ProductionAdmission,ProductionEvent,ProductionRegistry,ProductionSpec,ProductionState,ScopedRef } from './corpus-production-types.ts';

export type ProductionStoreOptions<S extends ProductionSpec|FormalProductionSpec=ProductionSpec>={approvedTrainingRoot:string;runtimeRoot:string;authorityPath:string;spec:S;key:Uint8Array;mode:'create'|'resume'|'inspect';admission:()=>S extends FormalProductionSpec?FormalAdmission:ProductionAdmission;now?:()=>number};
const submitFormal=FormalTeacherTransport.prototype.submit,openFormalSource=FormalTeacherTransport.prototype.openGenerationSource;
const SCHEMA=[
  'CREATE TABLE events(sequence INTEGER PRIMARY KEY, previous TEXT NOT NULL, ref TEXT NOT NULL, digest TEXT NOT NULL)',
  'CREATE TABLE metadata(id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL)',
  'CREATE TABLE attempts(id TEXT PRIMARY KEY, data TEXT NOT NULL)',
  'CREATE TABLE items(id TEXT PRIMARY KEY, data TEXT NOT NULL)',
  'CREATE TABLE shards(id TEXT PRIMARY KEY, data TEXT NOT NULL)',
];
function plain(path:string,max=67108864){const s=lstatSync(path);if(!s.isFile()||s.isSymbolicLink()||s.nlink!==1||s.size>max)stop('CPR_INTEGRITY');return s;}
function newFile(path:string,bytes:string){const fd=openSync(path,'wx',0o600);try{writeFileSync(fd,bytes);fsyncSync(fd);}finally{closeSync(fd);}}
function scoped(input:ScopedRef){shape(input,['bucket','ref']);if(!/^(meta|event-\d+|attempt-\d+|shard-\d+|tokens-\d+)$/.test(input.bucket))stop('CPR_BUCKET');artifactRef(input.ref);if(input.ref.partition!=='train')stop('CPR_INTEGRITY');return input;}
const meta=(s:ProductionState)=>{const {attempts:_,items:__,shards:___,...value}=s;return value;};
function reduce(current:ProductionState|null,event:ProductionEvent,spec:ProductionSpec):ProductionState{
  shape(event,['version','kind','data']);if(event.version!=='CorpusProductionEvent/0.1')stop('CPR_EVENT');
  if(event.kind==='INIT'){if(current)stop('CPR_EXISTS');const s=copyJson(event.data) as unknown as ProductionState;if(s.version!=='CorpusProductionState/0.1'||canonical(s.spec)!==canonical(spec)||s.status!=='ACTIVE'||s.items.length!==spec.unitCount||s.attempts.length||s.shards.length||s.tokenRefs.length||s.heldFamilies.length)stop('CPR_STATE');return s;}
  if(!current)stop('CPR_STATE');const s=structuredClone(current),d=event.data as Record<string,unknown>;
  if(event.kind==='PLAN'){shape(d,['id','ref','code']);const p=s.plans.find(p=>p.id===d.id);if(!p||p.ref||p.code)stop('CPR_CAS');p.ref=d.ref as ScopedRef|null;p.code=d.code as string|null;if(p.ref)scoped(p.ref);}
  else if(event.kind==='CONSUME'){
    const a=d as unknown as Attempt;if(s.status!=='ACTIVE'||s.attempts.some(v=>v.id===a.id)||a.result!==null||a.serviceMs!==null||a.settledAtMs!==null||a.reservedMicroUsd!==attemptReservation(spec)||spec.version==='CorpusProduction/0.1'&&(s.attempts.length>=worstCalls(spec)||s.attempts.reduce((n,v)=>n+v.reservedMicroUsd!,0)+a.reservedMicroUsd!>spec.budgetMicroUsd!))stop('CPR_ONCE');
    if(!['plan','candidate','review'].includes(a.operation)||a.itemIds.length===0||new Set(a.itemIds).size!==a.itemIds.length||a.itemIds.some(unit=>!s.items.some(i=>i.unitId===unit)||s.attempts.some(old=>old.operation===a.operation&&old.itemIds.includes(unit))))stop('CPR_ONCE');
    const cap=a.operation==='plan'?16:4;if(a.itemIds.length>cap||a.operation==='candidate'&&a.itemIds.length!==4)stop('CPR_BATCH');
    if(a.operation!=='plan'&&a.itemIds.some(unit=>s.items.find(i=>i.unitId===unit)!.status!==(a.operation==='candidate'?'PLANNED':'CANDIDATE')))stop('CPR_CAS');
    artifactRef(a.requestRef);id(a.id);s.attempts.push(a);
  }else if(event.kind==='RECOVER_UNKNOWN'){shape(d,['id','decidedAtMs']);const a=s.attempts.find(a=>a.id===d.id);if(spec.version!=='CorpusProduction/0.2'||!a||!productionAttemptPending(spec,a)||a.result!==null)stop('CPR_CAS');a.settledAtMs=integer(d.decidedAtMs,a.consumedAtMs);a.serviceMs=null;a.settlementSource='RECOVERY_UNKNOWN';
  }else if(event.kind==='SETTLE'){shape(d,['id','result','serviceMs','settledAtMs']);const a=s.attempts.find(a=>a.id===d.id);if(!a||!productionAttemptPending(spec,a))stop('CPR_CAS');integer(d.serviceMs);integer(d.settledAtMs,a.consumedAtMs);a.settledAtMs=Number(d.settledAtMs);a.result=d.result as Attempt['result'];a.serviceMs=Number(d.serviceMs);}
  else if(event.kind==='ITEM'){
    shape(d,['expected','item']);const next=d.item as Item,old=s.items[next.ordinal];if(!old||old.unitId!==next.unitId||old.poolId!==next.poolId||old.status!==d.expected||!['PLANNED','CANDIDATE'].includes(old.status)||!['CANDIDATE','ACCEPTED','QUARANTINED'].includes(next.status))stop('CPR_CAS');
    if(next.status==='ACCEPTED'&&(s.status!=='ACTIVE'||old.status!=='CANDIDATE'||!next.rowRef||!next.reviewRef||s.items.some(i=>i.status==='ACCEPTED'&&(i.exactDigest===next.exactDigest||i.normalizedDigest===next.normalizedDigest||i.promptDigest===next.promptDigest))))stop('CPR_DUPLICATE');
    s.items[next.ordinal]=next;
  }else if(event.kind==='LINKS'){shape(d,['unitId','matches']);const unit=String(d.unitId),matches=d.matches as string[];if(!s.items.some(i=>i.unitId===unit&&i.candidateRef)||!Array.isArray(matches)||matches.length>spec.unitCount)stop('CPR_CAS');for(const other of matches){if(other===unit||!s.items.some(i=>i.unitId===other&&i.candidateRef))stop('CPR_CAS');const pair=[unit,other].sort() as [string,string];if(!s.duplicateLinks.some(p=>p[0]===pair[0]&&p[1]===pair[1]))s.duplicateLinks.push(pair);}
  }else if(event.kind==='HOLD'){shape(d,['familyId']);id(d.familyId);if(!s.heldFamilies.includes(String(d.familyId)))s.heldFamilies.push(String(d.familyId));}
  else if(event.kind==='SHARD'){shape(d,['ref']);const ref=scoped(d.ref as ScopedRef);if(s.shards.some(v=>v.ref.id===ref.ref.id))stop('CPR_CAS');s.shards.push(ref);}
  else if(event.kind==='TOKENS'){shape(d,['ref']);const ref=scoped(d.ref as ScopedRef);if(s.tokenRefs.some(v=>v.ref.id===ref.ref.id))stop('CPR_CAS');s.tokenRefs.push(ref);}
  else if(event.kind==='EXPORT'){shape(d,['ref']);if(s.exportRef)stop('CPR_CAS');s.exportRef=scoped(d.ref as ScopedRef);}
  else if(event.kind==='FINISH'){shape(d,['status','code','wallMs','cpuMicros','peakRss']);if(!['COMPLETED','FENCED'].includes(String(d.status))||s.status==='FENCED'&&d.status!=='FENCED')stop('CPR_CAS');if(d.status==='COMPLETED'&&(s.items.some(i=>!['ACCEPTED','QUARANTINED'].includes(i.status))||s.attempts.some(a=>productionAttemptPending(spec,a))))stop('CPR_PENDING');s.status=d.status as ProductionState['status'];s.code=d.code as string|null;for(const key of ['wallMs','cpuMicros','peakRss'] as const){integer(d[key]);s[key]=Number(d[key]);}}
  else stop('CPR_EVENT');return s;
}

/** Job-local append-only encrypted events with narrow indexed projections. No retry lease. */
export class ProductionStore<S extends ProductionSpec|FormalProductionSpec=ProductionSpec> {
  readonly spec:S;readonly mode:ProductionStoreOptions['mode'];#o:ProductionStoreOptions<S>;#key:Buffer;#host:HostAuthority;#db!:DatabaseSync;#owner:DatabaseSync;#brokers=new Map<string,ArtifactPort>();#state:ProductionState|null=null;#sequence=0;#head='0'.repeat(64);#stamp='';#closed=false;#broken=false;#loading=true;#recoverable=new Set<string>();#parents:string[]=[];
  #formalSpec:FormalProductionSpec|null=null;#formalState:FormalProductionState|null=null;#formalRunning=false;
  get #boundSpec():ProductionSpec{return (this.#formalSpec??this.spec) as ProductionSpec;}
  constructor(options:ProductionStoreOptions<S>){
    if(!(options.key instanceof Uint8Array)||options.key.length!==32)stop('CPR_KEY');this.#key=Buffer.from(options.key);try{this.#o={...options,key:this.#key};this.mode=options.mode;this.#formalSpec=(options.spec as {version:string}).version==='CorpusProduction/0.3'?validateFormalProductionSpec(options.spec):null;this.spec=(this.#formalSpec??validateProductionSpec(options.spec)) as S;if(this.#formalSpec){if(this.#formalSpec.buildDigest!==teachingCycleBuildDigest())stop('FTG_BUILD');Object.defineProperty(this,'spec',{value:this.spec,writable:false,configurable:false});Object.defineProperty(this,'mode',{value:this.mode,writable:false,configurable:false});}requireTrainingBinding(options.approvedTrainingRoot,options.runtimeRoot,this.#boundSpec.storageBindingDigest,options.authorityPath);const now=options.now??Date.now;this.#host=new HostAuthority(options.authorityPath,this.#boundSpec.jobId,now);const authority=this.#host.read(now(),options.mode!=='inspect');
    if(options.mode!=='inspect'&&(authority.runtimeId!==this.#boundSpec.runtimeId||authority.revision!==this.#boundSpec.authorityRevision||now()<this.#boundSpec.createdAt||now()>=this.#boundSpec.expiresAt))stop('CPR_AUTHORITY');this.#admission(options.mode!=='inspect');
    const root=options.runtimeRoot,path=join(root,'corpus-production.sqlite'),owner=join(root,'corpus-production-owner.sqlite');if(options.mode==='create'){if(authority.head!==null||readdirSync(root).length)stop('CPR_EXISTS');mkdirSync(join(root,'objects'));newFile(owner,'');newFile(path,'');}
    plain(owner,4096);plain(path);this.#owner=new DatabaseSync(owner,{timeout:0});try{this.#owner.exec('PRAGMA trusted_schema=OFF; BEGIN IMMEDIATE');}catch{this.#owner.close();stop('CPR_OWNER');}
    try{
      for(const suffix of ['-wal','-shm'])if(existsSync(path+suffix))stop('CPR_INTEGRITY');if(existsSync(path+'-journal')&&statSync(path+'-journal').size>0)stop('CPR_COMMIT_UNKNOWN');this.#db=new DatabaseSync(path,{timeout:0,readOnly:options.mode==='inspect'});this.#db.exec('PRAGMA trusted_schema=OFF');
      if(options.mode==='create')this.#db.exec('PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL; BEGIN IMMEDIATE; PRAGMA application_id=1129337393; PRAGMA user_version=1; '+SCHEMA.join(';')+'; COMMIT;');
      else{if(this.#db.prepare('PRAGMA application_id').get()!.application_id!==1129337393||this.#db.prepare('PRAGMA user_version').get()!.user_version!==1)stop('CPR_INTEGRITY');const tables=this.#db.prepare("SELECT sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name").all().map(r=>r.sql);if(canonical(tables)!==canonical([...SCHEMA].sort((a,b)=>a.split(' ')[2]!<b.split(' ')[2]!?-1:a.split(' ')[2]!>b.split(' ')[2]!?1:0)))stop('CPR_INTEGRITY');}
      this.#stamp=this.#fileStamp();const count=this.#db.prepare('SELECT count(*) AS n FROM events').get()!.n;integer(count,0,4096);
      for(const [i,row] of this.#db.prepare('SELECT * FROM events ORDER BY sequence').all().entries()){
        if(row.sequence!==i+1||row.previous!==this.#head||typeof row.ref!=='string'||row.ref.length>2048||row.digest!==hash(this.#head+'\n'+row.ref))stop('CPR_INTEGRITY');const ref=scoped(parseProductionJson(row.ref) as unknown as ScopedRef);if(canonical(ref)!==row.ref||ref.ref.kind!=='corpus-production-event')stop('CPR_INTEGRITY');
        const event=parseProductionJson(this.read(ref).toString('utf8')) as unknown as ProductionEvent;if(this.#formalSpec)this.#formalState=reduceFormalProduction(this.#formalState,event as unknown as FormalEvent,this.#formalSpec);else this.#state=reduce(this.#state,event,this.#boundSpec);this.#head=String(row.digest);this.#sequence=i+1;
      }
      if(options.mode!=='create'&&(!(this.#formalState??this.#state)||authority.head!==this.#head))stop('CPR_HEAD');
      if(this.#formalState)this.#verifyFormalProjection();if(this.#state){const registry=validateProductionRegistry(parseProductionJson(this.read(this.#state.registryRef).toString('utf8')),this.#boundSpec);this.#parents=registry.parentGrantIds;this.#verifyProjection();}
      if(options.mode==='resume'){if(this.#formalState){for(const a of this.#formalState.attempts)if(a.settledAt===null)this.#recoverable.add(a.id);}else if(this.#boundSpec.version==='CorpusProduction/0.2')for(const a of this.#state?.attempts??[])if(productionAttemptPending(this.#boundSpec,a))this.#recoverable.add(a.id);}this.#loading=false;this.check(options.mode!=='inspect');
    }catch(error){try{this.#db?.close();}catch{}this.#owner.close();throw error;}}catch(error){this.#key.fill(0);throw error;}
  }
  #fileStamp(){const path=join(this.#o.runtimeRoot,'corpus-production.sqlite');plain(path);const s=statSync(path,{bigint:true});return [s.dev,s.ino,s.size,s.mtimeNs,s.ctimeNs].join(':');}
  #admission(active:boolean){if(this.#formalSpec){checkFormalAdmission(this.#formalSpec,this.#o.admission());return undefined as never;}const a=this.#o.admission() as ProductionAdmission;shape(copyJson(a),['registryDigest','sourceAllowed','retainAllowed','purposes']);if(a.registryDigest!==this.#boundSpec.registryDigest||a.sourceAllowed!==true||a.retainAllowed!==true)stop('CPR_SOURCE');const purposes=validatePurposes(a.purposes);if(active){if(hash(canonical(purposes))!==this.#boundSpec.purposeDigest)stop('CPR_PURPOSE');requirePurposes(purposes,this.#boundSpec.coordinator,'curriculum',this.#parents);requirePurposes(purposes,this.#boundSpec.coordinator,'training',this.#parents);for(const pool of this.#boundSpec.pools){requirePurposes(purposes,pool.generator,'generate',this.#parents);requirePurposes(purposes,pool.reviewer,'review',this.#parents);requirePurposes(purposes,pool.generator,'training',this.#parents);requirePurposes(purposes,pool.reviewer,'training',this.#parents);}}return purposes;}
  check(active=true){return this.#check(active);}
  #check(active=true){try{if(this.#closed||this.#broken)stop('CPR_CLOSED');requireTrainingBinding(this.#o.approvedTrainingRoot,this.#o.runtimeRoot,this.#boundSpec.storageBindingDigest,this.#o.authorityPath);this.#admission(active);const now=(this.#o.now??Date.now)(),a=this.#host.read(now,active||!!this.#formalSpec);if(this.#formalSpec&&(now<this.#formalSpec.createdAt||now>=this.#formalSpec.expiresAt))stop('FTG_EXPIRED');if(this.#stamp&&this.#stamp!==this.#fileStamp())stop('CPR_INTEGRITY');if(!this.#loading&&a.head!==(this.#sequence?this.#head:null))stop('CPR_HEAD');if(active&&(this.mode==='inspect'||a.runtimeId!==this.#boundSpec.runtimeId||a.revision!==this.#boundSpec.authorityRevision||now>=this.#boundSpec.expiresAt))stop('CPR_AUTHORITY');return a;}catch(error){if(this.#formalSpec)this.#broken=true;throw error;}}
  purposes(){this.check();return this.#admission(true);}
  port(bucket:string){return this.#port(bucket);}
  #port(bucket:string):ArtifactPort{
    if(!/^(meta|event-\d+|attempt-\d+|shard-\d+|tokens-\d+)$/.test(bucket))stop('CPR_BUCKET');const prior=this.#brokers.get(bucket);if(prior)return prior;const path=join(this.#o.runtimeRoot,'objects',bucket);
    if(!existsSync(path)){this.#check();mkdirSync(path);}const stat=lstatSync(path);if(!stat.isDirectory()||stat.isSymbolicLink())stop('CPR_INTEGRITY');const raw=createArtifactBroker(path,this.#boundSpec.jobId+':'+bucket,this.#o.key,()=>this.#check(false)).train;const port={read:raw.read,put:(kind:string,bytes:string|Uint8Array)=>{this.#check();return raw.put(kind,bytes);}};if(this.#formalSpec)Object.freeze(port);this.#brokers.set(bucket,port);return port;
  }
  put(bucket:string,kind:string,bytes:string|Uint8Array):ScopedRef{const ref={bucket,ref:this.port(bucket).put(kind,bytes)};const read=this.read(ref);if(!read.equals(Buffer.from(bytes)))stop('CPR_INTEGRITY');return ref;}
  read(input:ScopedRef){return this.#read(input);}
  #read(input:ScopedRef){const ref=scoped(input);return this.#port(ref.bucket).read(ref.ref);}
  snapshot():(S extends FormalProductionSpec?FormalProductionState:ProductionState)|null{this.check(false);return structuredClone(this.#formalState??this.#state) as (S extends FormalProductionSpec?FormalProductionState:ProductionState)|null;}
  initialize(objective:string,registry:ProductionRegistry){if(this.#formalSpec)stop('FTG_PRIVATE_WRITER');this.check();if(this.#state)stop('CPR_EXISTS');const validated=validateProductionRegistry(registry,this.#boundSpec);if(hash(canonical(validated))!==this.#boundSpec.registryDigest||hash(objective)!==this.#boundSpec.objectiveDigest)stop('CPR_SOURCE');this.#parents=validated.parentGrantIds;this.check();
    const objectiveRef=this.put('meta','corpus-production-objective',objective),registryRef=this.put('meta','corpus-production-registry',canonical(validated));const plans=[];for(let i=0;i<registry.slots.length;i+=16)plans.push({id:'plan:'+i/16,itemIds:registry.slots.slice(i,i+16).map(s=>s.unitId),ref:null,code:null});
    const state:ProductionState={version:'CorpusProductionState/0.1',spec:this.#boundSpec,status:'ACTIVE',code:null,objectiveRef,registryRef,plans,attempts:[],items:registry.slots.map(s=>({ordinal:s.ordinal,unitId:s.unitId,poolId:s.poolId,status:'PLANNED',code:null,candidateRef:null,candidateDigest:null,reviewRef:null,rowRef:null,exactDigest:null,normalizedDigest:null,promptDigest:null,sketch:null})),heldFamilies:[],duplicateLinks:[],shards:[],tokenRefs:[],exportRef:null,wallMs:0,cpuMicros:0,peakRss:process.memoryUsage().rss};this.apply('INIT',state);
  }
  apply(kind:ProductionEvent['kind'],data:unknown){if(this.#formalSpec)stop('FTG_PRIVATE_WRITER');this.check();if(kind==='RECOVER_UNKNOWN'){const id=(data as {id:string}).id;if(this.mode!=='resume'||!this.#recoverable.delete(id))stop('CPR_RECOVERY_OWNER');}if(this.#sequence>=4096)stop('CPR_LIMIT');const event={version:'CorpusProductionEvent/0.1' as const,kind,data:copyJson(data)},next=reduce(this.#state,event,this.#boundSpec),ref=this.put('event-'+Math.floor(this.#sequence/128),'corpus-production-event',canonical(event)),body=canonical(ref),head=hash(this.#head+'\n'+body);
    try{this.#db.exec('BEGIN IMMEDIATE');this.#db.prepare('INSERT INTO events VALUES (?,?,?,?)').run(this.#sequence+1,this.#head,body,head);this.#db.prepare('INSERT OR REPLACE INTO metadata VALUES (1,?)').run(canonical(meta(next)));
      if(kind==='INIT')for(const item of next.items)this.#db.prepare('INSERT INTO items VALUES (?,?)').run(item.unitId,canonical(item));
      if(kind==='CONSUME'||kind==='SETTLE'||kind==='RECOVER_UNKNOWN'){const id=(data as {id:string}).id,a=next.attempts.find(a=>a.id===id)!;this.#db.prepare('INSERT OR REPLACE INTO attempts VALUES (?,?)').run(id,canonical(a));}
      if(kind==='ITEM'){const item=(data as {item:Item}).item;this.#db.prepare('UPDATE items SET data=? WHERE id=?').run(canonical(item),item.unitId);}
      if(kind==='SHARD'){const r=(data as {ref:ScopedRef}).ref;this.#db.prepare('INSERT INTO shards VALUES (?,?)').run(r.ref.id,canonical(r));}
      this.#db.exec('COMMIT');this.#host.commitHead(this.#sequence?this.#head:null,head);this.#head=head;this.#sequence++;this.#state=next;this.#stamp=this.#fileStamp();this.check();
    }catch{this.#broken=true;stop('CPR_COMMIT_UNKNOWN');}
  }
  #verifyProjection(){const s=this.#state!;if(this.#db.prepare('SELECT count(*) AS n FROM metadata').get()!.n!==1||this.#db.prepare('SELECT data FROM metadata WHERE id=1').get()?.data!==canonical(meta(s)))stop('CPR_INTEGRITY');for(const [table,expected]of [['items',s.items.map(v=>[v.unitId,canonical(v)])],['attempts',s.attempts.map(v=>[v.id,canonical(v)])],['shards',s.shards.map(v=>[v.ref.id,canonical(v)])]] as const){const actual=this.#db.prepare('SELECT id,data FROM '+table+' ORDER BY id').all().map(r=>[r.id,r.data]);if(canonical(actual)!==canonical([...expected].sort((a,b)=>a[0]!<b[0]!?-1:a[0]!>b[0]!?1:0)))stop('CPR_INTEGRITY');}}
  #formalCommit(kind:FormalEvent['kind'],data:unknown){
    this.check();const spec=this.#formalSpec;if(!spec)stop('FTG_PROFILE');if(kind==='RECOVER_UNKNOWN'&&(this.mode!=='resume'||!this.#recoverable.delete((data as {id:string}).id)))stop('FTG_RECOVERY_OWNER');
    if(this.#sequence>=64)stop('FTG_LIMIT');const event:FormalEvent={version:'FormalStoreEvent/0.3',kind,data:copyJson(data)},next=reduceFormalProduction(this.#formalState,event,spec),ref=this.put('event-0','corpus-production-event',canonical(event)),body=canonical(ref),head=hash(this.#head+'\n'+body);
    try{this.#db.exec('BEGIN IMMEDIATE');this.#db.prepare('INSERT INTO events VALUES (?,?,?,?)').run(this.#sequence+1,this.#head,body,head);const {attempts,items,...metadata}=next;this.#db.prepare('INSERT OR REPLACE INTO metadata VALUES (1,?)').run(canonical(metadata));for(const a of attempts)this.#db.prepare('INSERT OR REPLACE INTO attempts VALUES (?,?)').run(a.id,canonical(a));for(const item of items)this.#db.prepare('INSERT OR REPLACE INTO items VALUES (?,?)').run(item.caseId,canonical(item));this.#db.exec('COMMIT');this.#host.commitHead(this.#sequence?this.#head:null,head);this.#head=head;this.#sequence++;this.#formalState=next;this.#stamp=this.#fileStamp();this.check();}catch{this.#broken=true;stop('CPR_COMMIT_UNKNOWN');}
  }
  #verifyFormalProjection(){const {attempts,items,...metadata}=this.#formalState!;if(this.#db.prepare('SELECT count(*) AS n FROM metadata').get()!.n!==1||this.#db.prepare('SELECT data FROM metadata WHERE id=1').get()?.data!==canonical(metadata))stop('FTG_PROJECTION');for(const [table,expected]of [['attempts',attempts.map(a=>[a.id,canonical(a)])],['items',items.map(i=>[i.caseId,canonical(i)])],['shards',[]]] as const){const actual=this.#db.prepare('SELECT id,data FROM '+table+' ORDER BY id').all().map(r=>[r.id,r.data]);if(canonical(actual)!==canonical([...expected].sort((a,b)=>a[0]!<b[0]!?-1:1)))stop('FTG_PROJECTION');}}
  inspectFormalProduction(){return this.#inspectFormalProduction();}
  #inspectFormalProduction(){try{
    this.#check(false);const spec=this.#formalSpec,state=this.#formalState;if(!spec||!state)stop('FTG_STATE');const expected=formalGenerationRequest(spec);
    for(const a of state.attempts){const request=validateFormalTeacherRequest(parseProductionJson(this.#read(a.requestRef).toString('utf8')));if(canonical(request)!==canonical(expected)||a.requestDigest!==hash(canonical(request)))stop('FTG_REQUEST_BINDING');
      const r=a.result;if(r)checkRetainedFormalResult(r,request,ref=>this.#port(a.bucket).read(ref));
      if(a.incoming){if(!r||r.outcome!=='VALIDATED'||!r.rawRef||!r.finalRef)stop('FTG_SOURCE_BINDING');const decoded=decodeFormalTeacherResponse(request,this.#port(a.bucket).read(r.rawRef).toString('utf8'),v=>{formalCandidates(v,spec.contract);return true;});if(!decoded.accepted||canonical(decoded.value)!==canonical(r.value)||canonical(decoded.usage)!==canonical(r.usage)||decoded.returnedModel!==r.returnedModel)stop('FTG_SOURCE_BINDING');
        const view=inspectFormalCandidate(a.incoming,{batchId:spec.contract.groupId,contractDigest:spec.contractDigest},this.#port('meta'),()=>{this.#check(false);}),binding=view.envelope.source;
        requireFormalResultBinding(request,r,view.envelope.finalText,binding);if(this.#port(a.bucket).read(r.finalRef).toString('utf8')!==view.envelope.finalText)stop('FTG_SOURCE_BINDING');
        if(binding.request.digest!==a.requestDigest||canonical(binding.final.artifact)!==canonical(r.finalRef)||binding.transportLane!==r.transportLane||view.envelope.finalText!==decoded.final||binding.final.valueDigest!==hash(canonical(r.value)))stop('FTG_SOURCE_BINDING');
      }
    }
    this.#check(false);return freezeFormal(structuredClone(state));
  }catch(error){this.#broken=true;throw error;}}
  formalSource(){return this.#formalSource();}
  #formalSource(){const state=this.#inspectFormalProduction(),a=state.attempts[0];if(state.status!=='COMPLETED'||!a?.incoming||a.result?.outcome!=='VALIDATED'||state.items.some(i=>i.status!=='INCOMING_UNVERIFIED'))stop('FTG_SOURCE_STATE');return freezeFormal({state,source:{jobId:state.spec.jobId,specDigest:hash(canonical(state.spec)),committedHead:this.#head,incomingDigest:a.incoming.digest},candidates:formalCandidates(a.result.value,state.spec.contract)});}
  async runFormalGeneration(options:{transport:FormalTeacherTransport;execution:CorpusExecution;signal?:AbortSignal}){
    const spec=this.#formalSpec;if(!spec)stop('FTG_PROFILE');if(this.mode==='inspect')return this.inspectFormalProduction();if(this.#formalRunning)stop('FTG_OWNER');
    const execution=requireFormalExecution(options.execution,{stage:'PRODUCTION',specDigest:hash(canonical(spec)),jobId:spec.jobId}),guard=()=>{this.check();execution.check();};let lease:CorpusExecutionLease|undefined,sent=false;const completion=corpusTransportCompletion();
    const authorizeCommit=execution.authorizeCommit.bind(execution),commit=(kind:FormalEvent['kind'],data:unknown)=>{let open=true,called=false;try{const value:unknown=authorizeCommit(()=>{if(!open||called)stop('FTG_COMMIT_GATE');called=true;guard();this.#formalCommit(kind,data);guard();});if(!called||value!==undefined)stop('FTG_COMMIT_GATE');}finally{open=false;}};
    this.#formalRunning=true;try{guard();if(!this.#formalState)commit('INIT',{spec});
      for(const a of this.#formalState!.attempts)if(a.settledAt===null){if(!this.#recoverable.has(a.id))stop('FTG_PENDING');commit('RECOVER_UNKNOWN',{id:a.id,at:(this.#o.now??Date.now)()});}
      if(!this.#formalState!.attempts.length){const request=formalGenerationRequest(spec),id='generate:'+spec.contract.groupId,account=formalTeacherAccount(request);lease=await execution.acquire({jobId:spec.jobId,attemptId:id,provider:account.provider,accountRef:account.accountRef,requestBytes:Buffer.byteLength(request.body),responseBytes:262144,expiresAt:spec.expiresAt},options.signal);guard();lease.check();
        const requestRef=this.put('attempt-0','formal-teacher-request',canonical(request));commit('CONSUME',freshFormalAttempt(id,'main','attempt-0',requestRef,request,(this.#o.now??Date.now)()));lease.consumed();
        const result=await completion.observe(registerNativeCompletion=>submitFormal.call(options.transport,request,{artifacts:this.port('attempt-0'),signal:options.signal??new AbortController().signal,decodeFinal:v=>{formalCandidates(v,spec.contract);return true;},authorizeSend:send=>{guard();if(sent)stop('FTG_ONCE');sent=true;return execution.authorizeSend(()=>this.authorizeSend(send));},registerNativeCompletion}));
        lease.settle({localReleased:completion.released(sent),remoteUnknown:result.outcome==='SUBMIT_UNKNOWN',httpStatus:result.httpStatus,retryAfterMs:result.retryAfterMs,retryAfterInvalid:result.retryAfterStatus==='INVALID'});let incoming:FormalCandidateReceipt|null=null;
        if(result.outcome==='VALIDATED'){try{const source=openFormalSource.call(options.transport,result,guard);try{if(readFormalGenerationSource(source).binding.request.digest!==hash(canonical(request)))stop('FTG_REQUEST_BINDING');incoming=retainFormalCandidate(source,{batchId:spec.contract.groupId,contractDigest:spec.contractDigest},this.port('meta'));}finally{source.close();}}catch{guard();}}
        guard();commit('SETTLE',{id,at:(this.#o.now??Date.now)(),result,incoming});
      }
      if(this.#formalState!.status==='ACTIVE'){commit('PROJECT',{});commit('FINISH',{});}return this.inspectFormalProduction();
    }catch(error){try{lease?.abandon(completion.released(sent));}catch{}throw error;}finally{this.#formalRunning=false;}
  }

  /** Only an actual store can issue this final-source capability. No writer is exposed. */
  openFormalArchiveSource(){
    this.#check(false);if(!this.#formalSpec||this.#formalSpec.buildDigest!==teachingCycleBuildDigest())stop('FTG_BUILD');
    let closed=false;const close=()=>{closed=true;},head=this.#head;
    const check=()=>{try{if(closed)stop('FQA_SOURCE_CLOSED');this.#check(false);if(!this.#formalSpec||this.#formalSpec.buildDigest!==teachingCycleBuildDigest())stop('FTG_BUILD');if(closed||this.#closed||this.#broken||this.#head!==head)stop('FQA_SOURCE_CHANGED');}catch(error){close();throw error;}};
    const read=():ProductionArchiveView=>{try{check();const value=(()=>{const source=this.#formalSource();return freezeFormal({...source,head:this.#head,sequence:this.#sequence});})();check();return value;}catch(error){close();throw error;}};
    read();const reader=Object.freeze({check,close});productionArchiveSources.set(reader,Object.freeze({check,read}));return reader;
  }
  authorizeSend<T>(send:()=>T):T{this.check();return this.#host.dispatch(this.#head,()=>{this.check();return send();});}
  control(status:'PAUSED'|'REVOKED'){this.check();this.#host.control(status);}
  close(){if(this.#closed)return;this.#closed=true;try{this.#db.close();}finally{try{this.#owner.close();}finally{this.#key.fill(0);this.#brokers.clear();}}}
}
export const openProductionJob=(options:ProductionStoreOptions)=>new ProductionStore(options);

export type ProductionArchiveView=ReturnType<ProductionStore<FormalProductionSpec>['formalSource']>&{head:string;sequence:number};
const productionArchiveSources=new WeakMap<object,{check:()=>void;read:()=>ProductionArchiveView}>();
export function productionArchiveCapability(reader:object){const cap=productionArchiveSources.get(reader);if(!cap)stop('FQA_SOURCE_CAPABILITY');return cap;}
