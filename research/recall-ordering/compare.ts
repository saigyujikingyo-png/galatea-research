import { createHash } from 'node:crypto';
import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { SourceRef } from '../../src/contracts.ts';
import { createSyntheticFixture, publishSynthetic, syntheticEvidence } from '../retrieval-baseline/fixture.ts';
import { evaluateOrdinals } from '../retrieval-baseline/evaluate.ts';
import { RECALL_COHORT, RECALL_PROTOCOL } from './fixtures.ts';
import type { RecallDocument, RecallFamily, RecallQuery } from './fixtures.ts';

export type RecallArm = typeof RECALL_PROTOCOL.arms[number];
export type RecallSelection = Readonly<{ ordinals:number[]; duplicateSourcePairs:number; sourcePairs:number }>;
type RecallRequest = Pick<RecallQuery,'text'|'currentSourceOrdinals'>;
const refKey = (ref:SourceRef) => `${ref.id}:${ref.revision}`;

export function createOrderingFixture(documents:readonly RecallDocument[],asOf:number=RECALL_PROTOCOL.asOf) {
  let previous=100_000;
  for(const document of documents) {
    if(!Number.isSafeInteger(document.recordedAt)||document.recordedAt<previous||
      !Number.isSafeInteger(document.root)||document.root<0)throw Error('INVALID_RECALL_DOCUMENT');
    previous=document.recordedAt;
  }
  if(!Number.isSafeInteger(asOf)||asOf<previous)throw Error('INVALID_RECALL_CLOCK');
  const fixture=createSyntheticFixture([]);
  let wall=100_000;
  const setWall=(value:number)=>{fixture.setWall(value);wall=value;};
  try {
    for(const document of documents) {
      setWall(document.recordedAt);
      let root=fixture.roots.get(document.root);
      if(!root) {
        root=fixture.store.acceptEvent(fixture.scope,{source:'synthetic-recall-ordering',eventKey:String(document.root),
          evidence:syntheticEvidence(String(document.root))});
        fixture.roots.set(document.root,root);
      }
      fixture.refs.push(publishSynthetic(fixture.store,fixture.scope,[root],document.statement,document.validTo??null));
    }
    setWall(asOf);
    return {...fixture,setWall,now:()=>wall};
  } catch(error) {fixture.close();throw error;}
}
export type OrderingFixture = ReturnType<typeof createOrderingFixture>;

export function compareRecallQuery(fixture:OrderingFixture,request:RecallRequest,afterCapture?:()=>void) {
  const {store,scope,refs}=fixture;
  if(new Set(request.currentSourceOrdinals).size!==request.currentSourceOrdinals.length||
    request.currentSourceOrdinals.some(ordinal=>!Number.isSafeInteger(ordinal)||ordinal<0||ordinal>=refs.length))
    throw Error('INVALID_CURRENT_SOURCE_ORDINAL');
  const before=fixture.now(),ordinalByRef=new Map(refs.map((ref,ordinal)=>[refKey(ref),ordinal]));
  if(ordinalByRef.size!==refs.length)throw Error('DUPLICATE_RECALL_REF');
  const candidates=store.search(scope,request.text,RECALL_PROTOCOL.candidateBudget)
    .map(({id,revision})=>({id,revision}));
  afterCapture?.();
  if(fixture.now()<before)throw Error('RECALL_CLOCK_ROLLBACK');
  const currentScope=store.scope(scope.id);
  if(currentScope.generation!==scope.generation||currentScope.consentRevision!==scope.consentRevision)
    throw Error('RECALL_SCOPE_CHANGED');
  const currentRefs=request.currentSourceOrdinals.map(ordinal=>refs[ordinal]!);
  if(currentRefs.some(ref=>store.read(scope,ref)===null))throw Error('RECALL_CURRENT_SOURCE_UNAVAILABLE');
  const currentSources=new Set(currentRefs.length?store.publishedEventSources(scope,currentRefs).map(refKey):[]);
  const ordinalOf=(ref:SourceRef)=>{
    const ordinal=ordinalByRef.get(refKey(ref));
    if(ordinal===undefined)throw Error('RECALL_CANDIDATE_OUTSIDE_FIXTURE');
    return ordinal;
  };
  const rejectedOrdinals:number[]=[];
  const valid=candidates.flatMap((ref,position)=>{
    const ordinal=ordinalOf(ref),record=store.read(scope,ref);
    if(!record){rejectedOrdinals.push(ordinal);return [];}
    return [{ordinal,position,recordedAt:record.recordedAt,
      sources:new Set(store.publishedEventSources(scope,[ref]).map(refKey))}];
  });
  const select=(rows:typeof valid):RecallSelection=>{
    const selected=rows.slice(0,RECALL_PROTOCOL.topK);
    let duplicateSourcePairs=0;
    for(let left=0;left<selected.length;left++)for(let right=left+1;right<selected.length;right++) {
      if([...selected[left]!.sources].some(source=>selected[right]!.sources.has(source)))duplicateSourcePairs++;
    }
    return {ordinals:selected.map(row=>row.ordinal),duplicateSourcePairs,
      sourcePairs:selected.length<2?0:selected.length*(selected.length-1)/2};
  };
  const recent=[...valid].sort((left,right)=>right.recordedAt-left.recordedAt||left.position-right.position);
  const excludedOrdinals=recent.filter(row=>[...row.sources].some(source=>currentSources.has(source))).map(row=>row.ordinal);
  const arms:Record<RecallArm,RecallSelection>={original:select(valid),recent:select(recent),
    recentExcludingCurrent:select(recent.filter(row=>![...row.sources].some(source=>currentSources.has(source))))};
  return {candidateOrdinals:candidates.map(ordinalOf),rejectedOrdinals,excludedOrdinals,arms};
}

export function measureRecallSelection(family:RecallFamily,query:RecallQuery,selection:RecallSelection) {
  const evaluation=evaluateOrdinals(family,query,selection.ordinals);
  return {hitAt3:query.relevantOrdinals.length?selection.ordinals.some(ordinal=>query.relevantOrdinals.includes(ordinal)):null,
    recallAt3:evaluation.recallAt3,unknownNonempty:evaluation.unknownNonempty,
    rareLiteralAt3:evaluation.exactAt3?.eligible?evaluation.exactAt3.hits>0:null,
    duplicateSourcePairs:selection.duplicateSourcePairs,sourcePairs:selection.sourcePairs,returnedCount:selection.ordinals.length};
}

type Metrics = ReturnType<typeof measureRecallSelection>;
export function summarizeRecallMetrics(rows:readonly Metrics[]) {
  const fraction=(values:readonly (boolean|null)[])=>{
    const eligible=values.filter(value=>value!==null);
    return {numerator:eligible.filter(value=>value).length,denominator:eligible.length};
  };
  const recalls=rows.map(row=>row.recallAt3).filter(value=>value!==null);
  return {hitAt3:fraction(rows.map(row=>row.hitAt3)),
    recallAt3:{mean:recalls.length?recalls.reduce((total,value)=>total+value,0)/recalls.length:null,denominator:recalls.length},
    unknownNonempty:fraction(rows.map(row=>row.unknownNonempty)),
    rareLiteralAt3:fraction(rows.map(row=>row.rareLiteralAt3)),
    duplicateSourcePairs:rows.reduce((total,row)=>total+row.duplicateSourcePairs,0),
    sourcePairs:rows.reduce((total,row)=>total+row.sourcePairs,0),
    returnedCount:rows.reduce((total,row)=>total+row.returnedCount,0),queries:rows.length};
}

const root=join(dirname(fileURLToPath(import.meta.url)),'../..');
const sha=(bytes:Uint8Array|string)=>createHash('sha256').update(bytes).digest('hex');

function describe() {
  return {protocol:RECALL_PROTOCOL,fixtureSha256:sha(readFileSync(join(root,'research/recall-ordering/fixtures.ts'))),
    families:RECALL_COHORT.length,documents:RECALL_COHORT.reduce((total,family)=>total+family.documents.length,0),
    queries:RECALL_COHORT.reduce((total,family)=>total+family.queries.length,0)};
}

function runFrozenComparison() {
  const files=[...readdirSync(join(root,'src')).filter(file=>file.endsWith('.ts')).map(file=>`src/${file}`),
    'research/recall-ordering/compare.ts','research/recall-ordering/fixtures.ts',
    'research/retrieval-baseline/fixture.ts','research/retrieval-baseline/evaluate.ts','research/retrieval-baseline/cohort.ts',
    'package-lock.json','tsconfig.json'].sort();
  const sources=files.map(path=>({path,sha256:sha(readFileSync(join(root,path)))}));
  const rows=RECALL_COHORT.flatMap(family=>{
    const fixture=createOrderingFixture(family.documents);
    try {
      return family.queries.map(query=>{
        const comparison=compareRecallQuery(fixture,query);
        const metrics=Object.fromEntries(RECALL_PROTOCOL.arms.map(arm=>[arm,measureRecallSelection(family,query,comparison.arms[arm])])) as Record<RecallArm,Metrics>;
        return {family:family.id,query:query.id,status:query.status,
          candidateRecallCeiling:query.relevantOrdinals.length?
            query.relevantOrdinals.filter(ordinal=>comparison.candidateOrdinals.includes(ordinal)).length/query.relevantOrdinals.length:null,
          ...comparison,metrics};
      });
    } finally {fixture.close();}
  });
  return {...describe(),nodeVersion:process.version,platform:process.platform,architecture:process.arch,
    sourceSha256:sha(sources.map(source=>`${source.path}\0${source.sha256}\n`).join('')),sources,
    acceptance:{syntheticOnly:true,ar1:'NOT_ESTABLISHED',realQualityBenefit:'NOT_EVALUATED',
      modelExecution:'NOT_RUN',weightUpdate:'NOT_RUN',sparkExecution:'NOT_RUN'},
    summary:Object.fromEntries(RECALL_PROTOCOL.arms.map(arm=>[arm,summarizeRecallMetrics(rows.map(row=>row.metrics[arm]))])),rows};
}

if(import.meta.main) {
  const args=process.argv.slice(2),description=describe();
  if(args.length===1&&args[0]==='--describe')console.log(JSON.stringify(description,null,2));
  else if(args.length===2&&args[0]==='--run'&&args[1]===`--fixture-sha256=${description.fixtureSha256}`)
    console.log(JSON.stringify(runFrozenComparison(),null,2));
  else throw Error('RECALL_RUN_REQUIRES_EXPLICIT_RUN_AND_FROZEN_FIXTURE_HASH');
}
