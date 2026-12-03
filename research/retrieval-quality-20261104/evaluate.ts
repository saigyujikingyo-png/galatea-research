import { METHODS } from './types.ts';
import type { ArmResult, Config, Gold, Method } from './types.ts';

export function evaluate(arm:ArmResult,gold:Gold,roots:readonly string[]) {
  const returned=new Set(arm.delivered),relevant=new Set(gold.relevant);
  const matched=arm.delivered.filter(ordinal=>relevant.has(ordinal));
  const supporting=new Set(gold.sufficientSets.flat()),supportedRows=arm.delivered.filter(ordinal=>supporting.has(ordinal));
  const normal=arm.state==='RETURNED_EMPTY'||arm.state==='RETURNED_NONEMPTY',supported=gold.sufficientSets.length>0;
  return {
    supported,pairedEligible:normal,
    hitAny:normal&&supported?matched.length>0:null,
    fullSupport:normal&&supported?gold.sufficientSets.some(set=>set.every(ordinal=>returned.has(ordinal))):null,
    recall:{numerator:normal&&supported?matched.length:null,denominator:normal&&supported?relevant.size:null,
      value:normal&&supported?matched.length/relevant.size:null},
    supportPrecision:{numerator:normal?supportedRows.length:null,denominator:normal?arm.delivered.length:null,
      value:normal&&arm.delivered.length?supportedRows.length/arm.delivered.length:null},
    distinctSupportingRoots:normal?[...new Set(supportedRows.map(ordinal=>roots[ordinal]))]:null,
    correctEmpty:normal&&!supported?arm.state==='RETURNED_EMPTY':null,
    unsupportedNonempty:normal&&!supported?arm.state==='RETURNED_NONEMPTY':null,
  };
}
export type Evaluated = {id:string;panel:string;category:string;arms:Record<Method,ReturnType<typeof evaluate>>};
export function summarize(rows:Evaluated[],config:Config) {
  const isPaired=(row:Evaluated)=>METHODS.every(method=>row.arms[method].pairedEligible);
  const supported=rows.filter(row=>row.arms.fts.supported),unknown=rows.filter(row=>!row.arms.fts.supported);
  const complete=rows.length===config.expectedSupported+config.expectedUnsupported&&
    supported.length===config.expectedSupported&&unknown.length===config.expectedUnsupported&&rows.every(isPaired);
  const denominator=(input:Evaluated[])=>({queries:input.length,supported:input.filter(r=>r.arms.fts.supported).length,
    unsupported:input.filter(r=>!r.arms.fts.supported).length});
  const count=(input:Evaluated[],method:Method)=>{
    const n=denominator(input),fullSupport=input.filter(r=>r.arms[method].fullSupport===true).length;
    const correctEmpty=input.filter(r=>r.arms[method].correctEmpty===true).length;
    return {...n,fullSupport,hitAny:input.filter(r=>r.arms[method].hitAny===true).length,correctEmpty,
      unsupportedNonempty:input.filter(r=>r.arms[method].unsupportedNonempty===true).length,
      fullSupportRate:n.supported?fullSupport/n.supported:null,correctEmptyRate:n.unsupported?correctEmpty/n.unsupported:null};
  };
  const groups=(input:Evaluated[])=>Object.fromEntries(METHODS.map(method=>[method,{
    planned:denominator(input),
    observed:count(input.filter(r=>r.arms[method].pairedEligible),method),
    paired:count(input.filter(isPaired),method),
    unpaired:denominator(input.filter(r=>!isPaired(r))),
  }])) as Record<Method,{planned:ReturnType<typeof denominator>;observed:ReturnType<typeof count>;
    paired:ReturnType<typeof count>;unpaired:ReturnType<typeof denominator>}>;
  const aggregate=groups(rows);
  function pairs(input:Evaluated[]){
    return Object.fromEntries((['fts','ar0'] as const).map(baseline=>{
      const paired=input.filter(isPaired),supportedPairs=paired.filter(r=>r.arms.tfidf.supported);
      const unknownPairs=paired.filter(r=>!r.arms.tfidf.supported);
      const compare=(rs:Evaluated[],key:'fullSupport'|'correctEmpty')=>({
        wins:rs.filter(r=>r.arms.tfidf[key]===true&&r.arms[baseline][key]===false).length,
        losses:rs.filter(r=>r.arms.tfidf[key]===false&&r.arms[baseline][key]===true).length,
        ties:rs.filter(r=>r.arms.tfidf[key]===r.arms[baseline][key]).length,denominator:rs.length,
      });
      return [baseline,{fullSupport:compare(supportedPairs,'fullSupport'),correctEmpty:compare(unknownPairs,'correctEmpty'),
        unpaired:input.length-paired.length}];
    }));
  }
  const slice=(key:'panel'|'category')=>Object.fromEntries([...new Set(rows.map(row=>row[key]))]
    .map(value=>{const part=rows.filter(row=>row[key]===value);return[value,{counts:groups(part),paired:pairs(part)}];}));
  const gain=complete?aggregate.tfidf.paired.fullSupport-Math.max(aggregate.fts.paired.fullSupport,aggregate.ar0.paired.fullSupport):null;
  const noExtraUnknown=complete?aggregate.tfidf.paired.unsupportedNonempty<=Math.min(aggregate.fts.paired.unsupportedNonempty,
    aggregate.ar0.paired.unsupportedNonempty):null;
  return {complete,decision:!complete?'INCOMPLETE':gain!>=config.minAdditionalFullSupport&&noExtraUnknown?
    'FINITE_COHORT_FOLLOWUP_SIGNAL':'NO_PROMOTION_SUPPORT',aggregate,fullSupportGain:gain,noExtraUnknown,
    paired:pairs(rows),byPanel:slice('panel'),byCategory:slice('category')};
}