import { readFileSync } from 'node:fs';
import { byteSize, check } from './types.ts';
import type { Cohort, Config, GoldFile, Panel, Visible } from './types.ts';
export const readJson = <T>(path:string|URL):T => JSON.parse(readFileSync(path,'utf8')) as T;

export function validate(cohort:Cohort,gold:GoldFile,config:Config):void {
  check(cohort.synthetic===true&&cohort.panels.length===config.expectedPanels,'COHORT_COUNT');
  check(config.ngrams.join(',')==='2,3'&&config.poolSize===32&&config.visibleBytes===1024&&config.visibleItems===8,'CONFIG');
  const ids=new Set<string>(),panelIds=new Set<string>();let supported=0,unsupported=0;
  for(const panel of cohort.panels){
    check(!panelIds.has(panel.id),'DUPLICATE_PANEL');panelIds.add(panel.id);
    const statements=panel.episodes.flatMap(e=>e.statements);
    check(panel.episodes.length===8&&panel.episodes.every(e=>e.statements.length===4)&&statements.length===32,'POOL_COUNT');
    check(panel.queries.length===12,'QUERY_COUNT');
    check(statements.every(s=>typeof s==='string'&&s.length>0&&s.length<=config.maxStatementCodeUnits&&!s.includes('\0')),'STATEMENT');
    check(panel.corrected.episode>=0&&panel.corrected.episode<8&&Number.isInteger(panel.corrected.episode),'CORRECTION');
    for(const query of panel.queries){
      check(!ids.has(query.id),'DUPLICATE_QUERY');ids.add(query.id);
      check(query.text.length>0&&query.text.length<=config.maxQueryCodeUnits&&!query.text.includes('\0'),'QUERY');
      const label=gold.queries.filter(g=>g.id===query.id);
      check(label.length===1&&label[0]!.panel===panel.id,'GOLD_ID');
      const g=label[0]!,good=(n:number)=>Number.isInteger(n)&&n>=0&&n<statements.length;
      check(g.relevant.every(good)&&new Set(g.relevant).size===g.relevant.length,'GOLD_RELEVANT');
      check(g.sufficientSets.every(set=>set.length>0&&new Set(set).size===set.length&&
        set.every(n=>good(n)&&g.relevant.includes(n))),'GOLD_SUFFICIENT');
      check(!g.sufficientSets.some((set,i)=>g.sufficientSets.some((other,j)=>i!==j&&other.every(n=>set.includes(n)))),'GOLD_NONMINIMAL');
      check((g.relevant.length>0)===(g.sufficientSets.length>0),'GOLD_EMPTY');
      if(g.sufficientSets.length)supported++;else unsupported++;
    }
  }
  check(gold.queries.length===ids.size&&supported===config.expectedSupported&&unsupported===config.expectedUnsupported,'GOLD_COUNT');
}
export function placeholders(panel:Panel):Visible[] {
  const uuid=(n:number)=>'00000000-0000-4000-8000-'+String(n).padStart(12,'0');
  let ordinal=0;
  return panel.episodes.flatMap((episode,root)=>episode.statements.map(statement=>({
    ref:{id:uuid(++ordinal),revision:1},statement,
    rootEventRefs:[{id:uuid(1000+root),revision:root===panel.corrected.episode?2:1}],
  })));
}
export function audit(cohort:Cohort,gold:GoldFile,config:Config){
  validate(cohort,gold,config);
  const panels=cohort.panels.map(panel=>{
    const items=placeholders(panel);
    const records=items.map((item,ordinal)=>({ordinal,bytes:byteSize([item]),fits:byteSize([item])<=config.visibleBytes}));
    const queries=gold.queries.filter(g=>g.panel===panel.id).map(g=>{
      const sufficientSets=g.sufficientSets.map(set=>({ordinals:set,bytes:byteSize(set.map(i=>items[i])),
        items:set.length,fits:set.length<=config.visibleItems&&byteSize(set.map(i=>items[i]))<=config.visibleBytes}));
      return {id:g.id,supported:sufficientSets.length>0,sufficientSets,
        fits:sufficientSets.length===0||sufficientSets.some(set=>set.fits)};
    });
    return {id:panel.id,records,queries,pass:records.every(r=>r.fits)&&queries.every(q=>q.fits)};
  });
  return {status:panels.every(p=>p.pass)?'PASS':'FAIL',rankingExecuted:false,
    frame:'JSON.stringify(array), UTF-8, fixed 36-character UUIDs, revision 1 or 2',panels};
}