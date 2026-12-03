import { byteSize, check } from './types.ts';
import type { Config, Ranked } from './types.ts';

export type Vector = Array<[string,number]>;
export type TfIdfIndex = {vocabulary:Vector;documents:Vector[];serializedBytes:number;features:number;postings:number};
function normalized(text:string):string {
  return text.normalize('NFKC').toLowerCase().replace(/\s+/gu,' ');
}
function frequencies(text:string):Map<string,number> {
  const points=Array.from(normalized(text)), counts=new Map<string,number>();
  for(const n of [2,3])for(let i=0;i+n<=points.length;i++){
    const key=n+':'+points.slice(i,i+n).join('');
    counts.set(key,(counts.get(key)??0)+1);
  }
  return counts;
}
function unit(entries:Vector):Vector {
  const norm=Math.sqrt(entries.reduce((sum,[,value])=>sum+value*value,0));
  return norm===0?[]:entries.map(([term,value])=>[term,value/norm]);
}
export function buildIndex(statements:readonly string[],config:Config):TfIdfIndex {
  check(statements.length>0&&statements.length<=config.poolSize,'INDEX_POOL_LIMIT');
  let points=0;
  for(const statement of statements){
    check(typeof statement==='string'&&statement.length<=config.maxStatementCodeUnits&&!statement.includes('\0'),'INDEX_INPUT');
    points+=Array.from(normalized(statement)).length;
  }
  check(points<=config.maxNormalizedCodePoints,'INDEX_INPUT_LIMIT');
  const counts=statements.map(frequencies),df=new Map<string,number>();
  for(const terms of counts)for(const term of terms.keys())df.set(term,(df.get(term)??0)+1);
  const vocabulary:Vector=[...df].sort(([a],[b])=>a<b?-1:a>b?1:0)
    .map(([term,count])=>[term,Math.log((statements.length+1)/(count+1))+1]);
  const idf=new Map(vocabulary);
  const documents=counts.map(count=>unit([...count].sort(([a],[b])=>a<b?-1:a>b?1:0)
    .map(([term,tf]):[string,number]=>[term,tf*idf.get(term)!])));
  const serializedBytes=byteSize({vocabulary,documents});
  check(serializedBytes<=config.maxIndexBytes,'INDEX_BYTE_LIMIT');
  return {vocabulary,documents,serializedBytes,features:vocabulary.length,
    postings:documents.reduce((sum,vector)=>sum+vector.length,0)};
}
export function rank(index:TfIdfIndex,query:string,config:Config):Ranked[] {
  check(typeof query==='string'&&query.length>0&&query.length<=config.maxQueryCodeUnits&&!query.includes('\0')
    &&normalized(query).trim().length>0,'QUERY_INPUT');
  const idf=new Map(index.vocabulary);
  const queryVector=new Map(unit([...frequencies(query)].filter(([term])=>idf.has(term))
    .map(([term,tf]):[string,number]=>[term,tf*idf.get(term)!])));
  return index.documents.map((document,ordinal)=>({ordinal,
    score:document.reduce((sum,[term,weight])=>sum+weight*(queryVector.get(term)??0),0)}))
    .filter(hit=>hit.score>0).sort((a,b)=>b.score-a.score||a.ordinal-b.ordinal);
}