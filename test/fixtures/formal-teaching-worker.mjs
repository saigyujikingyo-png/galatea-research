import { formalFixture,syntheticFormalTransport } from '../formal-teaching-fixture.ts';
import { runFormalTeachingCycle,verifyFormalTeachingCycle } from '../../src/formal-teaching-runner.ts';
import { FormalTeacherTransport } from '../../src/formal-teacher-transport.ts';
const [action,arg]=process.argv.slice(2);
if(action==='verify'){
 const f=formalFixture(arg,'inspect');try{const qa=f.openAudit();try{const result=verifyFormalTeachingCycle(f.cycle,f.production,qa);const transport=new FormalTeacherTransport({});let refused=false;try{transport.openGenerationSource(f.production.snapshot().attempts[0].result,()=>{});}catch{refused=true;}process.stdout.write(JSON.stringify({result,liveCapabilityRestored:!refused}));}finally{qa.close();}}finally{f.close();}
}else if(action==='crash'){
 const f=formalFixture(),path=f.persist();process.stdout.write(path+'\n');
 const crash=()=>{f.persist();process.exit(17);};
 const hook=(store,kind)=>{const put=store.put.bind(store);store.put=(bucket,name,bytes)=>{if(name===kind){const e=JSON.parse(String(bytes));if(arg==='generation-settle'&&kind==='corpus-production-event'&&e.kind==='SETTLE'||arg==='generation-project'&&kind==='corpus-production-event'&&e.kind==='PROJECT'||arg==='review-settle'&&kind==='corpus-qa-event'&&e.kind==='SETTLE'||arg==='review-project'&&kind==='corpus-qa-event'&&e.kind==='PROJECT'||arg==='review-aggregate'&&kind==='corpus-qa-event'&&e.kind==='AGGREGATE')crash();}return put(bucket,name,bytes);};};hook(f.production,'corpus-production-event');
 const native=syntheticFormalTransport(role=>{if(arg==='generation-consumed'&&role==='main')crash();});
 await runFormalTeachingCycle({...f,openAudit:()=>{const q=f.openAudit();f.persist();hook(q,'corpus-qa-event');return q;},transport:native.transport});throw new Error('crash window not reached');
}else throw new Error('unknown worker action');
