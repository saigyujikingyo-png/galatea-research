import assert from 'node:assert/strict';
import test from 'node:test';
import { constant } from './orient-fit.ts';
import { readRegulator } from './orient-regulator.ts';
import { OrientReturn } from './orient-return.ts';
import { replay } from './orient-replay.ts';
import type { Visit } from './orient-replay.ts';
import { foregroundWorker, scoreWork, WorkDesk, workCases } from './orient-work.ts';
import type { Workload } from './orient-work.ts';

const original={ref:{id:'day',revision:1},itemId:1,sourceKey:'desk'};
const item={id:'item',source:'desk',symbol:17,open:0,due:1,value:1 as const};
const reading={id:'item',source:'desk',symbol:17};
const workload:Workload={items:[item],potential:[reading,reading],heavy:[false,false]};
const visit=(target:string|null,switched=false,returned=false):Visit=>({at:10,target,read:1,step:false,switched,returned});

test('paid source-bound work advances once before its deadline and requires the correct symbol',()=>{
  const desk=new WorkDesk(workload);
  assert.equal(desk.take(0,'other',reading),null);assert.equal(desk.take(0,'desk',{...reading,symbol:3}),null);
  assert.equal(desk.take(2,'desk',reading),null);assert.equal(desk.take(0,'desk',null),null);
  assert.equal(desk.take(1,'desk',reading),item);assert.equal(desk.take(1,'desk',reading),null);
  const wrong=foregroundWorker(workload,'desk');wrong.observe(visit('lamp',true));wrong.observe(visit(null));
  assert.equal(wrong.receipts.length,0);
  const back=foregroundWorker(workload,'desk');back.observe(visit('lamp',true));back.observe(visit(null,false,true));
  assert.deepEqual(back.receipts,[{slot:1,id:'item',source:'desk'}]);
});

test('two controls share the world and deadlines when the meaning of the internal signal reverses',()=>{
  const bank=workCases(41828,1,true);
  for(let i=0;i<bank.length;i+=2){
    const ordinary=bank[i]!,reverse=bank[i+1]!;
    assert.deepEqual(ordinary.desk,reverse.desk);assert.deepEqual(ordinary.scene.slots,reverse.scene.slots);
    assert.deepEqual(ordinary.scene.original,reverse.scene.original);assert.notDeepEqual(ordinary.states[0],reverse.states[0]);
    for(const c of [ordinary,reverse]){
      assert.notEqual(c.desk.heavy[0],c.desk.heavy.at(-1));
      const worker=foregroundWorker(c.desk,c.scene.original.sourceKey);
      const trace=replay(c.scene,constant([0,0,0]),'fixed',null,worker.observe,c.states);
      const result=scoreWork(c,trace,worker.receipts);
      assert.equal(result.paid,32);assert.equal(result.heavyDone+result.lightDone,worker.receipts.length);
      assert.equal(result.expired+worker.receipts.length,c.desk.items.length);
      assert.throws(()=>scoreWork(c,trace,[...worker.receipts,{slot:31,id:'extra',source:'other'}]));
      assert(result.workAfterReturn<=result.returnedRight);
    }
  }
});

test('the conditional Kelly tilt activates only after an independently paid reading of that same target',()=>{
  const model=readRegulator({...constant([-.72,.72,-.72],[0,0,0]),afterPositive:[.94,.94,.94]});
  assert.throws(()=>readRegulator({...model,success:undefined}));
  const create=()=>new OrientReturn({episode:'x',beganAt:0,seed:11,anchor:original,regulator:model,mode:'fixed'});
  const yes=create(),no=create();let tested=false;
  for(let seq=0;seq<12;seq++){
    const t=300*(seq+1),input={seq,t,home:{x:0,y:0},sides:[{id:'near',x:.04,y:.04,salience:1}],state:null};
    const a=yes.look(input)!,b=no.look(input)!;
    if(a.tiltedCandidates){assert.equal(a.tiltedCandidates,1);assert.equal(b.tiltedCandidates,undefined);tested=true;break;}
    for(const [policy,l,support] of [[yes,a,.97],[no,b,-.7]] as const){
      policy.expose({lookId:l.id,target:l.target,measuredAt:t+12,receivedAt:t+24,seq,support});
    }
  }
  assert(tested);
});

test('a known real moment with equal corroboration can pass raw evidence while its smoothed score stays below threshold',()=>{
  const check=(gate:'dual'|'fresh-two')=>{
    const o=new OrientReturn({episode:'two',beganAt:0,seed:11,anchor:original,regulator:constant([-.72,.72,-.72]),mode:'fixed',gate});
    let seen=0;
    for(let seq=1;seq<=15;seq++){
      const t=seq*260,l=o.look({seq,t,home:{x:0,y:0},sides:[{id:'near',x:.04,y:.04,salience:1}],state:null})!;
      if(l.target===null)continue;
      seen++;
      const req=o.expose({lookId:l.id,target:l.target,seq,measuredAt:t+12,receivedAt:t+24,support:seen===1?1:.61});
      if(seen===1)assert.equal(req,null);
      if(seen===2)return req!==null;
    }
    throw Error('two observation fixture failed');
  };
  assert(!check('dual'));assert(check('fresh-two'));
});
