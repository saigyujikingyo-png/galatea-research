import assert from 'node:assert/strict';
import { mkdirSync,mkdtempSync,writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import test from 'node:test';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import { BODY_SUMMARY_UNITS } from '../src/edge-body-summary.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
const pause=()=>new Promise<void>(r=>setTimeout(r,10));
async function until(f:()=>boolean){for(let i=0;i<400;i++){if(f())return;await pause();}assert.fail('BOUNDED_WAIT');}
test('actual CP1/Host sleeps without a Night or an N request and its physiology wakes independently',async t=>{
 const root=mkdtempSync(join(tmpdir(),'cp1-physiological-')),runDirectory=join(root,'run');mkdirSync(runDirectory);
 writeFileSync(join(root,'INDEX.md'),'Synthetic original CP1/Host/Body/Store; no learning material, model or media.');
 let calls=0;const original=globalThis.fetch;globalThis.fetch=async()=>{calls++;throw new Error('NO_MODEL_REQUEST');};
 const config=cp1BodyFixtureConfig(root,runDirectory),sent:unknown[]=[];
 const bindings=createCp1LocalBindings({...config,sleep:{v2:{},
 physiology:{wakeTauMs:3600000,sleepTauMs:1000,circadianPeriodMs:86400000,circadianAmplitude:0,
 sleepThreshold:.7,wakeThreshold:.1,minimumSleepMs:100,maximumSleepMs:500,
 v2:{profile:'PHYSIOLOGY_V2',fatigueWorkTauMs:1000,fatigueIdleTauMs:2000,fatigueSleepTauMs:1000,
 criticalPressure:.9,criticalDwellMs:50,reentryDelayMs:100000,stages:{lightMs:100,deepMs:200,replayMs:100},
 recovery:{light:1,deep:2,replay:1}}},
 initial:{pressure:.95,circadianPhase:0,v2:{fatigue:.4,awakeElapsedMs:0,awakePressureCostSeconds:0,lastSleep:null}},
 plans:[{id:'sleep',text:'Sleep when needed; physiology manages its phases.',stages:{light:true,deep:false,dream:false},finish:'KEEP_CURRENT'}],
 intervalMs:50,opportunityIntervalMs:1000,maximumOpportunities:0}},{send:c=>{sent.push(c);return 'handed_over';}});
 const driver=createPerceptualDriver(bindings);t.after(async()=>{await driver.close();globalThis.fetch=original;});
 assert.equal(driver.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:'synthetic-body',session:'s',seq:1,
 nonce:driver.probe().nonce,clocks:{'edge-mono':100}}).outcome,'ADMITTED');
 const values=Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k=>[k,{unknown:'unsupported'}]));
 values.cpu_load={value:.3,n:30} as never;
 assert.equal(driver.receive({iface:'edge-perception/0.4',kind:'body_summary',body_id:'synthetic-body',session:'s',seq:2,
 clock:'edge-mono',t_start:70,t_end:100,t_reported:100,collector:'edge-intero/0.2; intero-summary/0.2',
 source:config.perception.interoception.source,values,unreadable_limits:[]}).outcome,'ADMITTED');
 // Stable receipt survives a scheduler pause across any short physiological phase.
 await until(()=>bindings.sleep!.snapshot().v2!.lastEpisode!==null);
 const s=bindings.sleep!.snapshot(),last=s.v2!.lastEpisode!;
 assert.equal(last.learning,'NO_LEARNING_MATERIAL');assert.equal(last.cause,'PHYSIOLOGICAL_PRESSURE');
 assert.equal(last.wakeReason,'PHYSIOLOGICAL');assert.equal(s.night,null);assert.equal(s.v2!.episode,null);
 assert.equal(bindings.host.snapshot().bodyMode,'AWAKE_IDLE');assert.equal(s.failed,null);assert.equal(calls,0);
 assert(s.physiology.v2!.lastSleep!.durationMs>=100);assert(s.physiology.v2!.lastSleep!.restorationMs>0);
 assert(sent.every((x:any)=>x.kind!=='say'&&x.kind!=='read'));
});
