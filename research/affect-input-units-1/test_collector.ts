import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { rawDecision, continuationOption, worldBridge } from './collect.ts';
import type { Spec } from './collect.ts';
import { copyDecisionV5 } from '../../src/cognitive-effector-decision.ts';
const spec: Spec = { sceneId: 'synthetic', familyId: 'synthetic-family', task: 'effort-conflict', split: 'train',
  purpose: 'balanced', firstAction: 'SPEAK', muSeed: 123, opportunitiesMs: [20000,40000,60000,80000,100000,120000],
  endMs: 180000, initialDesiredOutcome: 1, historyClearanceSign: -1 };

test('each balanced first action is a legal original Raw decision and post-actions share one mu', () => {
  for (const action of ['SPEAK','ASK','SILENT'] as const) {
    const row = { ...spec, firstAction: action };
    const first = rawDecision(row,0,'collect');assert.equal(first.z[action],2);assert.ok(copyDecisionV5(first));
    for (let index=1;index<6;index++) {
      const d=rawDecision(row,index,'collect');assert.equal(d.z[continuationOption(spec,index)],2);
      assert.deepEqual(d,rawDecision(spec,index,'reference'));
    }
  }
});
test('single deviation uses learned first choice then actual forced mu; greedy never forces a class', () => {
  const row={...spec,firstAction:null,purpose:'rollout' as const};
  for (let index=0;index<6;index++) {
    const greedy=rawDecision(row,index,'greedy');
    for(const option of ['SPEAK','ASK','SILENT'] as const)assert.equal(greedy.z[option],0);
    const one=rawDecision(row,index,'single-deviation');
    if(index===0)assert.deepEqual(one,greedy);
    else assert.equal(one.z[continuationOption(spec,index)],2);
  }
});

// No episode is opened: this only proves the actual JSONL worker and graceful close.
test('direct CPython meta/close preserves its spawned process identity without Host collection', async t => {
  const python=process.env.INPUT_UNITS_BASE_PYTHON, edge=process.env.INPUT_UNITS_EDGE_SOURCE;
  if(python===undefined||edge===undefined){t.skip('explicit direct CPython and original DSP source required');return;}
  const directory=mkdtempSync(join(tmpdir(),'units-jsonl-'));t.diagnostic('RETAINED: '+directory);
  const bridge=worldBridge(python,edge,directory,()=>{});let complete=false;
  try {const meta=await bridge.request('meta');assert.ok(Number.isSafeInteger(meta.pid)&&meta.pid>0);
    assert.equal(meta.sourceVersions?.native19,'core-native19/1');assert.equal(Object.keys(meta.producerPins??{}).length,3);complete=true;}
  finally {await bridge.close(complete);}
  const receipt=JSON.parse(readFileSync(join(directory,'world-process.json'),'utf8'));
  assert.equal(receipt.spawnedPid,receipt.reportedPid);assert.equal(receipt.code,0);assert.equal(receipt.signal,null);
  assert.equal(receipt.requests,2);assert.equal(receipt.normalRequested,true);
});
