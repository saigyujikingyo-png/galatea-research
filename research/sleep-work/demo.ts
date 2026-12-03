import assert from 'node:assert/strict';
import { openSyntheticSleepWork } from './planner.ts';

const work = openSyntheticSleepWork();
try {
  const plan = work.bindPlan();
  const first = plan(), repeat = plan();
  assert.equal(first.added, 3);
  assert.deepEqual(repeat, { ...first, added: 0 });
  console.log(JSON.stringify({ stage: first.stage, rulesVersion: first.rulesVersion, inputCount: first.decisions.length,
    kept: first.candidates.map(({ episode, basis }) => ({ episode, basis })), decisions: first.decisions,
    firstAdded: first.added, repeatAdded: repeat.added, repeatRemoved: repeat.removed }, null, 2));
} finally { work.close(); }
