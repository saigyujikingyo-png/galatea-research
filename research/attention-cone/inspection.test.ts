import assert from 'node:assert/strict';
import test from 'node:test';
import { privateBudgets } from './allocation.ts';
import { proposeInspection } from './inspection.ts';

test('uncertainty can ignite a question without any claim or change to the prior', () => {
  const prior = [.5,.5];
  const offer = proposeInspection(prior, [[.85,.85],[.85,.10]], .10);
  assert.equal(offer?.kind,'inspect'); assert.equal(offer?.action,1); assert.equal(offer?.origin,'rehearsal');
  assert.ok(offer!.expectedBits > .40); assert.deepEqual(prior,[.5,.5]);
  assert.equal(proposeInspection(prior,[[.5,.5],[.8,.8]],0),null);
  assert.equal(proposeInspection([1,0],[[1,0]],0),null);
  assert.equal(proposeInspection(prior,[[1,0]],1),null);
});
test('a rare, useful hypothesis can earn private work without becoming more probable', () => {
  const posterior = [.95,.05];
  assert.deepEqual(privateBudgets(posterior,[3,3],0),[8,0]);
  assert.deepEqual(privateBudgets(posterior,[3,3],0,[1,8]),[8,8]);
  assert.deepEqual(posterior,[.95,.05]);
});
