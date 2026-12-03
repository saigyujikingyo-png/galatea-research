import assert from 'node:assert/strict';
import test from 'node:test';
import { proposalResponse } from '../../src/wire.ts';
import { CoreError } from '../../src/validation.ts';

// Deliberately independent of expected.json and of the schema at runtime.
// Every literal registration below is reviewed against the frozen contract.
function register(parent, id, kind, basis, decision) {
  return parent.test(id, child => {
    const proposal = { kind, statement: 'synthetic contract case', basis, validFrom: 0, validTo: 1 };
    const raw = JSON.stringify({ version: 1, proposal });
    child.diagnostic('proposal-binding ' + JSON.stringify({ id, raw, decision }));
    if (decision === 'accept') assert.deepEqual(proposalResponse(raw), proposal);
    else {
      assert.equal(decision, 'reject');
      assert.throws(() => proposalResponse(raw), CoreError);
    }
  });
}

test('proposal-v1/kind-basis', { concurrency: false }, async parent => {
  await register(parent, 'claim/self_report', 'claim', 'self_report', 'accept');
  await register(parent, 'claim/observation', 'claim', 'observation', 'accept');
  await register(parent, 'claim/inference', 'claim', 'inference', 'reject');
  await register(parent, 'status/self_report', 'status', 'self_report', 'accept');
  await register(parent, 'status/observation', 'status', 'observation', 'accept');
  await register(parent, 'status/inference', 'status', 'inference', 'reject');
  await register(parent, 'belief/self_report', 'belief', 'self_report', 'reject');
  await register(parent, 'belief/observation', 'belief', 'observation', 'reject');
  await register(parent, 'belief/inference', 'belief', 'inference', 'accept');
  await register(parent, 'commitment/self_report', 'commitment', 'self_report', 'accept');
  await register(parent, 'commitment/observation', 'commitment', 'observation', 'accept');
  await register(parent, 'commitment/inference', 'commitment', 'inference', 'reject');
  await register(parent, 'episode/self_report', 'episode', 'self_report', 'accept');
  await register(parent, 'episode/observation', 'episode', 'observation', 'accept');
  await register(parent, 'episode/inference', 'episode', 'inference', 'reject');
});
