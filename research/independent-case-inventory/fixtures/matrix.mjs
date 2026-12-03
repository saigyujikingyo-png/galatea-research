import test from 'node:test';
import assert from 'node:assert/strict';

// Independently authored fixture; it does not read expected.json.
const variant = process.env.INVENTORY_PROBE_VARIANT;
const keys = variant === 'omit-and-repeat' ? ['red', 'red']
  : variant === 'common-omission' ? ['red'] : ['red', 'blue'];
await test('[case:matrix] parameter matrix', async t => {
  t.plan(keys.length);
  for (const key of keys) {
    const name = variant === 'same-name-no-id' ? 'same human title'
      : `[case:${key}] same human title`;
    await t.test(name, { skip: variant === 'unexpected-skip' && key === 'blue' ? 'unexpected skip' : false }, child => {
      const input = variant === 'body-substitution' ? 'red' : key;
      child.diagnostic(`synthetic input=${input}`);
      assert.ok(['red', 'blue'].includes(input));
    });
  }
});

await test('[case:late] asynchronous parent', {
  skip: variant === 'skip-parent' ? 'synthetic parent disabled' : false,
}, async t => {
  await Promise.resolve();
  if (variant === 'move-child') return;
  await t.test('[case:after-await] registered after await', () => assert.equal(2 + 2, 4));
});
if (variant === 'move-child') {
  await test('[case:after-await] registered after await', () => assert.equal(2 + 2, 4));
}

await test('[case:planned-skip] declared skipped leaf', {
  skip: variant === 'skip-reason' ? 'changed reason' : 'synthetic declared skip',
}, () => { throw new Error('a skipped callback must not execute'); });
