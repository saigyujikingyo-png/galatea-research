import test from 'node:test';
import assert from 'node:assert/strict';
await test('[case:runtime] runtime skip does not return', async t => {
  t.skip('runtime marker');
  await t.test('[case:still-registered] child after skip', () => assert.equal(5, 5));
  t.diagnostic('AFTER_RUNTIME_SKIP');
});
