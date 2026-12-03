import test from 'node:test';
import assert from 'node:assert/strict';
if (false) test('[case:unreachable] literal declaration', () => {});
function neverCalled() { test('[case:uncalled] literal declaration', () => {}); }
// Two runtime cases from one call site; the input is supplied by the probe.
for (const key of JSON.parse(process.env.INVENTORY_PROBE_KEYS)) {
  await test(`[case:${key}] generated title`, () => assert.ok(key));
}
