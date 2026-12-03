import test from 'node:test';
import assert from 'node:assert/strict';
await test('[case:reported] case reports success', () => assert.equal(7, 7));
setImmediate(() => { throw new Error('SYNTHETIC_LATE_ENTRY_FAILURE'); });
