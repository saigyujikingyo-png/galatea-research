import test from 'node:test';
import assert from 'node:assert/strict';
await test('[case:extra] separately expected entry', () => assert.equal(3 * 3, 9));
