import test from 'node:test';
await test('[case:empty] runtime skip with empty reason', t => { t.skip(''); });
