import test from 'node:test';
import { writeFileSync } from 'node:fs';
// The caller gives a fresh synthetic output path, never a user data file.
writeFileSync(process.env.INVENTORY_PROBE_MARKER, 'TOP_LEVEL_EXECUTED\n', { flag: 'wx' });
await test('[case:filtered] callback that should not run', () => {
  throw new Error('name filtering should exclude this callback');
});
