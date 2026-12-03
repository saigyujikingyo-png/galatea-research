import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spawnSync } from 'node:child_process';

function probe(target, smoke = false) {
  const source = [
    "import assert from 'node:assert/strict';",
    "import fs from 'node:fs';",
    "import os from 'node:os';",
    "import childProcess from 'node:child_process';",
    "import { registerHooks, syncBuiltinESMExports } from 'node:module';",
    "const seen = { sdk:0, context:0, config:0, spawn:0, profile:0 };",
    "registerHooks({ resolve(specifier, context, next) { if (specifier.startsWith('@deepseek-ai/')) { seen.sdk++; throw Error('SDK_LOOKUP_REACHED'); } return next(specifier, context); } });",
    "const forbiddenSpawn = () => { seen.spawn++; throw Error('RUNTIME_LOOKUP_REACHED'); };",
    "const forbiddenProfile = () => { seen.profile++; throw Error('PROFILE_WRITE_REACHED'); };",
    "childProcess.spawnSync = forbiddenSpawn; childProcess.spawn = forbiddenSpawn;",
    "fs.mkdtempSync = forbiddenProfile; fs.mkdirSync = forbiddenProfile; fs.writeFileSync = forbiddenProfile;",
    "os.tmpdir = forbiddenProfile;",
    "syncBuiltinESMExports();",
    smoke ? "process.argv = [process.execPath, 'retired-smoke-probe'];" : "",
    "const context = new Proxy({}, { get() { seen.context++; throw Error('CONTEXT_REACHED'); }, ownKeys() { seen.context++; throw Error('CONTEXT_REACHED'); } });",
    "const config = new Proxy({}, { get() { seen.config++; throw Error('CONFIG_REACHED'); }, ownKeys() { seen.config++; throw Error('CONFIG_REACHED'); } });",
    "let failure;",
    "try { const entry = await import(" + JSON.stringify(target) + "); " + (smoke ? "" : "await entry.apply(context, config);") + " } catch (error) { failure = error; }",
    "assert.equal(failure?.message, 'DSH_ROUTE_RETIRED');",
    "assert.deepEqual(seen, { sdk:0, context:0, config:0, spawn:0, profile:0 });",
    "process.stdout.write(JSON.stringify({ refusal:'DSH_ROUTE_RETIRED', seen })+'\\n');",
  ].join('\n');
  const env = { NODE_NO_WARNINGS:'1' };
  for (const key of ['SystemRoot','TEMP','TMP']) if (process.env[key] !== undefined) env[key] = process.env[key];
  const result = spawnSync(process.execPath, ['--input-type=module','--eval',source], {
    encoding:'utf8', timeout:10000, windowsHide:true, env,
  });
  assert.equal(result.error, undefined);
  assert.equal(result.status, 0, result.stderr);
  const receipt = JSON.parse(result.stdout.trim());
  assert.equal(receipt.refusal, 'DSH_ROUTE_RETIRED');
  assert.deepEqual(receipt.seen, { sdk:0, context:0, config:0, spawn:0, profile:0 });
}

test('retired coupled entry imports without SDK and refuses before context or config access', () => {
  probe(new URL('../integrations/dsh/lib/index.js', import.meta.url).href);
});

test('retired teacher plugin refuses before context or config access', () => {
  probe(new URL('../integrations/dsh-teacher-control/index.mjs', import.meta.url).href);
});

test('retired native smoke refuses before Python/DSH lookup, child spawn or profile/temp writes', () => {
  probe(new URL('../scripts/wf2-dsh-smoke.mjs', import.meta.url).href, true);
});
