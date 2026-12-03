/** Integration tests for the standalone CLI, independent of the repository's formal globs. */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, cpSync, globSync, mkdtempSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { systemPaths } from './environment.mjs';

const cli = fileURLToPath(new URL('./diagnose.mjs', import.meta.url));
const fixtureA = 'test/a.test.ts', fixtureB = 'test/z.test.mjs', aux = 'test/b.test.mjs';
const names = [fixtureA, aux, fixtureB];
const policy = (status, reason) => [{ entry: fixtureA, names: ['control'], status, ...(reason ? { reason } : {}) }];
const digest = data => createHash('sha256').update(data).digest('hex');
const get = p => JSON.parse(readFileSync(p, 'utf8'));
const put = (p, obj) => writeFileSync(p, JSON.stringify(obj, null, 2) + '\n');

// 'swapped-id' intentionally executes two different bodies in serial, but the first
// twice in A. Their emitted name, declaration site and ancestry are identical.
const aSource = `import assert from 'node:assert/strict';
import test from 'node:test';
const { phase, role } = JSON.parse(process.env.CORE_SHARD_BINDING ?? '{}');
const masked = phase === 'fail-to-skip' && role === 'A';
const skip = masked || phase === 'all-skip' ? 'fixture quarantine' : false;
const todo = ['all-todo','changed-todo'].includes(phase) ? 'future assertion' : false;
test('control', { skip, todo }, () => {
  assert.ok(!['fail','fail-to-skip','all-todo'].includes(phase) && !(phase === 'changed-todo' && role === 'S'), 'injected defect');
});
if (phase === 'env-switch') {
  assert.equal(process.env.CORE_SHARD_UNLISTED_TEST_VALUE, undefined);
  assert.equal(process.env.IF9_REPACK_EXPECTATION, 'required-supported');
}
if (process.env.CI === 'true' && (!phase || phase === 'env-switch')) test('CI-only invariant', () => assert.fail('CI control'));
if (phase === 'singleton') {
  const bodies = [() => { console.log('BODY_RED'); assert.equal(2+2,4); }, () => { console.log('BODY_BLUE'); assert.deepEqual([3],[3]); }];
  test('same dispatch', bodies[role === 'S' ? 0 : 1]);
}
if (phase === 'swapped-id') {
  const bodies = [() => assert.equal(2 + 2, 4), () => assert.deepEqual([2], [2])];
  for (const id of (role === 'A' ? [0, 0] : [0, 1])) test('generated', bodies[id]);
}
`;
const helper = `import test from 'node:test';
export async function exercise() {
  await test('parent', async t => { await t.test('leaf', () => {}); });
  test('same title, separate sites', () => {});
  test('same title, separate sites', () => {});
}
`;

function git(root, ...args) {
  // -C does not override a caller-supplied GIT_DIR, worktree or index.
  const env = systemPaths();
  const q = spawnSync('git', ['-C', root, '-c', 'user.name=Core diagnostic fixture', '-c',
    'user.email=fixture@example.invalid', '-c', 'commit.gpgSign=false', '-c', 'core.hooksPath=.no-hooks', ...args],
    { env, encoding: 'utf8', windowsHide: true });
  assert.equal(q.status, 0, q.error?.message ?? q.stderr); return q.stdout.trim();
}
function fixture(root) {
  mkdirSync(join(root, 'test', 'nested'), { recursive: true });
  git(root, 'init', '--quiet');
  assert.equal(realpathSync.native(git(root, 'rev-parse', '--show-toplevel')), realpathSync.native(root));
  writeFileSync(join(root, '.gitattributes'), '* text=auto eol=lf\n');
  writeFileSync(join(root, '.gitignore'), '/test/ignored.test.mjs\n');
  writeFileSync(join(root, '.node-version'), process.versions.node + '\n');
  put(join(root, 'package.json'), { type: 'module', scripts: { test: 'node --test --test-concurrency=1 test/*.test.ts test/*.test.mjs' } });
  writeFileSync(join(root, fixtureA), aSource);
  writeFileSync(join(root, aux), "import test from 'node:test'; test('auxiliary', () => {});\n");
  writeFileSync(join(root, 'test/helper.mjs'), helper);
  writeFileSync(join(root, fixtureB), "import { exercise } from './helper.mjs'; await exercise();\n");
  for (const f of ['test/nested/not-an-entry.test.ts','test/not-an-entry.test.js','test/.dot.test.mjs']) writeFileSync(join(root, f), 'throw Error("outside formal globs");\n');
  git(root, 'add', '--', '.gitattributes', '.gitignore', '.node-version', 'package.json', 'test');
  git(root, 'commit', '--quiet', '-m', 'Synthetic inputs');
}

test('replay actual Node processes from a synthetic Git checkout', async t => {
  // A caller may opt into a new evidence directory; never overwrite a previous run.
  const explicit = process.env.CORE_SHARDS_TEST_OUTPUT;
  const dir = realpathSync.native(explicit ? (mkdirSync(explicit), explicit) : mkdtempSync(join(tmpdir(), 'core-shards-')));
  const root = join(dir, 'fixture');
  await t.test('fixture writes ignore a caller-supplied Git directory, worktree and index', () => {
    const decoy = join(dir, 'unrelated'); mkdirSync(decoy); git(decoy, 'init', '--quiet');
    assert.equal(realpathSync.native(git(decoy, 'rev-parse', '--show-toplevel')), realpathSync.native(decoy));
    git(decoy, 'commit', '--quiet', '--allow-empty', '-m', 'Unrelated branch');
    const before = git(decoy, 'rev-parse', 'HEAD');
    const overrides = { GIT_DIR: join(decoy, '.git'), GIT_WORK_TREE: decoy, GIT_INDEX_FILE: join(decoy, '.git', 'index') };
    const previous = Object.fromEntries(Object.keys(overrides).map(k => [k, process.env[k]]));
    try { Object.assign(process.env, overrides); fixture(root); }
    finally { for (const [k, v] of Object.entries(previous)) { if (v === undefined) delete process.env[k]; else process.env[k] = v; } }
    assert.equal(git(decoy, 'rev-parse', 'HEAD'), before);
    assert.equal(git(decoy, 'status', '--porcelain'), '');
  });
  const invoke = (code, ...args) => invokeAt(root, code, ...args);
  function invokeAt(repo, code, ...args) {
    const c = spawnSync(process.execPath, [cli, ...args, '--repo', repo], { windowsHide: true, encoding: 'utf8', timeout: 90000 });
    assert.equal(c.status, code, c.error?.message ?? (c.stdout + c.stderr));
    return JSON.parse(c.stdout.trim() || c.stderr.trim());
  }
  function run(phase, code, expected, extra) {
    const out = join(dir, phase), args = ['run','--all','--out',out,'--phase',phase];
    if (extra) { const f = join(dir, phase+'-expect.json'); put(f, extra); args.push('--expect', f); }
    const r = invoke(code, ...args); assert.equal(r.status, expected, JSON.stringify(r));
    return r;
  }
  function verify(code, folder, phase, pin) { return invoke(code, 'verify','--out',folder,'--phase',phase,'--pin',pin); }
  let clean;
  await t.test('tracked globs, real file ownership and ancestry, and anchored clean replay', () => {
    const m = invoke(0, 'list'); assert.deepEqual(m.files, names);
    assert.deepEqual(m.shards, { A: [fixtureA, aux], B: [fixtureB] });
    clean = run('clean', 0, 'OBSERVATIONS_MATCHED');
    assert.equal(clean.scope, 'all'); assert.equal(clean.counts.S.passed, 6);
    assert.equal(clean.counts.A.passed, 2); assert.equal(clean.counts.B.passed, 4);
    assert.deepEqual(verify(0, join(dir,'clean'), 'clean', clean.receiptSha256), clean);
    if (process.platform === 'win32') {
      const alias = process.execPath.replace(/\.exe$/i, '.EXE');
      const other = spawnSync(alias, [cli, 'verify', '--repo', root, '--out', join(dir,'clean'), '--phase', 'clean', '--pin', clean.receiptSha256], { encoding: 'utf8', windowsHide: true });
      assert.equal(other.status, 0, other.stderr);
    }
    for (const selected of [[fixtureA, fixtureA, fixtureB], [fixtureA, 'test/missing.test.ts', fixtureB]]) {
      assert.match(invoke(2, 'run','--phase','bad-argv','--out',join(dir,'unused'), ...selected.flatMap(f=>['--file',f])).error, /unknown or duplicate/);
    }
  });
  await t.test('freeze only allowed CI switches and refuse an environment change on replay', () => {
    const env = { ...systemPaths(), CI: 'true', IF9_REPACK_EXPECTATION: 'required-supported', CORE_SHARD_UNLISTED_TEST_VALUE: 'synthetic sentinel' };
    const launch = (argv, environment = env) => spawnSync(process.execPath, argv, { cwd: root, env: environment, encoding: 'utf8', windowsHide: true });
    const formal = launch(['--test','--test-concurrency=1','test/*.test.ts','test/*.test.mjs']);
    assert.equal(formal.status, 1, formal.stderr); assert.match(formal.stdout, /CI-only invariant/);
    const out = join(dir,'env-switch'), base = ['--repo',root,'--phase','env-switch','--out',out];
    const actual = launch([cli,'run','--all',...base]); assert.equal(actual.status, 1, actual.stdout+actual.stderr);
    const r = JSON.parse(actual.stdout); assert.equal(r.status,'TEST_FAILURE'); assert.equal(r.counts.S.failed,1);
    assert.equal(r.counts.S.tests,7); assert.equal(r.claims.observedResults,'MATCHED');
    const contract = { CI: 'true', IF9_REPACK_EXPECTATION: 'required-supported', LC_ALL: 'C', TZ: 'UTC', NO_COLOR: '1' };
    assert.deepEqual(r.testEnvironment,contract); assert.deepEqual(get(join(out,'plan.json')).environment,contract);
    for (const role of ['S','A','B']) assert.deepEqual(JSON.parse(readFileSync(join(out,role+'.ndjson'),'utf8').split('\n')[0]).environment,contract);
    const verifyCmd = [cli,'verify',...base,'--pin',r.receiptSha256];
    const replay = launch(verifyCmd); assert.equal(replay.status,1); assert.deepEqual(JSON.parse(replay.stdout),r);
    for (const overrides of [{CI:'false'},{IF9_REPACK_EXPECTATION:'metadata-policy'}]) {
      const changed = launch(verifyCmd,{...env,...overrides}); assert.equal(changed.status,2); assert.match(changed.stderr,/frozen test environment differs/);
    }
    const unsupported = launch([cli,'run','--all',...base],{...env,CI:'synthetic-unrecordable'});
    assert.equal(unsupported.status,2); assert.match(unsupported.stderr,/unsupported test environment/); assert.doesNotMatch(unsupported.stderr,/synthetic-unrecordable/);
  });
  await t.test('one declared site can execute different callbacks: observed match; strict run and replay refuse', () => {
    const ordinary=run('singleton',0,'OBSERVATIONS_MATCHED');
    assert.deepEqual(ordinary.claims,{observedResults:'MATCHED',formalCoverage:'UNVERIFIED',testBodyEquivalence:'UNVERIFIED'});
    const out=join(dir,'singleton');
    for(const [role,marker] of [['S','BODY_RED'],['A','BODY_BLUE']]) {
      const stream=readFileSync(join(out,role+'.ndjson'),'utf8').trimEnd().split('\n').map(s=>JSON.parse(s));
      assert.deepEqual(stream.filter(e=>e.type==='test:stdout').map(e=>e.data.message.trim()),[marker]);
    }
    const requireBoth = r => { assert.equal(r.status,'REFUSED'); assert.equal(r.reason,'NO_INDEPENDENT_GROUND_TRUTH');
      assert.equal(r.observedStatus,'OBSERVATIONS_MATCHED'); assert.deepEqual(r.claims,ordinary.claims); };
    requireBoth(invoke(2,'verify','--strict','--out',out,'--phase','singleton','--pin',ordinary.receiptSha256));
    const strictDir=join(dir,'strict-singleton'); const strict=invoke(2,'run','--all','--strict','--out',strictDir,'--phase','singleton');
    requireBoth(strict); assert.deepEqual(verify(2,strictDir,'singleton',strict.receiptSha256),strict);
  });
  await t.test('persistent failure, unexpected success, and passing exits after a failure becomes a skip', () => {
    const failed = run('fail', 1, 'TEST_FAILURE', policy('fail'));
    assert.equal(failed.counts.S.failed, 1); assert.equal(failed.counts.A.failed, 1);
    const masked = run('fail-to-skip', 2, 'REFUSED', policy('fail'));
    assert.equal(masked.counts.S.failed, 1); assert.equal(masked.counts.A.skipped, 1); assert.ok(masked.different.length);
    const codes = get(join(dir,'fail-to-skip','receipt.json')).producers;
    assert.deepEqual([codes.S.code,codes.A.code,codes.B.code], [1,0,0]);
    assert.ok(run('unexpected-success', 2, 'REFUSED', policy('fail')).policyErrors.length);
  });
  await t.test('an all-lane skip requires a predeclared matching reason; TODO remains distinct from failure', () => {
    const s = run('all-skip', 2, 'REFUSED'); assert.ok(s.policyErrors[0].undeclaredSkipOrTodo);
    const p = join(dir,'declared-policy.json'); put(p, policy('skip','fixture quarantine'));
    const r = invoke(0,'run','--all','--phase','all-skip','--out',join(dir,'declared-skip'),'--expect',p);
    assert.equal(r.status, 'OBSERVATIONS_MATCHED'); assert.equal(r.counts.S.skipped, 1);
    put(join(dir,'wrong-policy.json'), policy('skip','different reason'));
    assert.equal(invoke(2,'run','--all','--phase','all-skip','--out',join(dir,'wrong-skip'),'--expect',join(dir,'wrong-policy.json')).status, 'REFUSED');
    assert.equal(run('all-todo', 0, 'OBSERVATIONS_MATCHED', policy('todo','future assertion')).counts.S.todo, 1);
    assert.ok(run('changed-todo', 2, 'REFUSED', policy('todo','future assertion')).different.length);
  });
  await t.test('indistinguishable generated assertions report unknown even when all three exits are zero', () => {
    const r = run('swapped-id', 2, 'COVERAGE_INDETERMINATE');
    assert.equal(r.coverage, '覆盖不可判定'); assert.equal(r.ambiguous.length, 1);
    assert.equal(r.different.length, 0); assert.equal(r.counts.S.tests, r.counts.A.tests + r.counts.B.tests);
    assert.ok(Object.values(get(join(dir,'swapped-id','receipt.json')).producers).every(p=>p.code===0));
  });
  await t.test('reject spliced stages, missing or duplicate entries and an inconsistent process exit', () => {
    const source = join(dir,'clean');
    function altered(label, change, pattern, oldPin = false) {
      const dest=join(dir,'altered-'+label); cpSync(source,dest,{recursive:true,errorOnExist:true,force:false});
      const file=join(dest,'receipt.json'), receipt=get(file); change(receipt.producers.A, dest);
      put(file,receipt); const newPin=digest(readFileSync(file));
      if(oldPin) assert.match(verify(2,dest,'clean',clean.receiptSha256).error,/receipt digest/);
      assert.match(verify(2,dest,'clean',newPin).error,pattern);
    }
    altered('producer-env',(row,dest)=>{
      const p=join(dest,'A.ndjson'), events=readFileSync(p,'utf8').trimEnd().split('\n');
      const header=JSON.parse(events[0]); header.environment.CI=header.environment.CI==='true' ? null : 'true';
      events[0]=JSON.stringify(header); writeFileSync(p,events.join('\n')+'\n'); row.stdout=digest(readFileSync(p));
    },/producer test environment/);
    altered('omit-argv', row=>row.command.pop(), /wrong launched file/, true);
    altered('duplicate-argv', row=>row.command.push(fixtureA), /wrong launched file/);
    altered('exit', row=>{row.code=1;}, /Node exit/);
    altered('spliced', (row,dest)=>{ copyFileSync(join(dir,'unexpected-success','A.ndjson'),join(dest,'A.ndjson')); row.stdout=digest(readFileSync(join(dest,'A.ndjson'))); }, /producer stage, role/);
    // Also exercise the *observed* file check independently of argv. Drop or replay a whole native
    // file block and adjust global counts, leaving the selected/command lists and job identity intact.
    for (const duplicate of [false,true]) altered(duplicate?'duplicate-events':'missing-events', (row,dest)=>{
      const p=join(dest,'A.ndjson'), ev=readFileSync(p,'utf8').trimEnd().split('\n').map(s=>JSON.parse(s));
      const start=ev.findIndex(e=>e.type==='test:summary' && e.data.file?.endsWith(fixtureA.slice(5)))+1;
      const stop=ev.findIndex(e=>e.type==='test:summary' && e.data.file?.endsWith(aux.slice(5)))+1;
      assert.ok(start>0 && stop>start); const block=ev.slice(start,stop);
      ev.splice(start,duplicate?0:block.length,...(duplicate?block:[]));
      const final=ev.find(e=>e.type==='test:summary' && !e.data.file);
      for(const k of ['tests','passed']) final.data.counts[k]+=duplicate?1:-1;
      writeFileSync(p,ev.map(e=>JSON.stringify(e)).join('\n')+'\n'); row.stdout=digest(readFileSync(p));
    },duplicate?/duplicate observed entry/:/missing, repeated or unexpected observed entry/);
    assert.match(verify(2,source,'other-stage',clean.receiptSha256).error,/stage/);
  });
  await t.test('a new commit on the same tree or an ignored matching disk file cannot reuse the receipt', () => {
    // Retain the pristine source of all prior captures so their pins remain usable after the test.
    const drift = join(dir, 'drift-fixture'), captured = join(dir, 'pre-drift'); fixture(drift);
    const before = invokeAt(drift, 0, 'run','--all','--phase','pre-drift','--out',captured);
    git(drift, 'commit','--quiet','--allow-empty','-m','Different source identity');
    assert.equal(invokeAt(drift, 0, 'list').tree, before.tree);
    assert.match(invokeAt(drift, 2, 'verify','--out',captured,'--phase','pre-drift','--pin',before.receiptSha256).error, /current checkout/);
    writeFileSync(join(drift,'test/upper.TEST.MJS'), 'export {};\n');
    git(drift, 'add', '--', 'test/upper.TEST.MJS'); git(drift, 'commit', '--quiet', '-m', 'Case-variant suffix');
    const nativeIncludes = globSync('test/*.test.mjs', { cwd: drift }).some(p => p.endsWith('upper.TEST.MJS'));
    if (nativeIncludes) assert.match(invokeAt(drift, 2, 'list').error, /native glob/);
    else assert.deepEqual(invokeAt(drift, 0, 'list').files, names);
    writeFileSync(join(drift,'test/ignored.test.mjs'), 'throw new Error();\n');
    assert.match(invokeAt(drift, 2, 'list').error, /worktree and tracked test entries/);
  });
});
