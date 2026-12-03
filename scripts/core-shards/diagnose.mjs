/** Compare the selected entries in one checkout, without changing CI. */
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { closeSync, mkdirSync, openSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { isDeepStrictEqual as equal, parseArgs } from 'node:util';
import { inventory, partition, sha, requireThat as check } from './git.mjs';
import { frozenEnvironment, producerEnvironment } from './environment.mjs';
import { claims, decode, decide, roles, validateExpectations } from './verdict.mjs';

const reporter = new URL('./reporter.mjs', import.meta.url).href;
const toolFiles = ['diagnose.mjs', 'environment.mjs', 'git.mjs', 'reporter.mjs', 'verdict.mjs'];
const fingerprints = () => Object.fromEntries(toolFiles.map(name => [name, sha(readFileSync(new URL(name, import.meta.url)))]));
const json = value => JSON.stringify(value, null, 2) + '\n';
const text = files => files.join('\n') + '\n';
const write = (path, data) => writeFileSync(path, data, { flag: 'wx' });
const read = path => readFileSync(path, 'utf8');
const argvFor = files => [realpathSync.native(process.execPath), '--test', '--test-concurrency=1', '--test-reporter=' + reporter, ...files];
const help = `Core shard diagnostic (local only)
  node scripts/core-shards/diagnose.mjs list [--repo ROOT]
  node scripts/core-shards/diagnose.mjs run --out NEW-DIR --phase LABEL [--repo ROOT] (--file test/X ... | --all) [--expect FILE] [--strict]
  node scripts/core-shards/diagnose.mjs verify --out DIR --phase LABEL --pin RECEIPT_SHA256 [--repo ROOT] [--strict]`;

function selection(full, chosen, all) {
  check(Array.isArray(chosen) && chosen.every(f => full.includes(f)) && new Set(chosen).size === chosen.length,
    'unknown or duplicate requested file');
  const files = [...chosen].sort();
  check(!all || equal(files, full), 'full scope omits entries');
  const parts = partition(files);
  check(parts.A.length && parts.B.length, 'select at least one file on each side of the cut');
  return { S: files, ...parts };
}

function binding(plan, planHash, role) {
  return { planHash, run: plan.run, phase: plan.phase, role, job: plan.jobs[role],
    commit: plan.manifest.commit, tree: plan.manifest.tree };
}

async function record(root, dir, plan, planHash, role, files) {
  const tmp = join(dir, role + '-tmp'), stdout = join(dir, role + '.ndjson'), stderr = join(dir, role + '.stderr');
  mkdirSync(tmp);
  const command = argvFor(files), id = binding(plan, planHash, role);
  const out = openSync(stdout, 'wx'), err = openSync(stderr, 'wx');
  let child;
  try {
    child = spawn(command[0], command.slice(1), { cwd: root, env: producerEnvironment(plan.environment, tmp, id), stdio: ['ignore', out, err], windowsHide: true });
  } finally { closeSync(out); closeSync(err); }
  let launchError = null;
  child.once('error', e => { launchError = e.message; });
  const { code, signal } = await new Promise(done => child.once('close', (code, signal) => done({ code, signal })));
  return { binding: id, command, code, signal, launchError, stdout: sha(readFileSync(stdout)), stderr: sha(readFileSync(stderr)) };
}

function replay(root, dir, phase, pin, strict = false) {
  const bytes = readFileSync(join(dir, 'receipt.json'));
  check(/^[a-f0-9]{64}$/.test(pin) && sha(bytes) === pin, 'unexpected parent receipt digest');
  const receipt = JSON.parse(bytes), planBytes = readFileSync(join(dir, 'plan.json'));
  check(receipt.planHash === sha(planBytes), 'manifest/plan digest mismatch');
  const plan = JSON.parse(planBytes);
  check(plan.format === 2 && plan.phase === phase && plan.root === root && equal(plan.tools, fingerprints()),
    'stage, tool revision or checkout location differs');
  check(equal(plan.environment, frozenEnvironment()), 'frozen test environment differs from verifier');
  check(['observed', 'strict'].includes(plan.request), 'unknown claim request');
  const current = inventory(root);
  check(equal(plan.manifest, current), 'current checkout, executable runtime or complete input inventory differs');
  check(['all', 'sample'].includes(plan.scope) && new Set(Object.values(plan.jobs)).size === 3 &&
    equal(Object.keys(plan.jobs).sort(), ['A', 'B', 'S']), 'invalid scope or role identities');
  const sets = selection(current.files, plan.selection, plan.scope === 'all');
  check(equal(sets.S, plan.selection), 'noncanonical plan selection');
  check(equal(Object.keys(receipt.producers).sort(), ['A', 'B', 'S']), 'missing/extra responsible producer');
  check(read(join(dir, 'all-files.txt')) === text(current.files), 'full manifest file differs');

  const lanes = {};
  for (const role of roles) {
    const row = receipt.producers[role], expected = binding(plan, receipt.planHash, role);
    const raw = readFileSync(join(dir, role + '.ndjson'));
    check(equal(row.binding, expected), 'foreign stage/role/job: ' + role);
    check(equal(row.command, argvFor(sets[role])) && read(join(dir, role + '.txt')) === text(sets[role]),
      'missing, duplicate or wrong launched file/command: ' + role);
    check(row.stdout === sha(raw) && row.stderr === sha(readFileSync(join(dir, role + '.stderr'))), 'changed process output: ' + role);
    const run = decode(raw.toString('utf8'), { ...current, root, environment: plan.environment }, expected);
    check(row.signal === null && row.launchError === null && row.code === (run.counts.failed ? 1 : 0),
      'Node exit or signal disagrees with evidence: ' + role);
    lanes[role] = run;
  }
  const request = strict || plan.request === 'strict' ? 'strict' : 'observed';
  return { ...decide(lanes, sets.S, sets, plan.policy, request), request, testEnvironment: plan.environment, scope: plan.scope, selected: sets.S.length, total: current.files.length,
    checkout: current.commit, tree: current.tree, phase, run: plan.run, receiptSha256: pin };
}

async function run(root, dir, opts) {
  const environment = frozenEnvironment();
  const manifest = inventory(root), all = opts.all === true, chosen = opts.file ?? [];
  check(all ? chosen.length === 0 : chosen.length > 0, 'choose explicit --file entries or --all');
  const sets = selection(manifest.files, all ? manifest.files : chosen, all);
  const policy = opts.expect ? JSON.parse(read(opts.expect)) : [];
  validateExpectations(policy, sets.S);
  const target = join(realpathSync.native(dirname(dir)), basename(dir)), rel = relative(root, target);
  check(isAbsolute(rel) || rel === '..' || rel.startsWith('..' + sep), 'store captures outside the source checkout');
  mkdirSync(target); // Exclusive creation: never mix with a previous run.
  const plan = { format: 2, root, manifest, environment, request: opts.strict ? 'strict' : 'observed', scope: all ? 'all' : 'sample', selection: sets.S, phase: opts.phase,
    run: randomUUID(), tools: fingerprints(), jobs: Object.fromEntries(roles.map(r => [r, randomUUID()])), policy };
  const planText = json(plan), planHash = sha(planText);
  write(join(target, 'plan.json'), planText);
  write(join(target, 'all-files.txt'), text(manifest.files));
  for (const r of roles) write(join(target, r + '.txt'), text(sets[r]));

  const producers = { S: await record(root, target, plan, planHash, 'S', sets.S) };
  check(equal(inventory(root), manifest), 'checkout changed between serial and shards');
  const shards = ['A', 'B'];
  const results = await Promise.allSettled(shards.map(r => record(root, target, plan, planHash, r, sets[r])));
  for (const [i, r] of shards.entries()) {
    if (results[i].status === 'rejected') throw results[i].reason;
    producers[r] = results[i].value;
  }
  const receipt = json({ planHash, producers }), pin = sha(receipt);
  write(join(target, 'receipt.json'), receipt);
  let report;
  try { report = replay(root, target, opts.phase, pin); }
  catch (e) { report = { status: 'REFUSED', claims: claims(), error: e.message, receiptSha256: pin }; }
  write(join(target, 'result.json'), json(report));
  return report;
}

async function main(args) {
  if (!args.length || args[0] === '--help') { console.log(help); return; }
  const op = args.shift();
  const { values: v } = parseArgs({ args, options: { repo: { type: 'string' }, out: { type: 'string' }, phase: { type: 'string' },
    pin: { type: 'string' }, file: { type: 'string', multiple: true }, all: { type: 'boolean' }, strict: { type: 'boolean' }, expect: { type: 'string' } } });
  const allowed = { list: ['repo'], run: ['repo', 'out', 'phase', 'file', 'all', 'expect', 'strict'], verify: ['repo', 'out', 'phase', 'pin', 'strict'] };
  check(Object.hasOwn(allowed, op) && Object.keys(v).every(k => allowed[op].includes(k)), 'unsupported command or option; use --help');
  const root = realpathSync.native(resolve(v.repo ?? '.'));
  if (op === 'list') { console.log(json(inventory(root)).trimEnd()); return; }
  check(v.out && typeof v.phase === 'string' && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(v.phase), '--out and an explicit --phase label are required');
  const dir = resolve(v.out);
  const report = op === 'run' ? await run(root, dir, v) : replay(root, dir, v.phase, v.pin ?? '', v.strict);
  console.log(json(report).trimEnd());
  process.exitCode = report.status === 'OBSERVATIONS_MATCHED' ? 0 : report.status === 'TEST_FAILURE' ? 1 : 2;
}
main(process.argv.slice(2)).catch(e => { console.error(JSON.stringify({ status: 'REFUSED', claims: claims(), error: e.message })); process.exitCode = 2; });
