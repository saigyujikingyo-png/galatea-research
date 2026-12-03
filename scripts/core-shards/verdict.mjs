import { isAbsolute, relative, sep } from 'node:path';
import { isDeepStrictEqual as equal } from 'node:util';
import { requireThat as check } from './git.mjs';

export const claims = (observedResults = 'UNVERIFIED') => ({ observedResults, formalCoverage: 'UNVERIFIED', testBodyEquivalence: 'UNVERIFIED' });
export const roles = ['S', 'A', 'B'];
const informational = new Set(['test:enqueue', 'test:dequeue', 'test:complete', 'test:plan', 'test:diagnostic', 'test:stdout', 'test:stderr']);
const flag = value => value === true || typeof value === 'string';
const bucket = { pass: 'passed', fail: 'failed', skip: 'skipped', todo: 'todo' };
function count(cases) {
  const n = { tests: 0, passed: 0, failed: 0, skipped: 0, todo: 0 };
  for (const c of cases) { n.tests++; n[bucket[c.status]]++; }
  return n;
}
function corroborate(summary, cases) {
  const totals = count(cases);
  check(summary.counts?.cancelled === 0 && summary.counts.suites === 0, 'cancelled tests or suite nodes require separate adjudication');
  check(Object.entries(totals).every(([k, v]) => summary.counts[k] === v) && summary.success === (totals.failed === 0),
    'Node summary disagrees with terminal events');
}

export function decode(raw, context, binding) {
  const [h, ...events] = raw.trimEnd().split('\n').map(line => JSON.parse(line));
  check(h?.type === 'producer' && equal(h.binding, binding) && equal(h.checkout, { commit: context.commit, tree: context.tree }) &&
    h.cwd === context.root && h.node === context.node && h.arch === context.arch && h.platform === context.platform,
    'producer stage, role, checkout or runtime mismatch');
  check(equal(h.environment, context.environment), 'producer test environment differs from frozen contract');
  const entries = [], cases = [], stack = [];
  let pending = [], final = false;
  function local(path) {
    check(typeof path === 'string' && isAbsolute(path), 'missing absolute declaration/entry');
    const p = relative(h.cwd, path).split(sep).join('/');
    check(p && p !== '..' && !p.startsWith('../') && !isAbsolute(p), 'source outside checkout');
    return p;
  }
  function site(d) {
    check(typeof d.name === 'string' && Number.isSafeInteger(d.line) && d.line > 0 && Number.isSafeInteger(d.column) && d.column > 0,
      'missing stable declaration site');
    return [d.name, local(d.file), d.line, d.column];
  }
  for (const { type, data: d } of events) {
    if (informational.has(type)) continue;
    check(!final, 'event after final summary');
    if (type === 'test:start') {
      check(d.nesting === stack.length, 'interleaved test ancestry');
      stack.push(site(d));
    } else if (type === 'test:pass' || type === 'test:fail') {
      check(d.nesting === stack.length - 1 && equal(site(d), stack.at(-1)), 'unbalanced or conflicting test ancestry');
      const skip = flag(d.skip), todo = flag(d.todo);
      check(!(skip && todo), 'conflicting skip/todo flags');
      const status = skip ? 'skip' : todo ? 'todo' : type === 'test:pass' ? 'pass' : 'fail';
      const reason = skip ? d.skip : todo ? d.todo : null;
      pending.push({ path: [...stack], status, reason, terminal: type, failureType: d.details?.error?.failureType ?? null });
      stack.pop();
    } else {
      check(type === 'test:summary' && !stack.length, 'unsupported or incomplete Node events: ' + type);
      if (d.file !== undefined) {
        // A helper can declare a test. Attribute it to the file Node actually launched.
        const entry = local(d.file);
        check(!entries.includes(entry), 'duplicate observed entry: ' + entry);
        check(pending.length > 0, 'entry without observable cases: ' + entry);
        corroborate(d, pending);
        entries.push(entry); cases.push(...pending.map(c => ({ entry, ...c }))); pending = [];
      } else {
        check(!pending.length, 'missing entry summary');
        corroborate(d, cases); final = true;
      }
    }
  }
  check(final && !stack.length && !pending.length, 'missing final Node summary');
  return { entries, cases, counts: count(cases) };
}

const identity = c => JSON.stringify([c.entry, c.path]);
function index(cases) {
  const out = new Map();
  for (const c of cases) {
    const id = identity(c);
    if (!out.has(id)) out.set(id, []);
    // TODO may emit either native failure or success. Keep that distinction as well as its reason.
    out.get(id).push(JSON.stringify([c.status, c.reason, c.terminal, c.failureType]));
  }
  for (const values of out.values()) values.sort();
  return out;
}

export function validateExpectations(rows, selection) {
  check(Array.isArray(rows), 'expectations must be an array');
  const keys = new Set();
  for (const r of rows) {
    check(r && selection.includes(r.entry) && Array.isArray(r.names) && r.names.length && r.names.every(n => typeof n === 'string') &&
      Object.hasOwn(bucket, r.status), 'invalid or out-of-scope expectation');
    check(!['skip', 'todo'].includes(r.status) || flag(r.reason), 'expected skip/todo needs exact reason (or true)');
    const k = JSON.stringify([r.entry, r.names]);
    check(!keys.has(k), 'duplicate expectation'); keys.add(k);
  }
}
function checkPolicy(policy, selection, cases) {
  validateExpectations(policy, selection);
  const byName = new Map();
  for (const c of cases) {
    const k = JSON.stringify([c.entry, c.path.map(site => site[0])]);
    if (!byName.has(k)) byName.set(k, []);
    byName.get(k).push(c);
  }
  const allowed = new Set(), errors = [];
  for (const r of policy) {
    const k = JSON.stringify([r.entry, r.names]), hits = byName.get(k) ?? [];
    if (hits.length !== 1 || hits[0].status !== r.status || (['skip', 'todo'].includes(r.status) && hits[0].reason !== r.reason)) {
      errors.push({ expectation: r, matches: hits.length });
    } else { allowed.add(k); }
  }
  for (const [k, hits] of byName) {
    if (hits.some(c => ['skip', 'todo'].includes(c.status)) && !allowed.has(k)) errors.push({ undeclaredSkipOrTodo: JSON.parse(k) });
  }
  return errors;
}

export function decide(lanes, selection, expected, policy, request) {
  for (const r of roles) check(equal([...lanes[r].entries].sort(), [...expected[r]].sort()), 'missing, repeated or unexpected observed entry in ' + r);
  check(equal([...lanes.A.entries, ...lanes.B.entries].sort(), selection) && new Set(selection).size === selection.length,
    'shards are not an exact partition');
  const all = lanes.S.cases, combined = [...lanes.A.cases, ...lanes.B.cases];
  const serial = index(all), shards = index(combined), ambiguous = [], different = [];
  for (const id of [...new Set([...serial.keys(), ...shards.keys()])].sort()) {
    const a = serial.get(id) ?? [], b = shards.get(id) ?? [];
    if (a.length > 1 || b.length > 1) ambiguous.push(JSON.parse(id));
    if (!equal(a, b)) different.push({ case: JSON.parse(id), serial: a.map(s => JSON.parse(s)), shards: b.map(s => JSON.parse(s)) });
  }
  const policyErrors = checkPolicy(policy, selection, all);
  const counts = Object.fromEntries(roles.map(r => [r, lanes[r].counts]));
  const observedStatus = different.length || policyErrors.length ? 'REFUSED' : counts.S.failed || counts.A.failed || counts.B.failed ? 'TEST_FAILURE'
    : ambiguous.length ? 'COVERAGE_INDETERMINATE' : 'OBSERVATIONS_MATCHED';
  const evidenceClaims = claims(different.length ? 'DIFFERENT' : ambiguous.length ? 'INDETERMINATE' : 'MATCHED');
  // Reported sites and outcomes cannot attest to a formal inventory of cases or the callbacks that executed.
  const decision = request === 'strict' ? { status: 'REFUSED', reason: 'NO_INDEPENDENT_GROUND_TRUTH', observedStatus } : { status: observedStatus };
  return { ...decision, claims: evidenceClaims, coverage: ambiguous.length ? '覆盖不可判定' : 'unique reported case identities', ambiguous, different, policyErrors, counts };
}
