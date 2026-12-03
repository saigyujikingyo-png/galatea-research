/** G-1 boundary inventory gate: only registered port files hold I/O capability; inside them every entry is a body
 * sense or DEV_BYPASS, every exit a body effector or DEV_BYPASS (plus the proposed OWN_STATE / OWN_MODEL classes for
 * flows that never touch the world). An unregistered new entry or exit fails this test, including a new site hidden
 * under an old tag name, a wrapper, a new API method, or I/O capability in a file that is not a port. */
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { test } from 'node:test';
import { compareInventory, scanTree } from '../src/boundary-scan.ts';
import type { Inventory, InventoryRow, PortFile } from '../src/boundary-scan.ts';
import { makeCore } from './fixtures.ts';

const LAB = join(import.meta.dirname, '..');
const inventory = JSON.parse(readFileSync(join(LAB, 'boundary-inventory.json'), 'utf8')) as Inventory & { api: Record<string, Record<string, string>> };
const walk = (dir: string): string[] => readdirSync(dir).flatMap(name => {
  const path = join(dir, name);
  return statSync(path).isDirectory() ? walk(path) : /\.(?:ts|mts|cts|js|mjs|cjs)$/u.test(name) ? [path] : [];
});
const files = ['src', 'demo', 'scripts'].flatMap(d => walk(join(LAB, d))).map(p => relative(LAB, p).split(String.fromCharCode(92)).join('/'));
const source = (f: string) => readFileSync(join(LAB, f), 'utf8');
const scanAll = () => scanTree(files.map(file => ({ file, source: source(file) })), inventory);
const BS = String.fromCharCode(92);

test('G-1: every boundary site in the lab is tagged, registered with its count and kinds, and of an allowed class', () => {
  const scanned = scanAll();
  assert.ok(scanned.flatMap(s => s.sites).length >= 40, 'the scanner sees the sites');
  assert.deepEqual(compareInventory(scanned, inventory), []);
  // Every file that is not a port passed confinement; the ports are exactly the files that hold I/O.
  const holding = scanned.filter(s => s.sites.some(x => x.kind !== 'tagged-api' && !x.kind.startsWith('port:') && !x.kind.startsWith('wrapper:')));
  assert.deepEqual(holding.map(s => s.file).sort(), inventory.ports.map(p => p.file).sort());
});

test('G-1: Core-side modules have exactly one body sense entry, one body effector exit and one labelled bypass', () => {
  const tags = scanAll().flatMap(s => s.tags).filter(t => t.file.startsWith('src/'));
  assert.deepEqual(tags.filter(t => t.cls === 'BODY_SENSE').map(t => t.name), ['sensory-ingress.receive']);
  assert.deepEqual(tags.filter(t => t.cls === 'BODY_EFFECTOR').map(t => t.name), ['cue-read-cycle.effectors']);
  assert.deepEqual(tags.filter(t => t.cls === 'DEV_BYPASS').map(t => t.name), ['cue-read-cycle.take-before-call']);
  // Edge records are decoded in one place only, and her history writer is created inside the ingress and never leaves it.
  assert.deepEqual(files.filter(f => f !== 'src/edge-percept-contract.ts' && source(f).includes('decodeEdgeRecord(')), ['src/sensory-ingress.ts']);
  assert.deepEqual(files.filter(f => f !== 'src/percept-history.ts' && source(f).includes('createPerceptHistory(')), ['src/sensory-ingress.ts']);
  const srcFiles = files.filter(f => f.startsWith('src/'));
  assert.deepEqual(srcFiles.filter(f => /\bledgers\.(?:commit|prepare\w+|mark\w+)\(/u.test(source(f))), ['src/sensory-ingress.ts']);
  assert.deepEqual(srcFiles.filter(f => /\bledgers\.command\w+\(/u.test(source(f))), ['src/cue-read-cycle.ts']);
});

test('G-1: the in-process API surface (launcher/operator methods) is registered method by method', () => {
  const core = makeCore();
  const surface: Record<string, readonly string[]> = { ingress: Object.keys(core.ingress), history: Object.keys(core.ingress.history),
    cycle: Object.keys(core.cycle), ledgers: Object.keys(core.ledgers) };
  for (const [object, methods] of Object.entries(surface))
    assert.deepEqual([...methods].sort(), Object.keys(inventory.api[object] ?? {}).sort(), object + ': every method must be registered');
  assert.deepEqual(Object.entries(inventory.api).flatMap(([o, m]) => Object.entries(m).filter(([, c]) => c === 'BODY_SENSE').map(([n]) => o + '.' + n)),
    ['ingress.receive'], 'the only method that takes content from outside is the body sense');
  assert.deepEqual(Object.keys(core.ingress.history).sort(), ['entries', 'events'], 'what leaves the ingress is a reader, never the writer');
  assert.ok(Object.isFrozen(core.ingress) && Object.isFrozen(core.ingress.history));
});

// ---- unit cases: x.ts is a registered DEV_BYPASS port; src/y.ts and others are plain files ----
const PORT_X: PortFile = { file: 'x.ts', class: 'DEV_BYPASS', reason: 'a test port file' };
const inv = (rows: InventoryRow[] = [], extra: Partial<Inventory> = {}): Inventory =>
  ({ rows, ports: [PORT_X], portConstructors: ['createJsonlStore'], modelPortFiles: [], ...extra });
const check = (tree: { file: string; source: string }[], rows: InventoryRow[] = [], extra: Partial<Inventory> = {}) => {
  const i = inv(rows, extra);
  return compareInventory(scanTree(tree, i), i);
};
const fail = (src: string, rows: InventoryRow[] = [], extra: Partial<Inventory> = {}) => check([{ file: 'x.ts', source: src }], rows, extra);
const row = (name: string, direction: InventoryRow['direction'], cls: InventoryRow['class'], count = 1, kinds = ['fs'], reason = 'a documented reason') =>
  ({ file: 'x.ts', name, direction, class: cls, count, kinds, reason });
const first = (src: string) => fail(src)[0] ?? 'NONE';
const all = (src: string) => fail(src).join('\n');
/** Confinement failures of a plain (non-port) file. */
const confine = (src: string, file = 'src/y.ts', others: { file: string; source: string }[] = [], ports: PortFile[] = [PORT_X]) =>
  scanTree([{ file, source: src }, ...others], { ports, portConstructors: ['createJsonlStore'] }).find(r => r.file === file)!.confinement.join('\n');

test('G-1: a new unregistered entry or exit fails', () => {
  assert.match(first("import { writeFileSync } from 'node:fs';\nwriteFileSync('a', 'b');\n"), /^UNTAGGED fs/u);
  assert.match(first("import { request } from 'https';\nrequest('https://x');\n"), /^UNTAGGED https/u, 'no node: prefix');
  assert.match(first("import { DatabaseSync } from 'node:sqlite';\nconst db = new DatabaseSync('her.db');\n"), /^UNTAGGED sqlite/u);
  assert.match(first("import * as cp from 'node:child_process';\ncp.spawn('x');\n"), /^UNTAGGED child_process/u);
  assert.match(first("import {\n  readFileSync,\n  writeFileSync,\n} from 'node:fs';\nwriteFileSync('a', 'b');\n"), /^UNTAGGED fs at x\.ts:5/u, 'multi-line import');
  assert.match(first("console.table(rows);\n"), /^UNTAGGED stdio/u);
  assert.match(first("const key = process.env.KEY;\n"), /^UNTAGGED process-input/u);
  assert.match(first("const { stdout, env } = process;\n"), /^UNTAGGED process-input/u);
  assert.match(first("import { env } from 'node:process';\nconst k = env.KEY;\n"), /^UNTAGGED process/u);
  assert.match(first("route('/api/live/messages', handler);\n"), /^UNTAGGED http-route/u);
  assert.match(first("app.post('/messages', handler);\n"), /^UNTAGGED http-route/u, 'express-style route');
  assert.match(first("const s = createJsonlStore('x.jsonl');\n"), /^UNTAGGED port:createJsonlStore/u);
  assert.match(first("const s = createJsonlStore('x.jsonl'); function later() {}\n"), /^UNTAGGED port:createJsonlStore/u);
  assert.deepEqual(fail("import { writeFileSync } from 'node:fs';\n// writeFileSync('commented out');\n"), []);
});

test('G-1: the usual ways around a static import, and around the scanner itself, are sites too', () => {
  assert.match(first("import { writeFileSync } from 'node:fs';\nconst w = writeFileSync;\n"), /^UNTAGGED fs/u, 'aliasing a binding');
  assert.match(first("import { writeFileSync as put } from 'node:fs';\nput('a', 'b');\n"), /^UNTAGGED fs/u, 'renamed import');
  assert.match(first("import { writeFileSync } from 'node:fs';\n/* x */ writeFileSync('a', 'b');\n"), /^UNTAGGED fs/u, 'code after a block comment');
  assert.match(first("const r = await fetch('https://example.invalid/x');\n"), /^UNTAGGED fetch/u, 'a URL literal before the call');
  assert.match(first("const f = globalThis.fetch; f(url);\n"), /^UNTAGGED fetch/u);
  assert.match(first("await globalThis['fetch'](url);\n"), /^UNTAGGED fetch/u);
  assert.match(first("fetch.call(null, url);\n"), /^UNTAGGED fetch/u);
  assert.match(first("const fs = await import('node:fs');\n"), /^UNTAGGED dynamic-import/u);
  assert.match(first("const m = await import(name);\n"), /^UNTAGGED dynamic-import/u);
  assert.equal(first("const m = await import('./local.ts');\n"), 'NONE', 'relative modules are scanned as files themselves');
  assert.match(first("const fs = require('fs');\n"), /^UNTAGGED require/u);
  assert.match(first("export { writeFileSync } from 'node:fs';\n"), /^UNTAGGED re-export/u);
  assert.match(first("const key = process['env'].KEY;\n"), /^UNTAGGED process-input/u);
  assert.match(first("process.exit(0);\n"), /^UNTAGGED process-exit/u);
  assert.match(first("await Bun.write('x', 'y');\n"), /^UNTAGGED runtime-global/u);
  assert.match(first("const w = new Worker('./w.js');\n"), /^UNTAGGED websocket/u);
  assert.match(first("eval(code);\n"), /^UNTAGGED eval/u);
  assert.match(first("import { writeFileSync } from 'node:fs';\nconst s = `${writeFileSync('a', 'b')}`;\n"), /^UNTAGGED fs/u, 'inside a template expression');
  assert.equal(first("const re = /fetch" + BS + "(/u; const s = 'process.env';\n"), 'NONE', 'regex and string literals are not code');
});

test('G-1 round 2: the bypasses the second review found are sites', () => {
  assert.match(first("import { writeFileSync } from 'node:fs'; writeFileSync('a', 'b');\n"), /^UNTAGGED fs at x\.ts:1/u, 'import and call on one line');
  assert.match(first("const s = 'a" + BS + "\nb'; fetch(u);\n"), /^UNTAGGED fetch at x\.ts:2/u, 'a string continued over a line break');
  assert.match(all(BS + "u0066etch(u);\n"), /IDENTIFIER_ESCAPE at x\.ts:1/u, 'unicode-escaped identifier');
  assert.match(first("let i = 0; const r = i++ / 2; fetch(u); const q = 1 / 2;\n"), /^UNTAGGED fetch/u, 'division after i++ is not a regex');
  assert.match(first("const r = a.in / 2; fetch(u); const q = 1 / 2;\n"), /^UNTAGGED fetch/u, 'a member named in is not the keyword');
  assert.match(first("globalThis?.fetch(u);\n"), /^UNTAGGED fetch/u);
  assert.match(first("global.fetch(u);\n"), /^UNTAGGED fetch/u);
  assert.match(first("const { log } = console;\nlog('x');\n"), /^UNTAGGED stdio/u);
  assert.match(first("console\n  .log('x');\n"), /^UNTAGGED stdio at x\.ts:1/u, 'a call split over lines');
  assert.match(first("Reflect.get(globalThis, 'fetch')(u);\n"), /^UNTAGGED global-object/u);
  assert.match(first("Function('return 1')();\n"), /^UNTAGGED eval/u);
  assert.match(first("(0, eval)(code);\n"), /^UNTAGGED eval/u);
  assert.match(first("export * as fs from 'node:fs';\n"), /^UNTAGGED re-export/u);
  for (const m of ['v8', 'repl', 'tty', 'inspector/promises', 'os'])
    assert.match(first("import { x } from 'node:" + m + "';\nx();\n"), new RegExp('^UNTAGGED ' + m.replace('/', BS + '/') + ' at', 'u'), m);
  assert.match(first("process.report.writeReport();\n"), /^UNTAGGED process-exit/u);
  assert.match(first("import axios from 'axios';\naxios.get(u);\n"), /^UNTAGGED module:axios/u, 'a package is a capability too');
  assert.match(first("import 'dotenv/config';\n"), /^UNTAGGED side-effect-import/u);
  assert.match(first("localStorage.setItem('k', 'v');\n"), /^UNTAGGED storage-global/u);
  assert.equal(first("const caches = rows.map(r => r);\nconst n = caches.length + counts.eval;\nconst o = { eval: 1 };\n"), 'NONE', 'local names and keys are not globals');
  // Every match counts: a second I/O call on a tagged line needs a registry change, and its kind must fit the class.
  const two = "import { readFileSync } from 'node:fs';\n// @boundary in DEV_BYPASS x.two\nreadFileSync('a'); readFileSync('b');\n";
  assert.match(fail(two, [row('x.two', 'in', 'DEV_BYPASS')]).join('\n'), /SITE_COUNT x\.two in x\.ts: registered 1, found 2/u);
  const ownState = "import { writeFileSync } from 'node:fs';\n// @boundary inout OWN_STATE x.state\nconst s = createJsonlStore('a'); writeFileSync('b', 'c');\n";
  assert.match(fail(ownState, [row('x.state', 'inout', 'OWN_STATE', 2, ['fs', 'port:createJsonlStore'])]).join('\n'), /CLASS_KIND OWN_STATE cannot cover fs/u);
});

test('G-1: a wrapper around a tagged site is itself a site wherever it is called, also from another file', () => {
  const src = "import { writeFileSync } from 'node:fs';\nconst put = (p: string) =>\n  // @boundary out DEV_BYPASS x.put\n  writeFileSync(p, 'x');\nput('a');\n";
  assert.match(fail(src, [row('x.put', 'out', 'DEV_BYPASS')]).join('\n'), /UNTAGGED wrapper:put at x\.ts:5/u);
  const port = (file: string, s: string) => ({ file, source: s });
  const lib = port('a.ts', "import { readFileSync } from 'node:fs';\nexport function readText(p: string) {\n  // @boundary in DEV_BYPASS a.read\n  return readFileSync(p, 'utf8');\n}\n");
  const ports: Partial<Inventory> = { ports: [PORT_X, { file: 'a.ts', class: 'DEV_BYPASS', reason: 'a test port file' }] };
  const readRow = { ...row('a.read', 'in', 'DEV_BYPASS'), file: 'a.ts' };
  const renamed = check([lib, port('x.ts', "import { readText as rt } from './a.ts';\nrt('x');\n")], [readRow], ports).join('\n');
  assert.match(renamed, /UNTAGGED wrapper:readText at x\.ts:2/u, 'renamed import of a wrapper');
  const namespaced = check([lib, port('x.ts', "import * as a from './a.ts';\na.readText('x');\n")], [readRow], ports).join('\n');
  assert.match(namespaced, /UNTAGGED wrapper:readText at x\.ts:2/u, 'wrapper through a namespace import');
});

test('G-1 layer 1: a file that is not a registered port holds no I/O capability in any syntax', () => {
  assert.match(confine("import { readFileSync } from 'node:fs';\n"), /CAPABILITY_IMPORT node:fs at src\/y\.ts:1/u);
  assert.match(confine("import type { Stats } from 'node:fs';\n"), /CAPABILITY_IMPORT node:fs/u, 'even a type import names the module');
  assert.match(confine("import { x } from 'axios';\n"), /CAPABILITY_IMPORT axios/u);
  assert.match(confine("const m = await import(name);\n"), /CAPABILITY_IMPORT dynamic module/u);
  assert.match(confine("const m = await import(`./${name}.ts`);\n"), /CAPABILITY_IMPORT dynamic module/u);
  assert.match(confine("const f = globalThis['fe' + 'tch'];\n"), /CAPABILITY_GLOBAL globalThis/u);
  assert.match(confine("const f = [].constructor.constructor('return this')();\n"), /CAPABILITY_GLOBAL \.constructor/u);
  assert.match(confine("const d = Object.getOwnPropertyDescriptor(p, 'constructor');\n"), /CAPABILITY_GLOBAL constructor/u);
  assert.match(confine("const F = f['constructor'];\n"), /CAPABILITY_GLOBAL constructor/u);
  assert.equal(confine("const GUARDED = ['__proto__', 'constructor', 'prototype'];\n"), '', 'a list of guarded keys is not a use');
  assert.match(confine("const here = import.meta.dirname;\n"), /CAPABILITY_GLOBAL import\.meta/u);
  assert.match(confine("console.log('x');\n"), /CAPABILITY_GLOBAL console/u);
  assert.match(confine("const ws = new WebSocket(u);\n"), /CAPABILITY_GLOBAL WebSocket/u);
  // Port files: only registered constructors and types may be imported from them; their top-level code must not run here.
  const store = { file: 'src/jsonl-store.ts', source: "export function createJsonlStore() {}\nexport function createMemoryStore() {}\n" };
  const storePort: PortFile[] = [{ file: 'src/jsonl-store.ts', class: 'PORT', reason: 'the store port' }];
  assert.equal(confine("import { createJsonlStore } from './jsonl-store.ts';\nimport type { RecordStore } from './jsonl-store.ts';\n", 'src/y.ts', [store], storePort), '');
  assert.match(confine("import { createMemoryStore } from './jsonl-store.ts';\n", 'src/y.ts', [store], storePort), /PORT_IMPORT createMemoryStore from src\/jsonl-store\.ts/u);
  assert.match(confine("import * as s from './jsonl-store.ts';\n", 'src/y.ts', [store], storePort), /PORT_IMPORT src\/jsonl-store\.ts/u);
  assert.match(confine("import './jsonl-store.ts';\n", 'src/y.ts', [store], storePort), /PORT_IMPORT src\/jsonl-store\.ts/u);
  assert.match(confine("const s = await import('./jsonl-store.ts');\n", 'src/y.ts', [store], storePort), /PORT_IMPORT src\/jsonl-store\.ts/u);
  assert.match(confine("import { adaptX22Run } from '../demo/x22-edge-adapter.ts';\n"), /LAYER_IMPORT demo\/x22-edge-adapter\.ts/u, 'src never reaches into the demo');
  assert.equal(confine("import { createHash } from 'node:crypto';\nimport { isProxy } from 'node:util/types';\nconst t = Date.now();\n"), '');
  assert.equal(confine("const self_echo = 1; const selfLabel = 2; const s = 'console.log(process.env)';\n"), '', 'names that only contain a capability word');
  // A browser/CommonJS global name the file binds itself is a local variable; an object or type key is not a use.
  assert.equal(confine("const window = 5; const w = window + 1;\nfor (const module of mods) use(module);\n"), '');
  assert.equal(confine("function f(window: W) { return window.size; }\nconst g = (caches) => caches.length;\n"), '');
  assert.equal(confine("const counts = { eval: 1, train: 2 };\ntype T = { window: number; process?: string };\n"), '');
  assert.equal(confine("type S = { window(): W; head(): string };\nlet head = null, window: W | null = null;\nwindow = next();\n"), '', 'method names and later declarators');
  assert.match(confine("window.fetch(u);\n"), /CAPABILITY_GLOBAL window/u, 'not bound here: the global');
  assert.match(confine("function f(window: W) { return window.size; }\nself.postMessage(1);\n"), /CAPABILITY_GLOBAL self/u);
  assert.match(confine("const process = 1;\nprocess.exit(0);\n"), /CAPABILITY_GLOBAL process/u, 'process, console, fetch ... are never shadowed');
});

test('G-1: the registry pins the number and kinds of sites behind each name', () => {
  const tagged = "import { writeFileSync } from 'node:fs';\n// @boundary out DEV_BYPASS x.dump\nwriteFileSync('a', 'b');\n";
  assert.deepEqual(fail(tagged, [row('x.dump', 'out', 'DEV_BYPASS')]), []);
  assert.match(fail(tagged)[0]!, /^UNREGISTERED x\.dump/u);
  assert.match(fail(tagged, [row('x.dump', 'out', 'BODY_EFFECTOR')]).join('\n'), /REGISTRY_MISMATCH/u);
  assert.match(fail(tagged, [row('x.dump', 'out', 'DEV_BYPASS', 1, ['fs'], 'x')]).join('\n'), /DEV_BYPASS_WITHOUT_REASON/u);
  const twice = tagged + "// @boundary out DEV_BYPASS x.dump\nawait fetch('https://teacher.invalid/api');\n";
  const failures = fail(twice, [row('x.dump', 'out', 'DEV_BYPASS')]).join('\n');
  assert.match(failures, /SITE_COUNT x\.dump/u, 'a second site under an old name needs a registry change');
  assert.match(failures, /SITE_KINDS x\.dump/u, 'and so does a new kind of site');
  assert.match(fail('', [row('x.gone', 'in', 'BODY_SENSE')])[0]!, /^STALE_REGISTRY_ROW/u);
  assert.match(fail('// @boundary in BODY_EFFECTOR x.wrong\nhandle();\n', [row('x.wrong', 'in', 'BODY_EFFECTOR', 1, ['tagged-api'])]).join('\n'), /CLASS_DIRECTION/u);
  const teacher = "// @boundary out OWN_MODEL x.teacher\nawait fetch('https://teacher.invalid');\n";
  assert.match(fail(teacher, [row('x.teacher', 'out', 'OWN_MODEL', 1, ['fetch'])]).join('\n'), /CLASS_KIND OWN_MODEL cannot cover fetch/u,
    'her own model is never a raw network call outside a registered model port');
  assert.deepEqual(fail(teacher, [row('x.teacher', 'out', 'OWN_MODEL', 1, ['fetch'])], { modelPortFiles: ['x.ts'] }), [], 'inside the model port it is');
  assert.match(fail('', [], { modelPortFiles: ['m.ts'] }).join('\n'), /MODEL_PORT_NOT_A_PORT m\.ts/u);
  assert.match(fail("import { writeFileSync } from 'node:fs';\n// @boundary out OWN_STATE x.state\nwriteFileSync('a', 'b');\n", [row('x.state', 'out', 'OWN_STATE')]).join('\n'),
    /CLASS_KIND OWN_STATE cannot cover fs/u, 'her own state only goes through a store port');
  assert.match(fail('// @boundary in TELEPATHY x.new\nhandle();\n')[0]!, /unknown boundary class/u);
  assert.match(fail('// @boundary inout PORT x.port\nhandle();\n', [row('x.port', 'inout', 'PORT', 1, ['tagged-api'])]).join('\n'), /PORT_OUTSIDE_PORT_FILE/u);
  assert.match(check([{ file: 'x.ts', source: '' }], [], { ports: [PORT_X, { file: 'gone.ts', class: 'DEV_BYPASS', reason: 'removed file' }] }).join('\n'), /STALE_PORT_FILE gone\.ts/u);
});
