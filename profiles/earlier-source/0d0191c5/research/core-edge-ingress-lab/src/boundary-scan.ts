/** G-1: boundary inventory. Two layers.
 *
 * 1. Capability confinement (the hard rule). Only files registered as ports may hold I/O capability. Every other
 *    file may import only relative modules and a short list of pure built-ins (SAFE_MODULES); may not mention a
 *    global that reaches the outside (process, console, globalThis, fetch, eval, Function, require, WebSocket, Worker,
 *    Bun, Deno, localStorage, ...), `.constructor`, `import.meta`, nor write identifiers with Unicode escapes; may
 *    import from a port file only its registered port constructors (and types); and src/ may not import demo/,
 *    scripts/ or test/. This does not depend on finding each call: I/O in any ordinary syntax has to name the
 *    capability, and that is what is refused.
 * 2. Inside port files, every site is tagged and registered:
 *
 *      // @boundary <in|out|inout> <CLASS> <name>
 *
 *    Sites: references to bindings imported from capability modules, stdio and console, CLI args and environment,
 *    process exit, fetch, WebSocket/XHR/Worker, global-object references, HTTP routes, dynamic import, require,
 *    re-export, eval/Function, Deno/Bun; calls of registered port constructors; calls of wrappers defined right
 *    around a tagged site, also when imported (renamed or as a namespace) by another file; tagged API entries. Every
 *    match counts, several per line too, and a construct may span lines. The registry pins, per tag name, its class,
 *    direction, number of sites and site kinds.
 *
 * CLASS is BODY_SENSE (entry from the body), BODY_EFFECTOR (exit to the body), DEV_BYPASS (labelled development
 * path), and, for flows that are not interaction with the world, OWN_STATE (her own durable state, only at a store
 * port) and OWN_MODEL (her own model, only at a registered API site, or at network sites inside a registered model
 * port file). PORT marks the I/O inside a store port definition.
 *
 * This is a lexical gate against unreviewed boundaries, not a sandbox: computed property names, values smuggled in
 * through a port's API, and a lexer misparse of unusual syntax can still get past it. Inside a port file an alias of
 * a tagged binding, a method or callback wrapper, or a wrapper body longer than three lines is not followed. Port
 * files are few and reviewed line by line (PORTING.md §2 G-1). */
import { posix } from 'node:path';

export const BOUNDARY_CLASSES = ['BODY_SENSE', 'BODY_EFFECTOR', 'OWN_STATE', 'OWN_MODEL', 'DEV_BYPASS', 'PORT'] as const;
export type BoundaryClass = typeof BOUNDARY_CLASSES[number];
export type Direction = 'in' | 'out' | 'inout';
export type BoundaryTag = Readonly<{ file: string; line: number; direction: Direction; cls: BoundaryClass; name: string }>;
export type BoundarySite = Readonly<{ file: string; line: number; column: number; kind: string; text: string; tag: BoundaryTag | null }>;
export type InventoryRow = Readonly<{ file: string; name: string; direction: Direction; class: BoundaryClass;
  count: number; kinds: readonly string[]; reason: string }>;
export type PortFile = Readonly<{ file: string; class: BoundaryClass; reason: string }>;
export type Inventory = Readonly<{ rows: readonly InventoryRow[]; ports: readonly PortFile[]; portConstructors: readonly string[];
  modelPortFiles: readonly string[] }>;
export type ScanResult = Readonly<{ file: string; sites: readonly BoundarySite[]; tags: readonly BoundaryTag[]; problems: readonly string[];
  wrappers: readonly string[]; confinement: readonly string[] }>;

/** Allowed classes per direction. The workorder's G-1 names only BODY_SENSE / BODY_EFFECTOR / DEV_BYPASS;
 * OWN_STATE and OWN_MODEL are this reference's proposal for flows that never touch the world (PORTING.md). */
export const ALLOWED: Readonly<Record<Direction, readonly BoundaryClass[]>> = Object.freeze({
  in: ['BODY_SENSE', 'OWN_STATE', 'DEV_BYPASS'],
  out: ['BODY_EFFECTOR', 'OWN_STATE', 'OWN_MODEL', 'DEV_BYPASS'],
  inout: ['PORT', 'OWN_STATE', 'DEV_BYPASS'],
});
const NETWORK_KINDS = ['http-route', 'net', 'tls', 'http', 'https', 'http2', 'dgram', 'websocket', 'fetch'];
function kindAllowed(cls: BoundaryClass, kind: string, file: string, modelPortFiles: readonly string[]): boolean {
  switch (cls) {
    case 'OWN_STATE': return kind.startsWith('port:');
    case 'OWN_MODEL': return kind === 'tagged-api' || (modelPortFiles.includes(file) && NETWORK_KINDS.includes(kind));
    case 'BODY_SENSE': case 'BODY_EFFECTOR': return kind === 'tagged-api' || kind.startsWith('port:') || NETWORK_KINDS.includes(kind);
    default: return true;
  }
}

/** Modules any file may import: no I/O, no code loading, no host or environment reads. Every other module (node:fs,
 * node:os, node:util, node:v8, packages ...) is a capability: only port files may import it, and there each reference
 * to its bindings is a site. */
export const SAFE_MODULES: readonly string[] = ['crypto', 'util/types', 'path', 'path/posix', 'path/win32', 'url', 'assert', 'assert/strict',
  'buffer', 'events', 'string_decoder', 'querystring', 'zlib', 'stream', 'stream/promises', 'stream/web', 'timers', 'timers/promises',
  'async_hooks'].flatMap(m => ['node:' + m, m]);
/** Built-ins that move data to or from the outside world (the rest of the non-safe modules are "unclassified"). */
export const IO_MODULES: readonly string[] = ['fs', 'fs/promises', 'http', 'https', 'http2', 'net', 'tls', 'dgram', 'child_process', 'readline',
  'readline/promises', 'worker_threads', 'dns', 'dns/promises', 'sqlite', 'process', 'inspector', 'inspector/promises', 'vm', 'cluster',
  'module', 'v8', 'repl', 'tty', 'os'];
const IO_ALTERNATION = IO_MODULES.map(m => m.replace('/', '\\/')).join('|');
const CAPABILITY_GLOBALS = /(?<![\w$.])(?:process|console|globalThis|global|window|self|fetch|eval|Function|require|module|exports|WebSocket|XMLHttpRequest|EventSource|Worker|SharedWorker|BroadcastChannel|Bun|Deno|navigator|importScripts|localStorage|sessionStorage|indexedDB|caches|__dirname|__filename)(?![\w$])/gu;
type Pattern = readonly [kind: string, re: RegExp, against: 'code' | 'strings'];
/** Matched on the whole file (constructs may span lines). Order matters: at one position the first kind wins. */
const GLOBAL_SITES: readonly Pattern[] = [
  ['stdio', /\bprocess\s*\??\.\s*(?:stdin|stdout|stderr)\b/gu, 'code'],
  ['stdio', /\bconsole\s*\??\.\s*[\w$]+|(?:\{[^}]*\}|\b[\w$]+)\s*=\s*console\b/gu, 'code'],
  ['process-input', /\bprocess\s*\??\.\s*(?:argv|env|execArgv|cwd)\b|\bprocess\s*\[/gu, 'code'],
  ['process-input', /(?:\{[^}]*\}|\b[\w$]+)\s*=\s*(?:globalThis\s*\.\s*)?process\b(?!\s*\??\.)|\bglobalThis\s*\??\.\s*process\b/gu, 'code'],
  ['process-exit', /\bprocess\s*\??\.\s*(?:exit|exitCode|kill|send|abort|chdir|binding|dlopen|report|emitWarning|on|once)\b/gu, 'code'],
  ['fetch', /(?<![\w$.])fetch(?![\w$])|\b(?:globalThis|global|window|self)\s*\??\.\s*fetch\b/gu, 'code'],
  ['fetch', /\b(?:globalThis|global|window|self)\s*\[\s*['"`]fetch['"`]\s*\]/gu, 'strings'],
  ['websocket', /\bnew\s+(?:WebSocket|XMLHttpRequest|EventSource|Worker|SharedWorker|BroadcastChannel)\s*\(|\bnavigator\s*\??\.\s*sendBeacon\b/gu, 'code'],
  ['http-route', /['"`]\/api\/[^'"`]*['"`]|\b[\w$]+\s*\.\s*(?:get|post|put|patch|delete|all|use|route)\s*\(\s*['"`]\//gu, 'strings'],
  ['dynamic-import', /(?<![\w$.])import\s*\(\s*(?!['"`]\.{1,2}\/)/gu, 'strings'],
  ['require', /(?<![\w$.])(?:require|createRequire)\s*\(/gu, 'code'],
  ['re-export', new RegExp('(?<![\\w$.])export\\s+(?:\\*(?:\\s+as\\s+[\\w$]+)?|\\{[^}]*\\})\\s*from\\s*[\'"](?:node:)?(?:' + IO_ALTERNATION + ')[\'"]', 'gu'), 'strings'],
  ['eval', /(?<![\w$.])(?:eval|Function)(?![\w$])/gu, 'code'],
  ['runtime-global', /(?<![\w$.])(?:Deno|Bun)\s*\??\.\s*[\w$]/gu, 'code'],
  ['storage-global', /(?<![\w$.])(?:localStorage|sessionStorage|indexedDB|caches)(?![\w$])/gu, 'code'],
  ['global-object', /(?<![\w$.])(?:globalThis|global|window|self)(?![\w$])/gu, 'code'],
];
/** Kinds matched on a bare global name; they are filtered by `bareGlobal` below. */
const BARE_KINDS = new Set(['fetch', 'eval', 'storage-global', 'global-object']);
/** Browser and CommonJS globals whose names are also ordinary variable names ("window" as a time window, "caches",
 * "module"): when a file binds such a name itself, its uses there are the local variable. */
const SHADOWABLE = new Set(['window', 'self', 'global', 'module', 'exports', 'caches', 'navigator', 'localStorage', 'sessionStorage', 'indexedDB']);
/** Names a file binds itself: declarations, destructuring, parameters, imports. A heuristic over the code view, file-wide. */
function declaredNames(code: string): ReadonlySet<string> {
  const names = new Set<string>();
  for (const m of code.matchAll(/\b(?:const|let|var|class|function\s*\*?)\s+([A-Za-z_$][\w$]*)/gu)) names.add(m[1]!);
  // Further declarators of one statement: `let head = null, window: W | null = null`.
  for (const m of code.matchAll(/\b(?:const|let|var)\s+([^;\n]*)/gu))
    for (const n of m[1]!.matchAll(/,\s*([A-Za-z_$][\w$]*)\s*(?=[:=,]|$)/gu)) names.add(n[1]!);
  for (const m of code.matchAll(/\b(?:const|let|var)\s*([{[][^=;]*?[}\]])\s*(?::[^=;]+)?=/gu))
    for (const n of m[1]!.matchAll(/([A-Za-z_$][\w$]*)\s*(?=[,}\]=]|$)/gu)) names.add(n[1]!);
  for (const m of code.matchAll(/(?<!\b(?:if|while|switch|for|with)\s*)\(([^()]*)\)\s*(?::\s*[^={;]+?)?\s*(?:=>|\{)/gu))
    for (const p of m[1]!.split(',')) { const n = /^\s*(?:\.\.\.)?([A-Za-z_$][\w$]*)\s*\??\s*(?::|=|$)/u.exec(p); if (n) names.add(n[1]!); }
  for (const m of code.matchAll(/(?<![\w$.])([A-Za-z_$][\w$]*)\s*=>/gu)) names.add(m[1]!);
  for (const m of code.matchAll(/\bimport\s+(?:type\s+)?([^'";]*?)\s+from\b/gu))
    for (const n of m[1]!.matchAll(/(?:\bas\s+)?([A-Za-z_$][\w$]*)\s*(?=[,}]|$)/gu)) names.add(n[1]!);
  return names;
}
/** A bare capability name that is an object or type key (`{ eval: 1 }`, `process?: string`) or a method name in a
 * type or object literal (`{ window(): W }`) is not a use. */
const isKey = (before: string, after: string) => /^\s*\??\s*:(?!:)/u.test(after)
  || (/(?:^|[{,;])\s*$/u.test(before) && /^\s*\??\s*\([^()]*\)\s*[:{]/u.test(after));
const bareGlobal = (name: string, before: string, after: string, declared: ReadonlySet<string>) =>
  !isKey(before, after) && !(SHADOWABLE.has(name) && declared.has(name));
const TAG = /@boundary\s+(in|out|inout)\s+([A-Z_]+)\s+(\S+)/u;
const DEFINITION = /(?:^|[\s;{(])(?:(export)\s+)?(?:async\s+)?(?:function\s*\*?\s*([A-Za-z_$][\w$]*)|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:function\b|\(|<|[A-Za-z_$][\w$]*\s*=>))/u;

/** Splits source into per-line views: `code` with comments, strings, templates and regex literals blanked, and
 * `strings` with comments and regex literals blanked but string contents kept (for routes and module names). Every
 * view keeps the source's character positions. */
export function lex(source: string): { code: string[]; strings: string[]; comments: string[] } {
  const code: string[] = [], strings: string[] = [], comments: string[] = [];
  let c = '', s = '', k = '', mode: 'code' | 'block' | 'line' | 'q1' | 'q2' | 'tpl' | 'regex' = 'code', inClass = false;
  let last = '', lastTwo = '';   // last significant code characters, to tell a regex literal from a division
  let continued = false;         // a backslash right before a newline continues a quoted string
  // `${ ... }` inside a template is code again: remember the brace depth at which each template expression closes.
  let depth = 0;
  const templateExits: number[] = [];
  const push = (ch: string, keep: 'all' | 'strings' | 'comment' | 'none') => {
    c += keep === 'all' ? ch : ' '; s += keep === 'all' || keep === 'strings' ? ch : ' '; k += keep === 'comment' ? ch : ' ';
  };
  const significant = (ch: string) => { lastTwo = last + ch; last = ch; };
  for (let i = 0; i < source.length; i++) {
    const ch = source[i]!, next = source[i + 1] ?? '';
    if (ch === '\n') {
      if (mode === 'line') mode = 'code';
      if ((mode === 'q1' || mode === 'q2') && !continued) mode = 'code';
      if (mode === 'regex') mode = 'code';
      continued = false;
      code.push(c.replace(/\r$/u, ' ')); strings.push(s.replace(/\r$/u, ' ')); comments.push(k.replace(/\r$/u, ' '));
      c = s = k = ''; continue;
    }
    switch (mode) {
      case 'code': {
        if (ch === '/' && next === '/') { mode = 'line'; push(ch, 'comment'); break; }
        if (ch === '/' && next === '*') { mode = 'block'; push(ch, 'none'); break; }
        const keyword = /(?<![\w$.])(?:return|typeof|case|of|in|instanceof|delete|void|throw|new|yield|await|else|do)$/u.test(c.trimEnd());
        const afterIncrement = lastTwo === '++' || lastTwo === '--';
        if (ch === '/' && !afterIncrement && (last === '' || /[(,=:[!&|?{};+\-*%<>~^]/u.test(last) || keyword)) {
          mode = 'regex'; inClass = false; push(ch, 'all'); break;
        }
        if (ch === "'") { mode = 'q1'; push(ch, 'all'); break; }
        if (ch === '"') { mode = 'q2'; push(ch, 'all'); break; }
        if (ch === '`') { mode = 'tpl'; push(ch, 'all'); break; }
        if (ch === '{') depth++;
        if (ch === '}') {
          if (templateExits.at(-1) === depth) { templateExits.pop(); mode = 'tpl'; push(ch, 'all'); break; }
          depth--;
        }
        push(ch, 'all'); if (!/\s/u.test(ch)) significant(ch); break;
      }
      case 'line': push(ch, 'comment'); break;
      // Block and doc comments are documentation: they are neither code nor tags.
      case 'block': push(ch, 'none'); if (ch === '*' && next === '/') { push(next, 'none'); i++; mode = 'code'; } break;
      case 'q1': case 'q2': case 'tpl': {
        const end = mode === 'q1' ? "'" : mode === 'q2' ? '"' : '`';
        if (ch === '\\') {
          push(ch, 'strings');
          if (next === '\n' || (next === '\r' && source[i + 2] === '\n')) { continued = true; break; }
          if (next !== '') { push(next, 'strings'); i++; }
          break;
        }
        if (ch === end) { push(ch, 'all'); mode = 'code'; significant(ch); break; }
        if (mode === 'tpl' && ch === '$' && next === '{') { push(ch, 'all'); push(next, 'all'); i++; templateExits.push(depth); mode = 'code'; significant('{'); break; }
        push(ch, 'strings'); break;
      }
      case 'regex':
        if (ch === '\\') { push(ch, 'none'); if (next !== '' && next !== '\n') { push(next, 'none'); i++; } break; }
        if (ch === '[') inClass = true; else if (ch === ']') inClass = false;
        if (ch === '/' && !inClass) { push(ch, 'all'); mode = 'code'; significant('a'); break; }
        push(ch, 'none'); break;
    }
  }
  code.push(c); strings.push(s); comments.push(k);
  return { code, strings, comments };
}
const escapeName = (name: string) => name.replace(/[$]/gu, '\\$');
const withGlobalFlag = (re: RegExp) => new RegExp(re.source, re.flags.includes('g') ? re.flags : re.flags + 'g');
const isRelative = (spec: string) => spec.startsWith('./') || spec.startsWith('../');
const isSafe = (spec: string, safe: readonly string[]) => safe.includes(spec);
export const resolveSpec = (file: string, spec: string): string => posix.normalize(posix.join(posix.dirname(file), spec));
/** Site kind for a capability module: the built-in name for I/O built-ins, `module:<name>` for every other one. */
const moduleKind = (spec: string) => { const bare = spec.replace(/^node:/u, ''); return IO_MODULES.includes(bare) ? bare : 'module:' + bare; };

export type ImportBinding = Readonly<{ imported: string; local: string; type: boolean }>;
export type ModuleImport = Readonly<{ line: number; start: number; end: number; kind: 'import' | 'export' | 'side-effect' | 'dynamic';
  spec: string | null; typeOnly: boolean; namespace: string | null; bindings: readonly ImportBinding[] }>;
type Joined = Readonly<{ code: string; strings: string; starts: readonly number[] }>;
function joinViews(views: { code: string[]; strings: string[] }): Joined {
  const code = views.code.join('\n'), strings = views.strings.join('\n'), starts = [0];
  for (let i = 0; i < code.length; i++) if (code[i] === '\n') starts.push(i + 1);
  return { code, strings, starts };
}
const lineIndex = (starts: readonly number[], offset: number) => {
  let lo = 0, hi = starts.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid]! <= offset) lo = mid; else hi = mid - 1; }
  return lo;
};
function clause(text: string): { namespace: string | null; bindings: ImportBinding[] } {
  const bindings: ImportBinding[] = [], trimmed = text.trim();
  const ns = /\*\s*(?:as\s+([\w$]+))?/u.exec(trimmed);
  const named = /\{([^}]*)\}/u.exec(trimmed);
  if (named) for (const part of named[1]!.split(',')) {
    const p = part.trim();
    if (!p) continue;
    const type = /^type\s+/u.test(p);
    const [imported, local] = p.replace(/^type\s+/u, '').split(/\s+as\s+/u).map(x => x.trim());
    bindings.push(Object.freeze({ imported: imported!, local: local ?? imported!, type }));
  }
  const def = /^([\w$]+)\s*(?:,|$)/u.exec(trimmed);
  if (def) bindings.push(Object.freeze({ imported: 'default', local: def[1]!, type: false }));
  return { namespace: ns ? ns[1] ?? '*' : null, bindings };
}
/** Every module a file loads: static imports, re-exports, side-effect imports, dynamic import/require. */
export function moduleImports(source: string): readonly ModuleImport[] {
  const views = lex(source), j = joinViews(views), out: ModuleImport[] = [];
  const specAt = (from: number, quote: string): string | null => {
    const end = j.strings.indexOf(quote, from);
    if (end < 0) return null;
    const spec = j.strings.slice(from, end);
    return quote === '`' && spec.includes('${') ? null : spec;
  };
  const add = (m: RegExpMatchArray, kind: ModuleImport['kind'], quote: string, rest: Partial<ModuleImport>) => {
    const from = m.index! + m[0].length, spec = quote === '' ? null : specAt(from, quote);
    out.push(Object.freeze({ line: lineIndex(j.starts, m.index!) + 1, start: m.index!, end: spec === null ? from : from + spec.length + 1, kind, spec,
      typeOnly: false, namespace: null, bindings: Object.freeze([]), ...rest }));
  };
  for (const m of j.code.matchAll(/(?<![\w$.])(import|export)\s+(type\s+)?((?:[\w$]+\s*,\s*)?(?:\*(?:\s+as\s+[\w$]+)?|\{[^}]*\})|[\w$]+)\s*from\s*(['"])/gu)) {
    const parsed = clause(m[3]!);
    add(m, m[1] === 'import' ? 'import' : 'export', m[4]!, { typeOnly: m[2] !== undefined || (parsed.namespace === null && parsed.bindings.length > 0
      && parsed.bindings.every(b => b.type)), namespace: parsed.namespace, bindings: Object.freeze(parsed.bindings) });
  }
  for (const m of j.code.matchAll(/(?<![\w$.])import\s*(['"])/gu)) add(m, 'side-effect', m[1]!, {});
  for (const m of j.code.matchAll(/(?<![\w$.])(?:import|require|createRequire)\s*\(\s*(['"`]?)/gu)) add(m, 'dynamic', m[1]!, {});
  return Object.freeze(out.sort((a, b) => a.start - b.start));
}

/** Layer 1: a file that is not a registered port holds no I/O capability. */
export function confinement(file: string, source: string, ctx: Readonly<{ ports: ReadonlySet<string>; portConstructors: readonly string[];
  safe?: readonly string[] }>): readonly string[] {
  const safe = ctx.safe ?? SAFE_MODULES, out: string[] = [];
  for (const d of moduleImports(source)) {
    const at = ' at ' + file + ':' + d.line;
    if (d.spec === null) { out.push('CAPABILITY_IMPORT dynamic module' + at); continue; }
    if (!isRelative(d.spec)) { if (!isSafe(d.spec, safe)) out.push('CAPABILITY_IMPORT ' + d.spec + at); continue; }
    const target = resolveSpec(file, d.spec);
    if (file.startsWith('src/') && /^(?:demo|scripts|test)\//u.test(target)) out.push('LAYER_IMPORT ' + target + at);
    if (!ctx.ports.has(target) || d.typeOnly) continue;
    // A port file's top-level code runs on load, and anything it exports besides a registered constructor may wrap I/O.
    if (d.kind === 'side-effect' || d.kind === 'dynamic' || d.namespace !== null) out.push('PORT_IMPORT ' + target + at);
    for (const b of d.bindings) if (!b.type && !ctx.portConstructors.includes(b.imported)) out.push('PORT_IMPORT ' + b.imported + ' from ' + target + at);
  }
  const { code, strings } = lex(source), declared = declaredNames(code.join('\n'));
  code.forEach((line, i) => {
    const at = ' at ' + file + ':' + (i + 1);
    for (const m of line.matchAll(CAPABILITY_GLOBALS))
      if (bareGlobal(m[0], line.slice(0, m.index), line.slice(m.index + m[0].length), declared)) out.push('CAPABILITY_GLOBAL ' + m[0] + at);
    for (const m of line.matchAll(/\.\s*constructor(?![\w$])|(?<![\w$.])import\s*\.\s*meta(?![\w$])/gu)) out.push('CAPABILITY_GLOBAL ' + m[0].replace(/\s+/gu, '') + at);
  });
  // `x['constructor']`, `Reflect.get(f, 'constructor')`, `getOwnPropertyDescriptor(p, 'constructor')` reach the Function
  // constructor; a plain list of guarded keys (['__proto__', 'constructor']) does not.
  strings.forEach((line, i) => {
    if (/\[\s*['"`]constructor['"`]\s*\]|(?:Reflect\s*\.\s*\w+|getOwnPropertyDescriptors?|getPrototypeOf)\s*\([^)]*['"`]constructor['"`]/u.test(line))
      out.push('CAPABILITY_GLOBAL constructor at ' + file + ':' + (i + 1));
  });
  return Object.freeze(out);
}

/** Layer 2 for one file. `foreign` are wrappers imported from other files: [callee as written here, kind]. */
export function scanSource(file: string, source: string, portConstructors: readonly string[] = [],
  foreign: readonly (readonly [callee: string, kind: string])[] = [], safe: readonly string[] = SAFE_MODULES): ScanResult {
  const views = lex(source), { code, comments } = views, j = joinViews(views);
  const tags: BoundaryTag[] = [], sites: BoundarySite[] = [], problems: string[] = [];
  const tagAt = new Map<number, BoundaryTag>();
  comments.forEach((comment, i) => {
    // Tags are line comments (own line or trailing). Block and doc comment lines are documentation, never tags.
    const at = comment.indexOf('//');
    if (at < 0 || !comment.slice(at).includes('@boundary')) return;
    const m = TAG.exec(comment.slice(at));
    if (!m) { problems.push(file + ':' + (i + 1) + ' malformed @boundary tag'); return; }
    const cls = m[2] as BoundaryClass;
    if (!BOUNDARY_CLASSES.includes(cls)) { problems.push(file + ':' + (i + 1) + ' unknown boundary class ' + m[2]); return; }
    const tag = Object.freeze({ file, line: i + 1, direction: m[1] as Direction, cls, name: m[3]! });
    tags.push(tag); tagAt.set(i + 1, tag);
  });
  code.forEach((line, i) => { if (/\\u[{0-9a-fA-F]/u.test(line)) problems.push('IDENTIFIER_ESCAPE at ' + file + ':' + (i + 1)); });
  const raw = source.split(/\r?\n/u);
  const imports = moduleImports(source);
  const patterns: Pattern[] = [];
  for (const name of portConstructors) patterns.push(['port:' + name, new RegExp('(?<![.\\w$])' + escapeName(name) + '\\s*(?:<[^>]*>)?\\s*\\(', 'gu'), 'code']);
  patterns.push(...GLOBAL_SITES);
  // Any reference to a binding imported from a capability module counts, not only a call: `const w = writeFileSync`
  // must not launder it.
  for (const d of imports) {
    if (d.kind !== 'import' || d.typeOnly || d.spec === null || isRelative(d.spec) || isSafe(d.spec, safe)) continue;
    const locals = [...d.bindings.filter(b => !b.type).map(b => b.local), ...(d.namespace !== null && d.namespace !== '*' ? [d.namespace] : [])];
    for (const local of locals) patterns.push([moduleKind(d.spec), new RegExp('(?<![.\\w$])' + escapeName(local) + '(?![\\w$])', 'gu'), 'code']);
  }
  // A side-effect import of a capability module runs it for its effect (e.g. reading an env file).
  const sideEffects = imports.filter(d => d.kind === 'side-effect' && d.spec !== null && !isRelative(d.spec) && !isSafe(d.spec, safe));
  // Static import statements are declarations, not uses: only the statement itself is skipped, code after it on the
  // same line is scanned. Re-exports stay sites.
  const declarations = imports.filter(d => d.kind === 'import');
  const inDeclaration = (offset: number) => declarations.some(d => offset >= d.start && offset < d.end);
  const tagFor = (line: number) => tagAt.get(line) ?? tagAt.get(line - 1) ?? null;
  const taken = new Set<number>();
  const addSite = (offset: number, kind: string) => {
    if (taken.has(offset)) return;
    taken.add(offset);
    const li = lineIndex(j.starts, offset);
    sites.push(Object.freeze({ file, line: li + 1, column: offset - j.starts[li]!, kind, text: (raw[li] ?? '').trim().slice(0, 120), tag: tagFor(li + 1) }));
  };
  const ownDefinition = (offset: number, name: string) => new RegExp('\\b(?:function\\s*\\*?\\s*|(?:const|let|var)\\s+)' + escapeName(name) + '\\b', 'u')
    .test(code[lineIndex(j.starts, offset)] ?? '');
  const declared = declaredNames(j.code);
  const scanWith = (list: readonly Pattern[], skip: (offset: number, kind: string) => boolean) => {
    for (const [kind, re, against] of list) for (const m of (against === 'code' ? j.code : j.strings).matchAll(withGlobalFlag(re))) {
      if (inDeclaration(m.index) || skip(m.index, kind)) continue;
      const end = m.index + m[0].length, lineStart = j.code.lastIndexOf('\n', m.index - 1) + 1;
      if (BARE_KINDS.has(kind) && /^[\w$]+$/u.test(m[0])
        && !bareGlobal(m[0], j.code.slice(lineStart, m.index), j.code.slice(end, j.code.indexOf('\n', end) < 0 ? undefined : j.code.indexOf('\n', end)), declared)) continue;
      addSite(m.index, kind);
    }
  };
  scanWith(patterns, (offset, kind) => kind.startsWith('port:') && ownDefinition(offset, kind.slice(5)));
  for (const d of sideEffects) addSite(d.start, 'side-effect-import');
  // Wrappers: a function defined on or within three lines above a tagged I/O site hides that I/O behind its name.
  const wrappers = new Map<string, number>();
  for (const site of sites) {
    if (site.tag === null || site.tag.cls === 'PORT') continue;
    for (let i = site.line - 1; i >= Math.max(0, site.line - 4); i--) {
      const m = DEFINITION.exec(code[i] ?? '');
      const name = m?.[2] ?? m?.[3];
      if (m && name) { wrappers.set(name, i); break; }
    }
  }
  const wrapperPatterns: Pattern[] = [
    ...[...wrappers.keys()].map(name => ['wrapper:' + name, new RegExp('(?<![.\\w$])' + escapeName(name) + '\\s*\\(', 'gu'), 'code'] as const),
    ...foreign.map(([callee, kind]) => [kind, new RegExp('(?<![.\\w$])' + callee.split('.').map(escapeName).join('\\s*\\??\\.\\s*') + '\\s*\\(', 'gu'), 'code'] as const),
  ];
  scanWith(wrapperPatterns, (offset, kind) => {
    const name = kind.slice(8);
    return wrappers.get(name) === lineIndex(j.starts, offset) || ownDefinition(offset, name);
  });
  // Tagged API entries/exits without an I/O site on the tagged line still count as sites (ingress.receive, ports).
  for (const tag of tags) if (!sites.some(s => s.tag === tag))
    sites.push(Object.freeze({ file, line: tag.line, column: 0, kind: 'tagged-api', text: tag.name, tag }));
  sites.sort((a, b) => a.line - b.line || a.column - b.column);
  return Object.freeze({ file, sites: Object.freeze(sites), tags: Object.freeze(tags), problems: Object.freeze(problems),
    wrappers: Object.freeze([...wrappers.keys()]), confinement: Object.freeze([]) });
}

/** Scans a tree: confinement for every file that is not a registered port, and the site inventory for every file. A
 * wrapper of one file is a site wherever another file calls it, under its imported name or through a namespace. */
export function scanTree(files: readonly Readonly<{ file: string; source: string }>[],
  inventory: Readonly<{ ports: readonly Pick<PortFile, 'file'>[]; portConstructors: readonly string[] }>): readonly ScanResult[] {
  const ports = new Set(inventory.ports.map(p => p.file));
  const first = new Map(files.map(f => [f.file, scanSource(f.file, f.source, inventory.portConstructors)] as const));
  return Object.freeze(files.map(f => {
    const foreign: (readonly [string, string])[] = [];
    for (const d of moduleImports(f.source)) {
      if (d.spec === null || !isRelative(d.spec) || d.typeOnly || d.kind === 'dynamic' || d.kind === 'side-effect') continue;
      const wrappers = (first.get(resolveSpec(f.file, d.spec))?.wrappers ?? []).filter(w => !inventory.portConstructors.includes(w));
      for (const b of d.bindings) if (!b.type && wrappers.includes(b.imported)) foreign.push([b.local, 'wrapper:' + b.imported]);
      if (d.namespace !== null && d.namespace !== '*') for (const w of wrappers) foreign.push([d.namespace + '.' + w, 'wrapper:' + w]);
    }
    const result = foreign.length === 0 ? first.get(f.file)! : scanSource(f.file, f.source, inventory.portConstructors, foreign);
    return Object.freeze({ ...result, confinement: ports.has(f.file) ? Object.freeze([]) as readonly string[]
      : confinement(f.file, f.source, { ports, portConstructors: inventory.portConstructors }) });
  }));
}

/** Compares a scan with the registry. Returns human-readable failures (empty = G-1 passes). */
export function compareInventory(scanned: readonly ScanResult[], inventory: Inventory): readonly string[] {
  const failures: string[] = [];
  const tags = scanned.flatMap(s => s.tags), sites = scanned.flatMap(s => s.sites);
  const portFiles = new Set(inventory.ports.map(p => p.file));
  for (const s of scanned) failures.push(...s.problems, ...s.confinement);
  for (const port of inventory.ports) {
    if (!scanned.some(s => s.file === port.file)) failures.push('STALE_PORT_FILE ' + port.file);
    if (port.reason.trim().length < 8) failures.push('PORT_WITHOUT_REASON ' + port.file);
  }
  for (const file of inventory.modelPortFiles) if (!portFiles.has(file)) failures.push('MODEL_PORT_NOT_A_PORT ' + file);
  for (const site of sites) {
    if (site.tag === null) failures.push('UNTAGGED ' + site.kind + ' at ' + site.file + ':' + site.line + ' — ' + site.text);
    else if (!kindAllowed(site.tag.cls, site.kind, site.file, inventory.modelPortFiles))
      failures.push('CLASS_KIND ' + site.tag.cls + ' cannot cover ' + site.kind + ' at ' + site.file + ':' + site.line);
    // A site that is not a tagged API entry means I/O capability: it may only live in a registered port file.
    if (site.kind !== 'tagged-api' && !site.kind.startsWith('port:') && !site.kind.startsWith('wrapper:') && !portFiles.has(site.file))
      failures.push('IO_OUTSIDE_PORT ' + site.kind + ' at ' + site.file + ':' + site.line);
  }
  for (const tag of tags) {
    if (!ALLOWED[tag.direction].includes(tag.cls)) failures.push('CLASS_DIRECTION ' + tag.cls + '/' + tag.direction + ' at ' + tag.file + ':' + tag.line);
    if (tag.cls === 'PORT' && inventory.ports.find(p => p.file === tag.file)?.class !== 'PORT') failures.push('PORT_OUTSIDE_PORT_FILE ' + tag.file + ':' + tag.line);
    const row = inventory.rows.find(r => r.file === tag.file && r.name === tag.name);
    if (!row) failures.push('UNREGISTERED ' + tag.name + ' at ' + tag.file + ':' + tag.line);
    else if (row.class !== tag.cls || row.direction !== tag.direction) failures.push('REGISTRY_MISMATCH ' + tag.name + ' at ' + tag.file + ':' + tag.line);
  }
  for (const row of inventory.rows) {
    const covered = sites.filter(s => s.tag !== null && s.tag.file === row.file && s.tag.name === row.name);
    if (covered.length === 0) { failures.push('STALE_REGISTRY_ROW ' + row.name + ' in ' + row.file); continue; }
    const kinds = [...new Set(covered.map(s => s.kind))].sort();
    if (covered.length !== row.count) failures.push('SITE_COUNT ' + row.name + ' in ' + row.file + ': registered ' + row.count + ', found ' + covered.length);
    if (JSON.stringify(kinds) !== JSON.stringify([...row.kinds].sort())) failures.push('SITE_KINDS ' + row.name + ' in ' + row.file + ': registered '
      + JSON.stringify([...row.kinds].sort()) + ', found ' + JSON.stringify(kinds));
    if (row.class === 'DEV_BYPASS' && row.reason.trim().length < 8) failures.push('DEV_BYPASS_WITHOUT_REASON ' + row.name);
  }
  return Object.freeze(failures);
}
