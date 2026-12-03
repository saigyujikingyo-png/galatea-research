// Test-only NODE_OPTIONS preload. It observes Node resources; it does not replace
// parse/fork/IPC/network functions or prove absence of activity outside this process.
import { asyncWrapProviders, createHook } from 'node:async_hooks';
import { lstatSync, realpathSync, writeFileSync } from 'node:fs';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const groups = Object.freeze({
  PROCESSWRAP:'PROCESSWRAP',
  TCPWRAP:'TCP', TCPSERVERWRAP:'TCP', TCPCONNECTWRAP:'TCP', TLSWRAP:'TLS',
  UDPWRAP:'UDP', UDPSENDWRAP:'UDP', JSUDPWRAP:'UDP', QUIC_UDP:'UDP',
  DNSCHANNEL:'DNS', GETADDRINFOREQWRAP:'DNS', GETNAMEINFOREQWRAP:'DNS', QUERYWRAP:'DNS',
});
// Provider names are version-dependent. Missing providers never become observed zeroes.
const providers = Object.fromEntries(Object.keys(groups).map(name =>
  [name,Object.hasOwn(asyncWrapProviders,name) && Number.isInteger(asyncWrapProviders[name])]));
const root = process.env.GALATEA_TEST_ROOT;
const output = process.env.GALATEA_TIER1_CLI_OBSERVATION_DIR;
if (!root || !output || !isAbsolute(root) || !isAbsolute(output)) throw new Error('CLI_OBSERVER_PATH');
const testRoot = realpathSync(root), directory = realpathSync(output), part = relative(testRoot,directory);
if (!part || part === '..' || part.startsWith('..'+sep) || isAbsolute(part)
  || !lstatSync(directory).isDirectory() || lstatSync(output).isSymbolicLink()) throw new Error('CLI_OBSERVER_PATH');
const cli = fileURLToPath(new URL('../../scripts/tier1-text-driver.ts',import.meta.url));
const atCli = process.argv[1] !== undefined && resolve(process.argv[1]) === cli;
const role = atCli && process.argv.length === 3 && process.argv[2] === '--tier1-owned-child'
  && typeof process.send === 'function' ? 'owned-child'
  : atCli && process.argv.length === 12 && process.argv[2] === '--request'
    && typeof process.send !== 'function' ? 'parent' : 'UNKNOWN';
const metadata = {
  pid:process.pid, ppid:process.ppid, role, nodeVersion:process.versions.node,
  paths:{ temp:process.env.TEMP ?? null, tmp:process.env.TMP ?? null,
    testRoot:process.env.GALATEA_TEST_ROOT ?? null, observationDirectory:directory },
  providers,
};
const counts = { PROCESSWRAP:0, TCP:0, TLS:0, UDP:0, DNS:0 };
const hook = createHook({ init(_id,type) {
  const group = Object.hasOwn(groups,type) ? groups[type] : undefined;
  if (group !== undefined) counts[group]++;
} });
// ESM --import finishes before the CLI module loads, including in its native fork.
hook.enable();
writeFileSync(join(directory,process.pid+'.started.json'),JSON.stringify({ ...metadata,status:'STARTED' })+'\n',
  { flag:'wx',mode:0o600 });
process.once('exit',exitCode => {
  hook.disable();
  const complete = process.versions.node === '24.16.0' && role !== 'UNKNOWN'
    && Object.values(providers).every(value => value === true);
  writeFileSync(join(directory,process.pid+'.exit.json'),JSON.stringify({ ...metadata,exitCode,counts,
    status:complete ? 'COMPLETE' : 'UNSUPPORTED_OBSERVATION',complete })+'\n',{ flag:'wx',mode:0o600 });
});
