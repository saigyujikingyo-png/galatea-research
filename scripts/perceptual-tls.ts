/** Operator entry: node scripts/perceptual-tls.ts --config <trusted-local-module>.
 * Export createTlsConfig(): PerceptualTlsConfig (or Promise thereof). Only the
 * operator selects this module and its PEM material/factory, never the TLS peer.
 * All wire frames use the socket; stdout is unused and diagnostics are fixed. */
import { realpathSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { startPerceptualTls } from '../src/perceptual-tls.ts';
import type { PerceptualTlsConfig } from '../src/perceptual-tls.ts';

function diagnostic(value: object): void {
  try { process.stderr.write(JSON.stringify(value) + '\n'); } catch { process.exitCode = 1; }
}
function error(code: string): void { process.exitCode = 1; diagnostic({ type: 'error', code }); }
process.stderr.on('error', () => { process.exitCode = 1; });
const args = process.argv.slice(2);
if (args.length !== 2 || args[0] !== '--config' || args[1]!.trim() === '') error('USAGE_CONFIG_REQUIRED');
else {
  const controller = new AbortController(), stop = () => controller.abort();
  process.once('SIGINT', stop); process.once('SIGTERM', stop);
  try {
    const path = realpathSync(resolve(args[1]!));
    if (!statSync(path).isFile()) throw new Error();
    const config: unknown = await import(pathToFileURL(path).href);
    const factory = (config as { createTlsConfig?: unknown }).createTlsConfig;
    if (typeof factory !== 'function') throw new Error();
    const local = await (factory as () => PerceptualTlsConfig | Promise<PerceptualTlsConfig>)();
    const server = await startPerceptualTls({ ...local, signal: controller.signal });
    diagnostic({ type: 'listening', address: server.address });
    const report = await server.closed;
    diagnostic({ type: 'closed', reason: report.reason, code: report.code });
    if (report.reason === 'ERROR') process.exitCode = 1;
  } catch { error('TLS_START_FAILED'); }
  finally { process.removeListener('SIGINT', stop); process.removeListener('SIGTERM', stop); }
}
