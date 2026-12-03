/** Operator entry: node scripts/perceptual-stdio.ts --config <trusted-local-module>
 * The named createBindings({send}) export constructs the original perception owner
 * and original Host/launcher, binds perception.port there, and returns fresh select
 * plus close. Use only a trusted local module; it must keep diagnostics off stdout.
 * No default config, grant, model, storage location or environment secret is invented. */
import { realpathSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { runPerceptualStdio } from '../src/perceptual-stdio.ts';
import type { PerceptualBindingsFactory } from '../src/perceptual-stdio.ts';

function error(code: string): void {
  process.exitCode = 1;
  try { process.stdout.write(JSON.stringify({ type: 'error', code }) + '\n'); } catch { /* no arbitrary exception text */ }
}
// Keep a late queued stdout failure from becoming an unhandled, contentful stack trace.
process.stdout.on('error', () => { process.exitCode = 1; });
const args = process.argv.slice(2);
if (args.length !== 2 || args[0] !== '--config' || args[1]!.trim() === '') {
  error('USAGE_CONFIG_REQUIRED');
} else {
  const controller = new AbortController();
  const stop = () => controller.abort();
  process.once('SIGINT', stop); process.once('SIGTERM', stop);
  try {
    // This is a filesystem path supplied by the process operator, never a URL or an
    // input-record field. Importing the selected module is the only configuration seam.
    const path = realpathSync(resolve(args[1]!));
    if (!statSync(path).isFile()) throw new Error('CONFIG_FILE_REQUIRED');
    const config: unknown = await import(pathToFileURL(path).href);
    const factory = (config as { createBindings?: unknown }).createBindings;
    if (typeof factory !== 'function') throw new Error('CONFIG_FACTORY_REQUIRED');
    const report = await runPerceptualStdio({ input: process.stdin, output: process.stdout,
      createBindings: factory as PerceptualBindingsFactory, signal: controller.signal });
    if (report.reason === 'ERROR') process.exitCode = 1;
  } catch { error('CONFIG_LOAD_FAILED'); }
  finally {
    process.removeListener('SIGINT', stop); process.removeListener('SIGTERM', stop);
    // This entry owns stdin. Releasing it permits a terminal parse/transport error
    // to exit even if the peer keeps its pipe open; stdout still flushes naturally.
    process.stdin.destroy();
  }
}
