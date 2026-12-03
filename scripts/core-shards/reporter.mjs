/** Node 24 file summaries identify an entry even when a helper declares its tests elsewhere. */
import { observedEnvironment } from './environment.mjs';
import { checkout } from './git.mjs';
export default async function* report(stream) {
  yield JSON.stringify({ type: 'producer', binding: JSON.parse(process.env.CORE_SHARD_BINDING),
    environment: observedEnvironment(), checkout: checkout(process.cwd()), cwd: process.cwd(), node: process.version, platform: process.platform, arch: process.arch }) + '\n';
  for await (const { type, data } of stream) {
    const error = data.details?.error;
    yield JSON.stringify({ type, data: error ? { ...data, details: { ...data.details, error: {
      message: error.message, code: error.code, failureType: error.failureType, stack: error.stack,
    } } } : data }) + '\n';
  }
}
