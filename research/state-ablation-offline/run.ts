import { spawnSync } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { compareArms, runArm } from './compare.ts';
import { PROTOCOL } from './fixtures.ts';
import type { Arm } from './fixtures.ts';

const arguments_ = process.argv.slice(2);
if (arguments_.length === 2 && arguments_[0] === '--worker' && PROTOCOL.arms.includes(arguments_[1] as Arm)) {
  if (process.env.NODE_OPTIONS !== '' || JSON.stringify(process.execArgv) !== JSON.stringify([`--max-old-space-size=${PROTOCOL.workerOldSpaceMiB}`]))
    throw new Error('WORKER_BUDGET_NOT_ESTABLISHED');
  const start = performance.now(), cpu = process.cpuUsage();
  const result = runArm(arguments_[1] as Arm);
  console.log(JSON.stringify({ result, measurement: { elapsedMs: performance.now() - start,
    cpuMicroseconds: process.cpuUsage(cpu), rssAtEndBytes: process.memoryUsage().rss,
    execArgv: process.execArgv, inheritedNodeOptionsCleared: true,
    meaning: 'single synthetic process observation, not energy or comparative performance acceptance' } }));
} else if (arguments_.length === 0) {
  const workers = PROTOCOL.arms.map(arm => {
    const child = spawnSync(process.execPath, [`--max-old-space-size=${PROTOCOL.workerOldSpaceMiB}`, fileURLToPath(import.meta.url), '--worker', arm], {
      timeout: PROTOCOL.workerTimeoutMs, maxBuffer: PROTOCOL.workerOutputBytes, encoding: 'utf8', windowsHide: true,
      env: { ...process.env, NODE_OPTIONS: '' },
    });
    if (child.error || child.status !== 0 || child.signal !== null) {
      throw new Error(JSON.stringify({ status: 'WORKER_FAILED_NO_RETRY', arm, exit: child.status, signal: child.signal,
        code: (child.error as NodeJS.ErrnoException | undefined)?.code ?? null }));
    }
    return JSON.parse(child.stdout) as { result: ReturnType<typeof runArm>; measurement: unknown };
  });
  console.log(JSON.stringify({ ...compareArms(workers.map(worker => worker.result)),
    processLimits: { oldSpaceMiBPerArm: PROTOCOL.workerOldSpaceMiB, configuredTimeoutMsPerArm: PROTOCOL.workerTimeoutMs,
      outputBytesPerArm: PROTOCOL.workerOutputBytes, note: 'old-space limit is not a total RSS cap or sandbox' },
    measurements: workers.map((worker, index) => ({ arm: PROTOCOL.arms[index], ...worker.measurement as object })),
  }, null, 2));
} else {
  throw new Error('USAGE: node research/state-ablation-offline/run.ts');
}
