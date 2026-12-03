import type { RawTextPort } from '../../src/raw-text-http.ts';
import { makePlan, PROTOCOL } from './cases.ts';
import { createReadoutExperiment } from './readout.ts';
import { SyntheticStateSource } from './source.ts';
import { summarizeArithmetic, summarizePairs } from './metrics.ts';

const mode = process.argv[2] ?? '--plan';
if (process.argv.length > 3 || !['--plan', '--fixture'].includes(mode)) throw new Error('ONLY_PLAN_OR_SYNTHETIC_FIXTURE');
if (mode === '--plan') {
  process.stdout.write(JSON.stringify({ status: 'PLAN_ONLY', protocol: PROTOCOL,
    plan: makePlan('synthetic-plan-only'), realModelCalls: 0 }, null, 2) + '\n');
} else {
  let fixtureCalls = 0;
  const raw: RawTextPort = { generate(input) {
    if (input.validateBeforeSend() !== true) return Promise.reject(new Error('SYNTHETIC_SEND_DENIED'));
    fixtureCalls++;
    return Promise.resolve('{"version":1,"choice":"SILENT"}');
  } };
  const experiment = createReadoutExperiment(raw, 'synthetic-fixture-only');
  const results = [];
  for (const item of experiment.plan) {
    const source = new SyntheticStateSource(item.probe, item.arm);
    try {
      const result = await experiment.attempt(item.index, source);
      results.push(result);
      if (result.actualPending || result.kind === 'UNKNOWN') break;
    } finally { source.close(); }
  }
  experiment.close();
  process.stdout.write(JSON.stringify({ status: 'SYNTHETIC_FIXTURE_NOT_MODEL_QUALITY', protocol: PROTOCOL,
    fixtureCalls, realModelCalls: 0, hostDispatches: 0, results,
    arithmetic: summarizeArithmetic(experiment.plan, results, []),
    pairs: summarizePairs(experiment.plan, results), final: experiment.snapshot() }, null, 2) + '\n');
}
