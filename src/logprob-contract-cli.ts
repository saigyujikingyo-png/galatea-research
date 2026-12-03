import { open } from 'node:fs/promises';
import { compareLogprobReceipts, LOGPROB_CONTRACT, parseLogprobReceipt } from './logprob-contract.ts';

async function readReceipt(path: string): Promise<unknown> {
  const handle = await open(path, 'r');
  try {
    const buffer = Buffer.alloc(LOGPROB_CONTRACT.maxReceiptBytes + 1);
    let offset = 0;
    while (offset < buffer.length) {
      const result = await handle.read(buffer, offset, buffer.length - offset, null);
      if (result.bytesRead === 0) break;
      offset += result.bytesRead;
    }
    if (offset > LOGPROB_CONTRACT.maxReceiptBytes) throw new Error('RECEIPT_BYTE_LIMIT');
    const decoder = new TextDecoder('utf-8', { fatal:true });
    return parseLogprobReceipt(decoder.decode(buffer.subarray(0, offset)));
  } finally {
    await handle.close();
  }
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const numeric = /^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?$/iu;
  if (args.length !== 4 || !numeric.test(args[2]!) || !numeric.test(args[3]!)) {
    console.error('Usage: node src/logprob-contract-cli.ts LEFT.json RIGHT.json ABSOLUTE RELATIVE');
    process.exitCode = 2;
    return;
  }
  try {
    const left = await readReceipt(args[0]!), right = await readReceipt(args[1]!);
    const report = compareLogprobReceipts(left, right, { absolute:Number(args[2]), relative:Number(args[3]) });
    console.log(JSON.stringify(report, null, 2));
    process.exitCode = report.numericalResult === 'WITHIN_TOLERANCE' ? 0 : report.numericalResult === 'OUTSIDE_TOLERANCE' ? 1 : 2;
  } catch {
    console.error('RECEIPT_READ_OR_JSON_INVALID');
    process.exitCode = 2;
  }
}

await main();
