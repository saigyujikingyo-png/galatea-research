import { MemoryStore } from '../../src/store.ts';
import { prepareInboxQuoteReplacement } from '../../src/text-instance-inbox-quote-replacement.ts';
import type { InboxQuoteReplacementConfig } from '../../src/text-instance-inbox-quote-replacement.ts';
import type { InboxQuoteSelection, InboxQuoteWithdrawal } from '../../src/text-instance-inbox-quote.ts';
import { createTextInstanceOperator } from '../../src/text-instance-operator.ts';
import { launchConfig, operatorConfig } from './text-instance-inbox-wiring.ts';
import { admission } from './text-instance-launcher-child.ts';
import type { encodeKeys } from './text-instance-launcher-child.ts';

// One isolated fixture process. These keys are generated for its temporary store by the parent test.
process.once('message', async (input: { root: string; keys: ReturnType<typeof encodeKeys>; port: number; scopeId: string;
  endpoint: string; old: InboxQuoteWithdrawal; candidate: InboxQuoteSelection }) => {
  const keys = { version: 2 as const, keyEpoch: input.keys.keyEpoch, storageDEK: new Uint8Array(Buffer.from(input.keys.storageDEK, 'base64')),
    ingressKey: new Uint8Array(Buffer.from(input.keys.ingressKey, 'base64')) };
  const config = launchConfig(input.root, keys, input.port, admission(), input.scopeId) as InboxQuoteReplacementConfig;
  const operator = createTextInstanceOperator(operatorConfig(input.endpoint), { fetch: () => { throw new Error('UNEXPECTED_MODEL_CALL'); } });
  const op = await prepareInboxQuoteReplacement(operator, { ...config, quotation: { ...config.quotation, speakerId: config.contact.sender.id } }, input.old, input.candidate);
  const revoke = MemoryStore.prototype.revoke;
  MemoryStore.prototype.revoke = function(...args) { revoke.apply(this, args); process.exit(73); };
  op.withdrawOld(); process.exit(74);
});
