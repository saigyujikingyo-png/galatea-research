import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createArtifactBroker } from '../../src/wf1-storage.ts';
import { FormalTeacherTransport,readFormalGenerationSource } from '../../src/formal-teacher-transport.ts';
import { inspectFormalCandidate } from '../../src/formal-candidate-intake.ts';

// Only invoked with newly created synthetic TEMP storage. No credential loader,
// provider replay or source-registration fallback exists in the cold reader.
const input=JSON.parse(readFileSync(process.argv[3]!,'utf8'));
const port=createArtifactBroker(process.argv[2]!,'synthetic.campaign',Buffer.alloc(32,19)).train;
let sends=0;const noNetwork:typeof fetch=async()=>{sends++;throw Error('cold inspection must not send');};
globalThis.fetch=noNetwork;
const provider=new FormalTeacherTransport({}, {fetch:noNetwork});
const view=inspectFormalCandidate(input.receipt,input.batch,port,()=>{});
assert.throws(()=>provider.openGenerationSource(input.result,()=>{}),/FCI_RESULT_IDENTITY/);
assert.throws(()=>readFormalGenerationSource(input.handle),/FCI_SOURCE_IDENTITY/);
assert.throws(()=>readFormalGenerationSource(view as any),/FCI_SOURCE_IDENTITY/);
console.log(JSON.stringify({authentication:view.authentication,status:view.receipt.status,transportLane:view.receipt.transportLane,trainingReady:view.receipt.trainingReady,forgedCapabilitiesRejected:3,sends}));
