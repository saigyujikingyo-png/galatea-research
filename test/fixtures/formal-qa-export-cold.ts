import { readFileSync } from 'node:fs';
import { openFormalQaMetadataArchive,openFormalQaBodyArchive,formalMetadataCapability } from '../../src/formal-qa-archive.ts';
import { createFormalMessagesSourcePort } from '../../src/corpus-messages-host-adapter.ts';
import { verifyMessagesExport } from '../../src/corpus-messages-export.ts';
import { createArtifactBroker } from '../../src/wf1-storage.ts';
const input=JSON.parse(readFileSync(process.argv[2]!,'utf8'));
globalThis.fetch=()=>{throw new Error('Synthetic cold verification cannot send');};
const metadata=openFormalQaMetadataArchive({...input,metadata:{...input.metadata,key:Buffer.alloc(32,61)},admission:()=>input.metadataAdmission,now:()=>input.now});
const body=openFormalQaBodyArchive({metadata,body:{...input.body,key:Buffer.alloc(32,62)},admission:()=>input.bodyAdmission,now:()=>input.now});
const source=createFormalMessagesSourcePort({metadata,body});
try{const receipt=verifyMessagesExport({source,output:createArtifactBroker(input.outputRoot,'synthetic-formal-messages',Buffer.alloc(32,63)).train,profile:input.profile,pythonPath:input.python,receipt:input.exportReceipt});if(formalMetadataCapability(metadata).read().index.rows.length!==4)throw new Error('Missing scope');process.stdout.write(JSON.stringify({rows:receipt.train.rows+receipt.dev.rows,liveSenderRestored:false,trainingReady:receipt.trainingReady}));}finally{source.close();body.close();metadata.close();}
