// Synthetic process-death proof; this fixture never creates a native transport.
import fs from 'node:fs';
import { runFormalHostOnce } from '../../runtime/formal-teaching/bindings.mjs';
import { exactOwner } from '../../runtime/formal-teaching/process.mjs';
import { syntheticFormalTransport } from '../formal-teaching-fixture.ts';
globalThis.fetch=()=>{throw new Error('SYNTHETIC network forbidden');};
const config=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
if(config.environment!=='SYNTHETIC_FIXTURE')throw new Error('fixture only');
const keys=Object.fromEntries(['cycle','production','qa','metadata','body','output'].map((n,i)=>[n,Buffer.alloc(32,81+i)])),mock=syntheticFormalTransport(()=>process.exit(23));
await runFormalHostOnce(config,{keys,credentials:null,owner:{epoch:'synthetic-crash',process:exactOwner(process.pid),workers:[]}},{transport:mock.transport});
throw new Error('crash boundary did not execute');
