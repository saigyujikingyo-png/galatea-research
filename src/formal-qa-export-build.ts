import { readFileSync } from 'node:fs';
import { hash } from './wf1-json.ts';
import { TEACHING_CYCLE_BUILD_FILES } from './teaching-cycle-build.ts';
/** Reader/export code is pinned independently of each historical producer. */
export const FORMAL_QA_EXPORT_BUILD_FILES=Object.freeze([...new Set([...TEACHING_CYCLE_BUILD_FILES,'src/formal-qa-export-build.ts','src/formal-qa-archive.ts','src/formal-qa-archive-set.ts','src/formal-qa-index.ts','src/corpus-messages-host-adapter.ts','src/corpus-messages-export.ts','src/corpus-messages-tokenizer.ts','workers/corpus/messages-tokenizer.py'])].sort());
export function formalQaExportBuildDigest(){return hash(Buffer.concat(FORMAL_QA_EXPORT_BUILD_FILES.flatMap(name=>[Buffer.from(name+'\0'),readFileSync(new URL('../'+name,import.meta.url))])));}
