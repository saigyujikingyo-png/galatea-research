import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { posix } from 'node:path';
import ts from 'typescript';
import { FORMAL_QA_EXPORT_BUILD_FILES,formalQaExportBuildDigest } from '../src/formal-qa-export-build.ts';
test('formal archive/export pin covers every local import and all executed tokenizer workers',()=>{
 const files=new Set<string>(),pending=['src/formal-teaching-runner.ts','src/teaching-cycle-runner.ts','src/formal-qa-archive.ts','src/formal-qa-index.ts','src/corpus-messages-host-adapter.ts','src/corpus-messages-export.ts','src/formal-qa-export-build.ts'];
 while(pending.length){const file=pending.pop()!;if(files.has(file))continue;files.add(file);const ast=ts.createSourceFile(file,fs.readFileSync(new URL('../'+file,import.meta.url),'utf8'),ts.ScriptTarget.Latest,true);const visit=(n:ts.Node)=>{if((ts.isImportDeclaration(n)||ts.isExportDeclaration(n))&&n.moduleSpecifier&&ts.isStringLiteral(n.moduleSpecifier)&&n.moduleSpecifier.text.startsWith('.'))pending.push(posix.normalize(posix.join(posix.dirname(file),n.moduleSpecifier.text)));ts.forEachChild(n,visit);};visit(ast);}
 // The producer's existing explicit closure additionally covers its runner.
 for(const file of ['src/formal-teaching-runner.ts','src/teaching-cycle-runner.ts','workers/corpus/tokenizer.py','workers/corpus/tokenizer-batch.py','workers/corpus/messages-tokenizer.py'])files.add(file);
 assert.deepEqual([...FORMAL_QA_EXPORT_BUILD_FILES],[...files].sort());
});
test('formal archive/export digest changes when the actual messages worker changes',()=>{
 const read=fs.readFileSync,before=formalQaExportBuildDigest();fs.readFileSync=((path:any,...args:any[])=>{const bytes=(read as any)(path,...args);return String(path).endsWith('workers/corpus/messages-tokenizer.py')?Buffer.concat([bytes,Buffer.from('\n# SYNTHETIC change')]):bytes;}) as any;syncBuiltinESMExports();try{assert.notEqual(formalQaExportBuildDigest(),before);}finally{fs.readFileSync=read;syncBuiltinESMExports();}
});
