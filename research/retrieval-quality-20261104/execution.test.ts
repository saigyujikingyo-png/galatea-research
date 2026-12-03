import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { executionRoot } from './execution.ts';

test('frozen output identity requires matching process roots without creating or moving files',()=>{
  const expected=resolve(tmpdir()),other=resolve(expected,'different');
  const environment={TEMP:expected,TMP:expected,GALATEA_SYNTHETIC_TEST_ROOT:expected};
  assert.equal(executionRoot({executionRoot:expected},environment,expected),expected);
  assert.throws(()=>executionRoot({executionRoot:expected},{...environment,TMP:other},expected),/EXECUTION_TEMP_MISMATCH/);
  assert.throws(()=>executionRoot({executionRoot:expected},{...environment,GALATEA_SYNTHETIC_TEST_ROOT:other},expected),/EXECUTION_ROOT_MISMATCH/);
  assert.throws(()=>executionRoot({executionRoot:expected},environment,other),/EXECUTION_TEMP_MISMATCH/);
  assert.throws(()=>executionRoot({executionRoot:'relative'},environment,expected),/EXECUTION_ROOT_ABSOLUTE/);
});