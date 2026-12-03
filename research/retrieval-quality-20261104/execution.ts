import { tmpdir } from 'node:os';
import { isAbsolute,resolve } from 'node:path';
import { check } from './types.ts';

/** Frozen experiment output identity; no directory creation or environment mutation. */
export function executionRoot(config:{executionRoot:string},environment:NodeJS.ProcessEnv=process.env,observedTemp=tmpdir()):string{
  check(typeof config.executionRoot==='string'&&isAbsolute(config.executionRoot),'EXECUTION_ROOT_ABSOLUTE');
  const expected=resolve(config.executionRoot),same=(value:unknown)=>typeof value==='string'&&
    isAbsolute(value)&&resolve(value).toLowerCase()===expected.toLowerCase();
  check(same(environment.GALATEA_SYNTHETIC_TEST_ROOT),'EXECUTION_ROOT_MISMATCH');
  check(same(environment.TEMP)&&same(environment.TMP)&&same(observedTemp),'EXECUTION_TEMP_MISMATCH');
  return expected;
}