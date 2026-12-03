import test from 'node:test';
import assert from 'node:assert/strict';
import { formalPlanCapability } from '../src/formal-teaching-plan.ts';
test('formal production admission cannot be manufactured by JSON or callback',()=>{
 for(const value of [{},{check(){}},{version:'FormalTeachingPlan/0.1',qualification:'ROOT_APPROVED_FORMAL_PLAN'}])assert.throws(()=>formalPlanCapability(value),{code:'FTP_CAPABILITY'});
});
