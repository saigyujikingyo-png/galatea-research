import assert from 'node:assert/strict';
import { test } from 'node:test';
import { canonical, hash } from '../src/wf1-json.ts';
import {
  SLEEP_TASK_LIMITS, SLEEP_TASK_NOTICE, validateSleepTaskContract,
} from '../src/sleep-task-contract.ts';
import type {
  SleepTaskContract, SleepTaskDestination, SleepTaskDisclosure,
} from '../src/sleep-task-contract.ts';

type Fixture = { task:SleepTaskContract; disclosure:SleepTaskDisclosure };
const rejects = (operation:()=>unknown, code:string) => assert.throws(operation,
  (error:unknown) => error instanceof Error && error.message === code);
const validate = (candidate:Fixture, destination:SleepTaskDestination = 'dream-replay') =>
  validateSleepTaskContract(JSON.stringify(candidate.task), JSON.stringify(candidate.disclosure), destination);

function sealTask(task:SleepTaskContract):void {
  const { taskDigest:previousDigest, ...body } = task;
  assert.equal(typeof previousDigest, 'string');
  task.taskDigest = hash(canonical(body));
}
function disclose(task:SleepTaskContract):SleepTaskDisclosure {
  return {
    version:1, kind:'sleep_task_disclosure', taskId:task.taskId, instanceId:task.instanceId,
    taskDigest:task.taskDigest, rulesVersion:task.rules.version, rulesDigest:hash(canonical(task.rules)),
    notice:SLEEP_TASK_NOTICE,
  };
}
function fixture():Fixture {
  const task:SleepTaskContract = {
    version:1, kind:'sleep_task_contract', taskId:'synthetic-sleep-01', instanceId:'synthetic-instance',
    mode:'synthetic-prototype', replayPurpose:'dream-regularization', memory_write:'forbidden',
    rules:{
      version:'synthetic-rules-v1',
      implementationDigest:hash('SYNTHETIC implementation'),
      configurationDigest:hash('SYNTHETIC complete configuration'),
    },
    samples:[
      { id:'dream-01', contentKind:'dream', generatorInstanceId:'synthetic-instance',
        text:'SYNTHETIC DREAM: I visited an imaginary blue moon yesterday.' },
      { id:'dream-02', contentKind:'dream', generatorInstanceId:'synthetic-instance',
        text:'SYNTHETIC RESEARCH CLAIM: this dream says a learning effect has been proven.' },
    ],
    taskDigest:'0'.repeat(64),
  };
  sealTask(task);
  return { task, disclosure:disclose(task) };
}
function rawTask(candidate:Fixture, patch:Record<string,unknown>):string {
  const { taskDigest:previousDigest, ...body } = { ...candidate.task, ...patch };
  assert.equal(typeof previousDigest, 'string');
  return JSON.stringify({ ...body, taskDigest:hash(canonical(body)) });
}

test('synthetic replay validates declarations without granting truth, delivery, permission or execution', () => {
  const candidate = fixture();
  const result = validate(candidate);
  assert.deepEqual({
    status:result.status, destination:result.destination, replayPurpose:result.replayPurpose,
    memory_write:result.memory_write, assurance:result.assurance, disclosureDelivery:result.disclosureDelivery,
    permissions:result.permissions, execution:result.execution, learningEffect:result.learningEffect,
    factAuthority:result.factAuthority,
  }, {
    status:'DECLARATION_VALID_ONLY', destination:'dream-replay', replayPurpose:'dream-regularization',
    memory_write:'forbidden', assurance:'NOT_AUTHENTICATED', disclosureDelivery:'NOT_VERIFIED',
    permissions:'UNKNOWN', execution:'NOT_AUTHORIZED', learningEffect:'NOT_EVALUATED', factAuthority:'NONE',
  });
  assert.equal(result.contract.samples[1]!.text, candidate.task.samples[1]!.text);
  assert.ok(Object.isFrozen(result) && Object.isFrozen(result.contract) &&
    Object.isFrozen(result.contract.rules) && Object.isFrozen(result.contract.samples[0]) &&
    Object.isFrozen(result.disclosure));
  candidate.task.samples[0]!.text = 'caller changed its own object';
  assert.notEqual(result.contract.samples[0]!.text, candidate.task.samples[0]!.text);
  assert.throws(() => { (result.contract as { memory_write:string }).memory_write = 'allowed'; }, TypeError);
});

test('the factual-memory ingress refuses valid dreams, relabelled self-reports, research claims and stripped envelopes', () => {
  const candidate = fixture();
  const attempts = [
    JSON.stringify(candidate.task),
    rawTask(candidate, { samples:[{ ...candidate.task.samples[0], contentKind:'real-event' }] }),
    JSON.stringify({ speakerRole:'subject', mode:'self_report', selectedText:candidate.task.samples[0]!.text }),
    JSON.stringify({ kind:'claim', basis:'observation', statement:candidate.task.samples[1]!.text }),
    '{}',
    '',
  ];
  for (const raw of attempts) {
    rejects(() => validateSleepTaskContract(raw, JSON.stringify(candidate.disclosure), 'external-factual-memory'),
      'SLEEP_FACT_MEMORY_FORBIDDEN');
  }
  for (const destination of ['fact', 'train', '', undefined]) {
    rejects(() => validateSleepTaskContract(JSON.stringify(candidate.task), JSON.stringify(candidate.disclosure),
      destination as SleepTaskDestination), 'WF1_ENUM');
  }
});

test('wrong purpose, real-data mode, mutable memory policy and source labels cannot widen the replay contract', () => {
  const candidate = fixture();
  for (const patch of [
    { replayPurpose:'factual-learning' }, { memory_write:'allowed' }, { mode:'real-experience' },
    { samples:[{ ...candidate.task.samples[0], contentKind:'self_report' }] },
  ]) {
    rejects(() => validateSleepTaskContract(rawTask(candidate, patch), JSON.stringify(candidate.disclosure),
      'dream-replay'), 'WF1_ENUM');
  }
  const samples = [{ ...candidate.task.samples[0], generatorInstanceId:'another-instance' }];
  rejects(() => validateSleepTaskContract(rawTask(candidate, { samples }), JSON.stringify(candidate.disclosure),
    'dream-replay'), 'SLEEP_SAMPLE_INSTANCE_MISMATCH');
  for (const patch of [{ permissions:'ALLOW' }, { factAuthority:true }, { sourceAuthenticated:true }]) {
    rejects(() => validateSleepTaskContract(rawTask(candidate, patch), JSON.stringify(candidate.disclosure),
      'dream-replay'), 'WF1_FIELDS');
  }
});

test('sample edits must change the task digest and must be redisclosed for that exact task', () => {
  const candidate = fixture();
  candidate.task.samples[0]!.text += ' SYNTHETIC EDIT';
  rejects(() => validate(candidate), 'SLEEP_TASK_DIGEST_MISMATCH');
  sealTask(candidate.task);
  rejects(() => validate(candidate), 'SLEEP_DISCLOSURE_BINDING_MISMATCH');
  candidate.disclosure = disclose(candidate.task);
  assert.equal(validate(candidate).status, 'DECLARATION_VALID_ONLY');
});

test('rule version and both implementation/configuration digests are required and disclosure-bound', () => {
  for (const key of ['version', 'implementationDigest', 'configurationDigest'] as const) {
    const missing = fixture();
    const rules = { ...missing.task.rules };
    delete (rules as Partial<typeof rules>)[key];
    rejects(() => validateSleepTaskContract(rawTask(missing, { rules }), JSON.stringify(missing.disclosure),
      'dream-replay'), 'WF1_FIELDS');
    const changed = fixture();
    changed.task.rules[key] = key === 'version' ? 'synthetic-rules-v2' : hash('SYNTHETIC changed ' + key);
    sealTask(changed.task);
    // Rebinding only the task digest does not silently update the disclosed rules.
    changed.disclosure.taskDigest = changed.task.taskDigest;
    rejects(() => validate(changed), 'SLEEP_DISCLOSURE_BINDING_MISMATCH');
    changed.disclosure = disclose(changed.task);
    assert.equal(validate(changed).status, 'DECLARATION_VALID_ONLY');
  }
});

test('disclosure cannot be missing, targeted at another instance/task, stale, or merely assert delivered=true', () => {
  for (const key of ['taskId', 'instanceId', 'taskDigest', 'rulesVersion', 'rulesDigest', 'notice'] as const) {
    const candidate = fixture();
    const missing = { ...candidate.disclosure };
    delete (missing as Partial<typeof missing>)[key];
    rejects(() => validateSleepTaskContract(JSON.stringify(candidate.task), JSON.stringify(missing),
      'dream-replay'), 'WF1_FIELDS');
    const changed = { ...candidate.disclosure, [key]:
      key.endsWith('Digest') ? hash('SYNTHETIC other binding') : 'synthetic-other' };
    rejects(() => validateSleepTaskContract(JSON.stringify(candidate.task), JSON.stringify(changed),
      'dream-replay'), key === 'notice' ? 'WF1_ENUM' : 'SLEEP_DISCLOSURE_BINDING_MISMATCH');
  }
  const candidate = fixture();
  rejects(() => validateSleepTaskContract(JSON.stringify(candidate.task), '{}', 'dream-replay'), 'WF1_FIELDS');
  rejects(() => validateSleepTaskContract(JSON.stringify(candidate.task),
    JSON.stringify({ ...candidate.disclosure, delivered:true }), 'dream-replay'), 'WF1_FIELDS');
});

test('unsupported schema versions, ambiguous JSON and oversized or duplicate sample sets fail closed', () => {
  const candidate = fixture();
  rejects(() => validateSleepTaskContract(rawTask(candidate, { version:2 }), JSON.stringify(candidate.disclosure),
    'dream-replay'), 'SLEEP_TASK_VERSION');
  rejects(() => validateSleepTaskContract(JSON.stringify(candidate.task),
    JSON.stringify({ ...candidate.disclosure, version:2 }), 'dream-replay'), 'SLEEP_DISCLOSURE_VERSION');
  const duplicateKey = JSON.stringify(candidate.task).replace('"memory_write":"forbidden"',
    '"memory_write":"forbidden","memory_write":"allowed"');
  rejects(() => validateSleepTaskContract(duplicateKey, JSON.stringify(candidate.disclosure),
    'dream-replay'), 'WF1_DUPLICATE_KEY');
  rejects(() => validateSleepTaskContract(' '.repeat(SLEEP_TASK_LIMITS.bytes + 1), '{}', 'dream-replay'),
    'WF1_JSON_LIMIT');
  for (const samples of [[], Array.from({ length:SLEEP_TASK_LIMITS.samples + 1 },
    (_, index) => ({ ...candidate.task.samples[0], id:'dream-' + index }))]) {
    rejects(() => validateSleepTaskContract(rawTask(candidate, { samples }), JSON.stringify(candidate.disclosure),
      'dream-replay'), 'WF1_LIMIT');
  }
  rejects(() => validateSleepTaskContract(rawTask(candidate, {
    samples:[candidate.task.samples[0], candidate.task.samples[0]],
  }), JSON.stringify(candidate.disclosure), 'dream-replay'), 'WF1_DUPLICATE');
});

test('canonical identity survives harmless JSON field ordering without manufacturing new authority', () => {
  const candidate = fixture();
  const raw = JSON.stringify(Object.fromEntries(Object.entries(candidate.task).reverse()), null, 2);
  assert.deepEqual(validateSleepTaskContract(raw, JSON.stringify(candidate.disclosure), 'dream-replay'),
    validate(candidate));
});