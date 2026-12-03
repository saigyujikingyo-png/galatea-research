import type { Frozen } from './curation-types.ts';
import { frozenCopy } from './curation-types.ts';
import { canonical, digest, hash, id, list, oneOf, parseJson, shape, text, unique } from './wf1-json.ts';
import { fail } from './validation.ts';

export const SLEEP_TASK_LIMITS = Object.freeze({
  bytes:131_072, depth:8, nodes:2_048, stringBytes:4_096, samples:16, sampleBytes:4_096,
});

/** Display content for the prototype disclosure, not evidence of actual delivery. */
export const SLEEP_TASK_NOTICE =
  'Synthetic dream replay is for regularization only. Its content is not evidence of real events ' +
  'and must not enter factual memory. This contract does not authorize training or activation.';

/** Digests declare the implementation and all effective configuration, not verified artifact bytes. */
export type SleepTaskRules = {
  version:string;
  implementationDigest:string;
  configurationDigest:string;
};

export type SleepTaskContract = {
  version:1;
  kind:'sleep_task_contract';
  taskId:string;
  instanceId:string;
  mode:'synthetic-prototype';
  replayPurpose:'dream-regularization';
  memory_write:'forbidden';
  rules:SleepTaskRules;
  samples:Array<{
    id:string;
    contentKind:'dream';
    generatorInstanceId:string;
    text:string;
  }>;
  /** SHA-256 of canonical JSON of every other field, including complete sample text. */
  taskDigest:string;
};

export type SleepTaskDisclosure = {
  version:1;
  kind:'sleep_task_disclosure';
  taskId:string;
  instanceId:string;
  taskDigest:string;
  rulesVersion:string;
  /** SHA-256 of canonical JSON of the task's complete rules object. */
  rulesDigest:string;
  notice:typeof SLEEP_TASK_NOTICE;
};

export type SleepTaskDestination = 'dream-replay'|'external-factual-memory';

export type SleepTaskValidation = Frozen<{
  version:1;
  status:'DECLARATION_VALID_ONLY';
  destination:'dream-replay';
  replayPurpose:'dream-regularization';
  memory_write:'forbidden';
  assurance:'NOT_AUTHENTICATED';
  disclosureDelivery:'NOT_VERIFIED';
  permissions:'UNKNOWN';
  execution:'NOT_AUTHORIZED';
  learningEffect:'NOT_EVALUATED';
  factAuthority:'NONE';
  contract:SleepTaskContract;
  disclosure:SleepTaskDisclosure;
}>;

function checkedTask(raw:string):SleepTaskContract {
  const value = shape(parseJson(raw, SLEEP_TASK_LIMITS), [
    'version', 'kind', 'taskId', 'instanceId', 'mode', 'replayPurpose', 'memory_write',
    'rules', 'samples', 'taskDigest',
  ]);
  if (value.version !== 1 || value.kind !== 'sleep_task_contract') fail('SLEEP_TASK_VERSION');
  const rules = shape(value.rules, ['version', 'implementationDigest', 'configurationDigest']);
  const instanceId = id(value.instanceId);
  const task:SleepTaskContract = {
    version:1,
    kind:'sleep_task_contract',
    taskId:id(value.taskId),
    instanceId,
    mode:oneOf(value.mode, ['synthetic-prototype']),
    replayPurpose:oneOf(value.replayPurpose, ['dream-regularization']),
    memory_write:oneOf(value.memory_write, ['forbidden']),
    rules:{
      version:id(rules.version),
      implementationDigest:digest(rules.implementationDigest),
      configurationDigest:digest(rules.configurationDigest),
    },
    samples:list(value.samples, SLEEP_TASK_LIMITS.samples, 1).map(rawSample => {
      const sample = shape(rawSample, ['id', 'contentKind', 'generatorInstanceId', 'text']);
      const generatorInstanceId = id(sample.generatorInstanceId);
      if (generatorInstanceId !== instanceId) fail('SLEEP_SAMPLE_INSTANCE_MISMATCH');
      return {
        id:id(sample.id),
        contentKind:oneOf(sample.contentKind, ['dream']),
        generatorInstanceId,
        text:text(sample.text, SLEEP_TASK_LIMITS.sampleBytes),
      };
    }),
    taskDigest:digest(value.taskDigest),
  };
  unique(task.samples.map(sample => sample.id));
  const { taskDigest, ...body } = task;
  if (hash(canonical(body)) !== taskDigest) fail('SLEEP_TASK_DIGEST_MISMATCH');
  return task;
}

function checkedDisclosure(raw:string, task:SleepTaskContract):SleepTaskDisclosure {
  const value = shape(parseJson(raw, SLEEP_TASK_LIMITS), [
    'version', 'kind', 'taskId', 'instanceId', 'taskDigest', 'rulesVersion', 'rulesDigest', 'notice',
  ]);
  if (value.version !== 1 || value.kind !== 'sleep_task_disclosure') fail('SLEEP_DISCLOSURE_VERSION');
  const disclosure:SleepTaskDisclosure = {
    version:1,
    kind:'sleep_task_disclosure',
    taskId:id(value.taskId),
    instanceId:id(value.instanceId),
    taskDigest:digest(value.taskDigest),
    rulesVersion:id(value.rulesVersion),
    rulesDigest:digest(value.rulesDigest),
    notice:oneOf(value.notice, [SLEEP_TASK_NOTICE]),
  };
  if (disclosure.taskId !== task.taskId || disclosure.instanceId !== task.instanceId ||
      disclosure.taskDigest !== task.taskDigest || disclosure.rulesVersion !== task.rules.version ||
      disclosure.rulesDigest !== hash(canonical(task.rules))) fail('SLEEP_DISCLOSURE_BINDING_MISMATCH');
  return disclosure;
}

/**
 * Pure declaration validation for the synthetic sleep-task ingress only.
 * The destination is a separate host argument: input labels cannot permit factual-memory use.
 * Neither a valid result nor a copied result is a MemoryStore/trainer capability.
 */
export function validateSleepTaskContract(
  rawTask:string, rawDisclosure:string, destination:SleepTaskDestination,
):SleepTaskValidation {
  const target = oneOf(destination, ['dream-replay', 'external-factual-memory']);
  // Deny the whole ingress before parsing: even stripped/relabelled or malformed dream input
  // cannot take this route. This does not intercept other, currently unwired MemoryStore APIs.
  if (target === 'external-factual-memory') fail('SLEEP_FACT_MEMORY_FORBIDDEN');
  const contract = checkedTask(rawTask);
  const disclosure = checkedDisclosure(rawDisclosure, contract);
  return frozenCopy({
    version:1,
    status:'DECLARATION_VALID_ONLY',
    destination:target,
    replayPurpose:'dream-regularization',
    memory_write:'forbidden',
    assurance:'NOT_AUTHENTICATED',
    disclosureDelivery:'NOT_VERIFIED',
    permissions:'UNKNOWN',
    execution:'NOT_AUTHORIZED',
    learningEffect:'NOT_EVALUATED',
    factAuthority:'NONE',
    contract,
    disclosure,
  } as const);
}