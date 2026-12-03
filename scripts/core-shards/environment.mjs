/** Only these bounded, nonsensitive switches can affect the recorded test contract. */
const switches = { CI: ['true', 'false', '1', '0'], IF9_REPACK_EXPECTATION: ['metadata-policy', 'required-supported'] };
const fixed = { LC_ALL: 'C', TZ: 'UTC', NO_COLOR: '1' };

function readSwitches() {
  return Object.fromEntries(Object.entries(switches).map(([key, allowed]) => {
    const value = process.env[key] ?? null; // Absence and an explicit false-like value are distinct.
    if (value !== null && !allowed.includes(value)) throw new Error('unsupported test environment value for ' + key);
    return [key, value];
  }));
}
export const frozenEnvironment = () => ({ ...readSwitches(), ...fixed });
// The reporter reads its own actual environment, independently of CORE_SHARD_BINDING.
export function observedEnvironment() {
  for (const [key, value] of Object.entries(fixed)) {
    if (process.env[key] !== value) throw new Error('unexpected producer environment for ' + key);
  }
  return frozenEnvironment();
}
// OS process plumbing is not archived and is not evidence of equivalence with a CI job.
export function systemPaths() {
  const env = {};
  for (const key of ['PATH', 'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'PATHEXT', 'SYSTEMDRIVE', 'HOME', 'USERPROFILE']) {
    if (process.env[key] !== undefined) env[key] = process.env[key];
  }
  return env;
}
export function producerEnvironment(contract, tmp, binding) {
  const env = systemPaths();
  for (const [key, value] of Object.entries(contract)) if (value !== null) env[key] = value;
  return { ...env, TEMP: tmp, TMP: tmp, TMPDIR: tmp, CORE_SHARD_BINDING: JSON.stringify(binding) };
}
