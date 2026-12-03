// One owned child for the explicitly configured same-N /tokenize endpoint. No retry or respawn.
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { parentPort, workerData } from 'node:worker_threads';
const { config, thinking, timeoutMs, maxMissAttempts } = workerData;
const state = new Int32Array(workerData.control);
let child = null, pending = null, ready = null, output = '', failed = false, closing = false;
let closeTimer = null;
function settle(error, value) {
  const p = pending; pending = null;
  if (p !== null) { clearTimeout(p.timer); error ? p.reject(error) : p.resolve(value); }
}
function stop() {
  if (closing) return;
  closing = true;
  settle(new Error('TOKENIZER_CLOSED'));
  if (child === null || child.exitCode !== null || child.signalCode !== null) { parentPort.close(); return; }
  child.stdin.end();
  closeTimer = setTimeout(() => { if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL'); }, 1000);
}
function refuse() { failed = true; settle(new Error('TOKENIZER_UNAVAILABLE')); stop(); }
function exchange(value) {
  return new Promise((resolve, reject) => {
    if (failed || closing || pending !== null || child === null) return reject(new Error('TOKENIZER_UNAVAILABLE'));
    pending = { resolve, reject, timer: setTimeout(refuse, timeoutMs) };
    child.stdin.write(JSON.stringify(value) + '\n', error => { if (error) refuse(); });
  });
}
function start() {
  if (ready !== null) return ready;
  const env = { HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1', TOKENIZERS_PARALLELISM: 'false', PYTHONDONTWRITEBYTECODE: '1' };
  for (const key of ['SystemRoot', 'WINDIR', 'PATH', 'TEMP', 'TMP', 'TMPDIR']) if (process.env[key] !== undefined) env[key] = process.env[key];
  child = spawn(config.pythonPath, ['-I', '-B', fileURLToPath(new URL('./image-token-counter.py', import.meta.url))], {
    env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'],
  });
  child.on('error', refuse);
  child.stdin.on('error', refuse);
  child.stderr.on('data', () => {}); // No Python traceback or local path enters application logs.
  child.stdout.setEncoding('utf8');
  child.stdout.on('data', chunk => {
    output += chunk;
    if (output.length > 4096) return refuse();
    let at;
    while ((at = output.indexOf('\n')) >= 0) {
      const line = output.slice(0, at); output = output.slice(at + 1);
      if (pending === null) return refuse();
      try { const value = JSON.parse(line); if (value.error) return refuse(); settle(null, value); }
      catch { return refuse(); }
    }
  });
  // close also covers spawn failure, where no exit event is emitted.
  child.on('close', () => {
    failed = true; settle(new Error('TOKENIZER_UNAVAILABLE'));
    if (closeTimer !== null) clearTimeout(closeTimer);
    parentPort.close();
  });
  ready = exchange({ config:config.tokenization, thinking, maxMissAttempts }).then(value => {
    if (value.ready !== true || Object.keys(value).length !== 1) throw new Error('TOKENIZER_UNAVAILABLE');
  });
  return ready;
}
parentPort.on('message', async message => {
  if (message.kind === 'close') { stop(); return; }
  if (message.kind !== 'count') { refuse(); return; }
  const { id, encoded, messagesSha256 } = message;
  try {
    await start();
    const result = await exchange({ encoded, messagesSha256 });
    if (Object.keys(result).length !== 2 || result.messagesSha256 !== messagesSha256
      || !Number.isSafeInteger(result.tokens) || result.tokens < 1 || result.tokens > 16384) throw new Error('TOKENIZER_UNAVAILABLE');
    Atomics.store(state, 1, result.tokens); Atomics.store(state, 2, id); Atomics.store(state, 0, 1);
  } catch { failed = true; Atomics.store(state, 2, id); Atomics.store(state, 0, 2); stop(); }
  Atomics.notify(state, 0);
});
