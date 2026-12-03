import { createHash, randomUUID } from 'node:crypto';
import { createServer } from 'node:http';

const queueId = randomUUID();
const waiting = [];
const events = [];
let fenced = false, reservation = null;
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const validId = value => typeof value === 'string' && /^[A-Za-z0-9._:-]{1,128}$/u.test(value);

function executeNext() {
  const { requestId, requestHash, response } = waiting.shift();
  const content = `fixture-${requestHash.slice(0, 16)}`;
  const bytes = Buffer.from(JSON.stringify({ model:'fixture', choices:[{
    index:0, finish_reason:'stop', message:{ role:'assistant', content },
  }] }) + '\n');
  events.push({ phase:'finished', requestId, requestHash, responseHash:digest(bytes) });
  response.writeHead(200, { 'content-type':'application/json', 'content-length':bytes.length });
  response.end(bytes);
}

const server = createServer(async (request, response) => {
  if (request.method !== 'POST' || request.url !== '/v1/chat/completions') {
    response.writeHead(404).end();
    return;
  }
  const chunks = [];
  for await (const chunk of request) chunks.push(chunk);
  const requestId = request.headers['x-request-id'] ?? null;
  const requestHash = digest(Buffer.concat(chunks));
  if (!validId(requestId) || (fenced && (!reservation || reservation.requestId !== requestId ||
      reservation.requestHash !== requestHash || reservation.nonce !== request.headers['x-fixture-nonce']))) {
    events.push({ phase:'refused', requestId, requestHash });
    response.writeHead(409, { 'content-type':'application/json' }).end('{}');
    return;
  }
  if (fenced) reservation = null;
  waiting.push({ requestId, requestHash, response });
  events.push({ phase:'enqueued', requestId, requestHash });
  setImmediate(executeNext);
});

process.on('message', message => {
  if (message === 'snapshot') process.send({ queueId, pending:waiting.length, reserved:reservation !== null, events });
  else if (message === 'fence') { fenced = true; process.send({ queueId, fenced }); }
  else if (message?.kind === 'reserve') {
    if (!fenced || reservation || !validId(message.requestId) || typeof message.requestHash !== 'string' ||
        !/^[a-f0-9]{64}$/u.test(message.requestHash)) process.send({ queueId, granted:false });
    else {
      reservation = { requestId:message.requestId, requestHash:message.requestHash, nonce:randomUUID() };
      process.send({ queueId, granted:true, nonce:reservation.nonce });
    }
  } else if (message?.kind === 'retire') {
    const retired = reservation !== null && reservation.requestId === message.requestId;
    if (retired) reservation = null;
    process.send({ queueId, retired });
  }
});
process.on('disconnect', () => { server.close(); server.closeAllConnections(); });
server.listen(0, '127.0.0.1', () => process.send({ queueId, port:server.address().port }));
