/** One authenticated edge connection over native TLS. The local operator owns all
 * configuration; wire bytes go unchanged through the original NDJSON/driver path. */
import { createHash } from 'node:crypto';
import type { AddressInfo, Socket } from 'node:net';
import { createServer } from 'node:tls';
import type { Server, TLSSocket } from 'node:tls';
import { runPerceptualStdio } from './perceptual-stdio.ts';
import type { PerceptualBindingsFactory, PerceptualStdioClose } from './perceptual-stdio.ts';

export const PERCEPTUAL_TLS_LIMITS = Object.freeze({
  connections: 8, handshakeMs: 5000, flushMs: 1000,
});
export type PerceptualTlsConfig = Readonly<{
  host: string;
  port: number;
  tls: Readonly<{ key: string | Buffer; cert: string | Buffer; ca: string | Buffer;
    clientFingerprintSha256: string }>;
  createBindings: PerceptualBindingsFactory;
}>;
export type PerceptualTlsOptions = PerceptualTlsConfig & Readonly<{ signal?: AbortSignal }>;
export type PerceptualTlsClose = PerceptualStdioClose;
export type PerceptualTlsServer = Readonly<{
  address: Readonly<AddressInfo>;
  /** Original local-close result, never physical model/effect settlement. An async
   * factory still pending at abort retires any later returned bindings separately. */
  closed: Promise<PerceptualTlsClose>;
}>;

function capture(options: PerceptualTlsOptions): PerceptualTlsOptions {
  try {
    const { host, port, tls, createBindings, signal } = options;
    if (typeof host !== 'string' || host.trim() !== host || host.length === 0
      || !Number.isInteger(port) || port < 0 || port > 65535 || typeof createBindings !== 'function'
      || (signal !== undefined && !(signal instanceof AbortSignal))) throw new Error();
    const { key, cert, ca, clientFingerprintSha256 } = tls;
    const pem = (value: string | Buffer): string | Buffer => {
      if (typeof value === 'string' && value.trim().length > 0) return value;
      if (Buffer.isBuffer(value) && value.length > 0) return Buffer.from(value);
      throw new Error();
    };
    if (typeof clientFingerprintSha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(clientFingerprintSha256))
      throw new Error();
    return Object.freeze({ host, port, tls: Object.freeze({ key: pem(key), cert: pem(cert), ca: pem(ca),
      clientFingerprintSha256: clientFingerprintSha256.toLowerCase() }), createBindings,
    ...(signal === undefined ? {} : { signal }) });
  } catch { throw new Error('PERCEPTUAL_TLS_CONFIG'); }
}

/** A matching authenticated leaf consumes the listener once, before calling the
 * factory. Failed handshakes/pins never construct Core. No reconnect or replay. */
export async function startPerceptualTls(options: PerceptualTlsOptions): Promise<PerceptualTlsServer> {
  const config = capture(options), signal = config.signal;
  if (signal?.aborted) throw new Error('PERCEPTUAL_TLS_ABORTED');
  let server: Server;
  try {
    server = createServer({ key: config.tls.key, cert: config.tls.cert, ca: config.tls.ca,
      requestCert: true, rejectUnauthorized: true, minVersion: 'TLSv1.3',
      allowHalfOpen: true, handshakeTimeout: PERCEPTUAL_TLS_LIMITS.handshakeMs });
  } catch { throw new Error('PERCEPTUAL_TLS_CONFIG'); }
  server.maxConnections = PERCEPTUAL_TLS_LIMITS.connections;
  const sockets = new Set<Socket>(), listener = new AbortController(), owner = new AbortController();
  let active: TLSSocket | null = null, consumed = false, ready = false, serverClosed = false, dropped = false;
  let terminal: PerceptualTlsClose | null = null;
  let flushTimer: ReturnType<typeof setTimeout> | undefined;
  let resolveClosed!: (report: PerceptualTlsClose) => void;
  const closed = new Promise<PerceptualTlsClose>(resolve => { resolveClosed = resolve; });
  let resolveReady!: (value: PerceptualTlsServer) => void, rejectReady!: (error: Error) => void;
  const listening = new Promise<PerceptualTlsServer>((resolve, reject) => { resolveReady = resolve; rejectReady = reject; });

  function settle(): void {
    if (terminal === null || !dropped || !serverClosed) return;
    signal?.removeEventListener('abort', aborted);
    resolveClosed(terminal);
  }
  function dropOwnedSockets(): void {
    if (dropped) { settle(); return; }
    dropped = true;
    if (flushTimer !== undefined) clearTimeout(flushTimer);
    active?.destroy();
    // Includes unfinished TLS handshakes: they cannot keep server.close pending.
    for (const socket of sockets) socket.destroy();
    settle();
  }
  function finish(report: PerceptualTlsClose): void {
    if (terminal !== null) return;
    terminal = Object.freeze({ reason: report.reason, code: report.code });
    listener.abort();
    if (active === null || active.destroyed || owner.signal.aborted) { dropOwnedSockets(); return; }
    // Peer EOF closes only its input half. Flush the original final frame before
    // ending our half. This is transport flushing, not an effect acknowledgement.
    flushTimer = setTimeout(dropOwnedSockets, PERCEPTUAL_TLS_LIMITS.flushMs);
    active.once('close', dropOwnedSockets);
    try { active.end(dropOwnedSockets); } catch { dropOwnedSockets(); }
  }
  function aborted(): void {
    if (!ready) rejectReady(new Error('PERCEPTUAL_TLS_ABORTED'));
    listener.abort();
    if (active === null) finish({ reason: 'ABORTED', code: null });
    else {
      // The original helper owns once/UNKNOWN and local owner close. Do not await
      // driver.idle(), release its held model resources, or create another owner.
      owner.abort();
      dropOwnedSockets();
    }
  }

  server.on('connection', socket => {
    socket.on('error', () => { /* fixed helper/server result, never raw TLS errors */ });
    if (consumed || terminal !== null) { socket.destroy(); return; }
    sockets.add(socket);
    socket.once('close', () => sockets.delete(socket));
    socket.setNoDelay(true);
  });
  server.on('tlsClientError', (_error, socket) => socket.destroy());
  server.on('secureConnection', socket => {
    let matches = false;
    try {
      const raw = socket.getPeerCertificate().raw;
      matches = socket.authorized && Buffer.isBuffer(raw)
        && createHash('sha256').update(raw).digest('hex') === config.tls.clientFingerprintSha256;
    } catch { /* no certificate means no binding factory */ }
    if (consumed || terminal !== null || !matches) { socket.destroy(); return; }
    consumed = true; active = socket;
    listener.abort(); // Stops accepting now; existing sockets are retired at terminal.
    socket.setNoDelay(true);
    void runPerceptualStdio({ input: socket, output: socket, createBindings: config.createBindings,
      signal: owner.signal }).then(finish, () => finish({ reason: 'ERROR', code: 'PERCEPTUAL_TLS_OWNER_FAILED' }));
  });
  server.on('close', () => { serverClosed = true; settle(); });
  server.on('error', () => {
    if (!ready) rejectReady(new Error('PERCEPTUAL_TLS_LISTEN_FAILED'));
    listener.abort();
    if (active === null) finish({ reason: 'ERROR', code: 'PERCEPTUAL_TLS_LISTEN_FAILED' });
    else { owner.abort(); dropOwnedSockets(); }
  });
  server.once('listening', () => {
    if (terminal !== null || signal?.aborted) { aborted(); return; }
    const address = server.address();
    if (address === null || typeof address === 'string') {
      rejectReady(new Error('PERCEPTUAL_TLS_LISTEN_FAILED'));
      finish({ reason: 'ERROR', code: 'PERCEPTUAL_TLS_LISTEN_FAILED' }); return;
    }
    ready = true;
    resolveReady(Object.freeze({ address: Object.freeze({ ...address }), closed }));
  });
  signal?.addEventListener('abort', aborted, { once: true });
  try { server.listen({ host: config.host, port: config.port, signal: listener.signal }); }
  catch {
    rejectReady(new Error('PERCEPTUAL_TLS_LISTEN_FAILED'));
    finish({ reason: 'ERROR', code: 'PERCEPTUAL_TLS_LISTEN_FAILED' });
  }
  return listening;
}
