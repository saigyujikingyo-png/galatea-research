/** One native TLS connection and POST for the owner-frozen Tier1 generation.
 * The owner must protect and never reuse the generation key, and must not hot-swap
 * the model within that generation. This does not defend against a malicious owner. */
import { createHash, X509Certificate } from 'node:crypto';
import { Agent, request } from 'node:https';
import type { ClientRequest, IncomingMessage } from 'node:http';
import { checkServerIdentity, TLSSocket } from 'node:tls';
import { url as inspectorUrl } from 'node:inspector';

export type Tier1GenerationTls = Readonly<{
  serverName:string; certificatePath:string; certificateSha256:string; tokenSha256:string;
}>;
const sha = (bytes:string|Uint8Array):string => createHash('sha256').update(bytes).digest('hex');
const refused = ():Error => new Error('TIER1_GENERATION_TLS_REFUSED');

/** Public leaf only. DER pin, exact DNS SAN, current validity and native trust are
 * separate checks. Native TLS verification remains enabled on every connection. */
export function tier1GenerationCertificate(pem:string, binding:Tier1GenerationTls):X509Certificate {
  try {
    if (!/^g-[a-f0-9]{32}\.[a-f0-9]{32}\.tier1\.invalid$/u.test(binding.serverName)
      || !/^[a-f0-9]{64}$/u.test(binding.certificateSha256)
      || !/^[a-f0-9]{64}$/u.test(binding.tokenSha256)
      || Buffer.byteLength(pem) > 16_384
      || !/^\s*-----BEGIN CERTIFICATE-----[A-Za-z0-9+/=\r\n]+-----END CERTIFICATE-----\s*$/u.test(pem)) throw refused();
    const certificate = new X509Certificate(pem);
    if (sha(certificate.raw) !== binding.certificateSha256
      || certificate.subjectAltName !== 'DNS:' + binding.serverName
      || certificate.checkHost(binding.serverName, { subject:'never',wildcards:false }) !== binding.serverName
      || certificate.publicKey.asymmetricKeyType !== 'ec'
      || certificate.publicKey.asymmetricKeyDetails?.namedCurve !== 'prime256v1'
      || !certificate.verify(certificate.publicKey)) throw refused();
    tier1CertificateCurrent(certificate);
    return certificate;
  } catch { throw refused(); }
}
export function tier1CertificateCurrent(certificate:X509Certificate):void {
  const at = Date.now(), from = certificate.validFromDate.getTime(), until = certificate.validToDate.getTime();
  if (!Number.isFinite(from) || !Number.isFinite(until) || at < from || at >= until) throw refused();
}
export function tier1GenerationEndpoint(value:string):URL {
  try {
    const endpoint = new URL(value);
    if (endpoint.protocol !== 'https:' || endpoint.hostname !== '127.0.0.1'
      || endpoint.username || endpoint.password || endpoint.search || endpoint.hash
      || endpoint.pathname !== '/v1/chat/completions') throw refused();
    return endpoint;
  } catch { throw refused(); }
}
export function tier1GenerationToken(token:string|undefined, binding:Tier1GenerationTls):void {
  if (typeof token !== 'string' || !/^[a-f0-9]{64}$/u.test(token) || sha(token) !== binding.tokenSha256) throw refused();
}
// Node's ParseNodeOptionsEnvVar: ASCII spaces delimit outside double quotes;
// inside double quotes a backslash escapes the next character. Empty quoted
// fragments do not create arguments. Refuse malformed input without echoing it.
// https://github.com/nodejs/node/blob/v24.16.0/src/node_options.cc
function nodeOptionsArguments(value:string):string[] {
  const args:string[] = [];
  let token = '', quoted = false;
  for (let i = 0; i < value.length; i++) {
    let character = value.charAt(i);
    if (character === '\\' && quoted) {
      if (++i === value.length) throw refused();
      character = value.charAt(i);
    } else if (character === '"') { quoted = !quoted; continue; }
    else if (character === ' ' && !quoted) {
      if (token) args.push(token);
      token = ''; continue;
    }
    token += character;
  }
  if (quoted) throw refused();
  if (token) args.push(token);
  return args;
}
export function tier1GenerationRuntime():void {
  // Refuse instrumentation that can print HTTP credentials or TLS session keys.
  // Do not change process/global trust, fetch, environment or user configuration.
  const enabled = (argument:string):boolean => {
    // Node normalizes underscores in the option name, before alias expansion;
    // its value is not part of that name. execArgv is already tokenized.
    // https://github.com/nodejs/node/blob/v24.16.0/src/node_options-inl.h
    // Separate values cannot start with an unescaped dash in Node's parser.
    // Keep their original prefix: neither __name nor \--name is a long option.
    if (!argument.startsWith('--')) return false;
    const equals = argument.indexOf('=');
    const name = '--' + argument.slice(2,equals < 0 ? argument.length : equals).replace(/_/gu,'-');
    return ['--trace-tls','--tls-keylog','--inspect','--inspect-brk','--inspect-brk-node','--inspect-wait'].includes(name);
  };
  if (process.env.NODE_DEBUG?.trim() || process.env.NODE_DEBUG_NATIVE?.trim()
    || inspectorUrl() !== undefined || nodeOptionsArguments(process.env.NODE_OPTIONS ?? '').some(enabled)
    || process.execArgv.some(enabled)) throw refused();
}

/** Adapt only the original raw port's fixed POST. No redirects, retry, proxy, pool,
 * TLS resumption, early data, or application writes before secureConnect.
 * A rejected fetch and body cancel/EOF settle only after this socket closes. */
export function createTier1GenerationTlsFetch(options:Readonly<{
  endpoint:string; binding:Tier1GenerationTls; certificatePem:string; beforeWrite:() => void;
}>):typeof fetch {
  tier1GenerationRuntime();
  const endpoint = tier1GenerationEndpoint(options.endpoint);
  const certificate = tier1GenerationCertificate(options.certificatePem,options.binding);
  const binding = Object.freeze({ ...options.binding }), beforeWrite = options.beforeWrite;
  let used = false;
  return ((url:Parameters<typeof fetch>[0], init?:RequestInit):Promise<Response> => {
    if (used) return Promise.reject(refused());
    used = true;
    try {
      tier1GenerationRuntime();
      if (String(url) !== endpoint.href || init?.method !== 'POST' || init.redirect !== 'error'
        || !(init.signal instanceof AbortSignal) || init.signal.aborted
        || typeof init.body !== 'string' || Buffer.byteLength(init.body) > 32768) throw refused();
      const headers = new Headers(init.headers), authorization = headers.get('authorization');
      if (!authorization?.startsWith('Bearer ')) throw refused();
      tier1GenerationToken(authorization.slice(7),binding);
      if ([...headers.keys()].some(key => !['content-type','accept','accept-encoding','authorization'].includes(key))
        || headers.get('content-type') !== 'application/json' || headers.get('accept') !== 'application/json'
        || headers.get('accept-encoding') !== 'identity') throw refused();
      tier1CertificateCurrent(certificate);
      const body = init.body, signal = AbortSignal.any([init.signal]);
      return new Promise<Response>((resolveResponse,rejectResponse) => {
        const agent = new Agent({ keepAlive:false,maxCachedSessions:0,maxSockets:1,maxTotalSockets:1,
          maxFreeSockets:0,proxyEnv:{},ALPNProtocols:['http/1.1'] });
        let req:ClientRequest|undefined, socket:TLSSocket|undefined, incoming:IncomingMessage|undefined;
        let requestClosed = false, socketClosed = false, replied = false, responseEnded = false, cancelled = false;
        let controller:ReadableStreamDefaultController<Uint8Array>|undefined, bodyDone = false;
        let finishClosed!:() => void;
        const closed = new Promise<void>(resolveClosed => { finishClosed = resolveClosed; });
        const checkClosed = ():void => {
          if (requestClosed && (!socket || socketClosed)) {
            signal.removeEventListener('abort',abort); agent.destroy(); finishClosed();
          }
        };
        const destroy = ():void => { incoming?.destroy(); req?.destroy(); socket?.destroy(); agent.destroy(); };
        const fail = ():void => {
          destroy();
          void closed.then(() => {
            if (!replied) rejectResponse(refused());
            else if (!bodyDone && !cancelled) { bodyDone = true; controller?.error(refused()); }
          });
        };
        const abort = ():void => { if (signal.aborted) fail(); };
        signal.addEventListener('abort',abort,{ once:true });
        try {
          req = request({ protocol:'https:',hostname:endpoint.hostname,port:endpoint.port || 443,
            path:endpoint.pathname,method:'POST',agent,ca:options.certificatePem,
            servername:binding.serverName,rejectUnauthorized:true,minVersion:'TLSv1.2',
            maxHeaderSize:16384,
            checkServerIdentity:(_name,peer) => {
              if (checkServerIdentity(binding.serverName,peer) || !peer.raw || sha(peer.raw) !== binding.certificateSha256) return refused();
              return undefined;
            },
            headers:{ ...Object.fromEntries(headers),'connection':'close','content-length':String(Buffer.byteLength(body)) },
          });
          req.once('close',() => { requestClosed = true; checkClosed(); });
          req.once('error',fail);
          req.once('socket',value => {
            if (!(value instanceof TLSSocket) || socket) { value.destroy(); fail(); return; }
            socket = value;
            socket.once('close',() => { socketClosed = true; checkClosed(); });
            socket.once('error',fail);
            socket.disableRenegotiation();
            socket.once('secureConnect',() => {
              try {
                const peer = socket!.getPeerCertificate();
                if (signal.aborted || !socket!.authorized || socket!.isSessionReused()
                  || checkServerIdentity(binding.serverName,peer) || !peer.raw
                  || sha(peer.raw) !== binding.certificateSha256) throw refused();
                // Owner proof I/O and the ORIGINAL host deadline are rechecked here.
                // No HTTP bytes have been queued, not even the Authorization header.
                beforeWrite();
                tier1CertificateCurrent(certificate);
                if (signal.aborted) throw refused();
                req!.end(body);
              } catch { fail(); }
            });
            if (signal.aborted) fail();
          });
          req.once('upgrade',(_response,upgraded) => { upgraded.destroy(); fail(); });
          req.once('response',response => {
            incoming = response; response.pause();
            try {
              if (signal.aborted || response.statusCode === undefined) throw refused();
              const responseHeaders = new Headers();
              for (let i=0;i<response.rawHeaders.length;i+=2) responseHeaders.append(response.rawHeaders[i]!,response.rawHeaders[i+1]!);
              const stream = new ReadableStream<Uint8Array>({
                start(value) {
                  controller = value;
                  response.on('data',(chunk:Buffer) => {
                    response.pause();
                    if (!bodyDone && !cancelled) {
                      controller!.enqueue(new Uint8Array(chunk));
                      if ((controller!.desiredSize ?? 0) > 0) response.resume();
                    }
                  });
                  response.once('end',() => {
                    responseEnded = true;
                    if (!response.complete) { fail(); return; }
                    // The HTTP parser observed its complete original message. Close
                    // even if a peer ignores Connection:close; do not wait/reconnect.
                    destroy();
                    void closed.then(() => { if (!bodyDone && !cancelled) { bodyDone = true; controller!.close(); } });
                  });
                  response.once('aborted',fail); response.once('error',fail);
                  response.once('close',() => { if (!responseEnded && !cancelled) fail(); });
                },
                pull() { response.resume(); },
                async cancel() { cancelled = true; destroy(); await closed; },
              },{ highWaterMark:1 });
              if ([204,205,304].includes(response.statusCode)) {
                cancelled = true; destroy();
                void closed.then(() => { replied = true; resolveResponse(new Response(null,{ status:response.statusCode!,headers:responseHeaders })); });
              } else {
                const result = new Response(stream,{ status:response.statusCode,headers:responseHeaders });
                replied = true; resolveResponse(result);
              }
            } catch { fail(); }
          });
          if (signal.aborted) fail();
        } catch {
          if (!req) { requestClosed = true; checkClosed(); }
          fail();
        }
      });
    } catch { return Promise.reject(refused()); }
  }) as typeof fetch;
}
