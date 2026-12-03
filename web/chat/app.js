// Galatea page controller: the realtime conversation is the main view and the
// letters stay a separate entrance. Owns the DOM only; wire, session, live
// stream and operation-record rules live in client.js, used here with native
// defaults. It renders only facts the client validated: no fabricated session,
// presence, typing, reading state, sample messages or replies, and no
// automatic POST, connection or reconnection.
import { createChatClient, OPERATIONS_KEY, LIVE_OPERATIONS_KEY, LIMITS, LIVE_LIMITS } from './client.js';

const client = createChatClient();

const $ = (id) => document.getElementById(id);
const ui = {
  connection: $('connection'),
  connectionText: $('connection-text'),
  refresh: $('refresh-button'),
  logout: $('logout-button'),
  sessionFeedback: $('session-feedback'),
  tabLive: $('tab-live'),
  tabLetters: $('tab-letters'),
  liveBadge: $('live-badge'),
  liveView: $('live-view'),
  lettersView: $('letters-view'),
  livePrimary: $('live-primary'),
  lettersPrimary: $('letters-primary'),
  noticePanel: $('notice-panel'),
  noticeTitle: $('notice-title'),
  noticeText: $('notice-text'),
  pairPanel: $('pair-panel'),
  pairTitle: $('pair-title'),
  pairForm: $('pair-form'),
  pairCode: $('pair-code'),
  pairButton: $('pair-button'),
  pairFeedback: $('pair-feedback'),
  livePanel: $('live-panel'),
  liveTitle: $('live-title'),
  livePeer: $('live-peer'),
  liveLine: $('live-line'),
  liveLineText: $('live-line-text'),
  liveConnect: $('live-connect'),
  liveReason: $('live-reason'),
  transcript: $('transcript'),
  transcriptEmpty: $('transcript-empty'),
  liveForm: $('live-form'),
  liveText: $('live-text'),
  liveSend: $('live-send'),
  liveCounter: $('live-counter'),
  liveBlock: $('live-block'),
  liveFeedback: $('live-feedback'),
  liveCapacity: $('live-capacity'),
  liveRecordsProblem: $('live-records-problem'),
  liveAnnouncer: $('live-announcer'),
  liveRecords: $('live-records'),
  liveRecordsEmpty: $('live-records-empty'),
  composePanel: $('compose-panel'),
  composeTitle: $('compose-title'),
  composeForm: $('compose-form'),
  composeText: $('compose-text'),
  counter: $('compose-counter'),
  send: $('send-button'),
  composeBlock: $('compose-block'),
  composeFeedback: $('compose-feedback'),
  recipient: $('recipient-name'),
  sender: $('sender-name'),
  capacity: $('capacity'),
  lettersProblem: $('letters-problem'),
  announcer: $('letters-announcer'),
  letters: $('letters'),
  lettersEmpty: $('letters-empty'),
};

const CONNECTION_TEXT = {
  PENDING: '正在确认连接…',
  UNAVAILABLE: '连接状态未确认',
  ANONYMOUS: '尚未配对',
  AUTHENTICATED: '已连接',
};

const STATE_TEXT = {
  ACCEPTED_VOLATILE: '服务已临时接收',
  REJECTED: '未被接收',
  UNKNOWN: '结果未确认',
};

const REJECT_TEXT = {
  INVALID_REQUEST: '内容没有通过服务的格式检查。',
  UNAUTHENTICATED: '连接已经失效，请重新确认状态。',
  CSRF_DENIED: '连接凭据已经失效，请重新确认状态。',
  ROUTE_DENIED: '当前线路不允许寄送这封信。',
  CAPACITY: '服务暂时繁忙，没有收下这封信。',
};

const BLOCK_TEXT = {
  NO_SESSION: '还没有连接，暂时不能寄信。',
  NETWORK_UNAVAILABLE: '这个浏览器无法发起所需的网络请求，寄信已停用。',
  STORAGE_UNAVAILABLE: '这个浏览器无法在本机记录寄送状态，寄信已停用。',
  STORAGE_INVALID: '本机的寄送记录无法识别。为保护原有记录，寄信已停用，记录保持原样。',
  STORAGE_FULL: `本机寄送记录已满（${LIMITS.operations} 条），寄信已停用。记录不会被自动清除。`,
  LOCKS_UNAVAILABLE: '这个浏览器不支持多个标签页之间的安全记录，寄信已停用。',
  CRYPTO_UNAVAILABLE: '这个浏览器无法生成安全的信件编号，寄信已停用。',
  WRITE_FAILED: '寄出前没能在本机记下这封信，所以没有寄出。',
  SESSION_CHANGED: '连接刚刚发生变化，这封信没有寄出。',
};

// The line is the page's network stream, never a statement about the other side.
const LINE_TEXT = {
  DISCONNECTED: '线路未接通',
  CONNECTING: '正在接通线路…',
  CONNECTED: '线路已接通',
  DISCONNECTING: '正在断开线路…',
  UNAVAILABLE: '实时线路不可用',
};

const CONNECT_LABEL = {
  DISCONNECTED: '接通线路',
  UNAVAILABLE: '重新接通',
  CONNECTING: '取消接通',
  CONNECTED: '断开线路',
  DISCONNECTING: '正在断开…',
};

const LINE_REASON = {
  USER: '线路已按你的操作断开。',
  SESSION_CHANGED: '连接状态发生了变化，线路随之断开。需要时可以重新接通。',
  NO_SESSION: '服务认为这次连接已经失效，线路没有接通。请先点「重新确认状态」。',
  BUSY: '另一个标签页或窗口正在使用实时线路；本页没有抢占它。',
  TIMEOUT: '接通超时，没有自动重试。',
  IDLE: '线路有一段时间没有任何信号，已经断开。',
  LIFETIME: `单次线路最长 ${LIVE_LIMITS.lifetimeMs / 60000} 分钟，已到时断开。需要时可以重新接通。`,
  ENDED: '服务结束了这条线路。',
  NETWORK: '网络中断，线路已经断开。',
  PROTOCOL: '收到了无法识别的数据，为安全起见线路已断开。',
  STREAM_LIMIT: '这条线路传输的数据已到上限，已经断开。需要时可以重新接通。',
  RECEIVER_FULL: `本页最多显示 ${LIVE_LIMITS.receivedFrames} 条收到的消息，已经满了；线路已断开，已有消息保持不变。`,
  RECEIVER_REFUSED: '本页没能显示刚收到的消息，所以没有回报收到，线路已断开。',
  LIVE_UNAVAILABLE: '服务目前没有开放实时线路。需要时可以改用信笺。',
  NETWORK_UNAVAILABLE: '这个浏览器无法发起所需的网络请求，实时线路已停用。',
  LOCKS_UNAVAILABLE: '这个浏览器不支持多个标签页之间的线路互斥，实时线路已停用。',
  INVALID_INPUT: '页面内部出错，没有接通线路。',
  UNKNOWN: '没能确认线路状态，也不会自动重试。',
};

const STUCK_CLOSING_TEXT = '上一条线路还没有真正关闭，关闭之前不会开启新的线路。如果长时间没有变化，可以刷新页面。';

const LIVE_STATE_TEXT = STATE_TEXT;

const LIVE_REJECT_TEXT = {
  INVALID_REQUEST: '内容没有通过服务的格式检查。',
  UNAUTHENTICATED: '连接已经失效，请重新确认状态。',
  CSRF_DENIED: '连接凭据已经失效，请重新确认状态。',
  ROUTE_DENIED: '当前线路不允许发送这条消息。',
  CAPACITY: '服务暂时繁忙，没有收下这条消息。',
};

const LIVE_BLOCK_TEXT = {
  NOT_CONNECTED: '接通线路后才能发送。线路没有接通时，消息不会发出，也不会改成信件寄出。',
  NO_SESSION: '还没有连接，暂时不能发送。',
  NETWORK_UNAVAILABLE: '这个浏览器无法发起所需的网络请求，实时发送已停用。',
  STORAGE_UNAVAILABLE: '这个浏览器无法在本机记录发送状态，实时发送已停用。',
  STORAGE_INVALID: '本机的实时发送记录无法识别。为保护原有记录，实时发送已停用，记录保持原样。',
  STORAGE_FULL: `本机实时发送记录已满（${LIVE_LIMITS.operations} 条），实时发送已停用。记录不会被自动清除。`,
  LOCKS_UNAVAILABLE: '这个浏览器不支持多个标签页之间的安全记录，实时发送已停用。',
  CRYPTO_UNAVAILABLE: '这个浏览器无法生成安全的消息编号，实时发送已停用。',
  WRITE_FAILED: '发出前没能在本机记下这条消息，所以没有发出。',
  SESSION_CHANGED: '连接刚刚发生变化，这条消息没有发出。',
};

// Outcomes after which the single POST may have left; none is ever resent.
const DISPATCHED = new Set(['ACCEPTED_VOLATILE', 'REJECTED', 'UNKNOWN', 'CONFLICT']);
const STUCK_CLOSING_MS = 2000;
const touchOnly = typeof matchMedia === 'function' ? matchMedia('(hover: none) and (pointer: coarse)') : null;

let view = location.hash === '#letters' ? 'letters' : 'live';
let panel = 'notice'; // settled session panel: 'notice' | 'pair' | 'ready'
let sessionBusy = false;
let sending = false;
let liveSending = false;
let everConnected = false;
let acceptedHintShown = false;
let liveFeedbackKey = null; // operation whose unconfirmed receipt the live feedback describes
let unseen = 0;
let closingSince = null;
let closingTimer = null;
let owner = null; // sender/channel pair the drafts and in-memory texts belong to
const letters = new Map(); // clientMessageId -> { owner, text, acceptedAt, code, notSent, fresh }; memory only
const queryNotes = new Map(); // "serverEpoch clientMessageId" -> transient note
const querying = new Set();
// Live texts stay in page memory only, bounded by the client's 64 records and 64 received frames.
const liveLocal = new Map(); // clientMessageId -> { owner, text, sentAt, code, notSent, operation, node, meta, signature }
const liveRemote = new Set(); // "serverEpoch roomEpoch operationId"
const liveNotes = new Map(); // "serverEpoch roomEpoch clientMessageId" -> transient note
const liveQuerying = new Set();

const timeFormat = new Intl.DateTimeFormat('zh-CN', {
  month: 'numeric',
  day: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
});
const clockFormat = new Intl.DateTimeFormat('zh-CN', { hour: '2-digit', minute: '2-digit' });

function formatTime(ms, format = timeFormat) {
  const date = new Date(ms);
  return Number.isFinite(date.getTime()) ? format.format(date) : '';
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function say(target, text, tone) {
  target.textContent = text;
  if (tone) target.dataset.tone = tone;
  else delete target.dataset.tone;
}

// Every live feedback write replaces what it describes; only an unconfirmed
// send outcome stays tied to its operation, for a later query to retire.
function sayLive(text, tone, key = null) {
  liveFeedbackKey = key;
  say(ui.liveFeedback, text, tone);
}

// aria-disabled keeps focus on a busy control; every handler checks it.
const setEnabled = (button, enabled) => button.setAttribute('aria-disabled', String(!enabled));
const isEnabled = (button) => button.getAttribute('aria-disabled') !== 'true';

const liveKeyOf = (operation) => `${operation.serverEpoch} ${operation.roomEpoch} ${operation.clientMessageId}`;

function adoptOwner(session) {
  const next = `${session.sender.id}\n${session.channel.id}`;
  if (owner === next) return;
  if (owner !== null) forgetLocalTexts();
  owner = next;
}

function forgetLocalTexts() {
  ui.composeText.value = '';
  letters.clear();
  queryNotes.clear();
  say(ui.composeFeedback, '');
  ui.liveText.value = '';
  liveLocal.clear();
  liveRemote.clear();
  liveNotes.clear();
  ui.transcript.replaceChildren();
  unseen = 0;
  sayLive('');
  owner = null;
}

function updateCounter() {
  const length = ui.composeText.value.length;
  ui.counter.textContent = `${length} / ${LIMITS.textUnits}`;
  ui.counter.dataset.over = String(length > LIMITS.textUnits);
}

function updateLiveCounter() {
  const length = ui.liveText.value.length;
  ui.liveCounter.textContent = `${length} / ${LIVE_LIMITS.textUnits}`;
  ui.liveCounter.dataset.over = String(length > LIVE_LIMITS.textUnits);
}

function focusFallback() {
  if (panel === 'notice') ui.noticeTitle.focus();
  else if (panel === 'pair') ui.pairTitle.focus();
  else (view === 'live' ? ui.liveTitle : ui.composeTitle).focus();
}

function render() {
  const hadFocus = document.activeElement && document.activeElement !== document.body;
  const session = client.getSession();
  const { status } = session;
  const authenticated = status === 'AUTHENTICATED';

  ui.connection.dataset.status = status;
  ui.connectionText.textContent = CONNECTION_TEXT[status];
  if (authenticated) adoptOwner(session);
  // While a transition is pending the last settled panel stays, with actions disabled.
  if (status !== 'PENDING') panel = { AUTHENTICATED: 'ready', ANONYMOUS: 'pair' }[status] ?? 'notice';
  if (authenticated) {
    ui.recipient.textContent = session.channel.displayName;
    ui.sender.textContent = session.sender.displayName;
    ui.livePeer.textContent = session.channel.displayName;
  }

  renderEntrances();
  renderSessionPanels(status);
  renderLetterDesk(authenticated);
  renderLive(authenticated);

  setEnabled(ui.refresh, !sessionBusy);
  ui.logout.hidden = panel !== 'ready';
  setEnabled(ui.logout, authenticated && !sessionBusy);
  setEnabled(ui.pairButton, status === 'ANONYMOUS' && !sessionBusy);

  const now = document.activeElement;
  if (hadFocus && (!now || now === document.body || !now.isConnected || now.closest('[hidden]'))) focusFallback();
}

function renderEntrances() {
  for (const [name, tab, panelNode] of [['live', ui.tabLive, ui.liveView], ['letters', ui.tabLetters, ui.lettersView]]) {
    const active = view === name;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    panelNode.hidden = !active;
  }
  ui.liveBadge.hidden = unseen === 0;
  ui.liveBadge.replaceChildren(String(unseen), el('span', 'visually-hidden', ' 条新消息'));
  document.title = view === 'live' ? 'Galatea · 对话' : 'Galatea · 信笺';
}

// One pairing/session UI, shown in whichever entrance is open.
function renderSessionPanels(status) {
  const primary = view === 'live' ? ui.livePrimary : ui.lettersPrimary;
  if (ui.noticePanel.parentElement !== primary) primary.prepend(ui.noticePanel, ui.pairPanel);
  ui.noticePanel.hidden = panel !== 'notice';
  ui.pairPanel.hidden = panel !== 'pair';
  ui.noticePanel.dataset.status = status;
  if (panel === 'notice') {
    const pending = status === 'PENDING';
    ui.noticeTitle.textContent = pending ? '正在确认连接…' : '暂时无法确认连接';
    ui.noticeText.textContent = pending
      ? '稍等片刻。'
      : '对话和寄信都已暂停。之前的记录原样保留；可以点「重新确认状态」再试一次。';
  }
}

function renderLetterDesk(authenticated) {
  ui.composePanel.hidden = panel !== 'ready';
  const listing = renderLetters(authenticated);
  const blocked = listing.kind === 'OK' ? listing.appendBlocked : listing.reason;
  ui.composeBlock.hidden = !(authenticated && blocked);
  ui.composeBlock.textContent = blocked ? BLOCK_TEXT[blocked] ?? BLOCK_TEXT.STORAGE_INVALID : '';
  setEnabled(ui.send, authenticated && !sending && !blocked);
  ui.composeText.readOnly = sending;
  updateCounter();
}

function renderLetters(canQuery) {
  const listing = client.listOperations();
  const focusKey = document.activeElement?.dataset?.key ?? null;
  ui.letters.replaceChildren();
  if (listing.kind !== 'OK') {
    ui.capacity.textContent = '';
    ui.lettersProblem.hidden = false;
    ui.lettersProblem.textContent = BLOCK_TEXT[listing.reason] ?? BLOCK_TEXT.STORAGE_INVALID;
    ui.lettersEmpty.hidden = true;
    return listing;
  }
  const { operations } = listing;
  ui.lettersProblem.hidden = true;
  ui.lettersEmpty.hidden = operations.length > 0;
  ui.capacity.textContent = `本机记录 ${operations.length} / ${LIMITS.operations}`;
  for (let index = operations.length - 1; index >= 0; index -= 1) {
    ui.letters.append(letterItem(operations[index], index + 1, canQuery));
  }
  if (focusKey) {
    [...ui.letters.querySelectorAll('button[data-key]')].find((button) => button.dataset.key === focusKey)?.focus();
  }
  return listing;
}

function letterItem(operation, number, canQuery) {
  const key = `${operation.serverEpoch} ${operation.clientMessageId}`;
  const memory = letters.get(operation.clientMessageId);
  // In-memory text is shown only to the same connected sender/channel.
  const local = memory && memory.owner === owner && panel === 'ready' ? memory : null;
  const item = el('li', 'letter');
  if (local?.fresh) {
    item.classList.add('is-new');
    local.fresh = false;
  }

  const head = el('div', 'letter-head');
  const stamp = el('span', 'stamp', local?.notSent ? '未寄出' : STATE_TEXT[operation.state]);
  stamp.dataset.state = local?.notSent ? 'NOT_SENT' : operation.state;
  head.append(el('span', 'letter-number', `第 ${number} 封`), stamp);
  item.append(head);

  if (local?.text) item.append(el('p', 'letter-text', local.text));
  else if (local?.notSent) item.append(el('p', 'letter-muted', '连接在寄出前发生变化，这封信没有寄出。'));
  else item.append(el('p', 'letter-muted', '内容未在本机保存'));

  const acceptedTime = local?.acceptedAt != null ? formatTime(local.acceptedAt) : '';
  if (acceptedTime && operation.state === 'ACCEPTED_VOLATILE') item.append(el('p', 'letter-meta', `临时接收于 ${acceptedTime}`));
  if (local?.code && operation.state === 'REJECTED') item.append(el('p', 'letter-meta', REJECT_TEXT[local.code] ?? ''));

  if (canQuery && operation.state !== 'REJECTED' && !local?.notSent) {
    const busy = querying.has(key);
    const button = el('button', 'link-button', busy ? '查询中…' : '查询回执');
    button.type = 'button';
    button.dataset.key = key;
    button.dataset.number = String(number);
    setEnabled(button, !busy);
    const actions = el('div', 'letter-actions');
    actions.append(button);
    item.append(actions);
  }
  const note = queryNotes.get(key);
  if (note) item.append(el('p', 'letter-note', note));
  return item;
}

// ---- Live view ---------------------------------------------------------------

function renderLive(authenticated) {
  ui.livePanel.hidden = panel !== 'ready';
  const line = client.getLiveState();
  const closing = line.status === 'DISCONNECTING';
  if (!closing) closingSince = null;
  else if (closingSince === null) closingSince = performance.now();
  // Physical cleanup is normally instant; explain only a close that stays outstanding.
  const stuck = closing && performance.now() - closingSince >= STUCK_CLOSING_MS;
  if (closing && !stuck && closingTimer === null) {
    closingTimer = setTimeout(() => {
      closingTimer = null;
      render();
    }, STUCK_CLOSING_MS);
  }

  ui.livePanel.dataset.line = line.status;
  ui.liveLine.dataset.status = line.status;
  ui.liveLineText.textContent = LINE_TEXT[line.status] ?? LINE_TEXT.DISCONNECTED;
  const reason = line.reason ? LINE_REASON[line.reason] ?? LINE_REASON.UNKNOWN : '';
  const explanation = line.status === 'CONNECTING' || line.status === 'CONNECTED' ? '' : reason;
  ui.liveReason.textContent = stuck ? `${explanation} ${STUCK_CLOSING_TEXT}`.trim() : explanation;
  ui.liveReason.hidden = ui.liveReason.textContent === '';
  ui.liveReason.dataset.tone = stuck || line.status === 'UNAVAILABLE' ? 'warn' : '';
  ui.liveConnect.textContent = line.status === 'DISCONNECTED' && everConnected ? '重新接通' : CONNECT_LABEL[line.status];
  setEnabled(ui.liveConnect, authenticated && !sessionBusy && !closing);

  const listing = renderLiveRecords(authenticated);
  const stored = listing.kind === 'OK' ? listing.appendBlocked : listing.reason;
  const blocked = stored ?? (line.status === 'CONNECTED' ? null : 'NOT_CONNECTED');
  ui.liveBlock.hidden = !(authenticated && blocked);
  ui.liveBlock.textContent = blocked ? LIVE_BLOCK_TEXT[blocked] ?? LIVE_BLOCK_TEXT.STORAGE_INVALID : '';
  ui.liveBlock.dataset.tone = blocked === 'NOT_CONNECTED' ? 'soft' : 'bad';
  setEnabled(ui.liveSend, authenticated && !liveSending && !blocked);
  ui.liveText.readOnly = liveSending;
  updateLiveCounter();
  refreshLocalMessages(listing, authenticated);
  ui.transcriptEmpty.hidden = ui.transcript.childElementCount > 0;
}

function visibleLocal(clientMessageId) {
  const memory = liveLocal.get(clientMessageId);
  return memory && memory.owner === owner && panel === 'ready' ? memory : null;
}

function queryAction(key, number, label = '查询回执') {
  const busy = liveQuerying.has(key);
  const button = el('button', 'link-button', busy ? '查询中…' : label);
  button.type = 'button';
  button.dataset.liveKey = key;
  if (number) button.dataset.number = String(number);
  setEnabled(button, !busy);
  return button;
}

function renderLiveRecords(canQuery) {
  const listing = client.listLiveOperations();
  const active = document.activeElement;
  const focusKey = ui.liveRecords.contains(active) ? active.dataset?.liveKey ?? null : null;
  ui.liveRecords.replaceChildren();
  if (listing.kind !== 'OK') {
    ui.liveCapacity.textContent = '';
    ui.liveRecordsProblem.hidden = false;
    ui.liveRecordsProblem.textContent = LIVE_BLOCK_TEXT[listing.reason] ?? LIVE_BLOCK_TEXT.STORAGE_INVALID;
    ui.liveRecordsEmpty.hidden = true;
    return listing;
  }
  const { operations } = listing;
  ui.liveRecordsProblem.hidden = true;
  ui.liveRecordsEmpty.hidden = operations.length > 0;
  ui.liveCapacity.textContent = `${operations.length} / ${LIVE_LIMITS.operations}`;
  for (let index = operations.length - 1; index >= 0; index -= 1) {
    ui.liveRecords.append(liveRecordItem(operations[index], index + 1, canQuery));
  }
  if (focusKey) {
    [...ui.liveRecords.querySelectorAll('button[data-live-key]')].find((button) => button.dataset.liveKey === focusKey)?.focus();
  }
  return listing;
}

function liveRecordItem(operation, number, canQuery) {
  const key = liveKeyOf(operation);
  const memory = visibleLocal(operation.clientMessageId);
  const item = el('li', 'letter');
  const head = el('div', 'letter-head');
  const stamp = el('span', 'stamp', memory?.notSent ? '未发出' : LIVE_STATE_TEXT[operation.state]);
  stamp.dataset.state = memory?.notSent ? 'NOT_SENT' : operation.state;
  head.append(el('span', 'letter-number', `第 ${number} 条`), stamp);
  item.append(head);
  if (memory?.notSent) item.append(el('p', 'letter-muted', '线路在发出前发生变化，这条消息没有发出。'));
  else if (memory) item.append(el('p', 'letter-muted', `内容见本页对话 · ${formatTime(memory.sentAt, clockFormat)}`));
  else item.append(el('p', 'letter-muted', '内容未在本机保存'));
  if (canQuery && operation.state !== 'REJECTED' && !memory?.notSent) {
    const actions = el('div', 'letter-actions');
    actions.append(queryAction(key, number));
    item.append(actions);
  }
  const note = liveNotes.get(key);
  if (note) item.append(el('p', 'letter-note', note));
  return item;
}

// Local bubbles show the stored record state; a meta line is rebuilt only when
// its content changes, so the conversation log does not repeat announcements.
function refreshLocalMessages(listing, authenticated) {
  const stored = new Map((listing.kind === 'OK' ? listing.operations : []).map((record) => [record.clientMessageId, record]));
  for (const [id, memory] of liveLocal) {
    if (memory.node) updateLocalMeta(memory, stored.get(id) ?? memory.operation, authenticated);
  }
}

function updateLocalMeta(memory, operation, authenticated) {
  const key = liveKeyOf(operation);
  const { state } = operation;
  const note = liveNotes.get(key) ?? '';
  const canQuery = authenticated && state === 'UNKNOWN';
  const signature = [state, canQuery, liveQuerying.has(key), note, memory.code].join('|');
  if (memory.signature === signature) return;
  memory.signature = signature;
  const hadFocus = memory.meta.contains(document.activeElement);
  const chip = el('span', 'message-state', LIVE_STATE_TEXT[state]);
  chip.dataset.state = state;
  const parts = [el('span', 'message-time', formatTime(memory.sentAt, clockFormat)), chip];
  if (state === 'REJECTED' && memory.code) parts.push(el('span', 'message-note', LIVE_REJECT_TEXT[memory.code] ?? ''));
  if (canQuery) parts.push(queryAction(key, null));
  if (note) parts.push(el('span', 'message-note', note));
  memory.meta.replaceChildren(...parts);
  if (hadFocus) memory.meta.querySelector('button')?.focus();
}

const nearBottom = () => ui.transcript.scrollHeight - ui.transcript.scrollTop - ui.transcript.clientHeight < 64;

function appendMessage(node, own) {
  const stick = own || nearBottom();
  ui.transcript.append(node);
  ui.transcriptEmpty.hidden = true;
  if (stick) ui.transcript.scrollTop = ui.transcript.scrollHeight;
}

function appendLocal(operation, text, outcome, sentBy) {
  const memory = {
    owner: sentBy,
    text,
    sentAt: Date.now(),
    code: outcome.code ?? null,
    notSent: false,
    operation,
    node: el('li', 'message message--local'),
    meta: el('p', 'message-meta'),
    signature: null,
  };
  const bubble = el('div', 'bubble');
  bubble.append(el('p', 'message-text', text));
  memory.node.append(el('p', 'visually-hidden', '我：'), bubble, memory.meta);
  liveLocal.set(operation.clientMessageId, memory);
  updateLocalMeta(memory, operation, true);
  appendMessage(memory.node, true);
}

// The client's onText. A complete, validated text is appended exactly once by
// its (serverEpoch, roomEpoch, operationId); returning true claims only that
// this page displayed it. Anything unexpected returns false: no receipt is sent.
function receiveRemote(message) {
  try {
    if (owner === null || panel !== 'ready' || liveRemote.size >= LIVE_LIMITS.receivedFrames) return false;
    const key = `${message.serverEpoch} ${message.roomEpoch} ${message.operationId}`;
    if (liveRemote.has(key) || typeof message.text !== 'string') return false;
    const session = client.getSession();
    const name = session.status === 'AUTHENTICATED' ? session.channel.displayName : '';
    const node = el('li', 'message message--remote');
    const bubble = el('div', 'bubble');
    bubble.append(el('p', 'message-text', message.text));
    const meta = el('p', 'message-meta');
    meta.append(el('span', 'message-time', `${formatTime(Date.now(), clockFormat)} 收到`));
    node.append(el('p', 'message-who', name || '对方'), bubble, meta);
    appendMessage(node, false);
    liveRemote.add(key);
    if (view !== 'live') {
      unseen += 1;
      renderEntrances();
    }
    return true;
  } catch {
    return false;
  }
}

function selectView(next, focusTab = false) {
  if (next !== 'live' && next !== 'letters') return;
  const reveal = next === 'live' && view !== 'live' && unseen > 0;
  view = next;
  if (next === 'live') unseen = 0;
  try {
    history.replaceState(null, '', next === 'letters' ? '#letters' : `${location.pathname}${location.search}`);
  } catch {
    // The address is only a convenience for opening the letters directly.
  }
  render();
  if (focusTab) (next === 'live' ? ui.tabLive : ui.tabLetters).focus();
  if (reveal) ui.transcript.scrollTop = ui.transcript.scrollHeight;
}

async function sessionAction(start) {
  if (sessionBusy) return null;
  sessionBusy = true;
  const pending = start(); // the client retires older responses and the live stream synchronously here
  render();
  try {
    return await pending;
  } finally {
    sessionBusy = false;
    render();
  }
}

function pairMessage(outcome) {
  switch (outcome.kind) {
    case 'PAIRING_DENIED': return ['pair', '配对码没有通过，请核对后再试。', 'bad'];
    case 'INVALID_INPUT': return ['pair', `配对码需要在 ${LIMITS.pairingUnits} 个字符以内。`, 'warn'];
    case 'ALREADY_AUTHENTICATED': return ['session', '这个浏览器似乎已经连上了。请点「重新确认状态」查看。', 'warn'];
    case 'UNKNOWN': return ['session', '没能确认配对结果，也不会自动重试。请点「重新确认状态」查看实际情况。', 'bad'];
    case 'BUSY': return ['session', '正在处理上一个请求。', 'warn'];
    case 'UNAVAILABLE': return ['session', '请先点「重新确认状态」。', 'warn'];
    default: return ['session', '', ''];
  }
}

function submitMessage(outcome) {
  switch (outcome.kind) {
    case 'ACCEPTED_VOLATILE': return ['服务已临时接收。这不代表已被阅读，也不保证会有回音。', 'good'];
    case 'REJECTED': return [`这封信没有被接收。${REJECT_TEXT[outcome.code] ?? ''}`, 'bad'];
    case 'UNKNOWN': return ['没能确认这封信是否被接收。为避免重复，它不会被自动重新寄出；稍后可以在寄信记录里手动查询回执。', 'warn'];
    case 'CONFLICT': return ['这封信的回执与本机记录相互矛盾，暂时无法确认；本机记录保持不变。', 'warn'];
    case 'NOT_SENT': return ['连接在寄出前发生了变化，这封信没有寄出，内容还留在信纸上。', 'warn'];
    case 'INVALID_INPUT': return ['这封信无法寄出：内容不能为空，也不能超过长度限制。', 'warn'];
    case 'BUSY': return ['上一封信还在寄送中。', 'warn'];
    default: return [BLOCK_TEXT[outcome.reason] ?? '现在还不能寄信。', 'bad'];
  }
}

function queryMessage(outcome) {
  switch (outcome.kind) {
    case 'CONFIRMED': return '刚刚查询：服务确认这封信曾被临时接收。';
    case 'NOT_CONFIRMED':
      return outcome.operation?.state === 'ACCEPTED_VOLATILE'
        ? '刚刚查询：服务现在无法确认是否仍保留这封信；此前的临时接收记录不变。'
        : '刚刚查询：服务目前无法确认这封信。';
    case 'CONFLICT': return '查询结果与本机记录相互矛盾，本机记录保持不变。';
    case 'UNKNOWN': return '这次查询没有得到可确认的结果。';
    case 'UNAVAILABLE': return '需要先连接才能查询。';
    default: return '这条记录无法查询。';
  }
}

function liveSendMessage(outcome) {
  switch (outcome.kind) {
    case 'ACCEPTED_VOLATILE':
      if (acceptedHintShown) return ['', ''];
      acceptedHintShown = true;
      return ['服务已临时接收这条消息。这不代表已被阅读，也不保证会有回复。', 'good'];
    case 'REJECTED': return [`这条消息没有被接收。${LIVE_REJECT_TEXT[outcome.code] ?? ''}`, 'bad'];
    case 'UNKNOWN': return ['没能确认这条消息是否被接收。为避免重复，它不会被自动重发；可以稍后手动查询回执。', 'warn'];
    case 'CONFLICT': return ['这条消息的回执与本机记录相互矛盾，暂时无法确认；本机记录保持不变。', 'warn'];
    case 'NOT_SENT': return ['线路在发出前发生了变化，这条消息没有发出，内容还在输入框里。', 'warn'];
    case 'INVALID_INPUT': return [`这条消息无法发送：内容不能为空，也不能超过长度限制（${LIVE_LIMITS.textUnits} 个字符）。`, 'warn'];
    case 'BUSY': return ['上一条消息还在发送中。', 'warn'];
    default: return [LIVE_BLOCK_TEXT[outcome.reason] ?? '现在还不能发送。', 'bad'];
  }
}

function liveQueryMessage(outcome) {
  switch (outcome.kind) {
    case 'CONFIRMED': return '刚刚查询：服务确认这条消息曾被临时接收。';
    case 'NOT_CONFIRMED':
      return outcome.operation?.state === 'ACCEPTED_VOLATILE'
        ? '刚刚查询：服务现在无法确认是否仍保留这条消息；此前的临时接收记录不变。'
        : '刚刚查询：服务目前无法确认这条消息。';
    case 'CONFLICT': return '查询结果与本机记录相互矛盾，本机记录保持不变。';
    case 'UNKNOWN': return '这次查询没有得到可确认的结果。';
    case 'UNAVAILABLE': return '需要先连接才能查询。';
    default: return '这条记录无法查询。';
  }
}

function textProblem(text) {
  if (!/\S/.test(text)) return '信纸还是空的。';
  if (text.length > LIMITS.textUnits) return `信太长了：最多 ${LIMITS.textUnits} 个字符。`;
  return null;
}

function liveTextProblem(text) {
  if (!/\S/.test(text)) return '先写点什么再发送。';
  if (text.length > LIVE_LIMITS.textUnits) return `消息太长了：最多 ${LIVE_LIMITS.textUnits} 个字符。`;
  return null;
}

// ---- Entrances -------------------------------------------------------------------

for (const tab of [ui.tabLive, ui.tabLetters]) {
  const name = tab === ui.tabLive ? 'live' : 'letters';
  tab.addEventListener('click', () => selectView(name));
  tab.addEventListener('keydown', (event) => {
    let next = null;
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') next = name === 'live' ? 'letters' : 'live';
    else if (event.key === 'Home') next = 'live';
    else if (event.key === 'End') next = 'letters';
    if (!next) return;
    event.preventDefault();
    selectView(next, true);
  });
}

window.addEventListener('hashchange', () => {
  if (location.hash === '#letters') selectView('letters');
  else if (location.hash === '#live') selectView('live');
});

// ---- Session -----------------------------------------------------------------------

ui.refresh.addEventListener('click', async () => {
  if (!isEnabled(ui.refresh)) return;
  say(ui.sessionFeedback, '');
  const outcome = await sessionAction(() => client.refreshSession());
  if (outcome?.kind === 'UNKNOWN') say(ui.sessionFeedback, '这次没能确认连接状态。', 'bad');
  if (outcome?.kind === 'BUSY') say(ui.sessionFeedback, '正在处理上一个请求。', 'warn');
});

ui.pairForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!isEnabled(ui.pairButton)) return;
  const code = ui.pairCode.value;
  ui.pairCode.value = ''; // the code lives only in this attempt's request
  say(ui.sessionFeedback, '');
  if (code.length === 0) {
    say(ui.pairFeedback, '请输入配对码。', 'warn');
    return;
  }
  say(ui.pairFeedback, '正在连接…');
  const outcome = await sessionAction(() => client.pair(code));
  if (!outcome) return;
  const [where, message, tone] = pairMessage(outcome);
  say(ui.pairFeedback, where === 'pair' ? message : '', tone);
  if (where === 'session') say(ui.sessionFeedback, message, tone);
  if (outcome.kind === 'AUTHENTICATED') {
    if (view === 'live') {
      sayLive('已连接。需要实时对话时，点「接通线路」。', 'good');
      ui.liveConnect.focus();
    } else {
      say(ui.composeFeedback, '已连接，可以写信了。', 'good');
      ui.composeText.focus();
    }
  } else if (where === 'pair' && !ui.pairPanel.hidden) {
    ui.pairCode.focus();
  }
});

ui.logout.addEventListener('click', async () => {
  if (!isEnabled(ui.logout)) return;
  say(ui.sessionFeedback, '');
  const outcome = await sessionAction(() => client.logout());
  if (outcome?.kind === 'ANONYMOUS') {
    forgetLocalTexts();
    render();
    say(ui.sessionFeedback, '已断开连接。发送与寄送记录仍保留在这个浏览器里。', 'good');
  } else if (outcome?.kind === 'UNKNOWN') {
    say(ui.sessionFeedback, '没能确认是否已经断开，对话和寄信已暂停。请点「重新确认状态」查看实际情况。', 'bad');
  } else if (outcome?.kind === 'BUSY') {
    say(ui.sessionFeedback, '正在处理上一个请求。', 'warn');
  }
});

// ---- Live conversation ---------------------------------------------------------------

ui.liveConnect.addEventListener('click', async () => {
  if (!isEnabled(ui.liveConnect)) return;
  const { status } = client.getLiveState();
  if (status === 'CONNECTED' || status === 'CONNECTING') {
    client.disconnectLive();
    render();
    return;
  }
  if (status === 'DISCONNECTING') return;
  sayLive('');
  const pending = client.connectLive({ onText: receiveRemote, onState: () => render() });
  render();
  const outcome = await pending;
  const line = client.getLiveState();
  if (outcome.kind === 'CONNECTED') {
    everConnected = true;
    if (document.activeElement === ui.liveConnect && line.status === 'CONNECTED') ui.liveText.focus();
  } else if (outcome.kind === 'BUSY' && line.reason !== 'BUSY') {
    sayLive('线路正在使用或仍在关闭中，请稍后再试。', 'warn');
  } else if (outcome.kind === 'UNAVAILABLE' && line.reason !== outcome.reason) {
    sayLive(LINE_REASON[outcome.reason] ?? LINE_REASON.UNKNOWN, 'bad');
  }
  render();
});

ui.liveForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (liveSending) return;
  if (!isEnabled(ui.liveSend)) {
    sayLive(ui.liveBlock.textContent || '现在还不能发送。', 'warn');
    return;
  }
  const text = ui.liveText.value;
  const problem = liveTextProblem(text);
  if (problem) {
    sayLive(problem, 'warn');
    return;
  }
  const sentBy = owner;
  liveSending = true;
  sayLive('正在发送…');
  render();
  let outcome;
  try {
    outcome = await client.sendLive(text);
  } finally {
    liveSending = false;
  }
  const operation = outcome.operation;
  if (operation && DISPATCHED.has(outcome.kind)) {
    // The text is kept only for the same sender/channel that sent it.
    if (sentBy !== null && sentBy === owner) appendLocal(operation, text, outcome, sentBy);
    if (ui.liveText.value === text) ui.liveText.value = '';
  } else if (operation && outcome.kind === 'NOT_SENT') {
    liveLocal.set(operation.clientMessageId, { owner: sentBy, notSent: true, operation, node: null });
  }
  render();
  const [message, tone] = liveSendMessage(outcome);
  // An unconfirmed receipt stays tied to its operation until a query settles it;
  // one a query already settled during the send is not reported as unconfirmed.
  const open = outcome.kind === 'UNKNOWN' && operation ? liveKeyOf(operation) : null;
  if (open && operation.state !== 'UNKNOWN') sayLive('');
  else sayLive(message, tone, open);
});

ui.liveText.addEventListener('input', updateLiveCounter);

// Enter sends and Shift+Enter starts a new line; IME composition is never interrupted.
// On touch-only screens Enter stays a newline and the button sends.
ui.liveText.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || event.isComposing || event.keyCode === 229) return;
  if (event.shiftKey || event.altKey) return;
  if (touchOnly?.matches && !(event.ctrlKey || event.metaKey)) return;
  event.preventDefault();
  if (typeof ui.liveForm.requestSubmit === 'function') ui.liveForm.requestSubmit();
  else ui.liveSend.click();
});

async function queryLive(key, number) {
  if (liveQuerying.has(key)) return;
  const [serverEpoch, roomEpoch, clientMessageId] = key.split(' ');
  liveQuerying.add(key);
  liveNotes.delete(key);
  render();
  let outcome;
  try {
    outcome = await client.queryLiveReceipt({ serverEpoch, roomEpoch, clientMessageId });
  } finally {
    liveQuerying.delete(key);
  }
  const message = liveQueryMessage(outcome);
  liveNotes.set(key, message);
  // Send feedback still calling this receipt unconfirmed is stale once it is known.
  // Any newer feedback has untied it, so nothing newer is overwritten or revived.
  const known = outcome.kind === 'CONFIRMED' || (outcome.operation && outcome.operation.state !== 'UNKNOWN');
  if (known && key === liveFeedbackKey) sayLive('');
  render();
  say(ui.liveAnnouncer, number ? `第 ${number} 条：${message}` : message);
}

for (const list of [ui.transcript, ui.liveRecords]) {
  list.addEventListener('click', (event) => {
    const button = event.target instanceof Element ? event.target.closest('button[data-live-key]') : null;
    if (!button || !isEnabled(button)) return;
    queryLive(button.dataset.liveKey, button.dataset.number ?? '');
  });
}

// ---- Letters --------------------------------------------------------------------------

ui.composeForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (sending) return;
  if (!isEnabled(ui.send)) {
    say(ui.composeFeedback, '现在还不能寄信。', 'warn');
    return;
  }
  const text = ui.composeText.value;
  const problem = textProblem(text);
  if (problem) {
    say(ui.composeFeedback, problem, 'warn');
    return;
  }
  const sentBy = owner;
  sending = true;
  say(ui.composeFeedback, '正在寄出…');
  render();
  let outcome;
  try {
    outcome = await client.submit(text);
  } finally {
    sending = false;
  }
  const id = outcome.operation?.clientMessageId;
  if (id && DISPATCHED.has(outcome.kind)) {
    letters.set(id, { owner: sentBy, text, acceptedAt: outcome.acceptedAt ?? null, code: outcome.code ?? null, fresh: true });
    if (ui.composeText.value === text) ui.composeText.value = '';
  } else if (id && outcome.kind === 'NOT_SENT') {
    letters.set(id, { owner: sentBy, notSent: true, fresh: true });
  }
  render();
  const [message, tone] = submitMessage(outcome);
  say(ui.composeFeedback, message, tone);
});

ui.composeText.addEventListener('input', updateCounter);

ui.composeText.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || !(event.ctrlKey || event.metaKey) || event.isComposing) return;
  event.preventDefault();
  if (typeof ui.composeForm.requestSubmit === 'function') ui.composeForm.requestSubmit();
  else ui.send.click();
});

ui.letters.addEventListener('click', async (event) => {
  const button = event.target instanceof Element ? event.target.closest('button[data-key]') : null;
  if (!button || !isEnabled(button)) return;
  const key = button.dataset.key;
  const number = button.dataset.number;
  if (querying.has(key)) return;
  const [serverEpoch, clientMessageId] = key.split(' ');
  querying.add(key);
  queryNotes.delete(key);
  render();
  let outcome;
  try {
    outcome = await client.queryReceipt({ serverEpoch, clientMessageId });
  } finally {
    querying.delete(key);
  }
  const message = queryMessage(outcome);
  queryNotes.set(key, message);
  const memory = letters.get(clientMessageId);
  if (outcome.kind === 'CONFIRMED' && memory && memory.owner === owner) memory.acceptedAt = outcome.acceptedAt;
  render();
  say(ui.announcer, `第 ${number} 封：${message}`);
});

// Another tab changed the records: redraw only. Never triggers a request.
window.addEventListener('storage', (event) => {
  if (event.key === null || event.key === OPERATIONS_KEY || event.key === LIVE_OPERATIONS_KEY) render();
});

render();
// The only automatic request: one session GET on page load. The live line is
// opened only by an explicit click and is never reopened automatically.
sessionAction(() => client.refreshSession());
