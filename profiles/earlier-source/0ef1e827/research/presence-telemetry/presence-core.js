/* presence-core.js: presence-telemetry v0 core. Pure functions, no DOM, no I/O, no network.
 * Embedded verbatim into scope.html and acg.html by sync_embeds.py; check_state_machine.py runs
 * this same file under node to compare it with its independent Python interpreter.
 * Read-only by construction: it consumes replay records and never emits anything to any channel.
 * Never displays text: the parser strips every text-bearing field before the engine sees it. */
(function (root) {
  'use strict';
  var VERSION = 'presence-core/0.1';

  // ------------------------------------------------------------------ helpers
  function clamp(x, a, b) { return x < a ? a : x > b ? b : x; }
  function smooth(u) { u = clamp(u, 0, 1); return u * u * (3 - 2 * u); }
  function isNum(x) { return typeof x === 'number' && isFinite(x); }
  function isInt(x) { return typeof x === 'number' && isFinite(x) && Math.floor(x) === x; }
  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function own(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }

  // --------------------------------------------------- parsing + allow-list
  // Allow-list, not deny-list: only the fields listed in table.renderable for a record's kind survive,
  // and only with the listed types. A string survives only as a listed enum value or a match of a
  // listed pattern, so no free text can reach the engine or the screen. check_state_machine.py
  // applies the same spec with its own code.
  var reCache = {};
  function rx(p) { return reCache[p] || (reCache[p] = new RegExp(p)); }
  function okType(v, t, R) {
    var alts = t.split(' ');
    for (var i = 0; i < alts.length; i++) {
      var a = alts[i], ok;
      if (a === 'num') ok = isNum(v);
      else if (a === 'int') ok = isInt(v);
      else if (a === 'bool') ok = v === true || v === false;
      else if (a === 'null') ok = v === null;
      else if (a.slice(0, 5) === 'enum:') ok = typeof v === 'string' && a.slice(5).split('|').indexOf(v) >= 0;
      else if (a.slice(0, 4) === 'pat:') ok = typeof v === 'string' && rx(R.patterns[a.slice(4)]).test(v);
      else if (a.slice(0, 4) === 'obj:') ok = v !== null && typeof v === 'object' && !Array.isArray(v);
      else if (a.slice(0, 5) === 'list:') {
        ok = Array.isArray(v) && v.length <= 16;
        for (var j = 0; ok && j < v.length; j++) ok = okType(v[j], a.slice(5), R);
      } else ok = false;
      if (ok) return true;
    }
    return false;
  }
  function sanitize(o, spec, R) {
    var removed = 0, keys = Object.keys(o);
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i], v = o[k], t = own(spec, k) ? spec[k] : own(spec, '*') ? spec['*'] : undefined;
      if (t === undefined || !okType(v, t, R)) { delete o[k]; removed++; continue; }
      var alts = t.split(' ');
      for (var j = 0; j < alts.length; j++) {
        if (alts[j].slice(0, 4) === 'obj:' && v !== null && typeof v === 'object' && !Array.isArray(v)) {
          removed += sanitize(v, R.objects[alts[j].slice(4)], R); break;
        }
        if (alts[j].slice(0, 9) === 'list:obj:' && Array.isArray(v)) {
          for (var q = 0; q < v.length; q++) removed += sanitize(v[q], R.objects[alts[j].slice(9)], R);
          break;
        }
      }
    }
    return removed;
  }
  function specFor(o, R) {
    if (o.rec === 'probe') return R.probe;
    var base = o.rec === 'edge' ? R.edge : o.rec === 'readout' ? R.readout : null;
    if (!base) return null;
    var key = o.rec === 'edge' ? o.ev : o.name, spec = {}, k;
    for (k in base['*']) spec[k] = base['*'][k];
    if (typeof key === 'string' && key !== '*' && own(base, key)) for (k in base[key]) spec[k] = base[key][k];
    return spec;
  }
  function parseNdjson(text, R) {
    if (!R || !R.patterns || !R.objects) throw new Error('parseNdjson needs table.renderable');
    var out = { header: null, records: [], errors: [], dropped: 0, guarded: 0 };
    var lines = String(text).split(/\r?\n/), lastT = -Infinity;
    for (var i = 0; i < lines.length; i++) {
      var s = lines[i].trim();
      if (!s) continue;
      var o;
      try { o = JSON.parse(s); } catch (e) { out.errors.push([i + 1, 'json']); continue; }
      if (!o || typeof o !== 'object' || Array.isArray(o)) { out.errors.push([i + 1, 'shape']); continue; }
      if (o.rec === 'header') {
        if (out.header || out.records.length) { out.errors.push([i + 1, 'header_position']); continue; }
        // Header fields outside the allow-list (the scenario description) are dropped silently: never rendered.
        sanitize(o, R.header, R);
        out.header = o;
        continue;
      }
      var spec = specFor(o, R);
      if (!spec) { out.dropped++; continue; }
      out.guarded += sanitize(o, spec, R);
      if (!isNum(o.t_ms) || o.t_ms < 0) { out.errors.push([i + 1, 't_ms']); continue; }
      if (o.t_ms < lastT) { out.errors.push([i + 1, 't_order']); continue; }
      lastT = o.t_ms;
      out.records.push(o);
    }
    return out;
  }

  // ------------------------------------------------------------ the engine
  // Reducer (records -> percepts with availability) + state machine (percepts -> states,
  // modifiers, overlays). Fixed tick; records with t_ms <= tick time are applied first.
  // check_state_machine.py mirrors this function line by line; keep both in step.
  function knownValue(x) { return x && isNum(x.value) ? x.value : null; }
  function softmaxAt(scores, idx) {
    var m = -Infinity, i;
    for (i = 0; i < scores.length; i++) if (scores[i] > m) m = scores[i];
    var s = 0, e = [];
    for (i = 0; i < scores.length; i++) { e.push(Math.exp(scores[i] - m)); s += e[i]; }
    return e[idx] / s;
  }
  function validScores(r) {
    if (!Array.isArray(r.scores) || !Array.isArray(r.labels) || r.scores.length !== r.labels.length || r.scores.length < 2) return false;
    for (var i = 0; i < r.scores.length; i++) if (!isNum(r.scores[i])) return false;
    return true;
  }
  var READOUT_STATUS = ['fresh', 'stale', 'empty', 'offline'];

  function createEngine(table) {
    var P = table.params, S = table.sources, TICK = table.tick_ms;
    var recs = [], ri = 0, k = -1, st = null, sm = null, log = [];

    function freshState() {
      return {
        linkT: null,
        lv: { t: null, mic: null, ref: null, lag: null, pl: false, plZeroSince: null },
        levels: { t: null, mic: null, ref: null, playing: false },
        userOn: null, userHeard: false,
        herPlaying: false, playStartT: null,
        ev: {}, consumed: {},
        l17: { t: null, status: null, p: null },
        l88: { t: null, status: null, verdict: null, margin: null },
        B: { t: null, status: null, value: null, threshold: null, glance: null },
        cam: { t: null, state: null, frameReady: false },
        look: { t: null, status: null, gaze: null },
        body: { t: null, f: null, margin: null, thr: null, cpu: null, gpu: null, cooling: null },
        probes: {}, lastTurnShort: false
      };
    }
    function reset(records) {
      if (records) recs = records;
      ri = 0; k = -1; st = freshState(); log = [];
      sm = { state: table.initial, entryT: 0,
        mods: { eyes_closed: false, blind: false, deaf: false, fatigue: false },
        lastOrientT: null, glanceArmed: true, suppressedLogged: false };
    }
    function mark(name, t) { st.ev[name] = t; }
    function apply(r, att, wake) {
      var t = r.t_ms;
      st.linkT = t;
      if (r.rec === 'edge') {
        switch (r.ev) {
          case 'lv': {
            st.lv.t = t;
            st.lv.mic = isNum(r.mic_db) ? r.mic_db : null;
            st.lv.ref = isNum(r.ref_db) ? r.ref_db : null;
            st.lv.lag = isNum(r.lag_ms) ? r.lag_ms : null;
            var pl = r.pl === 1 || r.pl === true;
            if (pl) st.lv.plZeroSince = null; else if (st.lv.plZeroSince === null) st.lv.plZeroSince = t;
            st.lv.pl = pl;
            break;
          }
          case 'levels':
            st.levels.t = t;
            st.levels.mic = isNum(r.clean_db) ? r.clean_db : null;
            st.levels.ref = isNum(r.ref_db) ? r.ref_db : null;
            st.levels.playing = r.playing === true;
            break;
          case 'speech_start':
            st.userOn = t; st.userHeard = r.playing !== true; mark('speech_start', t);
            break;
          case 'speech_sustained':
            if (st.userOn === null) st.userOn = t;
            st.userHeard = true;
            break;
          case 'verdict':
            st.userOn = null; st.userHeard = false;
            if (r.kind === 'turn_end' || r.kind === 'short_end') { mark('verdict_turn', t); st.lastTurnShort = r.kind === 'short_end'; }
            else mark('verdict_other', t);
            break;
          case 'play_start':
            if (isInt(r.utt) && r.utt >= 0) { st.herPlaying = true; st.playStartT = t; mark('play_start', t); }
            else mark('reflex_start', t);
            break;
          case 'play_end':
            if (isInt(r.utt) && r.utt >= 0) { st.herPlaying = false; mark('play_end', t); }
            break;
          case 'act':
            if (r.act === 'interrupt') mark('interrupt', t);
            break;
          case 'playback':
            if (r.interrupted_by === 'speech_to_her') mark('playback_cut', t);
            break;
          case 'sensory_status':
            if (['open', 'closed', 'opening', 'failed', 'unknown'].indexOf(r.state) >= 0)
              st.cam = { t: t, state: r.state, frameReady: r.frame_ready === true };
            break;
          case 'reflex_open':
            if (r.outcome === 'opened' && r.frame_ready === true) st.cam = { t: t, state: 'open', frameReady: true };
            break;
          case 'look_result': {
            var g = r.gaze, ok = (r.status === 'seen' || r.status === 'gaze_set') && g && isNum(g.x) && isNum(g.y) && isNum(g.zoom);
            st.look = { t: t, status: r.status, gaze: ok ? { x: g.x, y: g.y, zoom: g.zoom } : null };
            break;
          }
          case 'visual_attention':
            att.push(r); mark('attention', t);
            break;
          case 'wake_request':
            wake.push(r); mark('wake_request', t);
            break;
          case 'body_summary': {
            var v = r.values || {}, m = knownValue(v.thermal_margin_c), th = knownValue(v.throttled_s), f = null;
            if (m !== null) f = clamp((P.fatigue_margin_zero_c - m) / (P.fatigue_margin_zero_c - P.fatigue_margin_full_c), 0, 1);
            if (th !== null) { var ft = clamp(th / P.fatigue_throttle_full_s, 0, 1); f = f === null ? ft : Math.max(f, ft); }
            st.body = { t: t, f: f, margin: m, thr: th, cpu: knownValue(v.cpu_load), gpu: knownValue(v.gpu_load),
              cooling: knownValue(v.cooling_effort),
              limiting: m !== null && typeof v.thermal_margin_c.limiting === 'string' ? v.thermal_margin_c.limiting : null };
            break;
          }
          default: break;
        }
      } else if (r.rec === 'readout') {
        var status = READOUT_STATUS.indexOf(r.status) >= 0 ? r.status : 'offline';
        var live = status === 'fresh' || status === 'stale';
        if (r.name === 'L17') {
          var p = null;
          if (live && validScores(r) && r.labels.indexOf('respond') >= 0) p = softmaxAt(r.scores, r.labels.indexOf('respond'));
          st.l17 = { t: t, status: status, p: p };
        } else if (r.name === 'L88') {
          var verdict = null, margin = null;
          if (live && validScores(r)) {
            var top = 0, i2;
            for (i2 = 1; i2 < r.scores.length; i2++) if (r.scores[i2] > r.scores[top]) top = i2;
            var second = -Infinity;
            for (i2 = 0; i2 < r.scores.length; i2++) if (i2 !== top && r.scores[i2] > second) second = r.scores[i2];
            margin = r.scores[top] - second;
            verdict = margin >= P.l88_margin ? r.labels[top] : 'uncertain';
          }
          st.l88 = { t: t, status: status, verdict: verdict, margin: margin };
          if (status === 'fresh') {
            if (verdict === 'respond') mark('l88_respond', t);
            else if (verdict === 'silent' || verdict === 'listen') mark('l88_hold', t);
          }
        } else if (r.name === 'B') {
          var gl = r.glance && isNum(r.glance.x) && isNum(r.glance.y) ? { x: r.glance.x, y: r.glance.y } : null;
          st.B = { t: t, status: status, value: live && isNum(r.value) ? r.value : null,
            threshold: isNum(r.threshold) ? r.threshold : null, glance: gl };
        }
      } else if (r.rec === 'probe') {
        st.probes[r.probe_id] = { t: t, status: READOUT_STATUS.indexOf(r.status) >= 0 ? r.status : 'offline',
          score: isNum(r.score) ? r.score : null, channel: r.channel };
      }
    }
    function update(T) {
      if (st.userOn !== null && T - st.userOn > P.speech_max_ms) { st.userOn = null; st.userHeard = false; }
      // every tick the person is heard speaking voids verdicts made before it (table.invalidated_by)
      if (flag('user_speaking')) mark('user_speech', T);
      if (st.herPlaying && st.lv.t !== null && T - st.lv.t <= S.lv.fresh_ms && st.lv.plZeroSince !== null &&
          st.playStartT !== null && T - Math.max(st.lv.plZeroSince, st.playStartT) >= P.play_stuck_ms) {
        st.herPlaying = false; mark('play_end', T); mark('play_stuck', T);
      }
    }
    function lvAvail(T) {
      if (st.lv.t === null) return 'offline';
      var age = T - st.lv.t;
      if (age <= S.lv.fresh_ms && (st.lv.lag === null || st.lv.lag <= S.lv.max_lag_ms)) return 'fresh';
      if (age <= S.lv.stale_ms) return 'stale';
      return 'offline';
    }
    function levelsAvail(T) {
      if (st.levels.t === null) return 'offline';
      var age = T - st.levels.t;
      if (age <= S.levels.fresh_ms) return 'fresh';
      if (age <= S.levels.stale_ms) return 'stale';
      return 'offline';
    }
    function readoutAvail(x, spec, T) {
      if (x.t === null || x.status === null || x.status === 'offline') return 'offline';
      if (x.status === 'empty') return 'empty';
      var age = T - x.t;
      if (age > spec.stale_ms) return 'offline';
      if (x.status === 'stale' || age > spec.fresh_ms) return 'stale';
      return 'fresh';
    }
    function avail(name, T) {
      switch (name) {
        case 'mic': {
          var a = lvAvail(T);
          if (a === 'fresh') return 'fresh';
          var b = levelsAvail(T);
          if (b === 'fresh') return 'fresh_lo';
          if (a === 'stale' || b === 'stale') return 'stale';
          return 'offline';
        }
        case 'l17': return readoutAvail(st.l17, S.l17, T);
        case 'l88': return readoutAvail(st.l88, S.l88, T);
        case 'B': return readoutAvail(st.B, S.B, T);
        case 'body': {
          if (st.body.t === null) return 'offline';
          var age = T - st.body.t;
          return age <= S.body.fresh_ms ? 'fresh' : age <= S.body.stale_ms ? 'stale' : 'offline';
        }
        case 'cam': return st.cam.state === null ? 'offline' : 'fresh';
        default: throw new Error('unknown source ' + name);
      }
    }
    function linkState(T) { return st.linkT !== null && T - st.linkT <= P.link_timeout_ms ? 'up' : 'down'; }
    function flag(name) {
      if (name === 'user_speaking') return st.userOn !== null && st.userHeard;
      if (name === 'her_playing') return st.herPlaying;
      if (name === 'last_turn_short') return st.lastTurnShort;
      throw new Error('unknown flag ' + name);
    }
    function get(path, T) {
      if (path === 'l17.p') { var a = avail('l17', T); return a === 'fresh' || a === 'stale' ? st.l17.p : null; }
      throw new Error('unknown path ' + path);
    }
    function value(x) {
      if (typeof x === 'string' && x.charAt(0) === '$') { var v = P[x.slice(1)]; return isNum(v) ? v : null; }
      return isNum(x) ? x : null;
    }
    function pending(name, maxAge, T) {
      var t = st.ev[name];
      if (t === undefined) return false;
      var c = st.consumed[name];
      if (c !== undefined && t <= c) return false;
      var inv = (table.invalidated_by && own(table.invalidated_by, name)) ? table.invalidated_by[name] : [];
      for (var i = 0; i < inv.length; i++) { var ti = st.ev[inv[i]]; if (ti !== undefined && ti >= t) return false; }
      return T - t <= maxAge;
    }
    function cond(c, T) {
      if (own(c, 'all')) { for (var i = 0; i < c.all.length; i++) if (!cond(c.all[i], T)) return false; return true; }
      if (own(c, 'any')) { for (var j = 0; j < c.any.length; j++) if (cond(c.any[j], T)) return true; return false; }
      if (own(c, 'not')) return !cond(c.not, T);
      if (own(c, 'link')) return linkState(T) === c.link;
      if (own(c, 'flag')) return flag(c.flag);
      if (own(c, 'pending')) return pending(c.pending[0], c.pending[1], T);
      if (own(c, 'since_ge')) { var te = st.ev[c.since_ge[0]]; return te !== undefined && T - te >= c.since_ge[1]; }
      if (own(c, 'dwell_ge')) { var dv = value(c.dwell_ge); return dv !== null && T - sm.entryT >= dv; }
      if (own(c, 'avail')) return c.avail[1].indexOf(avail(c.avail[0], T)) >= 0;
      if (own(c, 'pred')) return cond(table.predicates[c.pred], T);
      var ops = ['ge', 'gt', 'le', 'lt'];
      for (var o = 0; o < ops.length; o++) {
        if (own(c, ops[o])) {
          var x = get(c[ops[o]][0], T), y = value(c[ops[o]][1]);
          if (x === null || y === null) return false;
          return ops[o] === 'ge' ? x >= y : ops[o] === 'gt' ? x > y : ops[o] === 'le' ? x <= y : x < y;
        }
      }
      throw new Error('bad condition ' + JSON.stringify(c));
    }
    function emit(e) { log.push(e); }
    function setMod(name, on, T, reason) {
      if (sm.mods[name] === on) return;
      sm.mods[name] = on;
      emit({ T: T, kind: 'mod', name: name, on: on, reason: reason });
    }
    function evalMods(T) {
      var cam = st.cam.state, closed = cam === 'closed' || cam === 'opening';
      setMod('eyes_closed', closed, T, null);
      setMod('blind', !closed && cam !== 'open', T, null);
      setMod('deaf', avail('mic', T) === 'offline', T, null);
      var bA = avail('body', T), f = st.body.f;
      if (sm.mods.fatigue) {
        if (f === null || bA === 'offline') setMod('fatigue', false, T, 'absent');
        else if (f <= P.fatigue_off) setMod('fatigue', false, T, 'recovered');
      } else if (bA === 'fresh' && f !== null && f >= P.fatigue_on) setMod('fatigue', true, T, null);
    }
    function admitOrient(r, T) {
      if (r.cause !== 'motion' && r.cause !== 'light') return 'cause';
      if (!r.point || !isNum(r.point.x) || !isNum(r.point.y)) return 'no_point';
      if (r.selfCaused === true) return 'self';
      if (r.cameraMotion === true) return 'camera_motion';
      if (isNum(r.edge_elapsed_ms) && r.edge_elapsed_ms > P.attention_max_age_ms) return 'stale';
      if (sm.mods.eyes_closed || sm.mods.blind) return 'not_seeing';
      var th = P.orient_threshold[sm.state];
      if (th === undefined) return 'state';
      if (!(isNum(r.strength) && r.strength >= th)) return 'weak';
      if (sm.lastOrientT !== null && T - sm.lastOrientT < P.orient_refractory_ms) return 'refractory';
      return null;
    }
    function overlays(att, wake, T) {
      for (var i = 0; i < att.length; i++) {
        var r = att[i], why = admitOrient(r, T);
        if (why === null) {
          sm.lastOrientT = T;
          emit({ T: T, kind: 'overlay', name: 'orient', x: r.point.x, y: r.point.y, strength: r.strength,
            age_ms: isNum(r.edge_elapsed_ms) ? r.edge_elapsed_ms : null });
        } else emit({ T: T, kind: 'overlay', name: 'orient_rejected', reason: why });
      }
      for (var j = 0; j < wake.length; j++) if (sm.mods.eyes_closed) emit({ T: T, kind: 'overlay', name: 'stir', cause: String(wake[j].cause) });
      if (avail('B', T) !== 'fresh') return;
      var b = st.B;
      if (b.value === null || b.threshold === null) return;
      if (b.value < P.b_rearm_fraction * b.threshold) { sm.glanceArmed = true; sm.suppressedLogged = false; }
      if (!sm.glanceArmed || b.value < b.threshold || !b.glance) return;
      var reason = null;
      if (sm.state !== 'rest') reason = 'state';
      else if (sm.mods.fatigue) reason = 'fatigue';
      else if (sm.mods.eyes_closed || sm.mods.blind) reason = 'not_seeing';
      else if (sm.lastOrientT !== null && T - sm.lastOrientT < P.glance_gap_after_orient_ms) reason = 'recent_orient';
      if (reason === null) { sm.glanceArmed = false; emit({ T: T, kind: 'overlay', name: 'glance', x: b.glance.x, y: b.glance.y }); }
      else if (!sm.suppressedLogged) { sm.suppressedLogged = true; emit({ T: T, kind: 'overlay', name: 'glance_suppressed', reason: reason }); }
    }
    function transitions(T) {
      var trs = table.transitions;
      for (var i = 0; i < trs.length; i++) {
        var tr = trs[i];
        if (tr.from === '*') { if (tr.except && tr.except.indexOf(sm.state) >= 0) continue; }
        else if (tr.from.indexOf(sm.state) < 0) continue;
        if (!cond(tr.when, T)) continue;
        if (tr.consume) for (var c = 0; c < tr.consume.length; c++) st.consumed[tr.consume[c]] = T;
        emit({ T: T, kind: 'state', from: sm.state, to: tr.to, id: tr.id });
        sm.state = tr.to; sm.entryT = T;
        return;
      }
    }
    function tick(T) {
      var att = [], wake = [];
      while (ri < recs.length && recs[ri].t_ms <= T) { apply(recs[ri], att, wake); ri++; }
      update(T);
      evalMods(T);
      overlays(att, wake, T);
      transitions(T);
    }
    function stepTo(Tend) {
      var n = 0;
      while ((k + 1) * TICK <= Tend) { k++; tick(k * TICK); n++; }
      return n;
    }
    function now() { return k < 0 ? 0 : k * TICK; }
    function view() {
      var T = now(), lvA = lvAvail(T), lvlA = levelsAvail(T);
      var micDb = lvA === 'fresh' ? st.lv.mic : lvlA === 'fresh' ? st.levels.mic : (st.lv.mic !== null ? st.lv.mic : st.levels.mic);
      var refDb = lvA === 'fresh' ? st.lv.ref : lvlA === 'fresh' ? st.levels.ref : (st.lv.ref !== null ? st.lv.ref : st.levels.ref);
      return {
        T: T, state: sm.state, entryT: sm.entryT,
        mods: { eyes_closed: sm.mods.eyes_closed, blind: sm.mods.blind, deaf: sm.mods.deaf, fatigue: sm.mods.fatigue },
        link: linkState(T),
        mic: { avail: avail('mic', T), db: micDb },
        ref: { avail: avail('mic', T), db: refDb, playing: st.herPlaying },
        cam: { state: st.cam.state, frameReady: st.cam.frameReady },
        focus: st.cam.state === 'open' && st.look.gaze ? st.look.gaze : null,
        look: st.look,
        l17: { avail: avail('l17', T), p: st.l17.p, t: st.l17.t },
        l88: { avail: avail('l88', T), verdict: st.l88.verdict, margin: st.l88.margin, t: st.l88.t },
        B: { avail: avail('B', T), value: st.B.value, threshold: st.B.threshold, t: st.B.t },
        body: { avail: avail('body', T), f: st.body.f, margin: st.body.margin, thr: st.body.thr, cpu: st.body.cpu,
          gpu: st.body.gpu, cooling: st.body.cooling, limiting: st.body.limiting || null, t: st.body.t },
        user_speaking: flag('user_speaking'),
        probes: st.probes, lvAvail: lvA, levelsAvail: lvlA, linkT: st.linkT, events: st.ev
      };
    }
    reset([]);
    return { reset: reset, stepTo: stepTo, now: now, view: view, log: function () { return log; },
      avail: function (n) { return avail(n, now()); } };
  }

  function logLine(e) {
    if (e.kind === 'state') return e.T + ' state ' + e.from + '>' + e.to + ' ' + e.id;
    if (e.kind === 'mod') return e.T + ' mod ' + e.name + ' ' + (e.on ? 'on' : 'off') + ' ' + (e.reason || '-');
    if (e.name === 'orient') return e.T + ' overlay orient ' + e.x.toFixed(4) + ',' + e.y.toFixed(4) + ' s=' + e.strength.toFixed(3);
    if (e.name === 'glance') return e.T + ' overlay glance ' + e.x.toFixed(4) + ',' + e.y.toFixed(4);
    if (e.name === 'stir') return e.T + ' overlay stir ' + e.cause;
    return e.T + ' overlay ' + e.name + ' ' + (e.reason || '-');
  }

  // ------------------------------------------------------------ the motion layer
  // Presentational micro-motion in replay time. Deterministic for a seed. Never fed back.
  // Gaze is in degrees: x to the right of the screen, y downwards; 0,0 is straight out.
  function mainSeqMs(D, A) { return D.saccade.main_seq_ms_per_deg * A + D.saccade.main_seq_ms_offset; }

  function createMotion(table, seed) {
    var D = table.dynamics, ST = table.states, P = table.params, PR = table.programs;
    var MOD = table.modifiers, OV = table.overlays, SAC = D.saccade, h = D.integrator.h_s;
    var rng = mulberry32(seed >>> 0);
    function R(a, b) { return a + (b - a) * rng(); }
    function gauss() { var u = Math.max(1e-12, rng()), v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
    var groupOf = {}, AUS = [];
    Object.keys(D.groups).forEach(function (g) { D.groups[g].aus.forEach(function (a) { groupOf[a] = g; AUS.push(a); }); });
    function neutral(a) { return a.charAt(0) === 'H' && a.charAt(1) === '_' ? 0.5 : 0; }
    var au = {}, auv = {}, tgt = {};
    AUS.forEach(function (a) { au[a] = neutral(a); auv[a] = 0; tgt[a] = neutral(a); });
    var rawMin = 0, rawMax = 1;

    var M = {
      t: 0, state: null, f: 0, mods: { eyes_closed: false, blind: false, deaf: false, fatigue: false },
      env: { mic: 0, ref: 0, micAbsent: true },
      G: [0, 0], pgoal: [0, 0], E: [0, 0], Ev: [0, 0], H: [0, 0], Hv: [0, 0], Ht: [0, 0], drift: [0, 0],
      eyeW: 2 * Math.PI * SAC.fixation_hz, eyeZ: SAC.fixation_zeta, sacc: null, lastSaccT: -1e9,
      want: [0, 0], wantKind: 'policy', anchor: null, offset: [0, 0], fixPt: [0, 0],
      sched: [], nextRefixT: 0, nextAwayT: 0, awayUntil: -1, overlay: null, corrective: null, headCmd: null,
      microInhibitUntil: -1, microReboundUntil: -1,
      blink: { t0: -1e9, dur: [0.08, 0.03, 0.16], lastT: -1e9, prevT: -1e9, extraGap: 0, blockUntil: -1, doubleAt: null },
      breath: { phase: 0, period: 4.4, amp: 1.0, b: -1, bPrev: -1, bdot: 0, osc: -1, speech: -1, pauseSince: null,
        prog: null, progVal: 0, w: 0, nextSighT: 0 },
      pause: { micSince: null, micFired: false, refSince: null, refFired: false },
      swallowT0: null, auAdd: [], presence: 0, tilt: 0, events: []
    };
    M.breath.nextSighT = R(D.breath.sigh_every_ms[0], D.breath.sigh_every_ms[1]) / 1000;

    function degOfPoint(p) {
      var x = (p.x - 0.5) * P.camera_hfov_deg, y = (p.y - 0.5) * P.camera_vfov_deg;
      return [P.camera_mirror_x ? -x : x, y];
    }
    function cur() { return [M.H[0] + M.E[0], M.H[1] + M.E[1]]; }
    function say(e) { M.events.push(e); }

    // ---------------------------------------------------------------- saccades
    function command(target, kind, velScale) {
      var c = cur(), dx = target[0] - c[0], dy = target[1] - c[1], A = Math.hypot(dx, dy);
      if (kind !== 'micro') M.pgoal = target.slice();
      if (A < SAC.min_amp_deg) { M.G = target.slice(); return; }
      var gain = (kind !== 'micro' && kind !== 'corrective' && A > SAC.large_deg) ? SAC.gain_large : 1;
      var goal = [c[0] + dx * gain, c[1] + dy * gain];
      var Dms = mainSeqMs(D, A * gain) / ((velScale || 1) * (1 - SAC.fatigue_velocity_drop * M.f));
      M.eyeW = SAC.tau90 / (Dms / 1000); M.eyeZ = SAC.zeta;
      M.G = goal;
      M.sacc = { t0: M.t, kind: kind, A: A * gain, Dms: Dms, until: M.t + 2.4 * Dms / 1000, peakV: 0 };
      M.lastSaccT = M.t;
      if (kind !== 'micro') {
        var hx = M.Ht[0], hy = M.Ht[1];
        if (A > SAC.head_threshold_deg) { var s = SAC.head_share * (A - SAC.head_threshold_deg) / A; hx = M.H[0] + dx * s; hy = M.H[1] + dy * s; }
        var ex = target[0] - hx, ey = target[1] - hy, rx = 0.8 * SAC.eye_range_deg[0], ry = 0.8 * SAC.eye_range_deg[1];
        if (Math.abs(ex) > rx) hx = target[0] - Math.sign(ex) * rx;
        if (Math.abs(ey) > ry) hy = target[1] - Math.sign(ey) * ry;
        hx = clamp(hx, -SAC.head_range_deg[0], SAC.head_range_deg[0]);
        hy = clamp(hy, -SAC.head_range_deg[1], SAC.head_range_deg[1]);
        M.headCmd = { at: M.t + R(SAC.head_lag_ms[0], SAC.head_lag_ms[1]) / 1000, to: [hx, hy] };
        M.corrective = gain < 1 ? { at: M.t + (Dms + R(SAC.corrective_ms[0], SAC.corrective_ms[1])) / 1000, to: target.slice() } : null;
        if (A >= D.blink.gaze_evoked_deg && rng() < D.blink.gaze_evoked_p) blinkStart('gaze_evoked', true);
      }
      say({ t: M.t, type: 'saccade', kind: kind, A: A * gain, Dms: Dms });
    }

    // ----------------------------------------------------------------- blinks
    function blinkStart(why, ignoreBlock) {
      var B = M.blink, minGap = D.blink.min_interval_ms / 1000 + B.extraGap;
      if (M.state === 'absent' || M.state === null || M.mods.eyes_closed) return false;
      if (why !== 'double' && M.t - B.lastT < minGap) return false;
      if (!ignoreBlock && M.t < B.blockUntil) return false;
      // never more than two blinks in any one-second window (no flashing at or above 3 Hz)
      if (M.t - B.prevT < 1.0) return false;
      var g = 1 + D.blink.fatigue_duration_gain * M.f;
      B.prevT = B.lastT; B.t0 = M.t; B.lastT = M.t; B.extraGap = 0;
      B.dur = [D.blink.close_ms * g / 1000, D.blink.hold_ms / 1000, D.blink.open_ms * g / 1000];
      say({ t: M.t, type: 'blink', why: why, dur: B.dur[0] + B.dur[1] + B.dur[2] });
      if (why === 'double') B.extraGap = 1.0 - D.blink.min_interval_ms / 1000;
      else if (rng() < D.blink.double_p) B.doubleAt = M.t + R(D.blink.double_gap_ms[0], D.blink.double_gap_ms[1]) / 1000;
      return true;
    }
    function blinkAmt() {
      var B = M.blink, d = M.t - B.t0, c = B.dur[0], hd = B.dur[1], o = B.dur[2];
      if (d < 0 || d > c + hd + o) return 0;
      if (d < c) return smooth(d / c);
      if (d < c + hd) return 1;
      return 1 - smooth((d - c - hd) / o);
    }

    // ----------------------------------------------------------------- breath
    function startProgram(name) {
      var p = PR[name]; if (!p) return;
      M.breath.prog = { name: name, segs: p.segments, i: 0, t0: M.t, v0: M.breath.b };
      say({ t: M.t, type: 'breath', name: name });
    }
    function oscValue(ph) {
      var fi = D.breath.inhale_frac;
      return ph < fi ? -Math.cos(Math.PI * ph / fi) : Math.cos(Math.PI * (ph - fi) / (1 - fi));
    }
    function stepBreath(spec) {
      var br = M.breath, Db = D.breath;
      var per = (spec.period_s || 4.4) * (1 + Db.fatigue_period_gain * M.f);
      var amp = (spec.amp === undefined ? 1 : spec.amp) * (1 + Db.fatigue_amp_gain * M.f);
      var k = 1 - Math.exp(-h / Db.period_tau_s);
      br.period += (per - br.period) * k; br.amp += (amp - br.amp) * k;
      br.phase = (br.phase + h / br.period) % 1;
      br.osc = oscValue(br.phase) * br.amp;
      var base = br.osc;
      if (M.state === 'speaking' && spec.mode === 'speech') {
        var voiced = M.env.ref > D.blink.phrase_env;
        if (!voiced) { if (br.pauseSince === null) br.pauseSince = M.t; } else br.pauseSince = null;
        if (br.pauseSince !== null && M.t - br.pauseSince >= spec.pause_ms / 1000) br.speech += (0.9 - br.speech) * (1 - Math.exp(-h / (spec.inhale_ms / 3000)));
        else br.speech = Math.max(-1, br.speech - h * 2 / spec.exhale_s);
        base = br.speech;
      } else { br.speech = br.b; br.pauseSince = null; }
      var prog = br.prog;
      if (prog) {
        var seg = prog.segs[prog.i], u = (M.t - prog.t0) / (seg.ms / 1000), v1, val;
        if (seg.hold || seg.shape === 'hold') { v1 = own(seg, 'to') ? seg.to : prog.v0; val = v1; }
        else { v1 = own(seg, 'delta') ? Math.min(1.4, prog.v0 + seg.delta) : seg.to; val = prog.v0 + (v1 - prog.v0) * smooth(u); }
        br.progVal = val;
        if (u >= 1) { prog.i++; prog.t0 = M.t; prog.v0 = v1; if (prog.i >= prog.segs.length) br.prog = null; }
        br.w = Math.min(1, br.w + h / (Db.blend_in_ms / 1000));
      } else br.w = Math.max(0, br.w - h / (Db.blend_out_ms / 1000));
      br.bPrev = br.b;
      br.b = base + (br.progVal - base) * br.w;
      br.bdot += ((br.b - br.bPrev) / h - br.bdot) * (1 - Math.exp(-h / 0.06));
      if (M.f > Db.sigh_f && (M.state === 'rest' || M.state === 'listening') && M.t >= br.nextSighT && !br.prog) {
        startProgram('sigh');
        br.nextSighT = M.t + R(Db.sigh_every_ms[0], Db.sigh_every_ms[1]) / 1000;
      }
    }

    // ----------------------------------------------------------------- policy
    function anchorFor(v) {
      if (M.mods.blind) return [0, MOD.blind.gaze.down_deg];
      if (v.focus) return degOfPoint(v.focus);
      return [0, 0];
    }
    function gammaDwell(meanMs, minMs) {
      var u1 = Math.max(1e-12, rng()), u2 = Math.max(1e-12, rng());
      return Math.max(minMs, -(meanMs / 2) * (Math.log(u1) + Math.log(u2))) / 1000;
    }
    function schedule(at, fn) { M.sched.push({ at: at, fn: fn }); }
    function setWant(kind) {
      M.fixPt = [M.anchor[0] + M.offset[0], M.anchor[1] + M.offset[1]];
      M.want = M.fixPt.slice(); M.wantKind = kind;
      // a new landing restarts the refixation clock, so a refixation never overrides it
      var g = ST[M.state] && ST[M.state].gaze;
      if (g && g.refix_mean_ms) M.nextRefixT = M.t + gammaDwell(g.refix_mean_ms, g.refix_min_ms);
    }
    function enterState(s) {
      var g = (ST[s] && ST[s].gaze) || { policy: 'none' };
      M.sched = []; M.awayUntil = -1;
      if (g.policy === 'avert') {
        var side = rng() < 0.5 ? -1 : 1, lat = R(g.latency_ms[0], g.latency_ms[1]);
        var off = [side * R(g.avert_side_deg[0], g.avert_side_deg[1]), -R(g.avert_up_deg[0], g.avert_up_deg[1])];
        schedule(M.t + lat / 1000, function () { M.offset = off; setWant('avert'); });
        schedule(M.t + (lat + g.reavert_after_ms) / 1000, function () {
          M.offset = [-M.offset[0] * R(0.6, 1.0), M.offset[1] * R(0.7, 1.1)]; setWant('avert');
        });
      } else if (g.policy === 'avert_return') {
        schedule(M.t + R(g.latency_ms[0], g.latency_ms[1]) / 1000, function () {
          if (Math.hypot(M.offset[0], M.offset[1]) < 1) M.offset = [(rng() < 0.5 ? -1 : 1) * R(6, 10), -R(3, 6)];
          else M.offset = [M.offset[0] * g.return_frac, M.offset[1] * g.return_frac];
          setWant('avert');
        });
      } else if (g.policy === 'contact') {
        schedule(M.t + R(g.latency_ms[0], g.latency_ms[1]) / 1000, function () { M.offset = [0, 0]; setWant('contact'); });
      } else if (g.policy === 'speaker') {
        schedule(M.t + R(80, 150) / 1000, function () { M.offset = [0, 0]; setWant('contact'); });
        M.nextAwayT = M.t + R(g.contact_first_ms[0], g.contact_first_ms[1]) / 1000;
      } else if (g.policy === 'focus') {
        M.offset = [0, 0]; if (M.anchor) setWant('land');
        if (g.away_every_ms) M.nextAwayT = M.t + R(g.away_every_ms[0], g.away_every_ms[1]) / 1000;
      }
      if (g.refix_mean_ms) M.nextRefixT = M.t + gammaDwell(g.refix_mean_ms, g.refix_min_ms);
      var spec = ST[s] && ST[s].breath;
      if (spec && spec.program) startProgram(spec.program);
      else if (s === 'speaking' && M.breath.prog && M.breath.prog.name === 'pre_speech_inhale') M.breath.prog = null;
      if (s === 'interrupted') M.swallowT0 = M.t;
      say({ t: M.t, type: 'enter', state: s });
    }
    function stepPolicy(v) {
      var g = (ST[M.state] && ST[M.state].gaze) || { policy: 'none' };
      var anchor = anchorFor(v);
      if (M.anchor === null) { M.anchor = anchor; setWant('land'); }
      else if (Math.hypot(anchor[0] - M.anchor[0], anchor[1] - M.anchor[1]) > 0.5) {
        M.anchor = anchor;
        schedule(M.t + R(120, 200) / 1000, function () { setWant('land'); });
      } else M.anchor = anchor;
      var due = [];
      for (var i = 0; i < M.sched.length; i++) if (M.t >= M.sched[i].at) due.push(i);
      for (var j = due.length - 1; j >= 0; j--) { var item = M.sched.splice(due[j], 1)[0]; item.fn(); }
      var ov = M.overlay;
      if (ov && ov.phase === 'wait' && M.t >= ov.at) {
        ov.phase = 'hold'; ov.until = M.t + ov.hold; ov.started = M.t;
        command(ov.target, ov.kind, ov.vel);
        say({ t: M.t, type: 'overlay_start', name: ov.kind, logT: ov.logT, age: ov.age });
        if (ov.kind === 'orient') {
          M.microInhibitUntil = M.t + R(D.orient.micro_inhibit_ms[0], D.orient.micro_inhibit_ms[1]) / 1000;
          M.microReboundUntil = M.microInhibitUntil + D.orient.rebound_ms / 1000;
          M.blink.blockUntil = M.t + D.orient.blink_block_ms / 1000;
        }
        M.auAdd.push({ t0: M.t, ms: OV[ov.kind].au_ms, add: OV[ov.kind].au_add });
      } else if (ov && ov.phase === 'hold' && M.t >= ov.until) { M.overlay = null; setWant('return'); }
      if (M.overlay && M.overlay.phase === 'hold') return;
      if (M.mods.eyes_closed || M.state === 'absent' || M.state === null) return;
      if (!M.overlay && (g.policy === 'focus' || g.policy === 'speaker') && (g.away_every_ms || g.away_ms)) {
        var awayMs = g.away_hold_ms || g.away_ms, everyMs = g.away_every_ms || g.back_ms;
        if (M.awayUntil < 0 && M.t >= M.nextAwayT) {
          M.offset = [(rng() < 0.5 ? -1 : 1) * R(g.away_deg[0], g.away_deg[1]), R(1, 3)]; setWant('away');
          M.awayUntil = M.t + R(awayMs[0], awayMs[1]) / 1000;
        } else if (M.awayUntil >= 0 && (M.t >= M.awayUntil || (g.policy === 'speaker' && M.pause.refFired))) {
          M.awayUntil = -1; M.offset = [0, 0]; setWant('back');
          M.nextAwayT = M.t + R(everyMs[0], everyMs[1]) / 1000;
        }
      }
      if (g.refix_mean_ms && !M.overlay && M.t >= M.nextRefixT) {
        if (!M.mods.blind) {
          var r = g.refix_radius_deg * Math.sqrt(rng()), a = 2 * Math.PI * rng();
          M.want = [M.fixPt[0] + r * Math.cos(a), M.fixPt[1] + r * Math.sin(a)]; M.wantKind = 'refix';
        }
        M.nextRefixT = M.t + gammaDwell(g.refix_mean_ms, g.refix_min_ms);
      }
      var busy = M.sacc && M.t < M.sacc.t0 + M.sacc.Dms / 1000;
      if (Math.hypot(M.want[0] - M.pgoal[0], M.want[1] - M.pgoal[1]) >= SAC.min_amp_deg && M.t - M.lastSaccT >= 0.12 && !busy)
        command(M.want, M.wantKind, 1);
    }
    function stepMicro() {
      var rate = (ST[M.state] && ST[M.state].micro_hz) || 0;
      if (M.state === 'absent' || M.state === null || M.mods.eyes_closed) rate = 0;
      else if (M.mods.blind) rate = 0.5;
      if (M.t < M.microInhibitUntil) rate = 0; else if (M.t < M.microReboundUntil) rate *= D.orient.rebound_gain;
      if (rate <= 0 || M.t - M.lastSaccT < D.microsaccade.refractory_ms / 1000) return;
      if (rng() < rate * h) {
        var A = R(D.microsaccade.amp_deg[0], D.microsaccade.amp_deg[1]) * (1 + D.microsaccade.fatigue_amp_gain * M.f);
        var ang = rng() < D.microsaccade.horizontal_bias ? (rng() < 0.5 ? 0 : Math.PI) + R(-0.35, 0.35) : 2 * Math.PI * rng();
        var base = M.overlay && M.overlay.phase === 'hold' ? M.overlay.target : M.pgoal;
        command([base[0] + A * Math.cos(ang), base[1] + A * Math.sin(ang)], 'micro', 1);
      }
    }
    function stepEyeHead() {
      if (M.headCmd && M.t >= M.headCmd.at) { M.Ht = M.headCmd.to; M.headCmd = null; }
      if (M.corrective && M.t >= M.corrective.at) { var c = M.corrective; M.corrective = null; command(c.to, 'corrective', 1); }
      var hw = 2 * Math.PI * D.groups.head.hz, hz = D.groups.head.zeta;
      var pitchAdd = (MOD.fatigue.head_pitch_deg_per_f || 0) * M.f;
      for (var i = 0; i < 2; i++) {
        var ht = M.Ht[i] + (i === 1 ? pitchAdd : 0);
        M.Hv[i] += (hw * hw * (ht - M.H[i]) - 2 * hz * hw * M.Hv[i]) * h;
        M.H[i] += M.Hv[i] * h;
      }
      if (M.sacc && M.t > M.sacc.until) {
        say({ t: M.t, type: 'saccade_end', kind: M.sacc.kind, peakV: M.sacc.peakV, A: M.sacc.A, t0: M.sacc.t0 });
        M.sacc = null;
      }
      var w = M.sacc ? M.eyeW : 2 * Math.PI * SAC.fixation_hz, z = M.sacc ? M.eyeZ : SAC.fixation_zeta;
      var et = [clamp(M.G[0] - M.H[0], -SAC.eye_range_deg[0], SAC.eye_range_deg[0]),
        clamp(M.G[1] - M.H[1], -SAC.eye_range_deg[1], SAC.eye_range_deg[1])];
      for (var j = 0; j < 2; j++) {
        M.Ev[j] += (w * w * (et[j] - M.E[j]) - 2 * z * w * M.Ev[j]) * h;
        M.E[j] += M.Ev[j] * h;
      }
      if (M.sacc) { var sp = Math.hypot(M.Ev[0] + M.Hv[0], M.Ev[1] + M.Hv[1]); if (sp > M.sacc.peakV) M.sacc.peakV = sp; }
      var dt = D.drift.tau_s, sg = D.drift.sigma_deg, still = M.state === 'absent' || M.mods.eyes_closed;
      for (var q = 0; q < 2; q++) M.drift[q] += -M.drift[q] * h / dt + (still ? 0 : sg * Math.sqrt(2 * h / dt) * gauss());
    }

    // ----------------------------------------------------------------- AUs
    function auTargets(v) {
      var a, s = ST[M.state] || {}, base = s.au || {};
      for (a in tgt) tgt[a] = neutral(a);
      for (a in base) if (own(tgt, a)) tgt[a] = base[a];
      if (M.f > 0) for (a in MOD.fatigue.au_per_f) if (own(tgt, a)) tgt[a] += MOD.fatigue.au_per_f[a] * M.f;
      for (var i = M.auAdd.length - 1; i >= 0; i--) {
        var o = M.auAdd[i], u = (M.t - o.t0) * 1000;
        if (u > o.ms + 200) { M.auAdd.splice(i, 1); continue; }
        var w = smooth(u / 60) * (1 - smooth((u - o.ms) / 200));
        for (a in o.add) if (own(tgt, a)) tgt[a] += o.add[a] * w;
      }
      if (M.swallowT0 !== null) {
        var sw = PR.swallow, us = (M.t - M.swallowT0) * 1000;
        if (us > sw.duration_ms + 300) M.swallowT0 = null;
        else {
          var wsw = us <= sw.duration_ms - 100 ? 1 : 1 - smooth((us - (sw.duration_ms - 100)) / 400);
          var vals = {};
          for (var kk = 0; kk < sw.keys.length; kk++) if (sw.keys[kk].ms <= us) for (a in sw.keys[kk].au) vals[a] = sw.keys[kk].au[a];
          for (a in vals) if (own(tgt, a)) tgt[a] += (vals[a] - tgt[a]) * wsw;
        }
      }
      if (M.state === 'speaking' && s.jaw) {
        tgt.AU25 = s.jaw.au25_base + s.jaw.au25_gain * M.env.ref;
        tgt.AU26 = s.jaw.au26_gain * M.env.ref;
      }
      if (M.mods.eyes_closed) for (a in MOD.eyes_closed.au_set) tgt[a] = MOD.eyes_closed.au_set[a];
      var tilt = 0;
      if (M.state === 'listening' && v.focus && s.tilt_toward_focus && M.anchor) tilt = s.tilt_toward_focus * Math.sign(M.anchor[0]);
      M.tilt += (tilt - M.tilt) * (1 - Math.exp(-h / 0.4));
      tgt.H_TILT = 0.5 + M.tilt;
      tgt.PRESENCE = M.state === 'absent' || M.state === null ? 0 : 1;
      for (a in tgt) tgt[a] = clamp(tgt[a], 0, 1);
    }
    function stepSprings() {
      var jawFast = M.swallowT0 !== null && (M.t - M.swallowT0) < 0.3;
      for (var i = 0; i < AUS.length; i++) {
        var a = AUS[i];
        if (a === 'H_TURN' || a === 'H_UPDN') continue;
        var g = D.groups[groupOf[a]], hz = jawFast && groupOf[a] === 'jaw' ? (g.interrupt_hz || g.hz) : g.hz;
        var w = 2 * Math.PI * hz;
        auv[a] += (w * w * (tgt[a] - au[a]) - 2 * g.zeta * w * auv[a]) * h;
        au[a] += auv[a] * h;
        if (au[a] < rawMin) rawMin = au[a];
        if (au[a] > rawMax) rawMax = au[a];
      }
    }
    function envNorm(db, floor, ceil) { return db === null || db === undefined ? 0 : clamp((db - floor) / (ceil - floor), 0, 1); }
    function stepEnv(v) {
      var at = D.envelope.attack_ms / 1000, rl = D.envelope.release_ms / 1000;
      var micOk = v.mic.avail === 'fresh' || v.mic.avail === 'fresh_lo';
      M.env.micAbsent = !micOk;
      var mt = micOk ? envNorm(v.mic.db, P.mic_floor_db, P.mic_ceil_db) : 0;
      var rt = micOk && v.ref.playing ? envNorm(v.ref.db, P.ref_floor_db, P.ref_ceil_db) : 0;
      M.env.mic += (mt - M.env.mic) * (1 - Math.exp(-h / (mt > M.env.mic ? at : rl)));
      M.env.ref += (rt - M.env.ref) * (1 - Math.exp(-h / (rt > M.env.ref ? at : rl)));
      var pz = M.pause, Db = D.blink;
      if (M.env.mic < Db.pause_env) { if (pz.micSince === null) { pz.micSince = M.t; pz.micFired = false; } }
      else pz.micSince = null;
      var micPause = pz.micSince !== null && !pz.micFired && M.t - pz.micSince >= Db.pause_min_ms / 1000;
      if (micPause) pz.micFired = true;
      if (M.env.ref < Db.phrase_env) { if (pz.refSince === null) { pz.refSince = M.t; pz.refFired = false; } }
      else { pz.refSince = null; pz.refFired = false; }
      var refPause = pz.refSince !== null && !pz.refFired && M.t - pz.refSince >= Db.phrase_min_ms / 1000;
      if (refPause) pz.refFired = true;
      return { micPause: micPause && micOk, refPause: refPause };
    }

    function step(v, newLog) {
      M.t += h;
      M.mods = v.mods;
      var fT = v.mods.fatigue && v.body && v.body.f !== null && v.body.f !== undefined ? v.body.f : 0;
      M.f += (fT - M.f) * (1 - Math.exp(-h / D.fatigue_tau_s));
      if (v.state !== M.state) { M.state = v.state; enterState(v.state); }
      for (var i = 0; i < newLog.length; i++) {
        var e = newLog[i];
        if (e.kind !== 'overlay') continue;
        if (e.name === 'orient' || e.name === 'glance') {
          var age = e.name === 'orient' && isNum(e.age_ms) ? e.age_ms : 0;
          var lat = e.name === 'orient' ? Math.max(D.orient.min_latency_ms, R(D.orient.latency_ms[0], D.orient.latency_ms[1]) - age)
            : R(D.glance.latency_ms[0], D.glance.latency_ms[1]);
          var holdR = e.name === 'orient' ? (M.state === 'listening' ? D.orient.hold_listening_ms : D.orient.hold_ms) : D.glance.hold_ms;
          M.overlay = { kind: e.name, phase: 'wait', at: e.T / 1000 + lat / 1000, target: degOfPoint({ x: e.x, y: e.y }),
            hold: R(holdR[0], holdR[1]) / 1000, vel: e.name === 'glance' ? SAC.endogenous_velocity_scale : 1, logT: e.T, age: age };
        } else if (e.name === 'stir') {
          M.auAdd.push({ t0: M.t, ms: OV.stir.au_ms, add: OV.stir.au_add });
          M.tilt += OV.stir.tilt_kick;
          say({ t: M.t, type: 'stir' });
        }
      }
      var pauses = stepEnv(v);
      stepBreath((ST[M.state] && ST[M.state].breath) || { period_s: 4.4, amp: 1 });
      stepPolicy(v);
      stepMicro();
      stepEyeHead();
      var Bk = M.blink, st = ST[M.state] || {};
      if (Bk.doubleAt !== null && M.t >= Bk.doubleAt) { Bk.doubleAt = null; blinkStart('double', true); }
      var rate = (st.blink_per_min || 0) / 60 * (1 + D.blink.fatigue_rate_gain * M.f);
      if (M.state === 'listening' && !M.env.micAbsent && M.env.mic > D.blink.pause_env) rate *= st.blink_speech_suppress || 1;
      if (rate > 0 && rng() < rate * h) blinkStart('spont', false);
      if (pauses.micPause && M.state === 'listening' && rng() < (st.blink_pause_p || 0)) blinkStart('pause', false);
      if (pauses.refPause && M.state === 'speaking' && rng() < (st.blink_phrase_p || 0)) blinkStart('phrase', false);
      auTargets(v);
      stepSprings();
      M.presence = au.PRESENCE;
    }

    function read() {
      var out = {};
      for (var a in au) out[a] = clamp(au[a], 0, 1);
      out.E_X = 0.5 + 0.5 * clamp((M.E[0] + M.drift[0]) / SAC.eye_range_deg[0], -1, 1);
      out.E_Y = 0.5 + 0.5 * clamp((M.E[1] + M.drift[1]) / SAC.eye_range_deg[1], -1, 1);
      out.H_TURN = 0.5 + 0.5 * clamp(M.H[0] / SAC.head_range_deg[0], -1, 1);
      out.H_UPDN = 0.5 - 0.5 * clamp(M.H[1] / SAC.head_range_deg[1], -1, 1);
      return { t: M.t, state: M.state, au: out, blink: blinkAmt(), breath: M.breath.b, breathDot: M.breath.bdot,
        gaze: [M.H[0] + M.E[0] + M.drift[0], M.H[1] + M.E[1] + M.drift[1]], eye: [M.E[0] + M.drift[0], M.E[1] + M.drift[1]],
        head: [M.H[0], M.H[1]], env: { mic: M.env.mic, ref: M.env.ref, micAbsent: M.env.micAbsent }, f: M.f,
        presence: M.presence, saccading: !!M.sacc, overlay: M.overlay ? M.overlay.kind : null, mods: M.mods };
    }
    return { step: step, read: read, events: function () { return M.events; }, h: h,
      rawRange: function () { return [rawMin, rawMax]; } };
  }

  // ------------------------------------------------------------ the driver
  // Used by both pages and by the checker: engine ticks (10 ms) and motion sub-steps (h)
  // advance together in replay time, so the output never depends on the frame rate.
  function createPlayer(table, records, seed) {
    var eng = createEngine(table), mot = createMotion(table, seed), seen = 0, n = 0, h = mot.h;
    eng.reset(records);
    function stepOnce() {
      n++;
      var t = n * h;
      eng.stepTo(Math.floor(t * 1000 + 1e-9));
      var L = eng.log(), fresh = L.slice(seen);
      seen = L.length;
      mot.step(eng.view(), fresh);
    }
    function advance(toS) { while ((n + 1) * h <= toS + 1e-12) stepOnce(); }
    return { advance: advance, stepOnce: stepOnce, engine: eng, motion: mot, time: function () { return n * h; } };
  }
  function simulate(table, records, opts) {
    opts = opts || {};
    var endMs = opts.end_ms || (records.length ? records[records.length - 1].t_ms + 2000 : 1000);
    if (!opts.motion) {
      var eng = createEngine(table); eng.reset(records); eng.stepTo(endMs);
      return { log: eng.log().map(logLine) };
    }
    var pl = createPlayer(table, records, opts.seed || 1), samples = [], every = opts.sample_hz ? 1 / opts.sample_hz : 0, nextS = 0;
    var auKeys = opts.sample_aus || ['AU25', 'AU26', 'AU24', 'AU43_L', 'AU5_L'];
    while (pl.time() * 1000 < endMs) {
      pl.stepOnce();
      if (!every) continue;
      var o = pl.motion.read();
      if (o.t + 1e-9 >= nextS) {
        nextS += every;
        var row = { t: +o.t.toFixed(4), state: o.state, blink: +o.blink.toFixed(4), breath: +o.breath.toFixed(4),
          gx: +o.gaze[0].toFixed(3), gy: +o.gaze[1].toFixed(3), hx: +o.head[0].toFixed(3), env_ref: +o.env.ref.toFixed(4),
          env_mic: +o.env.mic.toFixed(4), f: +o.f.toFixed(4), presence: +o.presence.toFixed(4) };
        for (var i = 0; i < auKeys.length; i++) row[auKeys[i]] = +o.au[auKeys[i]].toFixed(4);
        samples.push(row);
      }
    }
    return { log: pl.engine.log().map(logLine), events: pl.motion.events(), samples: samples, au_raw_range: pl.motion.rawRange() };
  }
  // A long motion run at a fixed state with synthetic envelopes, for rate statistics.
  function soak(table, seed, cfg) {
    var mot = createMotion(table, seed), h = mot.h, n = Math.round(cfg.seconds / h);
    var focus = cfg.focus === undefined ? { x: 0.46, y: 0.42, zoom: 2 } : cfg.focus;
    for (var i = 0; i < n; i++) {
      var t = (i + 1) * h, micDb = -58, refDb = -95, playing = false;
      if (cfg.mic === 'speech') { var c = t % 3.6; micDb = c < 3.0 ? -58 + 36 * (0.35 + 0.65 * Math.abs(Math.sin(Math.PI * 4.3 * t))) : -58; }
      if (cfg.ref === 'speech') { var c2 = t % 4.2; playing = true; refDb = c2 < 3.6 ? -60 + 46 * (0.35 + 0.65 * Math.abs(Math.sin(Math.PI * 4.6 * t))) : -60; }
      mot.step({ state: cfg.state, mods: { eyes_closed: false, blind: false, deaf: false, fatigue: !!cfg.f },
        focus: focus, body: { f: cfg.f || null }, mic: { avail: 'fresh', db: micDb },
        ref: { avail: 'fresh', db: refDb, playing: playing } }, []);
    }
    return { events: mot.events(), seconds: cfg.seconds, au_raw_range: mot.rawRange() };
  }

  var api = { VERSION: VERSION, parseNdjson: parseNdjson, createEngine: createEngine, createMotion: createMotion,
    createPlayer: createPlayer, simulate: simulate, soak: soak, logLine: logLine, mainSeqMs: mainSeqMs,
    mulberry32: mulberry32, clamp: clamp, smooth: smooth };
  root.PresenceCore = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
