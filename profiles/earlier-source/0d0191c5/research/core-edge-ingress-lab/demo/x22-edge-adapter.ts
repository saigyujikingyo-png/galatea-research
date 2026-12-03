/** DEMO FIXTURE ADAPTER (edge side, not for Core): turns a recorded voice-local run (experiment 22, label_ns
 * x22-shell-v0, interface v0.2 + 11-07 fields) into interface v0.3 records, and collects the fixture material the
 * dev checks need. Core receives only the v0.3 records; everything else stays in dev stores or in RAM for the
 * leak scans. Every conformance gap the adapter has to bridge is counted in `gaps` (PORTING.md §边缘原型差异). */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { HeardRecord, TextArrivalRecord } from '../src/edge-percept-contract.ts';

export type TimelineItem = Readonly<{ t: number; record: HeardRecord | TextArrivalRecord }>;
export type DeviceItem = Readonly<{ device: 'chat' | 'mail'; item: string; text: string }>;
export type FixtureTruth = Readonly<{ seq: number; role: 'user' | 'party' | 'unknown'; fixture: string; truth: string | null; retained: boolean }>;
export type AdaptedRun = Readonly<{
  body_id: string; session: string; timeline: readonly TimelineItem[]; devices: ReadonlyMap<string, DeviceItem>;
  truths: readonly FixtureTruth[]; thirdPartyTexts: readonly string[]; interventions: readonly Record<string, unknown>[];
  gaps: Readonly<Record<string, number>>;
}>;

type Json = Record<string, unknown>;
const readJsonl = (path: string): Json[] =>
  // @boundary in DEV_BYPASS demo.read-fixture-run
  readFileSync(path, 'utf8').split('\n').filter(l => l.trim() !== '').map(l => JSON.parse(l) as Json);
// @boundary in DEV_BYPASS demo.read-fixture-run
const readJson = (path: string): unknown => JSON.parse(readFileSync(path, 'utf8'));

export function adaptX22Run(runDir: string, transcriptFiles: readonly string[]): AdaptedRun {
  const events = readJsonl(join(runDir, 'app', 'events.jsonl')); // @boundary in DEV_BYPASS demo.read-fixture-run
  const script = readJson(join(runDir, 'shell_script.json')) as Json[]; // @boundary in DEV_BYPASS demo.read-fixture-run
  // Intervention records are read only to prove they never reach her prompt (G-2); nothing else uses them.
  const interventions = readJsonl(join(runDir, 'app', 'operator_interventions.jsonl')); // @boundary in DEV_BYPASS demo.read-fixture-run
  const transcripts = new Map<string, string>();
  // @boundary in DEV_BYPASS demo.read-fixture-run
  for (const file of transcriptFiles) for (const row of readJson(file) as Json[]) transcripts.set(String(row.file), String(row.text));
  const gaps: Record<string, number> = {};
  const gap = (name: string) => { gaps[name] = (gaps[name] ?? 0) + 1; };
  const timeline: TimelineItem[] = [];
  const firstReport = events.find(e => e.report !== undefined)?.report as Json | undefined;
  if (firstReport === undefined) throw new Error('FIXTURE_WITHOUT_REPORTS');
  let body_id = String(firstReport.body_id), session = String(firstReport.session);

  const heardRecord = (rep: Json, retainedText: boolean): HeardRecord => {
    body_id = String(rep.body_id); session = String(rep.session);
    if ('retained' in rep) gap('retained:boolean (v0.3: retain: text|event_only)');
    if ('level_db' in rep || 'asr_s' in rep) gap('telemetry fields in the report (level_db, asr_s) — must stay at the edge');
    const addressed = rep.addressed as Json;
    if ('cues' in addressed) gap('addressed.cues (not in v0.3; dev diagnostics)');
    const spk = rep.speaker_hyp as Json | null;
    let speaker_hyp: HeardRecord['speaker_hyp'] = null;
    if (spk !== null) {
      gap('speaker_hyp {voice,new_voice,alternatives} (v0.3: {label, confidence} or null)');
      if (spk.voice === null || spk.voice === undefined) gap('speaker_hyp {voice:null, confidence:0} instead of null');
      else speaker_hyp = { label: String(spk.voice), confidence: Number(spk.confidence) };
    }
    const affect = rep.affect_other as Json | null;
    if (affect && 'emotion' in affect) gap('affect_other.emotion (v0.3 decoder: affect_other.label)');
    if (!('stage' in rep)) gap('no stage/segment: partial hypotheses never reach Core');
    if (!('iface' in rep)) gap('no interface version tag');
    return {
      iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id, session, seq: Number(rep.seq),
      artifact: rep.artifact as HeardRecord['artifact'], label_ns: String(rep.label_ns), calib: rep.calib as HeardRecord['calib'],
      t_start: Number(rep.t_start), t_end: Number(rep.t_end), clock: String(rep.clock), clock_unc: Number(rep.clock_unc),
      valid_until: rep.valid_until === null ? null : Number(rep.valid_until), stage: 'final', segment: null,
      content: retainedText ? String(rep.content) : null, confidence: retainedText ? Number(rep.confidence) : null,
      alternatives: retainedText ? (rep.alternatives as Json[]).map(a => ({ content: String(a.content), confidence: Number(a.confidence) })) : [],
      lang: rep.lang === null ? null : String(rep.lang),
      affect_other: affect === null ? null : { label: String(affect.emotion ?? affect.label), calibrated: Boolean(affect.calibrated) },
      events: Array.isArray(rep.events) ? (rep.events as unknown[]).map(String) : [],
      track_id: rep.track_id === null ? null : String(rep.track_id), speaker_hyp,
      addressed: { value: addressed.value as 'to_her' | 'other' | 'unknown', confidence: Number(addressed.confidence) },
      retain: retainedText ? 'text' : 'event_only', self_output: Boolean(rep.self_output), raw_ref: null,
    };
  };

  // Message bodies live on the edge devices (the chat tool and the letter box), never in Core until she reads.
  const chatTexts = script.filter(s => typeof s.text === 'string').map(s => String(s.text));
  const letterTexts = script.filter(s => typeof s.letter === 'string').map(s => String(s.letter));
  const devices = new Map<string, DeviceItem>();
  let chatIndex = 0, letterIndex = 0;
  const simUsers: Json[] = [];
  const recordsBySeq: { seq: number; t_start: number; t_end: number; retained: boolean }[] = [];
  for (const e of events) {
    switch (e.ev) {
      case 'turn_end': case 'short_end': case 'speech_other': {
        const rep = e.report as Json;
        const retained = e.ev !== 'speech_other' && rep.retained === true;
        const record = heardRecord(rep, retained);
        timeline.push({ t: record.t_end, record });
        recordsBySeq.push({ seq: record.seq, t_start: record.t_start, t_end: record.t_end, retained });
        break;
      }
      case 'arrival': {
        const item = String(e.ref), letter = e.what === 'letter';
        const text = letter ? letterTexts[letterIndex++] : chatTexts[chatIndex++];
        if (text === undefined) throw new Error('FIXTURE_DEVICE_TEXT_MISSING');
        devices.set(item, { device: letter ? 'mail' : 'chat', item, text });
        gap('arrival {ref, what, units} (v0.3: kind text_arrival with device, sender_label, coarse time)');
        const units = Number(e.units);
        // A closed letter shows no length until opened (as in the prototype); its size stays null.
        timeline.push({ t: Number(e.t), record: { iface: EDGE_IFACE, kind: 'text_arrival', body_id, session, seq: 50_000 + devices.size,
          device: letter ? 'mail' : 'chat', item, sender_label: null, t_arrival: Number(e.t), clock: 'edge-mono',
          size: letter ? null : units < 30 ? 'short' : units < 120 ? 'medium' : 'long' } });
        break;
      }
      case 'letter_notice': gap('letter_notice carries transport refs {clientMessageId, transport}'); break;
      case 'text_in': case 'sim_letter': if (e.sender !== undefined) gap('sim sender label is the operator view ("你"), not a displayed contact label'); break;
      case 'sim_user': simUsers.push(e); break;
      default: break;
    }
  }
  // Dev truth: which fixture clip each heard segment came from. Third-party clips keep no words, even here.
  const truths: FixtureTruth[] = [], thirdPartyTexts: string[] = [];
  for (const u of simUsers) {
    const on = Number(u.speech_on), off = Number(u.speech_off), wav = String(u.wav);
    const role = u.role === 'user' ? 'user' : u.role === 'party' ? 'party' : 'unknown';
    const transcript = transcripts.get(wav) ?? null;
    if (role !== 'user' && transcript !== null) thirdPartyTexts.push(transcript);
    for (const r of recordsBySeq) if (r.t_start < off + 0.2 && r.t_end > on - 0.2)
      truths.push({ seq: r.seq, role, fixture: wav, truth: r.retained && role === 'user' ? transcript : null, retained: r.retained });
  }
  timeline.sort((a, b) => a.t - b.t);
  return Object.freeze({ body_id, session, timeline: Object.freeze(timeline), devices, truths: Object.freeze(truths),
    thirdPartyTexts: Object.freeze(thirdPartyTexts), interventions: Object.freeze(interventions), gaps: Object.freeze(gaps) });
}
