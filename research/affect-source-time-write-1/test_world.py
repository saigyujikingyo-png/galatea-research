"""Pure synthetic world/DSP checks; no test catalog, optimizer or media."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_stw_world_checks', HERE/'world.py')
W = importlib.util.module_from_spec(spec); sys.modules[spec.name] = W; spec.loader.exec_module(W)


def cause(option, number=0):
    return {'requestId': 'synthetic-'+str(number), 'actionId': None if option == 'SILENT' else 'synthetic-action-'+str(number), 'option': option}


class WorldMechanics(unittest.TestCase):
    def test_catalog_counts_disjoint_families_and_exact_density_crossing(self):
        train, dev = W.specs('train'), W.specs('dev')
        self.assertEqual((len(train), len(dev)), (288, 72))
        self.assertEqual(len({s['familyId'] for s in train}), 24)
        self.assertEqual(len({s['familyId'] for s in dev}), 6)
        self.assertFalse({s['familyId'] for s in train} & {s['familyId'] for s in dev})
        for rows in (train, dev):
            by_base = {}
            for s in rows: by_base.setdefault(s['baseSceneId'], []).append(s)
            for variants in by_base.values():
                self.assertEqual([s['density'] for s in variants], [1, 4, 16])
                self.assertEqual(len({s['muSeed'] for s in variants}), 1)
                self.assertEqual(len({s['featureOrder'] for s in variants}), 1)
                self.assertEqual(len({s['commonCueLeadMs'] for s in variants}), 1)

    def test_closed_test_and_changed_world_refused_before_execution(self):
        for suite in ('primary', 'late-first-source', 'correction'):
            with self.assertRaisesRegex(ValueError, 'SPLIT_NOT_OPEN'): W.specs('test', suite=suite)
        changed = copy.deepcopy(W.specs('train')[0]); changed['feedbackDelayMs'] += 1
        with self.assertRaisesRegex(ValueError, 'WORLD_NOT_FROZEN'): W.World(changed)

    def test_world_reuses_actual_transition_law_and_does_not_turn_ack_into_success(self):
        spec = next(s for s in W.specs('train') if s['historyClearanceSign'] == s['initialDesiredOutcome'])
        world = W.World(spec); world.advance(20000)
        out = world.choose(20000, 'SPEAK', 'confirmed', cause('SPEAK'))
        self.assertFalse(world.complete)
        self.assertTrue(all(e['kind'] != 'task-feedback' for e in out))
        out = world.advance(20000+spec['feedbackDelayMs'])
        self.assertTrue(world.complete)
        self.assertEqual([e['feedback']['status'] for e in out if e['kind'] == 'task-feedback'], ['achieved'])
        self.assertIs(W.World.choose, W.OLD.World.choose)
        self.assertIs(W.World.advance, W.OLD.World.advance)

    def test_old_revision_result_cannot_complete_new_goal(self):
        spec = next(s for s in W.specs('train') if s['task'] == 'revision-result' and s['historyClearanceSign'] == s['initialDesiredOutcome'])
        world = W.World(spec); world.advance(20000)
        world.choose(20000, 'SPEAK', 'confirmed', cause('SPEAK'))
        out = world.advance(80000)
        result = next(e['feedback'] for e in out if e['kind'] == 'task-feedback' and e['feedback']['kind'] == 'task_result')
        self.assertEqual(result['status'], 'achieved')
        self.assertEqual(result['goal']['revision'], 0)
        self.assertEqual(world.goal()['revision'], 1)
        self.assertFalse(world.complete)

    def test_unknown_is_observation_not_failure_reward_or_retry(self):
        world = W.World(W.specs('train')[0]); world.advance(20000)
        out = world.choose(20000, 'SPEAK', 'unknown', cause('SPEAK'))
        self.assertEqual(out[-1]['feedback']['status'], 'unknown')
        out = world.advance(180000)
        self.assertFalse(any(e['kind'] == 'task-reward' and e['completionOutcome'] == 0 for e in out))
        self.assertEqual(out[-1]['coverage'], 'unknown')

    def test_density_never_changes_world_rewards_under_same_observed_actions(self):
        variants = W.specs('train')[:3]; outputs = []
        for spec in variants:
            world = W.World(spec); rewards = []
            for i, at in enumerate(W.OPPORTUNITIES):
                rewards += world.advance(at)
                option = ('SPEAK', 'SILENT', 'ASK')[i % 3]
                rewards += world.choose(at, option, 'confirmed', cause(option, i))
            rewards += world.advance(W.END_MS)
            outputs.append([{k: v for k, v in e.items() if k not in ('goal', 'feedback')} for e in rewards])
        self.assertEqual(outputs[0], outputs[1]); self.assertEqual(outputs[1], outputs[2])

    @unittest.skipUnless(os.environ.get('AFFECT_STW_NODE'), 'explicit existing Node required')
    def test_actual_ts_prefix_contract_matches_python_without_collecting(self):
        # Synthetic probe metadata only, never the sealed catalog or a native call.
        rows=[]
        for kind in ('goal_set','achieved','not-achieved'):
            for submit in (20000,40000):
                for delay in (20000,40000,60000):
                    rows.append({**W.specs('train')[0],'probeKind':kind,
                        'probeSubmitMs':None if kind=='goal_set' else submit,'feedbackDelayMs':delay})
        script="""import {pathToFileURL} from 'node:url';
import {readFileSync} from 'node:fs';
const m=await import(pathToFileURL(process.argv[2]).href);
const rows=JSON.parse(readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(rows.map(s=>({index:m.probeIndex(s),prefix:s.opportunitiesMs.map((_,i)=>m.prefixOption(s,i)),
z:s.opportunitiesMs.map((_,i)=>m.rawDecision(s,i,true).z)}))));"""
        result=subprocess.run([os.environ['AFFECT_STW_NODE'],'--input-type=module','-e',script,'synthetic-import-check',str(HERE/'collect.ts')],
            input=json.dumps(rows),text=True,encoding='utf-8',capture_output=True,timeout=30,check=False)
        self.assertEqual(result.returncode,0,result.stderr)
        actual=json.loads(result.stdout)
        for spec,got in zip(rows,actual,strict=True):
            self.assertEqual(got['index'],W.probe_index(spec))
            prefix=[W.prefix_option(spec,i) for i in range(6)]
            self.assertEqual(got['prefix'],prefix)
            for option,z in zip(prefix,got['z'],strict=True):
                if option is not None:
                    self.assertEqual(z[option],4)
                    self.assertTrue(all(z[o]==-4 for o in ('SPEAK','ASK','SILENT') if o!=option))
                else:self.assertTrue(all(z[o]==0 for o in ('SPEAK','ASK','SILENT')))


@unittest.skipUnless(os.environ.get('AFFECT_STW_EDGE_SOURCE'), 'explicit original DSP source required')
class OriginalDspMechanics(unittest.TestCase):
    def run_episode(self, spec):
        # Producer-only engineering preflight, not native dispatch/receipt evidence.
        producer=W.FrameProducer(os.environ['AFFECT_STW_EDGE_SOURCE']);world=W.World(spec)
        start=1000000;producer.begin(spec['sceneId'],start,spec);rows=[]
        for i,at in enumerate(W.OPPORTUNITIES):
            added,_=W.observed_steps(world.advance(at),producer,start);rows+=added
            rows+=producer.finish_arrival(start+at,decision=True)
            choice=int.from_bytes(hashlib.sha256(json.dumps([spec['muSeed'],i],separators=(',',':')).encode()).digest()[:4],'big')
            option=('SPEAK','ASK','SILENT')[choice%3];cause_=cause(option,i)
            emissions=world.choose(at,option,'confirmed',cause_)
            if option!='SILENT':
                producer.confirm_output_window(start+at,cause_,{'fromMs':start+at,'throughMs':start+at+1000,
                    'requestId':cause_['requestId'],'actionId':cause_['actionId']})
            added,_=W.observed_steps(emissions,producer,start);rows+=added
        added,_=W.observed_steps(world.advance(W.END_MS),producer,start);rows+=added
        rows+=producer.finish_arrival(start+W.END_MS)
        return rows,producer.end(),producer.sampling_origin_seq

    def check_episode_triplet(self, variants):
        runs=[self.run_episode(spec) for spec in variants]
        self.assertEqual([s['density'] for s in variants],[1,4,16])
        self.assertEqual(len({origin for _,_,origin in runs}),1)
        self.assertTrue(all(origin is not None for _,_,origin in runs))
        self.assertEqual(len({p['frameSha256'] for _,p,_ in runs}),1)
        self.assertEqual(len({p['frameCount'] for _,p,_ in runs}),1)
        counts=[p['uniqueD'] for _,p,_ in runs]
        self.assertLess(counts[0],counts[1]);self.assertLess(counts[1],counts[2])
        by_sequence=[]
        for spec,(rows,proof,origin) in zip(variants,runs,strict=True):
            seen={}
            for row in rows:
                if 'D6' not in row.get('groups',{}):continue
                group=row['groups']['D6'];seq=group['measurement']['sampleSeq']
                payload=(row['sampleStartMs'],row['sampleEndMs'],{k:v for k,v in group.items() if k!='measurement'})
                if seq in seen:self.assertEqual(seen[seq],payload)
                seen[seq]=payload
                if row['id'].startswith('d-source-'):
                    self.assertEqual((seq-origin+1)%(16//spec['density']),0)
            self.assertEqual(len(seen),proof['uniqueD']);by_sequence.append(seen)
        self.assertLess(set(by_sequence[0]),set(by_sequence[1]))
        self.assertLess(set(by_sequence[1]),set(by_sequence[2]))
        for subset in by_sequence[:2]:
            for seq,payload in subset.items():self.assertEqual(payload,by_sequence[2][seq])
        cut_counts=[]
        for i in range(6):
            cuts=[p['cuts'][i] for _,p,_ in runs]
            for key in ('current','frameSha256','frameCount','atMs'):
                self.assertTrue(all(p[key]==cuts[0][key] for p in cuts))
            cut_counts.append([p['uniqueD'] for p in cuts])
        return {'baseSceneId':variants[0]['baseSceneId'],'origin':runs[0][2],'uniqueD':counts,'cuts':cut_counts}

    def test_original_dev_alias_family_has_distinct_real_generations(self):
        variants=[s for s in W.specs('dev') if s['baseSceneId']=='stw1-dev-retention-result-00-hn-gn']
        result=self.check_episode_triplet(variants)
        self.assertEqual(result['uniqueD'],[14,17,26])
        self.assertEqual(result['cuts'][0],[4,5,8])
        self.assertEqual(result['origin'],2)
        print('ALIAS_FAMILY_PRODUCER_PREFLIGHT',json.dumps(result),flush=True)

    @unittest.skipUnless(os.environ.get('AFFECT_STW_ALL_PRODUCERS')=='1','explicit bounded all train/dev producer preflight')
    def test_all_train_dev_producer_triplets_without_host_or_optimizer(self):
        results=[]
        for split in ('train','dev'):
            specs=W.specs(split)
            for i in range(0,len(specs),3):
                with self.subTest(base=specs[i]['baseSceneId']):
                    results.append(self.check_episode_triplet(specs[i:i+3]))
        self.assertEqual(len(results),120)
        # Per-cut separation is reported, not added to the formal scientific gate.
        strict_cuts=sum(c[0]<c[1]<c[2] for r in results for c in r['cuts'])
        print('ALL_PRODUCER_PREFLIGHT',json.dumps({'episodes':360,'triplets':120,'cutDenominator':720,
            'strictCuts':strict_cuts,'nativeCalls':0,'optimizerUpdates':0,'testOpened':False,'rows':results}),flush=True)

    def run_prefix(self, spec):
        producer = W.FrameProducer(os.environ['AFFECT_STW_EDGE_SOURCE']); world = W.World(spec)
        producer.begin(spec['sceneId'], 1000000, spec)
        rows, _ = W.observed_steps(world.advance(20000), producer, 1000000)
        rows += producer.finish_arrival(1020000, decision=True)
        return rows, producer.end()

    def test_three_densities_share_actual_frames_and_final_physical_measurement(self):
        runs = [self.run_prefix(s) for s in W.specs('train')[:3]]
        self.assertEqual(len({p['frameSha256'] for _, p in runs}), 1)
        self.assertEqual(len({p['frameCount'] for _, p in runs}), 1)
        self.assertEqual(runs[0][1]['cuts'][0]['current'], runs[1][1]['cuts'][0]['current'])
        self.assertEqual(runs[1][1]['cuts'][0]['current'], runs[2][1]['cuts'][0]['current'])
        self.assertLess(runs[0][1]['deliveredD'], runs[2][1]['deliveredD'])
        self.assertLess(runs[0][1]['uniqueD'], runs[1][1]['uniqueD'])
        self.assertLess(runs[1][1]['uniqueD'], runs[2][1]['uniqueD'])
        for rows, proof in runs:
            self.assertGreater(proof['generatedD'], 0)
            for row in rows:
                if row['kind'] == 'features':
                    for group in row['groups'].values():
                        self.assertIsInstance(group['measurement']['sampleSeq'], int)
                        self.assertTrue(group['measurement']['sourceEpoch'])
            by_id = {r['id']: i for i, r in enumerate(rows)}
            for i, row in enumerate(rows):
                if row['kind'] == 'features' and row['sourceHeardId'] is not None:
                    self.assertLess(by_id[row['sourceHeardId']], i)

    def test_final_cached_snapshot_retains_real_sample_identity(self):
        rows, proof = self.run_prefix(W.specs('train')[2])
        d = [r for r in rows if r['kind'] == 'features' and 'D6' in r['groups']]
        final = d[-1]['groups']['D6']['measurement']
        self.assertIn(final, [r['groups']['D6']['measurement'] for r in d[:-1]])
        self.assertGreater(proof['duplicatesD'], 0)
        self.assertEqual(proof['deliveredD']-proof['uniqueD'], proof['duplicatesD'])

    def test_late_first_d_keeps_initial_pitch_history_and_original_generation(self):
        initial_b = []
        for sign in (-1, 1):
            original = next(s for s in W.specs('train') if s['historyClearanceSign'] == sign and s['density'] == 16)
            world = W.World(original)
            producer = W.FrameProducer(os.environ['AFFECT_STW_EDGE_SOURCE'])
            producer.begin(original['sceneId'], 1000000, {**original, 'suite': 'late-first-source'})
            first, _ = W.observed_steps(world.advance(0), producer, 1000000)
            self.assertTrue(any(r['kind'] == 'heard' for r in first))
            self.assertFalse(any('D6' in r.get('groups', {}) for r in first))
            initial_b.append(next(r['groups']['B12']['values'] for r in first if 'B12' in r.get('groups', {})))
            middle, _ = W.observed_steps(world.advance(10000), producer, 1000000)
            self.assertFalse(any('D6' in r.get('groups', {}) for r in middle))
            self.assertEqual(producer.sampling_origin_seq,2)
            self.assertEqual(producer.delivered,0)
            origin=producer.sampling_origin_seq
            later, _ = W.observed_steps(world.advance(20000), producer, 1000000)
            d = next(r for r in later if 'D6' in r.get('groups', {}))
            self.assertGreater(d['atMs'], 1010000)
            self.assertGreater(d['groups']['D6']['measurement']['sampleSeq'], 0)
            self.assertGreater(producer.generated, 0)
            self.assertEqual(producer.sampling_origin_seq,origin)
            producer.end()
        self.assertNotEqual(initial_b[0], initial_b[1])

    def test_delivery_window_only_delays_inside_open_interval_without_renumbering(self):
        spec=W.specs('train')[2];producer=W.FrameProducer(os.environ['AFFECT_STW_EDGE_SOURCE'])
        producer.begin(spec['sceneId'],1000000,spec)
        W.observed_steps(W.World(spec).advance(20000),producer,1000000)
        cause_=cause('SPEAK');window={'fromMs':1020000,'throughMs':1021000,
                                     'requestId':cause_['requestId'],'actionId':cause_['actionId']}
        producer.confirm_output_window(1020000,cause_,window)
        rows=[producer.d_step(producer.latest_d,t,'probe-'+str(i)) for i,t in enumerate((1020000,1020500,1021000,1022000))]
        self.assertEqual([r['atMs'] for r in rows],[1020000,1021000,1021000,1022000])
        self.assertTrue(all(r['groups']==rows[0]['groups'] and r['sampleStartMs']==rows[0]['sampleStartMs']
                            and r['sampleEndMs']==rows[0]['sampleEndMs'] for r in rows))
        self.assertEqual(len(producer.deferred_reports),1)
        with self.assertRaisesRegex(ValueError,'CONTROLLED_OUTPUT_WINDOW'):
            producer.confirm_output_window(1040000,cause_,{**window,'fromMs':1040000})
        producer.end()


@unittest.skipUnless(os.environ.get('AFFECT_STW_NATIVE')=='1' and os.environ.get('AFFECT_STW_NODE')
                    and os.environ.get('AFFECT_STW_DIRECT_PYTHON') and os.environ.get('AFFECT_STW_EDGE_SOURCE'),
                    'explicit bounded original Host mechanical acceptance only')
class NativeDeliveryMechanics(unittest.TestCase):
    def test_real_say_then_dense_reports_preserve_clock_identity_and_final_inputs(self):
        output=Path(tempfile.mkdtemp(prefix='stw-native-mechanics-'))
        print('RETAINED_NATIVE_MECHANICS:',output,flush=True)
        script=r"""import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';import {readFileSync,writeFileSync} from 'node:fs';import {join} from 'node:path';
const [source,output,python,edge]=process.argv.slice(1);
const m=await import(pathToFileURL(source).href);
const started=performance.now(),deadline=()=>assert.ok(performance.now()-started<60000,'FIXTURE_DEADLINE');
const bridge=m.worldBridge(python,edge,output,deadline,false);let normal=false;const cases=[];
try {
 const meta=await bridge.request('meta');writeFileSync(join(output,'producer-pins.json'),JSON.stringify(meta,null,2));
 const specs=(await bridge.request('list',{split:'train',suite:'primary'})).specs;
 const high=specs.find(s=>s.density===16 && s.historyClearanceSign!==s.initialDesiredOutcome && m.explorationOption(s,0)==='SPEAK');
 assert.ok(high);const low=specs.find(s=>s.baseSceneId===high.baseSceneId && s.density===1);assert.ok(low);
 for(const spec of [low,high]) {
  const directory=join(output,'density-'+spec.density);
  const result=await m.collectTaskScene(spec,bridge,directory,null,deadline);
  const read=n=>JSON.parse(readFileSync(join(directory,n),'utf8'));
  const raw=read('raw-evidence.json'),proof=read('producer-proof.json'),scene=read('action-value.scene.json');
  assert.equal(result.native.nativeCalls,6);assert.equal(raw.decisions[0].result.option,'SPEAK');
  assert.equal(result.native.actualSends,result.native.admittedReceipts);
  assert.equal(raw.completed,true);assert.equal(raw.captureErrors.length,0);
  for(let i=1;i<raw.arrivals.length;i++)assert.ok(raw.arrivals[i].atMs>=raw.arrivals[i-1].atMs,'BACKWARD_ARRIVAL');
  for(const d of proof.deferredD) {
   const window=proof.deliveryWindows.find(w=>w.fromMs<d.scheduledArrivalMs && d.scheduledArrivalMs<w.throughMs);
   assert.ok(window);assert.equal(d.actualArrivalMs,window.throughMs);
   const arrival=raw.arrivals.find(a=>a.recordRef===d.id);assert.ok(arrival);
   assert.equal(arrival.atMs,d.actualArrivalMs);assert.deepEqual(arrival.wire.groups.D6.measurement,d.measurement);
   const event=scene.events.find(e=>e.recordRef==='dense-'+arrival.wire.seq);assert.ok(event);
   assert.deepEqual(event.groups.D6.measurement,d.measurement);
   assert.ok(event.groups.D6.ageMs>=arrival.atMs-arrival.wire.t_end*1000 && event.groups.D6.ageMs>0,'ORIGINAL_INGRESS_AGE');
  }
  cases.push({density:spec.density,nativeCalls:result.native.nativeCalls,proof,choices:raw.decisions.map(d=>d.result.option)});
 }
 assert.deepEqual(cases[0].choices,cases[1].choices);
 assert.ok(cases[1].proof.uniqueD>cases[0].proof.uniqueD,'DISTINCT_FRESH_EXPOSURE');
 assert.ok(cases[1].proof.deferredD.length>0,'REAL_WINDOW_NOT_EXERCISED');
 assert.equal(cases[0].proof.frameSha256,cases[1].proof.frameSha256);
 for(let i=0;i<6;i++)assert.deepEqual(cases[0].proof.cuts[i].current,cases[1].proof.cuts[i].current);
 normal=true;
} finally {await bridge.close(normal);writeFileSync(join(output,'mechanics.json'),JSON.stringify({normal,cases,pid:process.pid,
 formalCollection:false,testOpened:false,optimizerUpdates:0},null,2));}
"""
        # argv[1] is a synthetic driver, not the imported collector CLI entry.
        script=script.replace('process.argv.slice(1)','process.argv.slice(2)')
        command=[os.environ['AFFECT_STW_NODE'],'--input-type=module','-e',script,'synthetic-native-mechanics',
                 str(HERE/'collect.ts'),str(output),os.environ['AFFECT_STW_DIRECT_PYTHON'],os.environ['AFFECT_STW_EDGE_SOURCE']]
        result=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',timeout=90,check=False)
        (output/'node.stdout.log').write_text(result.stdout,encoding='utf-8')
        (output/'node.stderr.log').write_text(result.stderr,encoding='utf-8')
        self.assertEqual(result.returncode,0,result.stderr)
        report=json.loads((output/'mechanics.json').read_text(encoding='utf-8'))
        self.assertTrue(report['normal']);self.assertEqual(sum(c['nativeCalls'] for c in report['cases']),12)


if __name__ == '__main__':
    unittest.main()
