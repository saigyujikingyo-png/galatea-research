"""Recipe/DSP mechanical checks only; no Host collection, test worlds or optimizer."""
import collections
import importlib.util
import os
from pathlib import Path
import sys
import unittest

sp = importlib.util.spec_from_file_location('_units_study_world', Path(__file__).with_name('scenarios.py'))
S = importlib.util.module_from_spec(sp); sys.modules[sp.name] = S; sp.loader.exec_module(S)

class StudyRecipeTests(unittest.TestCase):
    def test_train_dev_are_disjoint_and_first_actions_exactly_balanced(self):
        train, dev = S.worlds('train','balanced'), S.worlds('dev','balanced')
        self.assertEqual((len(train),len(dev)),(96,24))
        self.assertFalse({x['familyId'] for x in train} & {x['familyId'] for x in dev})
        groups = collections.defaultdict(list)
        for row in train+dev: groups[(row['familyId'],row['historyClearanceSign'],row['initialDesiredOutcome'])].append(row)
        for rows in groups.values():
            self.assertEqual([x['firstAction'] for x in rows],list(S.ACTIONS))
            self.assertEqual(len({x['muSeed'] for x in rows}),1)
            self.assertEqual(len({tuple(x['opportunitiesMs']) for x in rows}),1)
        for split in ('train','dev'):
            rolls = S.worlds(split,'rollout')
            self.assertEqual(len(rolls),S.COUNTS[split]*4)
            self.assertTrue(all(x['firstAction'] is None for x in rolls))

    def test_changed_recipe_is_not_accepted(self):
        row = S.worlds('train','balanced')[0]
        for key, value in [('muSeed',row['muSeed']+1),('commonCueLeadMs',0),('firstAction','REST')]:
            with self.assertRaises(ValueError): S.World({**row,key:value})

    def test_original_rewards_and_transition_are_unchanged_and_cues_do_not_overlap(self):
        for row in S.worlds('train','balanced')[:12]:
            world = S.World(row)
            legacy = next(x for x in S.OLD.specs('train') if x['task']=='effort-conflict' and x['familyId'].endswith('-00')
                          and x['historyClearanceSign']==row['historyClearanceSign'] and x['initialDesiredOutcome']==row['initialDesiredOutcome'])
            old = S.OLD.World(legacy); emitted=[]; expected=[]
            actions=[row['firstAction'],'ASK','SPEAK','SILENT','SILENT','SILENT']
            for at, option in zip(S.OLD.OPPORTUNITIES,actions):
                emitted.extend(world.advance(at));expected.extend(old.advance(at))
                emitted.extend(world.choose(at,option,'confirmed'));expected.extend(old.choose(at,option,'confirmed'))
            emitted.extend(world.advance(S.OLD.END_MS));expected.extend(old.advance(S.OLD.END_MS))
            def rewards(rows):return [(x['atMs'],x.get('completionOutcome'),x.get('effort'),x.get('interruption')) for x in rows if x['kind']=='task-reward']
            self.assertEqual(rewards(emitted),rewards(expected))
            ends=[x['atMs'] for x in emitted if 'f0' in x]
            self.assertTrue(all(b-a>=1000 for a,b in zip(ends,ends[1:])),ends)

    def test_actual_original_producers_keep_epoch_and_generation_ordinal(self):
        source=os.environ.get('INPUT_UNITS_EDGE_SOURCE')
        if source is None:self.skipTest('explicit original DSP source path required')
        producer=S.FrameProducer(source); row=S.worlds('train','balanced')[1];world=S.World(row)
        producer.begin(row['sceneId'],1000000); last_frame=None; ids={'B12':[],'D6':[]}
        try:
            for i,at in enumerate(S.OLD.OPPORTUNITIES):
                emissions=world.advance(at)
                for emission in emissions:
                    rows,proof=producer.cue(emission,1000000)
                    if proof is None:continue
                    self.assertGreater(proof['frameCount'],0)
                    if last_frame is not None:self.assertEqual(proof['firstFrameMs'],last_frame+32)
                    last_frame=proof['lastFrameMs']
                    self.assertLessEqual(last_frame,1000000+emission['atMs'])
                    for name in ids:
                        ob=next(x['groups'][name] for x in rows if x['kind']=='features' and name in x['groups'])
                        self.assertEqual(ob['measurement'],proof['measurement'][name])
                        self.assertEqual(ob['measurement']['sourceEpoch'],producer.epochs[name])
                        ids[name].append(ob['measurement']['sampleSeq'])
                world.choose(at,('ASK','SPEAK','SILENT','SILENT','SILENT','SILENT')[i],'confirmed')
            self.assertEqual(ids['B12'],list(range(1,len(ids['B12'])+1)))
            self.assertTrue(all(b>=a for a,b in zip(ids['D6'],ids['D6'][1:])))
            self.assertEqual(ids['B12'][-1],producer.pb.n['stretches'])
            self.assertEqual(ids['D6'][-1],producer.latest_d['measurement']['sampleSeq'])
        finally:producer.end()

if __name__=='__main__':unittest.main()
