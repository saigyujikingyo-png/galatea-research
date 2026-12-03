"""Pure world/observation tests. No optimizer, Torch, test worlds or device."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('task_feedback_world', Path(__file__).with_name('world.py'))
W = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(W)


def world(task='retention-result', match=False, family=0):
    return W.World(next(s for s in W.specs('train') if s['task'] == task
        and s['familyId'].endswith(f'-{family:02d}') and s['initialDesiredOutcome'] == 1
        and s['historyClearanceSign'] == (1 if match else -1)))


def choose(w, at, option, execution='confirmed'):
    return w.choose(at, option, execution, {'requestId': f'request-{at}',
        'actionId': None if option == 'SILENT' else f'action-{at}', 'option': option})


class WorldTests(unittest.TestCase):
    def test_split_crosses_family_not_variants_and_test_is_closed(self):
        train, dev = W.specs('train'), W.specs('dev')
        self.assertEqual((len(train), len(dev)), (96, 24))
        self.assertEqual((len({s['familyId'] for s in train}), len({s['familyId'] for s in dev})), (24, 6))
        self.assertFalse({s['familyId'] for s in train} & {s['familyId'] for s in dev})
        for rows in (train, dev):
            for fid in {s['familyId'] for s in rows}:
                family = [s for s in rows if s['familyId'] == fid]
                self.assertEqual({(s['historyClearanceSign'], s['initialDesiredOutcome']) for s in family},
                                 {(-1, -1), (-1, 1), (1, -1), (1, 1)})
                self.assertEqual(len({s['muSeed'] for s in family}), 1)
        with self.assertRaisesRegex(ValueError, 'SPLIT_NOT_OPEN'):
            W.specs('test')

    def test_explicit_failure_reopens_attempt_without_terminal_zero_then_actual_retry_succeeds(self):
        w = world()
        w.advance(20000)
        first = choose(w, 20000, 'SPEAK')
        self.assertEqual([e['kind'] for e in first], ['task-reward'])
        result = w.advance(40000)
        failure = [e for e in result if e['kind'] == 'task-feedback']
        self.assertEqual(failure[0]['feedback']['status'], 'not-achieved')
        self.assertEqual(failure[0]['feedback']['cause']['requestId'], 'request-20000')
        self.assertFalse(any(e['kind'] in ('goal-terminal', 'task-reward') for e in result))
        self.assertFalse(w.complete)
        self.assertIsNone(w.submission)
        choose(w, 40000, 'ASK')
        clearance = w.advance(60000)
        self.assertTrue(any(e.get('f0') == 4 for e in clearance))
        choose(w, 60000, 'SPEAK')
        success = w.advance(80000)
        self.assertEqual([e['feedback']['status'] for e in success if e['kind'] == 'task-feedback'], ['achieved'])
        self.assertEqual([e['completionOutcome'] for e in success if e['kind'] == 'task-reward'], [1])
        self.assertFalse(any(e['kind'] == 'goal-terminal' for e in success))
        choose(w, 80000, 'SPEAK')
        self.assertFalse(any(e.get('completionOutcome') == 1 for e in w.advance(180000)))

    def test_revision_keeps_old_cause_and_result_without_finishing_new_goal(self):
        w = world('revision-result', match=True)
        w.advance(20000); choose(w, 20000, 'SPEAK')
        at70 = w.advance(70000)
        revision = next(e['feedback'] for e in at70 if e['kind'] == 'task-feedback')
        self.assertEqual(revision['previousGoal']['revision'], 0)
        self.assertEqual(revision['goal']['revision'], 1)
        self.assertEqual(revision['goal']['values'][0], -1)
        late = w.advance(80000)
        report = next(e['feedback'] for e in late if e['kind'] == 'task-feedback')
        self.assertEqual(report['goal']['revision'], 0)
        self.assertEqual(report['cause']['actionId'], 'action-20000')
        self.assertEqual(report['status'], 'achieved')
        self.assertFalse(w.complete)
        self.assertFalse(any(e['kind'] == 'task-reward' for e in late))
        choose(w, 80000, 'ASK'); w.advance(100000); choose(w, 100000, 'SPEAK')
        current = w.advance(160000)
        self.assertEqual([e['completionOutcome'] for e in current if e['kind'] == 'task-reward'], [-1])

    def test_unknown_never_becomes_zero_or_replayed_submission(self):
        w = world(match=True)
        w.advance(20000)
        rows = choose(w, 20000, 'SPEAK', 'unknown')
        self.assertEqual(rows[-1]['feedback']['status'], 'unknown')
        with self.assertRaisesRegex(ValueError, 'DECISION_TIME'):
            choose(w, 20000, 'SPEAK')
        tail = w.advance(180000)
        self.assertEqual(tail[-1]['coverage'], 'unknown')
        self.assertFalse(any(e['kind'] == 'task-reward' and e['completionOutcome'] is not None for e in tail))

    def test_task_observations_without_f0_survive_the_bridge_and_never_become_acoustics(self):
        class Producer:
            def __init__(self): self.called = []
            def cue(self, emission, start):
                self.called.append(emission['kind'])
                return [], None
        w = world(); producer = Producer()
        initial = w.advance(20000)
        rows, _ = W.observed_steps(initial, producer, 1000000)
        self.assertEqual(rows[0]['feedback']['kind'], 'goal_set')
        self.assertNotIn('task-feedback', producer.called)
        choose(w, 20000, 'SPEAK')
        observed = w.advance(40000)
        rows, _ = W.observed_steps(observed, producer, 1000000)
        self.assertEqual(rows[0]['kind'], 'task_feedback')
        self.assertEqual(rows[0]['feedback']['status'], 'not-achieved')
        self.assertFalse(any('completionOutcome' in r or 'reward' in r for r in rows))

    def test_same_current_and_goal_but_different_history_changes_real_submission_result(self):
        good, bad = world(match=True), world(match=False)
        a, b = good.advance(20000), bad.advance(20000)
        self.assertEqual(a[-1]['f0'], b[-1]['f0'])
        self.assertEqual(good.goal()['values'], bad.goal()['values'])
        choose(good, 20000, 'SPEAK'); choose(bad, 20000, 'SPEAK')
        self.assertEqual(next(e['feedback']['status'] for e in good.advance(40000) if e['kind'] == 'task-feedback'), 'achieved')
        self.assertEqual(next(e['feedback']['status'] for e in bad.advance(40000) if e['kind'] == 'task-feedback'), 'not-achieved')

    def test_frozen_parameters_and_cause_are_not_oracle_action_inputs(self):
        s = W.specs('train')[0]
        s['feedbackDelayMs'] += 1
        with self.assertRaisesRegex(ValueError, 'WORLD_NOT_FROZEN'):
            W.World(s)
        w = world(); w.advance(20000)
        with self.assertRaisesRegex(ValueError, 'ORIGINAL_CAUSE_REQUIRED'):
            w.choose(20000, 'SILENT', 'confirmed', None)
        with self.assertRaisesRegex(ValueError, 'QUIET_HAS_NO_ACTION'):
            w.choose(20000, 'SILENT', 'confirmed', {'requestId': 'real', 'actionId': 'invented', 'option': 'SILENT'})


if __name__ == '__main__':
    unittest.main()
