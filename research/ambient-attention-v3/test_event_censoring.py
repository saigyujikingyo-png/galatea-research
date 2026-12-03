"""Paired semantic oracles: observed short events versus administratively cut tails."""
import unittest
import numpy as np
from evaluation_v3 import event_lags

class CensoringOracles(unittest.TestCase):
    def test_two_window_tail_is_not_observed_two_window_event(self):
        middle=np.zeros((1,12),bool);middle[:,4:6]=True
        tail=np.zeros((1,12),bool);tail[:,10:]=True
        a=event_lags(middle,middle,np.ones_like(middle))
        b=event_lags(tail,tail,np.ones_like(tail))
        for r in (a,b):
            self.assertEqual(r["candidateTransitions"],1)
            self.assertEqual(r["opportunities"],0)
            self.assertEqual(r["excludedEvents"],1)
            self.assertFalse(r["deadlinePass"])
        self.assertEqual(a["exclusionReasonCounts"],{"short_span":1})
        self.assertEqual(a["rightCensoredEvents"],0)
        self.assertEqual(b["exclusionReasonCounts"],{"right_censored_span":1})
        self.assertEqual(b["rightCensoredEvents"],1)
        self.assertEqual(b["excludedRightCensoredEvents"],1)
        self.assertEqual(b["admittedRightCensoredEvents"],0)

    def test_observed_return_in_last_window_is_short_not_censored(self):
        truth=np.zeros((1,12),bool);truth[:,9:11]=True
        result=event_lags(truth,truth,np.ones_like(truth))
        self.assertEqual(result["exclusionReasonCounts"],{"short_span":1})
        self.assertEqual(result["rightCensoredEvents"],0)

    def test_exactly_four_tail_windows_still_qualify(self):
        truth=np.zeros((1,12),bool);truth[:,8:]=True
        result=event_lags(truth,truth,np.ones_like(truth))
        self.assertEqual(result["opportunities"],1)
        self.assertEqual(result["excludedEvents"],0)
        self.assertEqual(result["admittedRightCensoredEvents"],1)
        self.assertEqual(result["rightCensoredEvents"],1)
        self.assertEqual(result["p95Windows"],1)
        self.assertTrue(result["deadlinePass"])

    def test_three_window_gate_and_misses_unchanged(self):
        truth=np.zeros((1,12),bool);truth[:,8:]=True
        for first,expected_lag,passes in ((10,3,True),(11,4,False)):
            pred=np.zeros_like(truth);pred[:,first:]=True
            result=event_lags(pred,truth,np.ones_like(truth))
            self.assertEqual(result["p95Windows"],expected_lag)
            self.assertEqual(result["deadlinePass"],passes)
        miss=event_lags(np.zeros_like(truth),truth,np.ones_like(truth))
        self.assertEqual(miss["opportunities"],1)
        self.assertEqual(miss["misses"],1)
        self.assertTrue(miss["p95IsMiss"])
        self.assertIsNone(miss["p95Windows"])
        self.assertFalse(miss["deadlinePass"])

    def test_falling_tail_has_same_censoring_semantics(self):
        middle=np.ones((1,12),bool);middle[:,4:6]=False
        tail=np.ones((1,12),bool);tail[:,10:]=False
        a=event_lags(middle,middle,np.ones_like(middle),fall=True)
        b=event_lags(tail,tail,np.ones_like(tail),fall=True)
        self.assertEqual(a["exclusionReasonCounts"],{"short_span":1})
        self.assertEqual(a["rightCensoredEvents"],0)
        self.assertEqual(b["exclusionReasonCounts"],{"right_censored_span":1})
        self.assertEqual(b["excludedRightCensoredEvents"],1)

if __name__=="__main__":unittest.main()
