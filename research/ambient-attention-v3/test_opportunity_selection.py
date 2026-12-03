"""Selector oracles use only counters, no audio generation or model execution."""
import unittest
from scan_train_opportunities import RETAINED,REQUIRED,select_candidates
from data_v3 import hard_slot

def row(index,ok):
    return {"group":index,"target":index%4,"hard":hard_slot(index),
      "counts":{key:int(ok) for key in REQUIRED},"missing":[] if ok else list(REQUIRED)}

class SelectionOracles(unittest.TestCase):
    def prior(self):
        return [row(i,i in RETAINED) for i in (0,4,1,5,2,10,3,15)]

    def test_ascending_first_eligible_keeps_original_five(self):
        called=[]
        def evaluate(i):
            called.append(i);return row(i,i in (6,8,16,20,32))
        r=select_candidates(self.prior(),evaluate)
        self.assertEqual(r["status"],"READY_FOR_TRAIN_SMALL_REVIEW")
        self.assertEqual([x["group"] for x in r["selection"]],[16,8,5,1,10,6,15,3])
        self.assertEqual([x["group"] for x in r["checked"]],[0,2,4,6,8,16])
        self.assertEqual(called,[6,8,16])
        self.assertEqual(len(set(x["group"] for x in r["selection"])),8)

    def test_exhaustion_stays_not_ready_with_no_extra_indices(self):
        called=[]
        def evaluate(i):
            called.append(i);return row(i,False)
        r=select_candidates(self.prior(),evaluate)
        self.assertEqual(r["status"],"NOT_READY")
        self.assertEqual(len(r["missingCells"]),3)
        self.assertTrue(all(0<=i<=63 for i in called))
        self.assertEqual(max(called),62)
        self.assertEqual(len(r["checked"]),len(called)+3)

    def test_missing_one_denominator_cannot_pass(self):
        def evaluate(i):
            x=row(i,True);x["counts"]["focusRelease"]=0;return x
        r=select_candidates(self.prior(),evaluate)
        self.assertEqual(r["status"],"NOT_READY")
        self.assertEqual(len(r["missingCells"]),3)

    def test_retained_group_cannot_lose_original_coverage(self):
        prior=self.prior();next(r for r in prior if r["group"]==1)["counts"]["passiveRise"]=0
        with self.assertRaisesRegex(ValueError,"RETAINED_COVERAGE_BINDING"):
            select_candidates(prior,lambda i:row(i,True))

if __name__=="__main__":unittest.main()
