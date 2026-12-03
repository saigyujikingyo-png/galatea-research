import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from compare_v2 import compare,PLAN

COUNTS=("missed_frames","meaningful_frames","false_focus_events","active_correct_frames","active_frames",
        "unsupported_selected_frames","unsupported_query_frames","query_unknown_frames","query_unobserved_frames",
        "geometry_scored_frames","seconds","geometry_error_sum")


def refresh(value):
    def rates(row):
        pairs={"miss_rate":("missed_frames","meaningful_frames",1),"false_focus_per_minute":("false_focus_events","seconds",60),
               "active_acquisition":("active_correct_frames","active_frames",1),
               "unsupported_query_selection_rate":("unsupported_selected_frames","unsupported_query_frames",1),
               "geometry_mse":("geometry_error_sum","geometry_scored_frames",1)}
        return {key:None if row[b]==0 else scale*row[a]/row[b] for key,(a,b,scale) in pairs.items()}
    for row in value["scenes"]:row.update(rates(row))
    total={key:sum(row[key] for row in value["scenes"]) for key in COUNTS}
    value["totals"]=total;value["frame_weighted"]=rates(total)
    value["scene_macro"]={key:sum(values)/len(values) if values else None
                          for key in rates(total) for values in [[row[key] for row in value["scenes"] if row[key] is not None]]}


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.fits=[];self.evals=[]
        for seed in (1701,2701):
            for arm in ("reference-v1","matched-balanced-v2"):
                root=Path(self.tmp.name)/f"{seed}-{arm}";root.mkdir()
                raw=f"synthetic-{seed}-{arm}".encode();(root/"final.pt").write_bytes(raw)
                fit={"seed":seed,"arm":arm,"plan":PLAN,"feature_version":"synthetic","feature_manifest_sha256":"features",
                     "initial_tensors_sha256":str(seed),"batch_values_sha256":str(seed),"final_sha256":hashlib.sha256(raw).hexdigest(),
                     "status":"FIT_COMPLETED_NOT_QUALITY_ACCEPTED","seconds":1.,"source_pins":{"fixture":"sha"},
                     "balance":{"positive":1,"negative":3},"parameter_count":100}
                rows=[]
                for g in (20,21,22,23):
                    for scenario in ("approach","retreat","flicker","occlusion","active_present","active_absent","view_shift","background_change"):
                        rows.append({"scene":f"v2-group-{g:02}-{scenario}.npz","group":g,
                                     "meaningful_frames":10,"missed_frames":5 if arm=="reference-v1" else 4,
                                     "false_focus_events":1,"seconds":600.,"active_frames":20,"active_correct_frames":17,
                                     "unsupported_query_frames":100,"unsupported_selected_frames":2,
                                     "query_unknown_frames":4,"query_unobserved_frames":3,
                                     "geometry_scored_frames":10,"geometry_error_sum":1.})
                ev={"seed":seed,"arm":arm,"plan":PLAN,"split":"sealed","checkpoint_sha256":fit["final_sha256"],
                    "feature_manifest_sha256":"features","source_pins":{"fixture":"sha"},"evaluation_seconds":1.,"scenes":rows}
                refresh(ev)
                self.fits.append(root/"fit.json");self.evals.append(root/"metrics.json")
                self.fits[-1].write_text(json.dumps(fit),encoding="utf-8");self.evals[-1].write_text(json.dumps(ev),encoding="utf-8")

    def change(self,path,edit,*,recalculate=False):
        x=json.loads(path.read_text(encoding="utf-8"));edit(x)
        if recalculate:refresh(x)
        path.write_text(json.dumps(x),encoding="utf-8")

    def rows(self,path,edit):self.change(path,lambda x:[edit(row) for row in x["scenes"]],recalculate=True)

    def test_both_seeds_pass_with_derived_statistics(self):
        result=compare(self.fits,self.evals)
        self.assertEqual(result["primary"],"PASS");self.assertTrue(result["secondary_pass_both_seeds"])
        self.assertEqual(result["seeds"][0]["absolute_counts"]["matched-balanced-v2"]["query_unobserved_frames"],96)

    def test_stored_rounding_cannot_change_stricter_geometry_gate(self):
        def stored_rate(ev,value):
            for row in ev["scenes"]:row["geometry_mse"]=value
            ev["scene_macro"]["geometry_mse"]=value
        self.change(self.evals[-1],lambda ev:stored_rate(ev,.100000000009))
        self.assertEqual(compare(self.fits,self.evals)["primary"],"PASS")
        self.rows(self.evals[-1],lambda row:row.update(geometry_error_sum=1.00000000009))
        self.change(self.evals[-1],lambda ev:stored_rate(ev,.1))
        result=compare(self.fits,self.evals)
        self.assertEqual(result["primary"],"FAIL")
        self.assertFalse(result["seeds"][-1]["checks"]["geometry_not_worse"])

    def test_negative_seed_is_retained(self):
        self.rows(self.evals[-1],lambda r:r.update(missed_frames=6))
        result=compare(self.fits,self.evals);self.assertEqual(result["primary"],"FAIL")
        self.assertEqual([x["primary"] for x in result["seeds"]],["PASS","FAIL"])

    def test_zero_baseline_remains_inconclusive(self):
        for p in self.evals:self.rows(p,lambda r:r.update(missed_frames=0))
        self.assertEqual(compare(self.fits,self.evals)["primary"],"INCONCLUSIVE")

    def test_regression_from_zero_is_failure(self):
        for p in self.evals:self.rows(p,lambda r:r.update(missed_frames=0))
        self.rows(self.evals[-1],lambda r:r.update(missed_frames=1))
        self.assertEqual(compare(self.fits,self.evals)["primary"],"FAIL")

    def test_unknown_secondary_keeps_primary_but_is_not_acceptance(self):
        self.rows(self.evals[-1],lambda r:r.update(active_frames=0,active_correct_frames=0))
        result=compare(self.fits,self.evals);self.assertEqual(result["primary"],"PASS")
        self.assertFalse(result["secondary_pass_both_seeds"])

    def test_unknown_geometry_cannot_hide_miss_failure(self):
        self.rows(self.evals[-1],lambda r:r.update(geometry_scored_frames=0,geometry_error_sum=0.,missed_frames=6))
        result=compare(self.fits,self.evals);self.assertEqual(result["primary"],"FAIL")
        self.assertIsNone(result["seeds"][-1]["checks"]["geometry_not_worse"])

    def test_unknown_miss_cannot_hide_false_focus_failure(self):
        self.rows(self.evals[-1],lambda r:r.update(meaningful_frames=0,missed_frames=0,false_focus_events=3))
        self.assertEqual(compare(self.fits,self.evals)["primary"],"FAIL")

    def test_checkpoint_change_and_missing_arm_rejected(self):
        self.fits[-1].with_name("final.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"checkpoint bytes"):compare(self.fits,self.evals)
        with self.assertRaisesRegex(ValueError,"both arms"):compare(self.fits[:2],self.evals[:2])

    def test_paired_input_table_mismatch_rejected(self):
        self.change(self.fits[-1],lambda x:x.update(batch_values_sha256="different"))
        with self.assertRaisesRegex(ValueError,"paired"):compare(self.fits,self.evals)

    def test_missing_or_duplicate_scene_rejected(self):
        self.change(self.evals[-1],lambda x:x["scenes"].__setitem__(-1,x["scenes"][0]))
        with self.assertRaisesRegex(ValueError,"complete unique"):compare(self.fits,self.evals)

    def test_missing_raw_counts_cannot_pass_despite_good_macro(self):
        self.change(self.evals[-1],lambda x:x["scenes"][0].pop("missed_frames"))
        with self.assertRaisesRegex(ValueError,"scene count"):compare(self.fits,self.evals)

    def test_forged_aggregate_cannot_pass(self):
        self.change(self.evals[-1],lambda x:x["scene_macro"].update(miss_rate=.1))
        with self.assertRaisesRegex(ValueError,"aggregate"):compare(self.fits,self.evals)

    def test_zero_denominator_cannot_claim_zero_rate(self):
        self.rows(self.evals[-1],lambda r:r.update(active_frames=0,active_correct_frames=0))
        self.change(self.evals[-1],lambda x:x["scenes"][0].update(active_acquisition=0.))
        with self.assertRaisesRegex(ValueError,"zero denominators"):compare(self.fits,self.evals)

    def test_negative_and_nonfinite_denominators_rejected(self):
        for value in (-1.,float("nan")):
            self.change(self.evals[-1],lambda x:x["scenes"][0].update(seconds=value))
            with self.assertRaisesRegex(ValueError,"denominator"):compare(self.fits,self.evals)

    def test_missing_pooled_counts_rejected(self):
        self.change(self.evals[-1],lambda x:x.update(totals={},frame_weighted={}))
        with self.assertRaisesRegex(ValueError,"aggregate"):compare(self.fits,self.evals)


if __name__=="__main__":unittest.main()
