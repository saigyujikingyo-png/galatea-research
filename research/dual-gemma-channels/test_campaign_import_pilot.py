"""CPU controls for importing only the named 34 previously captured pilot prefills."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from campaign_import_pilot import INDEX_SHA, PilotArchive, check_plan
from campaign_plan import REAL_SENDER
from pilot_inputs import ASSETS, PILOT, REV, SHARDS


def fixtures():
    p = {"rows":[{"pair":"p"+str(i),"choice_ids":[236776,236799],"question_lexical_ids_sha256":"q",
                  "members":[{"event":f"e{i}{j}","right_lexical_ids_sha256":"r",
                              "donor_lexical_ids_sha256":"d","png_sha256":"p"} for j in (0,1)]} for i in range(6)],
         "anchors":[{"anchor":"a"+str(i),"prompt_ids_sha256":"a"} for i in range(4)]}
    part = {"pairs":[r["pair"] for r in p["rows"]],"anchors":[a["anchor"] for a in p["anchors"]]}
    blank = {"pairs":[],"anchors":[]}
    plan = {"scope":"two-step-device-smoke","max_steps":2,"local_steps":1,"revision":REV,
            "sender_sha256":REAL_SENDER,"pilot_sha256":PILOT,"receiver_math":{"expert":"w4a4-ste",
            "language":"combined","cache":"vllm-modelopt"},"splits":{"fit":part,"calibration":blank,"dev":blank},
            "batches":[part,part],"check_at":[],"calibration_pairs":[]}
    return p,plan


class PilotImportTest(unittest.TestCase):
    def test_repeated_batch_is_registered_but_new_rows_are_rejected(self):
        pilot,plan=fixtures()
        check_plan(plan,pilot)
        for edit in ("new_pair","repeat_id","heldout","wrong_order","extra_update","legacy","check"):
            wrong=deepcopy(plan)
            if edit=="new_pair": wrong["splits"]["fit"]["pairs"][0]="other"
            elif edit=="repeat_id": wrong["splits"]["fit"]["anchors"][1]="a0"
            elif edit=="heldout": wrong["splits"]["dev"]["pairs"].append("from_train")
            elif edit=="wrong_order": wrong["batches"][0]["pairs"].reverse()
            elif edit=="extra_update": wrong["max_steps"]+=1
            elif edit=="legacy": wrong["receiver_math"]["cache"]="hf"
            else: wrong["check_at"]=[1]
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                check_plan(wrong,pilot)

    def test_full_native_scope_and_uid_ownership(self):
        from native_alignment import panel
        pilot,_=fixtures()
        roots={}
        opts=SimpleNamespace(source=Path("source"),receiver=Path("receiver"),source_sha256="s",receiver_sha256="r")
        for role in ("source","receiver"):
            rows=[{"kind":k,"key":key,"physical_uid":role+"-"+k+"-"+key, "file":k+"-"+key+".pt",
                   "sha256":"c"*64} for (k,key) in panel(pilot,role)]
            roots[role]={"backend":"vllm-modelopt","status":"COMPLETE","role":role,
                "verified_model_files":ASSETS|SHARDS|{"model.safetensors.index.json":INDEX_SHA}, "run":"one",
                "worker":{"model_class":"Gemma4ForConditionalGeneration","packed_methods":{"experts":"modelopt"},
                          "global_sites":[6,12,18,24,30]},"rows":rows}
        for mode in ("complete","cross_run","cross_uid","missing_row","wrong_weights","packed_hf"):
            m=deepcopy(roots)
            if mode=="cross_run": m["receiver"]["run"]="other"
            elif mode=="cross_uid": m["receiver"]["rows"][0]["physical_uid"]=m["source"]["rows"][0]["physical_uid"]
            elif mode=="missing_row": m["source"]["rows"].pop()
            elif mode=="wrong_weights": m["source"]["verified_model_files"]["config.json"]="x"
            elif mode=="packed_hf": m["receiver"]["backend"]="packed-hf-reference"
            with self.subTest(mode=mode), patch("campaign_import_pilot.read_manifest",
                                              side_effect=lambda where,_:m[where.name]):
                if mode=="complete":
                    archive=PilotArchive(opts,pilot)
                    self.assertEqual([len(a[2]) for a in archive.roles.values()],[12,22])
                    with self.assertRaisesRegex(ValueError,"never consumed"):
                        archive.sources("source","p0",["e00","e01"])
                else:
                    with self.assertRaises((ValueError,KeyError)):
                        PilotArchive(opts,pilot)


if __name__=="__main__":
    unittest.main()
