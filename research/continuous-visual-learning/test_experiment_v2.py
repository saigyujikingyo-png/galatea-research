from copy import deepcopy
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from corpus import SCENARIOS,SPLITS
from corpus_v2 import SEED_BASE,SEED_STRIDE
from experiment_v2 import ReadoutTraining,batch_table,batch_v2,loss_v2,validate_manifest,summarize_v2,new_scenes,query_visibility_counts
from experiment import event_at
from test_experiment import fixture

torch.set_num_threads(1)


def scene(seed=83):
    x=fixture(seed,frames=80);x["query_absent"]=np.zeros(80,bool)
    x["query_label_known"]=x["query_known"]&x["observed"]&((x["active_target"]>.5)&x["known"]).any(-1)
    return x


class ProtocolChecks(unittest.TestCase):
    def test_both_arms_have_identical_initial_tensors_and_parameter_count(self):
        torch.manual_seed(1701);a=ReadoutTraining("synthetic-v2","reference-v1")
        torch.manual_seed(1701);b=ReadoutTraining("synthetic-v2","matched-balanced-v2")
        self.assertEqual(list(a.state_dict()),list(b.state_dict()))
        for name,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[name],rtol=0,atol=0)

    def test_fixed_table_and_effective_class_weights_reproduce(self):
        data=[scene(),scene(97)]
        a,b,w=batch_table(data,1701);c,d,v=batch_table(data,1701)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d);self.assertEqual(w,v)
        self.assertGreater(w["positive"],0);self.assertGreater(w["negative"],0)
        # Unknown positive labels must make no contribution.
        changed=deepcopy(data)
        for x in changed:x["passive_target"][~x["known"]]=1
        aa,bb,ww=batch_table(changed,1701)
        self.assertEqual(w,ww);np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(b,bb)

    def test_single_class_train_table_stops_before_fit(self):
        x=scene();x["passive_target"][:]=0
        with self.assertRaisesRegex(ValueError,"lack a class"):batch_table([x],1701)

    def test_repaired_total_loss_reaches_passive_and_matching_heads(self):
        data=[scene(),scene(97)];batch=batch_v2(data,[0,1],[0,0],40,"cpu")
        model=ReadoutTraining("synthetic-v2","matched-balanced-v2");state=None
        for t in range(20):
            with torch.no_grad():_,state=model(event_at(batch,t,"synthetic-v2"),state)
        out,_=model(event_at(batch,20,"synthetic-v2"),state)
        loss=loss_v2(out,batch,20,"matched-balanced-v2",{"positive":1,"negative":3}).mean()
        self.assertTrue(torch.isfinite(loss));loss.backward()
        for p in (model.core.match_projection.weight,model.core.passive_head[2].weight):
            self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(p.grad.norm().item(),0)

    def test_new_manifest_requires_all_unique_isolated_episodes(self):
        m={"schema":"synthetic-rgb-readout-v2","seed_base":SEED_BASE,"seed_stride":SEED_STRIDE,"scenes":[]}
        for split,groups in SPLITS.items():
            for g in groups:
                for s in SCENARIOS:m["scenes"].append({"file":f"v2-group-{g:02}-{s}.npz","split":split,"group":g,"scenario":s})
        validate_manifest(m)
        bad=deepcopy(m);bad["scenes"][-1]=bad["scenes"][0]
        with self.assertRaises(ValueError):validate_manifest(bad)
        bad=deepcopy(m);bad["seed_base"]=90311
        with self.assertRaises(ValueError):validate_manifest(bad)

    def test_feature_cache_cannot_silently_omit_train_episodes(self):
        m={"schema":"synthetic-rgb-readout-v2","seed_base":SEED_BASE,"seed_stride":SEED_STRIDE,
           "scenes":[{"file":f"v2-group-{g:02}-{s}.npz","split":split,"group":g,"scenario":s}
                     for split,groups in SPLITS.items() for g in groups for s in SCENARIOS]}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
            with patch("experiment_v2.load_scenes",return_value=("synthetic",[])):
                with self.assertRaisesRegex(ValueError,"feature cohort"):new_scenes(root,root,"train")

    def test_unobserved_requested_frames_are_reported_separately(self):
        x={"query_known":np.array([True,True,True,False,True]),
           "observed":np.array([False,True,True,False,False]),
           "query_label_known":np.array([False,False,True,False,False])}
        self.assertEqual(query_visibility_counts(x,0),{"query_unknown_frames":1,"query_unobserved_frames":1})

    def test_absolute_counts_preserve_known_miss_and_unknown_query_denominator(self):
        r={"dt":.2,"observed":True,"known":np.array([True,True]),"passive":np.array([.1,.8]),
           "active":np.array([.9,.1]),"passive_target":np.array([1.,0.]),"active_target":np.array([1.,0.]),
           "query_known":False,"geometry_mse":.1}
        result=summarize_v2([r])
        self.assertEqual(result["missed_frames"],1);self.assertEqual(result["false_focus_events"],1)
        self.assertEqual(result["active_frames"],0);self.assertEqual(result["unsupported_query_frames"],0)
        self.assertIsNone(result["active_acquisition"])


if __name__=="__main__":unittest.main()
