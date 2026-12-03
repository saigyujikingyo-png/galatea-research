"""Metadata-only fixtures; no sound generation, model construction, forward or optimizer."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from config_v3 import CONTRACT_SHA,SPLITS
from data_v3 import sha
from train_v3 import load_bound

class MetadataBinding(unittest.TestCase):
    def fixture(self,root,split,groups=None,rows=None):
        start,count=SPLITS[split];groups=count if groups is None else groups
        rows=groups*4 if rows is None else rows
        path=Path(root)/(split+".npz")
        # Deliberately only a small synthetic tensor for loader metadata tests.
        with path.open("xb") as f:np.savez(f,x=np.zeros((rows,1,1),np.float32))
        episodes=[{"group":i//4,"target":(i//4)%4,"seed":start+i//4,"split":split,
                   "targetPresent":i%4>=2,"queryOn":bool(i%2)} for i in range(groups*4)]
        m={"format":"ambient-v3-train-dev","contractSha256":CONTRACT_SHA,"split":split,
           "groups":groups,"completeSplit":groups==count,"episodes":episodes,"sha256":sha(path)}
        self.save(path,m);return path,m

    def save(self,path,m):
        path.with_suffix(".json").write_text(json.dumps(m),encoding="utf8")

    def test_exact_train_and_dev_metadata_accepted(self):
        with tempfile.TemporaryDirectory() as root:
            for split in ("train","dev"):
                path,m=self.fixture(root,split);data,loaded=load_bound(path,split)
                self.assertEqual(len(data["x"]),SPLITS[split][1]*4)
                self.assertEqual(loaded,m)

    def test_dev_top_level_relabel_does_not_change_npz_or_grant_train(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"dev");original=path.read_bytes()
            m["split"]="train";self.save(path,m)
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(sha(path),m["sha256"])
            with self.assertRaisesRegex(ValueError,"GROUP_BINDING"):load_bound(path,"train")

    def test_partial_train_cannot_assert_complete(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train",groups=16)
            m["completeSplit"]=True;self.save(path,m)
            with self.assertRaisesRegex(ValueError,"GROUP_BINDING"):load_bound(path,"train")

    def test_complete_flag_requires_boolean_true(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train")
            m["completeSplit"]=1;self.save(path,m)
            with self.assertRaisesRegex(ValueError,"DATA_BINDING"):load_bound(path,"train")

    def test_group_count_requires_integer_not_equal_float(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train")
            m["groups"]=384.0;self.save(path,m)
            with self.assertRaisesRegex(ValueError,"GROUP_BINDING"):load_bound(path,"train")

    def test_x_and_episode_rows_each_bind_fixed_count(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train",rows=384*4-1)
            with self.assertRaisesRegex(ValueError,"GROUP_BINDING"):load_bound(path,"train")
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train");m["episodes"].pop();self.save(path,m)
            with self.assertRaisesRegex(ValueError,"GROUP_BINDING"):load_bound(path,"train")

    def test_each_episode_split_binds_requested_split(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train");m["episodes"][81]["split"]="dev";self.save(path,m)
            with self.assertRaisesRegex(ValueError,"EPISODE_SOURCE"):load_bound(path,"train")

    def test_each_episode_seed_binds_start_plus_group(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train");m["episodes"][81]["seed"]+=1;self.save(path,m)
            with self.assertRaisesRegex(ValueError,"EPISODE_SOURCE"):load_bound(path,"train")

    def test_seed_equal_float_is_not_integer_identity(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train")
            m["episodes"][81]["seed"]=float(m["episodes"][81]["seed"]);self.save(path,m)
            with self.assertRaisesRegex(ValueError,"EPISODE_SOURCE"):load_bound(path,"train")

    def test_original_four_variant_order_remains_required(self):
        with tempfile.TemporaryDirectory() as root:
            path,m=self.fixture(root,"train");m["episodes"][0]["queryOn"]=True;self.save(path,m)
            with self.assertRaisesRegex(ValueError,"VARIANT_ORDER"):load_bound(path,"train")

    def test_no_heldout_loader_entry(self):
        with self.assertRaisesRegex(ValueError,"TRAIN_DEV_ONLY"):load_bound("not-read.npz","test")

if __name__=="__main__":unittest.main()
