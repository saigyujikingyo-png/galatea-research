"""CPU controls/metadata only; no sound or forward in these unit fixtures."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import train_small_v3 as small
from config_v3 import CONTRACT_SHA,SPLITS
from data_v3 import sha
from train_v3 import load_bound
torch.set_num_threads(2)

class SmallPlanOracles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.states=small.initial_states();cls.init=small.initialization(cls.states)

    def fixture(self,root):
        root=Path(root);groups=small.PLAN["groups"];rows=len(groups)*4
        with (root/"train-small.npz").open("xb") as f:np.savez(f,x=np.zeros((rows,1,1),np.float32))
        with (root/"batches.npy").open("xb") as f:np.save(f,small.batch_table(),allow_pickle=False)
        with patch.object(small,"initial_states",return_value=self.states):small.export_initialization(root)
        episodes=[{"group":groups[i//4],"target":groups[i//4]%4,"seed":SPLITS["train"][0]+groups[i//4],
                   "split":"train","targetPresent":i%4>=2,"queryOn":bool(i%2)} for i in range(rows)]
        m={"format":"ambient-v3-train-small","split":"train","completeSplit":False,
           "contractSha256":CONTRACT_SHA,"smallPlanSha256":small.PLAN_SHA,"selectionSha256":small.PLAN["selectionSha256"],
           "groups":groups,"episodes":episodes,"dataSha256":sha(root/"train-small.npz"),
           "batchSha256":sha(root/"batches.npy"),"initializationSha256":sha(root/"initialization.json"),
           "dataSource":{n:sha(small.HERE/n) for n in small.DATA_SOURCE},
           "modelSource":{n:sha(small.HERE/n) for n in small.MODEL_SOURCE}}
        self.save(root,m);return m

    def save(self,root,m):(Path(root)/"manifest.json").write_text(json.dumps(m),encoding="utf8")

    def test_fixed_table_balances_class_and_keeps_all_variants(self):
        table=small.batch_table();self.assertEqual(table.shape,(160,16))
        np.testing.assert_array_equal(table,small.batch_table())
        for row in table:
            cells=row.reshape(4,4)
            np.testing.assert_array_equal(cells%4,np.tile(np.arange(4),(4,1)))
            self.assertTrue(np.all(cells//4==cells[:,0,None]//4))
            self.assertEqual([small.PLAN["groups"][int(i)//4]%4 for i in cells[:,0]],[0,1,2,3])

    def test_common_initial_parameters_and_loss_arms_match(self):
        self.assertEqual(len({r["shared"] for r in self.init["arms"].values()}),1)
        self.assertEqual(len({self.init["arms"][a]["full"] for a in ("N2","N3","N4","N5")}),1)
        self.assertNotEqual(self.init["arms"]["N0"]["full"],self.init["arms"]["N1"]["full"])

    def test_valid_metadata_only_fixture(self):
        with tempfile.TemporaryDirectory() as root:
            m=self.fixture(root);data,actual,table,init=small.load_bundle(root)
            self.assertEqual(len(data["x"]),32);self.assertEqual(actual,m)
            self.assertEqual(table.shape,(160,16));self.assertEqual(init["arms"],self.init["arms"])

    def test_small_format_cannot_claim_complete_formal_split(self):
        with tempfile.TemporaryDirectory() as root:
            m=self.fixture(root);m["completeSplit"]=True;self.save(root,m)
            with self.assertRaisesRegex(ValueError,"TRAIN_SMALL_BINDING"):small.load_bundle(root)

    def test_group_order_is_fixed(self):
        with tempfile.TemporaryDirectory() as root:
            m=self.fixture(root);m["groups"]=list(reversed(m["groups"]));self.save(root,m)
            with self.assertRaisesRegex(ValueError,"GROUPS_BINDING"):small.load_bundle(root)

    def test_episode_source_is_actual_original_group(self):
        with tempfile.TemporaryDirectory() as root:
            m=self.fixture(root);m["episodes"][0]["seed"]=SPLITS["train"][0];self.save(root,m)
            with self.assertRaisesRegex(ValueError,"EPISODE_SOURCE"):small.load_bundle(root)

    def test_rehashed_alternate_batch_order_still_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            m=self.fixture(root);table=small.batch_table();table[0,[0,1]]=table[0,[1,0]]
            with (Path(root)/"batches.npy").open("wb") as f:np.save(f,table,allow_pickle=False)
            m["batchSha256"]=sha(Path(root)/"batches.npy");self.save(root,m)
            with self.assertRaisesRegex(ValueError,"BATCH_BINDING"):small.load_bundle(root)

    def test_formal_loader_rejects_small_purpose(self):
        with tempfile.TemporaryDirectory() as root:
            m=self.fixture(root);path=Path(root)/"train-small.npz"
            path.with_suffix(".json").write_text(json.dumps(m),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"CONTRACT_BINDING"):load_bound(path,"train")

    def test_small_loader_rejects_formal_purpose(self):
        with tempfile.TemporaryDirectory() as root:
            m=self.fixture(root);m["format"]="ambient-v3-train-dev";self.save(root,m)
            with self.assertRaisesRegex(ValueError,"TRAIN_SMALL_BINDING"):small.load_bundle(root)

    def test_fit_has_no_cpu_or_laptop_gpu_fallback(self):
        with patch.object(torch.cuda,"is_available",return_value=False):
            with self.assertRaisesRegex(RuntimeError,"EDGE_RTX_PRO_4000_REQUIRED"):
                small.fit("not-read","N0","not-created")
        with patch.object(torch.cuda,"is_available",return_value=True),patch.object(torch.cuda,"get_device_name",return_value="NVIDIA GeForce RTX 5070"):
            with self.assertRaisesRegex(RuntimeError,"EDGE_RTX_PRO_4000_REQUIRED"):
                small.fit("not-read","N0","not-created")

if __name__=="__main__":unittest.main()
