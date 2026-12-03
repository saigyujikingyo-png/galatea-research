"""Actual CPU export/reload oracles; no model forward or optimization."""
import tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import train_small_v3 as small
class FrozenInitialStateOracles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.states=small.initial_states();cls.expected=small.initialization(cls.states)
    def fixture(self,root):
        with patch.object(small,"initial_states",return_value=self.states):return small.export_initialization(root)
    def rewrite(self,root,init,change):
        p=Path(root)/"initial-states.npz"
        with np.load(p,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        change(arrays)
        with p.open("wb") as f:np.savez_compressed(f,**arrays)
        init["stateArtifactSha256"]=small.sha(p)
    def test_exact_values_load_despite_different_constructor_seed(self):
        with tempfile.TemporaryDirectory() as root:
            init=self.fixture(root);loaded={}
            for arm in small.PLAN["arms"]:
                torch.manual_seed(9999)
                loaded[arm]=small.load_initial_model(root,arm,init).state_dict()
                for name,value in loaded[arm].items():self.assertTrue(torch.equal(value,self.states[arm][name]))
            self.assertEqual(small.initialization(loaded)["arms"],self.expected["arms"])
    def test_changed_artifact_hash_fails_before_loading(self):
        with tempfile.TemporaryDirectory() as root:
            init=self.fixture(root);p=Path(root)/"initial-states.npz"
            b=p.read_bytes();p.write_bytes(b[:-1]+bytes([b[-1]^1]))
            with self.assertRaisesRegex(ValueError,"INITIALIZATION_ARTIFACT_BINDING"):small.load_initial_model(root,"N0",init)
    def test_rehashed_shape_change_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            init=self.fixture(root);self.rewrite(root,init,lambda a:a.update({"N0::presence.weight":a["N0::presence.weight"][:,:-1]}))
            with self.assertRaisesRegex(ValueError,"INITIALIZATION_TENSOR"):small.load_initial_model(root,"N0",init)
    def test_rehashed_dtype_change_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            init=self.fixture(root);self.rewrite(root,init,lambda a:a.update({"N0::presence.weight":a["N0::presence.weight"].astype(np.float64)}))
            with self.assertRaisesRegex(ValueError,"INITIALIZATION_TENSOR"):small.load_initial_model(root,"N0",init)
    def test_one_ulp_change_is_not_tolerance_accepted(self):
        def change(a):a["N0::presence.weight"][0,0]=np.nextafter(a["N0::presence.weight"][0,0],np.float32(np.inf))
        with tempfile.TemporaryDirectory() as root:
            init=self.fixture(root);self.rewrite(root,init,change)
            with self.assertRaisesRegex(ValueError,"INITIALIZATION_BINDING"):small.load_initial_model(root,"N0",init)
    def test_missing_or_extra_parameter_rejected(self):
        for change in [lambda a:a.pop("N0::presence.bias"),lambda a:a.update({"N0::extra":np.zeros(1,np.float32)})]:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as root:
                init=self.fixture(root);self.rewrite(root,init,change)
                with self.assertRaisesRegex(ValueError,"INITIALIZATION_KEYS"):small.load_initial_model(root,"N0",init)
    def test_nonfinite_value_rejected(self):
        def change(a):a["N0::presence.weight"][0,0]=np.nan
        with tempfile.TemporaryDirectory() as root:
            init=self.fixture(root);self.rewrite(root,init,change)
            with self.assertRaisesRegex(ValueError,"INITIALIZATION_TENSOR"):small.load_initial_model(root,"N0",init)
    def test_old_hash_only_witness_not_silently_recreated(self):
        with tempfile.TemporaryDirectory() as root:
            init=self.fixture(root);init.pop("format")
            with self.assertRaisesRegex(ValueError,"INITIALIZATION_BINDING"):small.load_initial_model(root,"N0",init)
if __name__=="__main__":unittest.main()
