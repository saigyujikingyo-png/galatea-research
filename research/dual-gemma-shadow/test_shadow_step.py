"""CPU fault controls for run custody and per-tensor arithmetic."""
import unittest
from copy import deepcopy

import torch

from shadow_compare import paired, tensor_difference
from shadow_contract import policy


class ShadowControls(unittest.TestCase):
    def test_nonzero_disappearing_and_new_gradients(self):
        zero=torch.zeros(4,dtype=torch.float32)
        x=torch.tensor([1.,-2.,0.,0.])
        a=tensor_difference(x,zero)
        b=tensor_difference(zero,x)
        self.assertEqual((a["base_nonzero"],a["other_nonzero"],a["relative_l2"]),(2,0,1.0))
        self.assertIsNone(a["cosine"])
        self.assertEqual((b["base_nonzero"],b["other_nonzero"]),(0,2))
        self.assertIsNone(b["relative_l2"])

    def test_signed_zero_bits_and_nonfinite(self):
        z=torch.tensor([0.],dtype=torch.bfloat16)
        self.assertFalse(tensor_difference(z,-z)["bitwise"])
        self.assertEqual(tensor_difference(z,-z)["max_abs"],0.)
        nan=torch.tensor([float("nan")])
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            tensor_difference(nan,nan)
        with self.assertRaisesRegex(ValueError,"shape/dtype"):
            tensor_difference(z,z.float())

    def test_case_board_initial_and_options(self):
        key={"initial":{"seed":7},"environment":{"uuid":"first"},"runtime":{},"process":{"host":"node"},
             "steps":[{"step":1,"stage":"local","signed_batch":["p"],"bound_cache":["byte-hash"],
                       "physical_cases":{"same":"registered"},"proof_enabled":True}]}
        paired((None,key),(None,deepcopy(key)))
        for name,value,reason in (("initial",{"seed":8},"initial RNG"),("environment",{"uuid":"second"},"board")):
            bad=deepcopy(key)
            bad[name]=value
            with self.assertRaisesRegex(ValueError,reason):
                paired((None,key),(None,bad))
        bad=deepcopy(key)
        bad["steps"][0]["bound_cache"]=["unrelated"]
        with self.assertRaisesRegex(ValueError,"physical inputs"):
            paired((None,key),(None,bad))
        with self.assertRaisesRegex(ValueError,"unregistered math"):
            policy({"id":"speed","route":"dummy","qdq":False})


if __name__=="__main__":
    unittest.main()
