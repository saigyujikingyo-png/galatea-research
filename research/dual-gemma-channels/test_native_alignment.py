"""CPU regression checks for paired full-vocabulary and physical-input comparisons."""
import copy
import unittest

import torch

from native_alignment import measure, score_logits, tensor_metrics
from pilot_inputs import CHOICES


def text_record():
    pos = torch.arange(2)
    x = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    return {"rendered": "synthetic", "lexical_ids": [8, 9], "row": {
                "kind": "question", "key": "x", "pair": "p", "target": None, "last_position": 1,
                "rgb_sha256": None, "image_rows": [], "emitted": None},
            "actual": {"embed_ids": torch.tensor([8, 9]), "position_ids": pos, "embeddings_sha256": "one",
                       "layer_24": x, "layer_30": x, "sampled_hidden": x,
                       "native_logits": torch.zeros(1, 262144, dtype=torch.bfloat16)}}


class AlignmentTests(unittest.TestCase):
    def test_tie_and_full_distribution(self):
        a, b = (torch.zeros(1, 262144, dtype=torch.bfloat16) for _ in range(2))
        b[0, CHOICES[0]] = 1
        values = score_logits(a, b, True)
        self.assertFalse(values["same_candidate_direction"])
        self.assertEqual(values["margin_a_minus_b"], [0, 1])
        self.assertEqual(values["top1"], [0, CHOICES[0]])
        self.assertEqual(values["top_ties"], [262144, 1])
        self.assertGreater(values["tv"], 0)
        b.zero_()
        b[0, 7] = 1
        values = score_logits(a, b, True)
        self.assertTrue(values["same_candidate_direction"])
        self.assertGreater(values["tv"], 0)

    def test_float_bits_and_numerical_equality(self):
        a, b = torch.tensor([0.0, 3.0]), torch.tensor([-0.0, 3.0])
        self.assertFalse(tensor_metrics(a, b)["byte_equal"])
        self.assertEqual(tensor_metrics(a, b)["different_values"], 0)
        self.assertFalse(tensor_metrics(a, a.bfloat16())["byte_equal"])
        self.assertIsNone(tensor_metrics(a*0, a)["relative_l2"])
        with self.assertRaises(ValueError):
            tensor_metrics(a, torch.tensor([float("nan"), 3.0]))

    def test_member_tokens_and_positions(self):
        a = text_record()
        for key in ("embed_ids", "position_ids"):
            b = copy.deepcopy(a)
            b["actual"][key][0] += 1
            with self.assertRaisesRegex(ValueError, key):
                measure(a, b)
        b = copy.deepcopy(a)
        b["row"]["target"] = 0
        with self.assertRaisesRegex(ValueError, "member inputs"):
            measure(a, b)

    def test_applied_image_and_layer_differences(self):
        a = text_record()
        a["row"]["kind"], a["row"]["image_rows"] = "donor", [0]
        a["actual"].update(pixels={"dtype": "torch.bfloat16", "shape": [1, 2], "sha256": "a"},
                           patch_positions=torch.tensor([[3, 4]]), encoded_image=torch.zeros(1, 2))
        for key in ("pixels", "patch_positions"):
            b = copy.deepcopy(a)
            if key == "pixels":
                b["actual"][key]["sha256"] = "b"
            else:
                b["actual"][key][0, 1] += 1
            with self.assertRaisesRegex(ValueError, "applied pixels"):
                measure(a, b)
        b = copy.deepcopy(a)
        b["actual"]["encoded_image"][0, 0] = 1
        b["actual"]["embeddings_sha256"] = "two"
        result = measure(a, b)
        self.assertFalse(result["embeddings_byte_equal"])
        self.assertEqual(result["activations"]["encoded_image"]["max_abs"], 1.0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
