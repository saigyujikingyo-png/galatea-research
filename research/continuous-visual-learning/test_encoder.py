"""Pure adapter tests with fake backbone tensors; no weights or sensors."""
from types import SimpleNamespace
import unittest
import tempfile
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from encoder import OFFICIAL, FrozenDino, Letterbox, prepare_rgb, region_features, split_tokens


class FakeBackbone(nn.Module):
    def __init__(self, patch, registers):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(1., 5.))
        self.count = 1+registers+(224//patch)**2

    def forward(self, pixel_values):
        b = pixel_values.shape[0]
        hidden = self.weight[None, None].expand(b, self.count, -1).clone()
        hidden[:, 1:] += torch.arange(self.count-1, device=hidden.device)[None, :, None]*0.001
        return SimpleNamespace(last_hidden_state=hidden)


class EncoderMechanisms(unittest.TestCase):
    def test_letterbox_preserves_full_non_square_field(self):
        source = np.zeros((80, 160, 3), np.uint8)
        source[:, :20, 0] = 255
        source[:, -20:, 2] = 255
        pixels, transforms = prepare_rgb([source])
        self.assertEqual(pixels.shape, (1, 3, 224, 224))
        t = transforms[0]
        self.assertEqual((t.x, t.y, t.width, t.height), (0, 56, 224, 112))
        self.assertGreater(pixels[0, 0, 100, 1].item(), 2)
        self.assertGreater(pixels[0, 2, 100, -2].item(), 2)
        self.assertTrue(torch.isfinite(pixels).all())

    def test_v3_registers_are_not_regions(self):
        tokens = torch.zeros(1, 1+4+196, 2)
        tokens[:, 0, 1] = 1
        tokens[:, 1:5] = 10000
        tokens[:, 5:, 0] = 1
        global_features, patches = split_tokens(tokens, 16, 4)
        torch.testing.assert_close(global_features, torch.tensor([[0., 1.]]))
        self.assertEqual(patches.shape, (1, 196, 2))
        self.assertEqual(patches.max().item(), 1)
        with self.assertRaises(ValueError):
            split_tokens(tokens, 16, 0)

    def test_v2_and_v3_accept_their_distinct_grids(self):
        for patch, registers in ((14, 0), (16, 4)):
            with self.subTest(patch=patch):
                model = FakeBackbone(patch, registers)
                encoder = FrozenDino(model, version="fake", patch_size=patch,
                                     registers=registers, device="cpu", dtype=torch.float32)
                out = encoder.encode([np.zeros((96, 128, 3), np.uint8)],
                                     torch.tensor([[[0., 0., 1., 1.], [0., 0., 0., 0.]]]))
                self.assertEqual(out["regions"].shape, (1, 2, 4))
                self.assertEqual(out["region_known"].tolist(), [[True, False]])
                self.assertFalse(out["global"].requires_grad)
                self.assertFalse(model.weight.requires_grad)
                self.assertEqual(out["regions"][0, 1].count_nonzero().item(), 0)

    def test_padding_and_outside_roi_patches_do_not_enter_pool(self):
        patch = torch.full((1, 196, 2), 10000.)
        grid = patch.reshape(1, 14, 14, 2)
        grid[:, 3:10, :7, 0], grid[:, 3:10, :7, 1] = 1., 0.
        transforms = [Letterbox(224, 112, 0, 48, 224, 112)]
        pooled, known = region_features(
            patch, torch.tensor([[[0., 0., .5, 1.]]]), transforms, 16)
        torch.testing.assert_close(pooled, torch.tensor([[[1., 0.]]]))
        self.assertTrue(known.item())

    def test_region_intersection_weights_boundary_patches(self):
        patches = torch.zeros(1, 196, 2)
        patches[:, 0] = torch.tensor([1., 0.])
        patches[:, 1] = torch.tensor([0., 1.])
        pooled, _ = region_features(patches, torch.tensor([[[0., 0., 24/224, 16/224]]]),
                                   [Letterbox(224, 224, 0, 0, 224, 224)], 16)
        expected = torch.tensor([[[2., 1.]]])
        expected = expected/expected.norm(dim=-1, keepdim=True)
        torch.testing.assert_close(pooled, expected)


    def test_changed_config_and_self_updated_pin_cannot_change_feature_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = json.dumps({"model_type": "dinov2", "hidden_size": 384,
                                 "num_attention_heads": 12}).encode()
            (directory/"config.json").write_bytes(config)
            repo, revision, weight_hash = OFFICIAL["dinov2"]
            pin = {"repo": repo, "revision": revision,
                   "files": {"config.json": {"sha256": hashlib.sha256(config).hexdigest()},
                             "model.safetensors": {"sha256": weight_hash}}}
            (directory/"PIN.json").write_text(json.dumps(pin), encoding="utf-8")
            # No weights are created or loaded: the trusted config pin rejects first.
            with self.assertRaisesRegex(ValueError, "official configuration differs"):
                FrozenDino.local(directory, device="cpu", dtype=torch.float32)

    def test_invalid_images_and_regions_rejected(self):
        with self.assertRaises(ValueError):
            prepare_rgb([np.zeros((4, 4, 3), np.float32)])
        for boxes in ([[[.8, .1, .2, .5]]], [[[0., 0., 2., 1.]]]):
            with self.assertRaises(ValueError):
                region_features(torch.zeros(1, 196, 2), torch.tensor(boxes),
                                [Letterbox(224, 224, 0, 0, 224, 224)], 16)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
