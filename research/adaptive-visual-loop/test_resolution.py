"""Synthetic RGB-resolution controls. No trained model, device or external data."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image
import torch
from experiment import transformed_records, RTDetrConsumer
from loop import DetailBudget, make_local_view

# Captured from the original da8006 generator before this slice changed it.
DEFAULT_GOLDENS = {0: 'a4d2044c8e9e32e6c3b03b0c54bcac31d8992289fee15830719e3f124103d873', 1: '37c78d7b6596cf83b975d3c75266ccc61a97f39c62c2f6d5cbaef793c98e74f8'}


def source_pixels(width=640, height=384, *, flat=False):
    yy, xx = np.indices((height, width))
    if flat:
        rgb = np.full((height, width, 3), (80, 130, 180), dtype=np.uint8)
    else:
        checker = (((xx // 4 + yy // 4) % 2) * 240 + 8).astype(np.uint8)
        rgb = np.stack((checker, (xx % 256).astype(np.uint8),
                        (yy % 256).astype(np.uint8)), axis=-1)
    source = {"image": {"id": 900001, "width": width, "height": height},
              "annotations": [{"bbox": [width / 8, height / 6, width / 2, height / 2],
                               "category_id": 1}]}
    return source, rgb


def records_digest(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(row.rgb.tobytes())
        h.update(row.frame.gray.tobytes())
        metadata = {"stamp": asdict(row.frame.stamp),
                    "truth": [asdict(v) for v in row.truth],
                    "features": row.features, "aligned": row.aligned,
                    "relevance": row.relevance}
        h.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


class ResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.source, cls.rgb = source_pixels()
        cls.before = cls.rgb.tobytes()
        cls.low = [transformed_records(cls.source, cls.rgb, v) for v in (0, 1)]
        cls.high = [transformed_records(cls.source, cls.rgb, v, rgb_size=(640, 384))
                    for v in (0, 1)]

    def test_default_matches_original_bytes(self):
        for variant in (0, 1):
            self.assertEqual(records_digest(self.low[variant]), DEFAULT_GOLDENS[variant])
            explicit = transformed_records(self.source, self.rgb, variant, rgb_size=(160, 96))
            self.assertEqual(records_digest(explicit), DEFAULT_GOLDENS[variant])

    def test_geometry_clock_truth_and_analysis_are_paired(self):
        for variant in (0, 1):
            self.assertEqual(len(self.high[variant]), 90)
            for low, high in zip(self.low[variant], self.high[variant]):
                a, b = asdict(low.frame.stamp), asdict(high.frame.stamp)
                self.assertEqual((a.pop("width"), a.pop("height")), (160, 96))
                self.assertEqual((b.pop("width"), b.pop("height")), (640, 384))
                self.assertEqual(a, b)
                self.assertEqual(low.truth, high.truth)
                self.assertEqual(low.features, high.features)
                self.assertEqual(high.frame.gray.shape, (48, 80))
                np.testing.assert_array_equal(low.frame.gray, high.frame.gray)
                self.assertEqual(high.rgb.shape, (384, 640, 3))
                high.frame.check()
                self.assertEqual(high.relevance, low.relevance)
                self.assertEqual(high.aligned, low.aligned)
        self.assertEqual(self.rgb.tobytes(), self.before)

    def test_occlusion_and_reappearance_remain_on_the_original_grid(self):
        for index, row in enumerate(self.high[1]):
            hidden = 40 <= index < 50
            self.assertEqual(row.frame.stamp.seq, index)
            self.assertEqual(row.frame.stamp.t, index / 30)
            self.assertEqual(len(row.truth) == 0, hidden)
            if hidden:
                self.assertFalse(np.any(row.rgb))
                self.assertFalse(np.any(row.frame.gray))
        self.assertTrue(np.any(self.high[1][39].rgb))
        self.assertTrue(np.any(self.high[1][50].rgb))

    def test_high_rgb_is_rendered_from_original_source(self):
        # The legacy 640x384 source at variant0/time0 occupies136x82 at(12,7).
        # Its paired detailed view must render the ORIGINAL into544x328 at(48,28).
        expected = Image.new("RGB", (640, 384), (0, 0, 0))
        expected.paste(Image.fromarray(self.rgb).resize((544, 328), Image.Resampling.BILINEAR),
                       (48, 28))
        high = self.high[0][0]
        np.testing.assert_array_equal(high.rgb, np.asarray(expected))
        enlarged_low = np.asarray(Image.fromarray(self.low[0][0].rgb).resize(
            (640, 384), Image.Resampling.BILINEAR))
        self.assertFalse(np.array_equal(high.rgb, enlarged_low))
        native_contrast = float(high.rgb[32:352, 52:588, 0].std())
        lost_contrast = float(enlarged_low[32:352, 52:588, 0].std())
        self.assertGreater(native_contrast, 2 * lost_contrast + 20)

    def test_real_local_crop_reaches_original_640_consumer(self):
        high = self.high[0][0]
        box = (.25, .25, .5, .5)
        view = make_local_view(high.rgb, high.frame.stamp, box, encoder_key="synthetic")
        self.assertEqual(view.crop, (160, 96, 320, 192))
        self.assertEqual(view.parent_stamp, high.frame.stamp)
        self.assertFalse(view.rgb.flags.writeable)
        np.testing.assert_array_equal(view.rgb, high.rgb[96:288, 160:480])

        class Processor:
            def __call__(self, *, images, return_tensors):
                self.received = np.array(images)
                pixels = np.array(images.resize((640, 640), Image.Resampling.BILINEAR))
                return {"pixel_values": torch.from_numpy(pixels.copy()).permute(2, 0, 1)[None].float()}

            def post_process_object_detection(self, output, *, threshold, target_sizes):
                self.target_sizes = target_sizes.tolist()
                h, w = self.target_sizes[0]
                return [{"boxes": torch.tensor([[0., 0., float(w), float(h)]]),
                         "labels": torch.tensor([0]), "scores": torch.tensor([.9])}]

        class Model:
            def eval(self):
                return self

            def __call__(self, **inputs):
                self.shape = tuple(inputs["pixel_values"].shape)
                return None

        processor, model = Processor(), Model()
        clock = iter((.01, .02))
        consumer = RTDetrConsumer(processor, model, device="cpu", encoder_key="synthetic",
                                 now=lambda: next(clock))
        budget = DetailBudget(1, 640 * 640)
        result = budget.execute(view, consumer)
        np.testing.assert_array_equal(processor.received, view.rgb)
        self.assertEqual(processor.target_sizes, [[192, 320]])
        self.assertEqual(model.shape, (1, 3, 640, 640))
        self.assertEqual(result.detections[0][0], (0., 0., 1., 1.))
        self.assertEqual((budget.calls, budget.pixels, consumer.model_calls), (1, 640 * 640, 1))
        self.assertFalse(torch.cuda.is_initialized())

    def test_crop_boundaries_use_the_actual_rgb_grid(self):
        for row in (self.low[0][0], self.high[0][0]):
            width, height = row.frame.stamp.width, row.frame.stamp.height
            cases = [((0., 0., 1., 1.), (0, 0, width, height)),
                     ((0., 0., 1/width, 1/height), (0, 0, 1, 1)),
                     (((width-1)/width, (height-1)/height, 1/width, 1/height),
                      (width-1, height-1, 1, 1))]
            for box, expected in cases:
                view = make_local_view(row.rgb, row.frame.stamp, box, encoder_key="synthetic")
                self.assertEqual(view.crop, expected)
                x, y, w, h = expected
                np.testing.assert_array_equal(view.rgb, row.rgb[y:y+h, x:x+w])
                self.assertFalse(view.rgb.flags.writeable)
            for outside in ((-1/width, 0., 1/width, 1/height),
                            (1., 0., 1/width, 1/height)):
                with self.assertRaises(ValueError):
                    make_local_view(row.rgb, row.frame.stamp, outside, encoder_key="synthetic")

    def test_small_native_image_does_not_gain_invented_texture(self):
        source, rgb = source_pixels(40, 24, flat=True)
        row = transformed_records(source, rgb, 0, rgb_size=(640, 384))[0]
        # A larger output grid may interpolate a small source; it cannot add information.
        expected = np.broadcast_to(np.array((80, 130, 180), dtype=np.uint8), (328, 544, 3))
        np.testing.assert_array_equal(row.rgb[28:356, 48:592], expected)
        row.frame.check()

    def test_only_the_explicit_resolution_pair_is_supported(self):
        for size in ((320, 192), (640, 480), (0, 0), (640,), None):
            with self.subTest(size=size), self.assertRaises(ValueError):
                transformed_records(self.source, self.rgb, 0, rgb_size=size)


if __name__ == "__main__":
    unittest.main()
