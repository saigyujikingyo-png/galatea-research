from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiment import PLAN, TrainingModel, event_at
from experiment_v2 import PLAN as READOUT_PLAN, ReadoutTraining
from latest_frame import LatestFrame, Snapshot
from temporal import TemporalVision
from temporal_v2 import ReadoutVision
import vision_probe as probe
from vision_probe import publish_frames

torch.set_num_threads(1)


def checkpoint(arm):
    """Use each trainer's actual exported core/config envelope, without a fit."""
    torch.manual_seed(1701)
    if arm in ("reset", "carry"):
        model, plan = TrainingModel("synthetic-probe-v1"), PLAN
    else:
        model, plan = ReadoutTraining("synthetic-probe-v1", arm), READOUT_PLAN
    saved = {"config": asdict(model.core.config), "state_dict": model.core.state_dict(),
             "training_state": model.state_dict(), "seed": 1701, "arm": arm,
             "plan": deepcopy(plan)}
    if arm not in ("reset", "carry"):
        # Source provenance is supplied by the existing trainer, not inferred by the probe.
        from experiment_v2 import source_pins
        saved["source_pins"] = source_pins()
    return saved, model.core.eval()


def event():
    values = torch.linspace(.1, .9, 2*384).reshape(1, 1, 2, 384)
    batch = {"region_values": values, "region_known": torch.ones((1, 1, 2), dtype=torch.bool),
             "known": torch.ones((1, 1, 2), dtype=torch.bool),
             "global_values": values.mean(2), "observed": torch.ones((1, 1), dtype=torch.bool),
             "geometry": torch.zeros((1, 1, 2, 8)), "dt": torch.tensor([[.2]]),
             "query": values[0, 0, :1].clone(), "query_known": torch.ones((1, 1), dtype=torch.bool)}
    return event_at(batch, 0, "synthetic-probe-v1")


class CheckpointMechanisms(unittest.TestCase):
    def load(self, saved):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"final.pt"
            torch.save(saved, path)
            return probe.load_probe_checkpoint(path, feature_version="synthetic-probe-v1",
                                                device=torch.device("cpu"))

    def compare(self, arm, expected_class, carry):
        saved, original = checkpoint(arm)
        loaded, actual_carry = self.load(saved)
        self.assertIs(type(loaded), expected_class)
        self.assertEqual(actual_carry, carry)
        self.assertFalse(loaded.training)
        frame = event()
        original_state = loaded_state = None
        with torch.inference_mode():
            for _ in range(2):
                expected, original_state = original(frame, original_state, carry_state=carry)
                actual, loaded_state = loaded(frame, loaded_state, carry_state=actual_carry)
                self.assertEqual(set(actual), set(expected))
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                for key in ("objects", "scene", "object_seen", "scene_seen"):
                    torch.testing.assert_close(getattr(loaded_state, key), getattr(original_state, key),
                                               rtol=0, atol=0)

    def test_legacy_export_preserves_reset_and_carry_exactly(self):
        for arm in ("reset", "carry"):
            with self.subTest(arm=arm):
                self.compare(arm, TemporalVision, arm == "carry")

    def test_readout_export_preserves_both_arms_and_carries_state(self):
        for arm in ("reference-v1", "matched-balanced-v2"):
            with self.subTest(arm=arm):
                self.compare(arm, ReadoutVision, True)

    def test_unknown_or_inconsistent_plan_and_arm_are_rejected(self):
        saved, _ = checkpoint("matched-balanced-v2")
        cases = []
        for plan in (None, {}, {**READOUT_PLAN, "schema": "future-v3"},
                     {**READOUT_PLAN, "state": "reset"}, {**READOUT_PLAN, "threshold": .9}):
            bad = deepcopy(saved); bad["plan"] = plan; cases.append(bad)
        for arm in (None, "carry", "other"):
            bad = deepcopy(saved); bad["arm"] = arm; cases.append(bad)
        bad = deepcopy(saved); bad["plan"] = deepcopy(PLAN); cases.append(bad)
        legacy, _ = checkpoint("carry")
        bad = deepcopy(legacy); bad["arm"] = "reference-v1"; cases.append(bad)
        for index, bad in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.load(bad)

    def test_feature_identity_and_event_dimensions_must_match(self):
        saved, _ = checkpoint("carry")
        for key, value in (("feature_version", "different-features"), ("visual_dim", 192),
                           ("geometry_dim", 4), ("auditory_dim", 6), ("body_dim", 3)):
            bad = deepcopy(saved); bad["config"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load(bad)
        for config in (None, {**saved["config"], "unknown_field": True}):
            bad = deepcopy(saved); bad["config"] = config
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.load(bad)

    def test_cross_type_or_shape_weights_cannot_load_non_strictly(self):
        legacy, _ = checkpoint("carry")
        readout, _ = checkpoint("matched-balanced-v2")
        cases = []
        bad = deepcopy(legacy); bad["state_dict"] = readout["state_dict"]; cases.append(bad)
        bad = deepcopy(readout); bad["state_dict"] = legacy["state_dict"]; cases.append(bad)
        bad = deepcopy(readout); bad["config"]["hidden"] = 32; cases.append(bad)
        for index, bad in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(RuntimeError):
                self.load(bad)


class ProbeStateMechanisms(unittest.TestCase):
    def run_probe(self, arm):
        """Exercise the real consumer loop/models with synthetic features and delivery time."""
        clock = FakeTime()
        samples = [(10., 10.1), (10.2, 11.3), (11.4, 11.5)]
        calls = []

        class Encoder:
            feature_version = "synthetic-probe-v1"
            def encode(self, images, boxes):
                index = int(images[0][0, 0, 0])
                if clock.value >= 10.:
                    clock.value = samples[index][1]
                value = .1*(index+1)
                return {"regions": torch.full((1, 2, 384), value),
                        "region_known": torch.ones((1, 2), dtype=torch.bool),
                        "global": torch.full((1, 384), value)}

        class Delivery(LatestFrame):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.index, self.epoch = 0, None
            def open_epoch(self, source, source_epoch, domain, opened_at):
                self.epoch = source_epoch
                super().open_epoch(source, source_epoch, domain, opened_at)
            def take_after(self, cursor):
                if self.index == len(samples):
                    clock.value = 14.
                    return None
                index = self.index; self.index += 1
                clock.value = samples[index][0]
                self.publish(Snapshot("synthetic-file", self.epoch, index, clock.value,
                                      "edge-mono", 2, 2, "rgb8", bytes([index])*12))
                return super().take_after(cursor)

        class InlineProducer:
            def __init__(self, *, target, **kwargs): self.target = target
            def start(self): self.target()
            def join(self, **kwargs): pass
            def is_alive(self): return False

        def start(_):
            clock.value = 10.
            return 10., 14.

        def construct(kind):
            def create(*args, **kwargs):
                model = kind(*args, **kwargs)
                def before(module, args, kwargs):
                    calls.append({"frame": args[0], "previous": args[1],
                                  "carry": kwargs["carry_state"]})
                def after(module, args, output): calls[-1]["next"] = output[1]
                model.register_forward_pre_hook(before, with_kwargs=True)
                model.register_forward_hook(after)
                return model
            return create

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = np.stack([np.full((2, 2, 3), i, np.uint8) for i in range(3)])
            scene = root/"scene.npz"
            np.savez(scene, rgb=images, boxes=np.zeros((3, 2, 4), np.float32),
                     geometry=np.zeros((3, 2, 8), np.float32), visible=np.ones((3, 2), bool))
            saved, _ = checkpoint(arm)
            artifact = root/"final.pt"; torch.save(saved, artifact)
            with patch.object(probe, "edge_device", return_value=torch.device("cpu")), \
                 patch.object(probe.FrozenDino, "local", return_value=Encoder()), \
                 patch.object(probe, "TemporalVision", construct(TemporalVision)), \
                 patch.object(probe, "ReadoutVision", construct(ReadoutVision), create=True), \
                 patch.object(probe, "LatestFrame", Delivery), \
                 patch.object(probe, "Thread", InlineProducer), \
                 patch.object(probe, "publish_frames", return_value=[0, 1, 2]), \
                 patch.object(probe, "wait_start", side_effect=start), \
                 patch.object(probe.time, "perf_counter", side_effect=clock), \
                 patch.object(probe.time, "sleep", side_effect=clock.sleep), \
                 patch.object(probe.torch.cuda, "reset_peak_memory_stats"), \
                 patch.object(probe.torch.cuda, "synchronize"), \
                 patch.object(probe.torch.cuda, "get_device_name", return_value="synthetic-cpu"), \
                 patch.object(probe.torch.cuda, "max_memory_allocated", return_value=0), \
                 patch("builtins.print"):
                probe.run(root/"unused-encoder", artifact, scene,
                          hashlib.sha256(scene.read_bytes()).hexdigest(), root/"out", root/"start.json")
            result = json.loads((root/"out/result.json").read_text())
        self.assertEqual([row["accepted"] for row in result["frames"]], [True, False, True])
        self.assertEqual((result["processed"], result["accepted"]), (3, 2))
        self.assertIsNone(calls[0]["previous"])
        self.assertIs(calls[1]["previous"], calls[0]["next"])
        self.assertIs(calls[2]["previous"], calls[0]["next"])
        self.assertIsNot(calls[2]["previous"], calls[1]["next"])
        for call, expected_dt in zip(calls, (0., .2, 1.4)):
            self.assertAlmostEqual(call["frame"].dt_seconds.item(), expected_dt, places=6)
            self.assertEqual(call["carry"], arm != "reset")
            self.assertEqual(call["frame"].feature_version, "synthetic-probe-v1")
            self.assertFalse(call["frame"].query_known.any().item())

    def test_readout_consumer_rejects_expired_state_without_resetting_its_carry_arm(self):
        self.run_probe("matched-balanced-v2")

    def test_legacy_and_reference_consumer_keep_the_original_state_commit_boundary(self):
        for arm in ("reset", "carry", "reference-v1"):
            with self.subTest(arm=arm):
                self.run_probe(arm)


class FakeTime:
    def __init__(self, delay_first=False):
        self.value, self.delay_first = 0., delay_first
    def __call__(self):
        return self.value
    def sleep(self, amount):
        self.value += amount
        if self.delay_first:
            self.value += .45
            self.delay_first = False


class RecordingChannel(LatestFrame):
    def __init__(self, clock):
        super().__init__(max_bytes=16)
        self.clock, self.frames, self.closed_at = clock, [], None
        self.open_epoch("synthetic-file", "epoch", "edge-mono", 0.)
    def publish(self, snapshot):
        accepted = super().publish(snapshot)
        if accepted:
            self.frames.append(snapshot)
        return accepted
    def close(self):
        self.closed_at = self.clock()
        super().close()


class OfferedRateMechanisms(unittest.TestCase):
    def test_last_frame_remains_available_until_window_end(self):
        clock = FakeTime()
        channel = RecordingChannel(clock)
        offered = publish_frames(channel, [b"a", b"b"], width=1, height=1, epoch="epoch",
                                 start=0., stop=1., rate=5., clock=clock, sleep=clock.sleep)
        self.assertEqual(offered, [0, 1, 2, 3, 4])
        self.assertAlmostEqual(channel.frames[-1].captured_at, .8)
        self.assertEqual(channel.closed_at, 1.)

    def test_late_producer_skips_slots_instead_of_catching_up_with_burst(self):
        clock = FakeTime(delay_first=True)
        channel = RecordingChannel(clock)
        offered = publish_frames(channel, [b"a"], width=1, height=1, epoch="epoch",
                                 start=0., stop=1., rate=5., clock=clock, sleep=clock.sleep)
        self.assertEqual(offered, [0, 3, 4])
        self.assertEqual(channel.closed_at, 1.)


if __name__ == "__main__":
    unittest.main()
