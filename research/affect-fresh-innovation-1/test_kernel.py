"""Portable, CPU-only synthetic checks for current-only continuous innovation.

Optional --legacy-kernel supplies the exact frozen base source for byte/gradient
compatibility. --legacy-red runs the stale-observation specification against
that original kernel and is expected to fail. No training, network or device API.
Temporary artifacts use tempfile's caller-selected directory and are retained.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / "affect-held-innovation-1/kernel.py"
LEGACY_SHA = "7ce5e132f2938ccc1d523482016acc76294be39ccf666b19c73b78fd21c76d0d"
LEGACY, LEGACY_RED = None, False
spec = importlib.util.spec_from_file_location("fresh_innovation_kernel", KERNEL)
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
torch = k.torch


def load_legacy(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != LEGACY_SHA:
        raise ValueError("FROZEN_LEGACY_SOURCE_HASH")
    module = types.ModuleType("fresh_innovation_frozen_legacy")
    # Only the frozen Python kernel is supplied; shared model/protocol remain at
    # the reviewed source tree, not relative to the caller's artifact directory.
    module.__file__ = str(KERNEL)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def candidate(coalesced=False, dtype=torch.float32):
    flags = {"continuous_innovation": True, "coalesced_checks": coalesced}
    if not LEGACY_RED:
        flags["fresh_innovation"] = True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(74123)
        model = k.model_class(**flags)(8).to(dtype=dtype)
    with torch.no_grad():
        generator = torch.Generator(device="cpu").manual_seed(9162)
        model.innovation_K.copy_(.15 * torch.randn(model.innovation_K.shape, generator=generator, dtype=dtype))
    return model


def deterministic(coalesced=False):
    model = candidate(coalesced)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.rate.bias.fill_(math.log((60000. - 1000.) / (3600000. - 60000.)))
        model.head.weight[5, 0] = 1.
        model.innovation_K[0, 5] = 1.
    return model


def frame(batch=1, slot=5, value=1., age=0.):
    x = torch.zeros(batch, 48)
    x[:, slot], x[:, 16 + slot], x[:, 32 + slot] = value, 1., age
    return x


def initialized(model, batch=1):
    state = model.initial(batch)
    return state._replace(initialized=torch.ones_like(state.initialized))


def signature(prediction, state):
    return {"prediction": prediction.detach().tolist(),
            "state": [v.detach().tolist() for v in state]}


def rollout_gradient(model, frames):
    state = model.initial(frames[0].shape[0])
    outputs, inputs, loss = [], [], None
    for i, original in enumerate(frames):
        x = original.detach().clone().requires_grad_(True)
        inputs.append(x)
        prediction, state = model.step(x, state, x.new_full((len(x),), 0. if i == 0 else 1370.),
                                       reset=i == 3)
        outputs.extend([prediction.detach(), *(v.detach() for v in state)])
        term = prediction.square().sum() + state.h.square().sum() + state.mu.square().sum() + state.tau.sum() / 1e6
        loss = term if loss is None else loss + term
    loss.backward()
    gradients = {n: None if p.grad is None else p.grad.detach().clone() for n, p in model.named_parameters()}
    gradients.update({"input-" + str(i): None if x.grad is None else x.grad.detach().clone() for i, x in enumerate(inputs)})
    return outputs, gradients


class FreshInnovationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = Path(tempfile.mkdtemp(prefix="affect-fresh-kernel-"))

    def equal_result(self, left, right):
        self.assertTrue(torch.equal(left[0], right[0]))
        for a, b in zip(left[1], right[1]):
            self.assertTrue(torch.equal(a, b))
        if len(left) == 3:
            self.assertEqual(left[2] is None, right[2] is None)
            if left[2] is not None:
                for name in left[2]:
                    self.assertTrue(torch.equal(left[2][name], right[2][name]))

    def equal_rollout(self, left, right, frames):
        right.load_state_dict(left.state_dict())
        a, ga = rollout_gradient(left, frames)
        b, gb = rollout_gradient(right, frames)
        self.assertEqual(ga.keys(), gb.keys())
        for i, (x, y) in enumerate(zip(a, b)):
            self.assertTrue(torch.equal(x, y), f"output/state {i}")
        for name in ga:
            self.assertEqual(ga[name] is None, gb[name] is None, name)
            if ga[name] is not None:
                self.assertTrue(torch.equal(ga[name], gb[name]), "gradient " + name)

    def test_closed_selection_and_format_flags(self):
        self.assertIs(k.model_class(), k.HeldInnovationObservationFlow)
        self.assertIs(k.model_class(continuous_innovation=True), k.ContinuousInnovationObservationFlow)
        for coalesced in (False, True):
            expected = (k.CoalescedFreshContinuousInnovationObservationFlow if coalesced
                        else k.FreshContinuousInnovationObservationFlow)
            self.assertIs(k.model_class(continuous_innovation=True, fresh_innovation=True,
                                       coalesced_checks=coalesced), expected)
        for flag in (0, 1, None, "true"):
            with self.assertRaisesRegex(ValueError, "FRESH_INNOVATION"):
                k.model_class(continuous_innovation=True, fresh_innovation=flag)
        with self.assertRaisesRegex(ValueError, "FRESH_REQUIRES_CONTINUOUS"):
            k.model_class(fresh_innovation=True)

    def test_known_stale_does_not_correct_current_state(self):
        # Analytic red: old J yields tanh(.5), although the observation is old.
        for coalesced in (False, True):
            with self.subTest(coalesced=coalesced):
                model = deterministic(coalesced)
                _, state = model.step(frame(age=.7), initialized(model), torch.zeros(1))
                self.assertTrue(torch.equal(state.h, torch.zeros_like(state.h)),
                                f"stale current correction={state.h[0, 0].item()}")

    def test_fresh_signed_analytic_correction(self):
        for coalesced in (False, True):
            for slot in (5, 11):
                for sign in (-1., 1.):
                    with self.subTest(coalesced=coalesced, slot=slot, sign=sign):
                        model = deterministic(coalesced)
                        with torch.no_grad():
                            model.innovation_K.zero_()
                            model.innovation_K[0, slot] = 1.
                        _, state = model.step(frame(slot=slot, value=sign), initialized(model), torch.zeros(1))
                        self.assertEqual(state.h[0, 0].item(), torch.tanh(torch.tensor(sign / 2)).item())

    def test_fresh_exact_outputs_states_and_gradients_vs_frozen_j(self):
        if LEGACY is None:
            self.skipTest("Supply --legacy-kernel for exact frozen-source comparison")
        frames = [frame(3, slot=5, value=.6), frame(3, slot=11, value=-.4),
                  torch.zeros(3, 48), frame(3, slot=0, value=.8), frame(3, slot=5, value=-.2)]
        frames[1][1].zero_()
        for coalesced in (False, True):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(coalesced=coalesced, dtype=dtype):
                    new = candidate(coalesced, dtype)
                    old = LEGACY.model_class(continuous_innovation=True, coalesced_checks=coalesced)(8).to(dtype)
                    self.equal_rollout(new, old, [x.to(dtype) for x in frames])

    def test_old_default_and_j_unchanged_vs_frozen_source(self):
        if LEGACY is None:
            self.skipTest("Supply --legacy-kernel for exact frozen-source comparison")
        frames = [frame(2, value=.6), frame(2, slot=11, value=-.7, age=.5),
                  frame(2, slot=2, value=1.), torch.zeros(2, 48), frame(2, slot=0, value=.8, age=.01)]
        for continuous in (False, True):
            for coalesced in (False, True):
                with self.subTest(continuous=continuous, coalesced=coalesced):
                    flags = {"continuous_innovation": continuous, "coalesced_checks": coalesced}
                    new, old = k.model_class(**flags)(8), LEGACY.model_class(**flags)(8)
                    with torch.no_grad():
                        new.innovation_K.fill_(.07)
                    self.equal_rollout(new, old, frames)

    def test_coalesced_matches_checked_with_stale_and_mixed_rows(self):
        frames = [frame(3, value=.7), frame(3, slot=11, value=-.8, age=.4),
                  frame(3, slot=0, value=.2), frame(3, value=-.5)]
        frames[1][1, 43] = 0.
        frames[1][2].zero_()
        self.equal_rollout(candidate(False), candidate(True), frames)

    def test_mixed_batch_fresh_stale_missing(self):
        for coalesced in (False, True):
            model = deterministic(coalesced)
            x = frame(3)
            x[1, 37], x[2] = .1, 0.
            _, state = model.step(x, initialized(model, 3), torch.zeros(3))
            expected = torch.zeros_like(state.h)
            expected[0, 0] = torch.tanh(torch.tensor(.5))
            self.assertTrue(torch.equal(state.h, expected))

    def test_stale_still_updates_context_and_future_flow(self):
        for coalesced in (False, True):
            model = deterministic(coalesced)
            with torch.no_grad():
                model.input.weight[1, 5] = 1.
                model.input.weight[1, 37] = .4
                model.context.weight[1, 1] = 1.
                model.target.weight[1, 1] = 1.
                model.rate.weight[1, 1] = .2
            _, plus = model.step(frame(age=.3), initialized(model), torch.zeros(1))
            _, minus = model.step(frame(value=-1., age=.3), initialized(model), torch.zeros(1))
            self.assertTrue(torch.equal(plus.h, minus.h))
            self.assertFalse(torch.equal(plus.mu, minus.mu))
            self.assertFalse(torch.equal(plus.tau, minus.tau))
            _, later_plus = model.step(torch.zeros(1, 48), plus, torch.tensor([1000.]), event=False)
            _, later_minus = model.step(torch.zeros(1, 48), minus, torch.tensor([1000.]), event=False)
            self.assertFalse(torch.equal(later_plus.h, later_minus.h))

    def test_missing_and_binary_slots_cannot_innovate(self):
        for coalesced in (False, True):
            model = deterministic(coalesced)
            with torch.no_grad():
                model.innovation_K.fill_(2.)
            for x in (torch.zeros(1, 48), frame(slot=2), frame(slot=3), frame(slot=10)):
                _, state = model.step(x, initialized(model), torch.zeros(1))
                self.assertTrue(torch.equal(state.h, torch.zeros_like(state.h)))

    def test_first_observation_and_reset_keep_encoder_initialization(self):
        for coalesced in (False, True):
            model = candidate(coalesced)
            x = frame(age=.8)
            expected = torch.tanh(model.input(x))
            for reset, state in ((False, model.initial(1)), (True, initialized(model))):
                _, after, current = model.step(x, state, torch.tensor([19.]), reset=reset, return_current=True)
                self.assertTrue(torch.equal(after.h, expected))
                self.assertFalse(bool(current["initialized"].any()))
                self.assertTrue(torch.equal(current["prediction"], k.normalized(k.decoded(model.head(torch.zeros_like(after.h))))))

    def test_current_readout_is_before_correction_and_not_forecast(self):
        model = deterministic()
        state = initialized(model)._replace(h=torch.full((1, 8), .2), mu=torch.full((1, 8), .4))
        prior = k._held_flow(state.h, state.mu, state.tau, torch.tensor([1000.]))
        x = frame()
        prediction, after, current = model.step(x, state, torch.tensor([1000.]), return_current=True)
        self.assertTrue(torch.equal(current["prediction"], k.normalized(k.decoded(model.head(prior)))))
        self.assertFalse(torch.equal(current["prediction"], k.normalized(prediction)))
        self.assertFalse(torch.equal(after.h, prior))
        self.equal_result((prediction, after), model.step(x, state, torch.tensor([1000.])))

    def test_stale_blocks_k_gradient_but_not_encoder_gradient(self):
        for coalesced in (False, True):
            model = candidate(coalesced)
            _, after = model.step(frame(age=.2), initialized(model), torch.zeros(1))
            loss = after.h.sum() + after.mu.square().sum() + after.tau.sum() / 1e6
            loss.backward()
            self.assertTrue(torch.equal(model.innovation_K.grad, torch.zeros_like(model.innovation_K)))
            self.assertGreater(model.input.weight.grad.abs().sum().item(), 0.)
            model.zero_grad(set_to_none=True)
            _, fresh = model.step(frame(), initialized(model), torch.zeros(1))
            fresh.h.sum().backward()
            self.assertGreater(model.innovation_K.grad.abs().sum().item(), 0.)

    def test_quiet_split_flow_and_no_input_replay(self):
        for coalesced in (False, True):
            model = candidate(coalesced)
            _, state = model.step(frame(), model.initial(1), torch.zeros(1))
            original = state.clone()
            large = model.step(frame(age=.8), state, torch.tensor([10000.]), event=False)
            _, first = model.step(torch.zeros(1, 48), state, torch.tensor([2000.]), event=False)
            split = model.step(frame(value=-1.), first, torch.tensor([8000.]), event=False)
            for a, b in zip(large[1], split[1]):
                if a.dtype == torch.bool:
                    self.assertTrue(torch.equal(a, b))
                else:
                    torch.testing.assert_close(a, b, atol=2e-6, rtol=0)
            torch.testing.assert_close(large[0], split[0], atol=2e-6, rtol=0)
            for a, b in zip(state, original):
                self.assertTrue(torch.equal(a, b))

    def test_unknown_or_invalid_age_is_not_coerced_to_fresh(self):
        for coalesced in (False, True):
            model = candidate(coalesced)
            for age in (float("nan"), float("inf"), -.1, 1.1):
                with self.assertRaises(ValueError):
                    model.step(frame(age=age), initialized(model), torch.zeros(1))
            with self.assertRaises(ValueError):
                model.step(torch.zeros(1, 32), initialized(model), torch.zeros(1))
            # A small positive, representable age is stale; no epsilon threshold.
            _, state = deterministic(coalesced).step(frame(age=1e-8), initialized(model), torch.zeros(1))
            self.assertTrue(torch.equal(state.h, torch.zeros_like(state.h)))

    def test_new_delayed_reading_is_not_distinguishable_from_cached_reading(self):
        # Both descriptions have the same encoded48: the format has no arrival
        # identity bit. Both still feed the encoder; neither corrects current h.
        # This negative capability boundary must not be called delayed filtering.
        model = deterministic()
        new_delayed, cached = frame(age=.25), frame(age=.25)
        self.assertTrue(torch.equal(new_delayed, cached))
        a = model.step(new_delayed, initialized(model), torch.zeros(1))
        b = model.step(cached, initialized(model), torch.zeros(1))
        self.equal_result(a, b)
        self.assertEqual(a[1].h[0, 0].item(), 0.)

    def test_artifact_routes_do_not_alias_old_formats(self):
        for name, flags, expected in (
            ("I", {}, k.FORMAT),
            ("J", {"continuous_innovation": True}, k.CONTINUOUS_FORMAT),
            ("fresh", {"continuous_innovation": True, "fresh_innovation": True}, k.FRESH_CONTINUOUS_FORMAT),
        ):
            model = k.model_class(**flags)(8)
            directory = self.artifacts / ("route-" + name)
            manifest = k.export_model(directory, model, model.export_tensors())
            self.assertEqual(manifest["format"], expected)
            loaded, restored = k.load_model(directory, manifest["weightsSha256"], **flags)
            self.assertEqual(restored, manifest)
            self.assertIs(type(loaded), k.model_class(**flags))
            for a, b in zip(model.parameters(), loaded.parameters()):
                self.assertTrue(torch.equal(a, b))
            alternatives = ({}, {"continuous_innovation": True},
                            {"continuous_innovation": True, "fresh_innovation": True})
            for wrong in alternatives:
                if wrong != flags:
                    with self.assertRaisesRegex(ValueError, "INNOVATION_MANIFEST"):
                        k.load_model(directory, manifest["weightsSha256"], **wrong)
            with self.assertRaisesRegex(ValueError, "INNOVATION_MANIFEST"):
                k.load_model(directory, "0" * 64, **flags)

    def test_fresh_artifact_cold_process_reload(self):
        model = candidate(True)
        directory = self.artifacts / "cold-fresh"
        manifest = k.export_model(directory, model, model.export_tensors())
        loaded, _ = k.load_model(directory, manifest["weightsSha256"], continuous_innovation=True,
                                 fresh_innovation=True, coalesced_checks=True)
        x = frame(2, age=.3)
        x[0, 37] = 0.
        expected = signature(*loaded.step(x, initialized(loaded, 2), torch.tensor([11., 23.])))
        code = """import importlib.util,json,sys,torch
from pathlib import Path
torch.set_num_threads(1)
spec=importlib.util.spec_from_file_location('cold_test_helpers',sys.argv[1])
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
m,_=t.k.load_model(Path(sys.argv[2]),sys.argv[3],continuous_innovation=True,fresh_innovation=True,coalesced_checks=True)
x=t.frame(2,age=.3);x[0,37]=0.
print(json.dumps(t.signature(*m.step(x,t.initialized(m,2),torch.tensor([11.,23.]))),allow_nan=False))
"""
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result = subprocess.run([sys.executable, "-B", "-c", code, str(Path(__file__).resolve()),
                                 str(directory), manifest["weightsSha256"]], env=env,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                encoding="utf-8", timeout=45, check=False)
        (self.artifacts / "cold.stdout.log").write_text(result.stdout, encoding="utf-8")
        (self.artifacts / "cold.stderr.log").write_text(result.stderr, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), expected)


def main():
    global LEGACY, LEGACY_RED, k
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-kernel", type=Path)
    parser.add_argument("--legacy-red", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.legacy_kernel:
        LEGACY = load_legacy(args.legacy_kernel)
    if args.legacy_red:
        if LEGACY is None:
            parser.error("--legacy-red requires the frozen --legacy-kernel")
        k, LEGACY_RED = LEGACY, True
        suite = unittest.TestSuite([FreshInnovationTests("test_known_stale_does_not_correct_current_state")])
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(FreshInnovationTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"testsRun": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
              "skipped": len(result.skipped), "successful": result.wasSuccessful(),
              "legacyRed": args.legacy_red, "legacySha256": LEGACY_SHA if LEGACY is not None else None,
              "kernelSha256": hashlib.sha256(KERNEL.read_bytes()).hexdigest(),
              "testSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "python": sys.version, "torch": torch.__version__,
              "tempDirectory": tempfile.gettempdir(), "artifactDirectory": str(FreshInnovationTests.artifacts),
              "tempBound": all(n in os.environ and Path(os.environ[n]).resolve() == Path(tempfile.gettempdir()).resolve()
                               for n in ("TEMP", "TMP", "TMPDIR")),
              "scope": "synthetic CPU kernel mechanics; no training or target-platform acceptance"}
    if args.report:
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
