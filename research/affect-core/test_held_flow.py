"""Synthetic H8/H16 only: CoreTests/bridge zero updates; TrainingTests two once."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from model import HeldObservationFlow, HeldFlowState, export_model, load_model, snapshot
from protocol import (HELD_FLOW_FORMAT, HELD_FLOW_TENSOR_ORDER, check_temp_binding,
                      event_input, external_path, file_digest, read_json, write_json)


def configure():
    check_temp_binding()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(2026110601)


def x(value=.4, batch=1, dtype=torch.float64):
    result = torch.zeros((batch, 48), dtype=dtype)
    result[:, 0] = value
    result[:, 16] = 1
    return result


def fresh(prefix):
    check_temp_binding()
    return Path(tempfile.mkdtemp(prefix=prefix, dir=os.environ["TEMP"]))


def scalar_lane(tau=230000.):
    model = HeldObservationFlow(8).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.input.bias.fill_(math.atanh(.15))
        model.target.bias.fill_(math.atanh(.85))
        model.rate.bias.fill_(math.log((tau - 1000) / (3600000 - tau)))
        model.head.weight[0, 0] = 1
    return model.requires_grad_(False)


class CoreTests(unittest.TestCase):
    def test_exact_tensor_order_counts_and_real_export_reload(self):
        folder = fresh("held-export-")
        for hidden, count in ((8, 752), (16, 1872)):
            model = HeldObservationFlow(hidden)
            self.assertEqual(tuple(model.export_tensors()), HELD_FLOW_TENSOR_ORDER)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            artifact = folder / str(hidden)
            manifest = export_model(artifact, model, snapshot(model))
            self.assertEqual(set(manifest), {"format", "featureSchema", "hiddenSize", "weightsSha256"})
            self.assertEqual(manifest["format"], HELD_FLOW_FORMAT)
            self.assertEqual((artifact / "weights.f32le").stat().st_size, count * 4)
            loaded, again = load_model(artifact, manifest["weightsSha256"])
            self.assertEqual(manifest, again)
            self.assertIs(type(loaded), HeldObservationFlow)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            for a, b in zip(snapshot(model).values(), snapshot(loaded).values()):
                self.assertTrue(torch.equal(a, b))
            for event in (True, False):
                frame, dt = x(dtype=torch.float32), torch.tensor([12500.])
                a, _ = model.step(frame, model.initial(1), dt, event=event)
                b, _ = loaded.step(frame, loaded.initial(1), dt, event=event)
                self.assertTrue(torch.equal(a, b))
            with self.assertRaisesRegex(ValueError, "MANIFEST_BINDING"):
                load_model(artifact, "0" * 64)
        self.assertEqual(3 * 600**2 + 68 * 600 + 16, 1120816)  # no H600 allocation

    def test_first_present_rows_only_initialize_once_and_missing_keeps_coefficients(self):
        model = scalar_lane()
        frame = x(batch=2)
        frame[1].zero_()
        _, state = model.step(frame, model.initial(2), torch.zeros(2, dtype=torch.float64))
        self.assertEqual(state.initialized.tolist(), [True, False])
        self.assertTrue(torch.allclose(state.h[0], torch.full_like(state.h[0], .15), atol=1e-14, rtol=0))
        self.assertTrue(torch.equal(state.h[1], torch.zeros_like(state.h[1])))
        self.assertTrue(torch.equal(state.tau[1], torch.full_like(state.tau[1], 60000)))
        before = state.clone()
        _, missing = model.step(torch.zeros_like(frame), state, torch.zeros(2, dtype=torch.float64))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, missing)))
        # A changed encoder cannot reinitialize an already initialized row.
        with torch.no_grad():
            model.input.bias.fill_(math.atanh(.7))
        _, again = model.step(x(batch=2), missing, torch.zeros(2, dtype=torch.float64))
        self.assertAlmostEqual(float(again.h[0, 0]), .15, places=12)
        self.assertAlmostEqual(float(again.h[1, 0]), .7, places=12)

    def test_true_held_event_and_quiet_partitions_are_semigroup(self):
        model = HeldObservationFlow(8).double()
        frame = x()
        _, initial = model.step(frame, model.initial(1), torch.zeros(1, dtype=torch.float64))
        expected, whole = model.step(frame, initial.clone(), torch.tensor([15000.], dtype=torch.float64))
        for events in ((False, False, False), (True, True, True), (True, False, True)):
            split = initial.clone()
            for dt, event in zip((1000., 4000., 10000.), events):
                actual, split = model.step(frame, split, torch.tensor([dt], dtype=torch.float64), event=event)
            self.assertTrue(torch.allclose(actual, expected, atol=1e-12, rtol=0))
            for a, b in zip(split[:3], whole[:3]):
                self.assertTrue(torch.allclose(a, b, atol=1e-11, rtol=0))
        first, stable = model.step(frame, initial, torch.zeros(1, dtype=torch.float64))
        for _ in range(9):
            again, stable = model.step(frame, stable, torch.zeros(1, dtype=torch.float64))
            self.assertTrue(torch.equal(first, again))
            self.assertTrue(torch.equal(stable.h, initial.h))

    def test_new_observation_is_not_applied_to_past_interval_and_forecast_is_read_only(self):
        model = HeldObservationFlow(8).double()
        _, initial = model.step(x(.2), model.initial(1), torch.zeros(1, dtype=torch.float64))
        after, one = model.step(x(.9), initial.clone(), torch.tensor([60000.], dtype=torch.float64))
        _, quiet = model.step(x(.1), initial.clone(), torch.tensor([60000.], dtype=torch.float64), event=False)
        separate, two = model.step(x(.9), quiet, torch.zeros(1, dtype=torch.float64))
        self.assertTrue(torch.equal(one.h, quiet.h))
        self.assertTrue(torch.equal(after, separate))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(one, two)))
        _, reread = model.step(x(.3), one, torch.zeros(1, dtype=torch.float64), event=False)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(one, reread)))

    def test_hand_set_latent_lane_15_second_interval_and_600_second_endpoint_not_quality(self):
        model = scalar_lane(230000.)
        _, state = model.step(x(), model.initial(1), torch.zeros(1, dtype=torch.float64))
        y15, s15 = model.step(x(.9), state.clone(), torch.tensor([15000.], dtype=torch.float64), event=False)
        current = .85 + (.15 - .85) * math.exp(-15 / 230)
        expected = .85 + (.15 - .85) * math.exp(-30 / 230)
        self.assertAlmostEqual(float(s15.h[0, 0]), current, places=12)
        # Inverse of the deliberately unit-weight head exposes this scalar lane,
        # not a claim that a trained 16-output network recovered physical state.
        actual = float(torch.logit(y15[0, 0]))
        self.assertAlmostEqual(actual, expected, places=12)
        lower = .85 + (current - .85) * math.exp(-15 / 300)
        upper = .85 + (current - .85) * math.exp(-15 / 90)
        self.assertLessEqual(lower, actual)
        self.assertLessEqual(actual, upper)
        self.assertGreater(.569, upper)
        y600, _ = model.step(x(), state, torch.tensor([600000.], dtype=torch.float64), event=False)
        final = float(torch.logit(y600[0, 0]))
        self.assertAlmostEqual(final, .85 + (.15 - .85) * math.exp(-615 / 230), places=12)
        self.assertGreater(final, .8)
        self.assertLess(final, .85)

    def test_long_elapsed_not_clipped_and_zero_elapsed_is_identity(self):
        model = scalar_lane(1800000.)
        _, state = model.step(x(), model.initial(1), torch.zeros(1, dtype=torch.float64))
        _, advanced = model.step(x(), state, torch.tensor([7200000.], dtype=torch.float64), event=False)
        self.assertAlmostEqual(float(advanced.h[0, 0]), .85 + (.15 - .85) * math.exp(-4), places=12)
        _, unchanged = model.step(x(), state, torch.zeros(1, dtype=torch.float64), event=False)
        self.assertTrue(torch.equal(unchanged.h, state.h))

    def test_clone_and_row_reset_preserve_only_nonreset_gradients(self):
        leaves = [torch.full((2, 8), value, dtype=torch.float64, requires_grad=True) for value in (.2, .8, 60000.)]
        state = HeldFlowState(*leaves, torch.ones(2, dtype=torch.bool))
        copied = state.clone()
        self.assertTrue(all(a.data_ptr() != b.data_ptr() for a, b in zip(state, copied)))
        self.assertTrue(all(v.requires_grad for v in copied[:3]))
        reset = copied.reset(torch.tensor([True, False]))
        sum(v.sum() for v in reset[:3]).backward()
        for original in leaves:
            self.assertTrue(torch.equal(original.grad[0], torch.zeros(8, dtype=torch.float64)))
            self.assertTrue(torch.equal(original.grad[1], torch.ones(8, dtype=torch.float64)))
        self.assertEqual(reset.initialized.tolist(), [False, True])
        self.assertTrue(torch.equal(reset.tau[0], torch.full((8,), 60000., dtype=torch.float64)))
        model = HeldObservationFlow(8).double()
        a, sa = model.step(x(batch=2), state, torch.ones(2, dtype=torch.float64), reset=True)
        b, sb = model.step(x(batch=2), model.initial(2), torch.ones(2, dtype=torch.float64))
        self.assertTrue(torch.equal(a, b) and all(torch.equal(u, v) for u, v in zip(sa, sb)))

    def test_analytic_flow_derivatives_and_encoder_rate_finite_differences(self):
        model = HeldObservationFlow(8).double()
        h, mu, tau = [torch.full((1, 8), v, dtype=torch.float64, requires_grad=True) for v in (.2, .8, 180000.)]
        _, state = model.step(x(), HeldFlowState(h, mu, tau, torch.tensor([True])),
                              torch.tensor([15000.], dtype=torch.float64), event=False)
        state.h.sum().backward()
        decay = math.exp(-15000 / 180000)
        expected = (decay, 1 - decay, (.2 - .8) * decay * 15000 / 180000**2)
        for leaf, derivative in zip((h, mu, tau), expected):
            self.assertTrue(torch.allclose(leaf.grad, torch.full_like(leaf, derivative), atol=1e-14, rtol=1e-10))

        def loss():
            _, first = model.step(x(.7), model.initial(1), torch.zeros(1, dtype=torch.float64))
            y, _ = model.step(x(.1), first.clone(), torch.tensor([30000.], dtype=torch.float64), event=False)
            return (y - .3).square().mean()

        params = (model.input.weight, model.context.bias, model.target.bias, model.rate.bias, model.head.weight)
        gradients = torch.autograd.grad(loss(), params)
        for parameter, gradient in zip(params, gradients):
            flat_index = int(gradient.abs().flatten().argmax())
            self.assertGreater(float(gradient.abs().sum()), 0.)
            original = float(parameter.flatten()[flat_index].detach())
            with torch.no_grad():
                parameter.flatten()[flat_index] = original + 1e-5
            plus = float(loss().detach())
            with torch.no_grad():
                parameter.flatten()[flat_index] = original - 1e-5
            minus = float(loss().detach())
            with torch.no_grad():
                parameter.flatten()[flat_index] = original
            self.assertAlmostEqual(float(gradient.flatten()[flat_index]), (plus - minus) / 2e-5, delta=1e-8)

    def test_invalid_state_input_and_presaturation_overflow_reject(self):
        model = HeldObservationFlow(8)
        frame, state, dt = x(dtype=torch.float32), model.initial(1), torch.zeros(1)
        for elapsed in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                model.step(frame, state, torch.tensor([elapsed]))
        bad = frame.clone(); bad[0, 16] = 2
        with self.assertRaisesRegex(ValueError, "HELD_ENCODED_INPUT"):
            model.step(bad, state, dt)
        with self.assertRaisesRegex(ValueError, "HELD_INITIALIZED"):
            model.step(frame, state._replace(initialized=torch.zeros(1)), dt)
        with self.assertRaisesRegex(ValueError, "TAU_RANGE"):
            model.step(frame, state._replace(tau=torch.zeros_like(state.tau)), dt)
        for branch in ('input', 'head', 'rate'):
            overflow = scalar_lane().float()
            with torch.no_grad():
                if branch == 'input':
                    overflow.input.weight[0, 0] = 3e38
                    overflow.input.weight[0, 16] = 3e38
                elif branch == 'head':
                    overflow.head.bias.fill_(3e38)
                    overflow.head.weight.fill_(3e38)
                else:
                    overflow.context.bias.fill_(1)
                    overflow.rate.weight.fill_(3e38)
                    overflow.rate.bias.fill_(3e38)
            with self.assertRaisesRegex(ValueError, "HELD_NONFINITE_F32"):
                overflow.step(x(1., dtype=torch.float32), overflow.initial(1), dt)
        self.assertFalse(torch.cuda.is_initialized())

    def test_elapsed_safe_integer_limit_is_not_rounded_up_to_float32(self):
        for dtype in (torch.float32, torch.float64):
            model = HeldObservationFlow(8).to(dtype=dtype)
            with self.assertRaisesRegex(ValueError, 'ELAPSED'):
                model.step(x(dtype=dtype), model.initial(1),
                           torch.tensor([9007199254740992.], dtype=dtype), event=False)
        model = HeldObservationFlow(8).double()
        prediction, _ = model.step(x(), model.initial(1),
                                   torch.tensor([9007199254740991.], dtype=torch.float64), event=False)
        self.assertTrue(bool(torch.isfinite(prediction).all()))


class TrainingTests(unittest.TestCase):
    def test_two_real_tiny_updates_once(self):
        directory = fresh('held-two-updates-')
        model = HeldObservationFlow(8)
        before = snapshot(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=.05)
        completed, in_flight, status = 0, False, 'FAILED'
        try:
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                state = model.initial(2)
                loss = 0.
                for index in range(4):
                    frame = x(.2 + index * .15, batch=2, dtype=torch.float32)
                    y, state = model.step(frame, state, torch.tensor([15000., 45000.]), event=index % 2 == 0)
                    loss = loss + (y - .7).square().mean()
                loss.backward()
                self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
                in_flight = True
                optimizer.step()
                completed += 1
                in_flight = False
            changed = {name: int(torch.count_nonzero(value - before[name])) for name, value in snapshot(model).items()}
            self.assertTrue(all(count > 0 for count in changed.values()), changed)
            manifest = export_model(directory / 'artifact', model, snapshot(model))
            loaded, _ = load_model(directory / 'artifact', manifest['weightsSha256'])
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(snapshot(model).values(), snapshot(loaded).values())))
            status = 'TINY_GRADIENT_MECHANISM_PASS'
        finally:
            write_json(directory / 'result.json', {'status': status, 'optimizerUpdates': completed,
                'optimizerUpdateInFlight': in_flight, 'hiddenSize': 8, 'device': 'cpu',
                'cudaInitialized': torch.cuda.is_initialized(), 'quality': 'NOT_EVALUATED',
                'H600': 'NOT_RUN', 'retry': 'NOT_PERFORMED'})
            print(json.dumps({'tinyEvidence': str(directory), 'optimizerUpdates': completed}))


def bridge():
    raw = sys.stdin.buffer.read(1048577)
    if len(raw) > 1048576:
        raise ValueError('BRIDGE_SIZE')
    request = json.loads(raw.decode('utf-8'))
    directory = external_path(request['directory'])
    frames = request['frames']
    if not 1 <= len(frames) <= 256:
        raise ValueError('BRIDGE_FRAMES')

    def sequence(model):
        state, outputs = model.initial(1), []
        with torch.no_grad():
            for item in frames:
                if item['reset']:
                    state = model.initial(1)
                f = item['frame']
                encoded = event_input({'values': f['values'], 'mask': f['mask'], 'ageMs': f['agesMs'], 'elapsedMs': f['elapsedMs']})
                y, state = model.step(torch.tensor([encoded]), state, torch.tensor([f['elapsedMs']], dtype=torch.float32), event=f['event'])
                outputs.append(y[0].tolist())
        return outputs

    cases = []
    for hidden in (8, 16):
        model = HeldObservationFlow(hidden)
        with torch.no_grad():
            for group, (name, tensor) in enumerate(model.export_tensors().items()):
                if name != 'bias_tau':
                    tensor.copy_(((torch.arange(tensor.numel()).reshape(tensor.shape) * 13 + group * 7) % 29 - 14) / (40 * math.sqrt(hidden)))
        path = directory / ('python-' + str(hidden))
        manifest = export_model(path, model, snapshot(model))
        loaded, again = load_model(path, manifest['weightsSha256'])
        expected = sequence(model)
        if again != manifest or sequence(loaded) != expected:
            raise AssertionError('PYTHON_COLD_RELOAD')
        cases.append({'directory': str(path), 'predictions': expected})
    path = external_path(request['typescriptDirectory'])
    loaded, _ = load_model(path, request['typescriptSha256'])
    cases.append({'directory': str(path), 'predictions': sequence(loaded)})
    if torch.cuda.is_initialized():
        raise AssertionError('CUDA_INITIALIZED')
    print(json.dumps({'cases': cases, 'optimizerUpdates': 0, 'device': 'cpu',
                      'torch': str(torch.__version__), 'cudaInitialized': False}, allow_nan=False))


if __name__ == '__main__':
    configure()
    if sys.argv[1:] == ['--bridge']:
        bridge()
    else:
        unittest.main()
