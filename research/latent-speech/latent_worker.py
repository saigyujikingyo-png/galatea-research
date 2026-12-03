"""vLLM worker extension for the single-lane, eager hidden-state experiment.

Install on the target language model's compute_logits seam. Sampling rows, unlike
the last padded row of a whole model forward, are selected by the serving engine.
The owning driver serializes bind -> generate -> take and uses max_num_seqs=1.
"""
from types import MethodType
import math
import torch


class LatentWorker:
    def install_latent_readout(self):
        model = self.model_runner.get_model()
        if getattr(self, "_latent_original", None) is not None:
            raise RuntimeError("already installed")
        original = model.compute_logits
        self._latent_original = original
        self._latent_request = None
        self._latent_head = None

        def compute(instance, states, *args, **kwargs):
            req = self._latent_request
            if req is None or not req["armed"]:
                return original(states, *args, **kwargs)
            if states.ndim != 2 or states.shape[0] != 1:
                raise RuntimeError("unattributed sampled rows")
            first = req["steps"] == 0
            req["steps"] += 1
            if first:
                row = states[0].detach().to(torch.float32)
                req["hidden"] = row.cpu().tolist() if req["capture"] else None
                if self._latent_head is not None:
                    weight, bias = self._latent_head
                    if row.shape != weight.shape[1:]:
                        raise RuntimeError("hidden width mismatch")
                    projected = weight @ row + bias
                    if req['control_bias'] is not None:
                        projected = projected + projected.new_tensor(req['control_bias'])
                    req["readout"] = projected.cpu().tolist()
            head = req["readout"]
            quiet = head is not None and (max(range(3), key=head.__getitem__) != 0 or
                                          max(range(7,10), key=head.__getitem__) != 7)
            if req["capture"] or quiet:
                # The sampler needs a terminal id even on a no-output turn. No
                # vocabulary projection or language decode is performed here.
                out = torch.full((1, req["vocab"]), -torch.inf, device=states.device)
                out[0, req["eos"]] = 0
                return out
            req["lm_steps"] += 1
            return original(states, *args, **kwargs)
        model.compute_logits = MethodType(compute, model)
        return type(model).__name__

    def set_latent_weights(self, weights, bias):
        device = self.model_runner.device
        w = torch.as_tensor(weights, dtype=torch.float32, device=device)
        b = torch.as_tensor(bias, dtype=torch.float32, device=device)
        if (w.ndim != 2 or w.shape[0] != 10 or b.shape != (10,) or
                not torch.isfinite(w).all().item() or not torch.isfinite(b).all().item()):
            raise ValueError("invalid head")
        self._latent_head = (w.contiguous(), b.contiguous())

    def arm_latent(self, key, vocab, eos, capture=False, control_bias=None):
        if control_bias is not None and (len(control_bias) != 10 or not all(math.isfinite(v) for v in control_bias)):
            raise ValueError('invalid control bias')
        if self._latent_request is not None or not key or not 0 <= eos < vocab:
            raise ValueError("active request or invalid identity")
        if not capture and self._latent_head is None:
            raise ValueError("unfitted head")
        self._latent_request = dict(key=key, vocab=vocab, eos=eos, armed=True,
                                    capture=capture, control_bias=control_bias, steps=0, lm_steps=0, hidden=None, readout=None)

    def take_latent(self, key):
        req = self._latent_request
        if req is None or key != req["key"]:
            raise ValueError("request mismatch")
        self._latent_request = None
        if not req["steps"]:
            raise RuntimeError("target readout not called")
        return {k: req[k] for k in ("key", "steps", "lm_steps", "readout", "hidden")}
