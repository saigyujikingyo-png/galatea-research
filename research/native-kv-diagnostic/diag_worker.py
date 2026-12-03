"""One-engine diagnostic. All hooks are scoped to one witnessed, uncached full prefill."""

from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path

import torch
from diag_plan import DEPTHS, GLOBALS, plan
from diag_reference import dense, error, witness
from native_attention import EventKV, event_differences, install_prefill


def cpu(x):
    return x.detach().to(device="cpu", copy=True).contiguous()


def signature(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def store_pair(pair):
    return EventKV(cpu(pair.key), cpu(pair.value), cpu(pair.positions))


class DiagnosticWorker:
    def native_diag(self, action, data):
        import pilot_worker

        pilot = pilot_worker.PilotWorker.gemma_pilot
        if action == "attach":
            if hasattr(self, "_kv_diag"):
                raise ValueError("diagnostic already attached")
            if (
                hashlib.sha256(Path(pilot_worker.__file__).read_bytes()).hexdigest()
                != "908cc256c8d32277ba3b43f8b71df724db4e9b3ef5ef8d52889e4ec44bd14741"
            ):
                raise ValueError("different physical observer")
            rows = plan(json.loads(Path(__file__).with_name("wave-inputs.json").read_bytes()))
            ident = pilot(self, "attach", {})
            self._kv_diag = {
                "rows": rows,
                "next": 0,
                "nonces": set(),
                "active": None,
                "base": {},
                "match": {},
                "wrong": {},
                "match_post": {},
                "wrong_post": {},
            }
            return ident
        state = self._kv_diag
        if action == "detach":
            if state["active"] is not None:
                state["active"]["stack"].close()
                self._pilot_capture.active = None
            del self._kv_diag
            return pilot(self, "detach", {})
        if action == "take":
            return self._diag_take(state)
        if action != "arm" or state["active"] is not None or state["next"] >= len(state["rows"]):
            raise ValueError("invalid diagnostic sequence")
        row = state["rows"][state["next"]]
        nonce = data["nonce"]
        if (
            not isinstance(nonce, str)
            or not nonce
            or nonce in state["nonces"]
            or any(data.get(k) != row[k] for k in ("arm", "row_id", "index", "source_id", "event"))
        ):
            raise ValueError("different physical diagnostic step or reused nonce")
        state["next"] += 1
        state["nonces"].add(nonce)
        stack = ExitStack()
        active = {
            "row": row,
            "nonce": nonce,
            "stack": stack,
            "kv_hash": {},
            "block_hash": {},
            "repeat_kv": {},
            "calibration": {},
            "local": {},
            "witness": {},
            "kv_diffs": {},
        }
        state["active"] = active
        try:
            is_capture = row["arm"] in ("capture_match", "capture_wrong")
            pilot(self, "arm", {"nonce": nonce, "kind": "right" if is_capture else "donor"})
            probe = self._pilot_capture
            inner = probe.model.language_model.model
            if len(inner.layers) != 30:
                raise ValueError("different Gemma layer count")
            for d, layer in enumerate(inner.layers, 1):
                host = layer.self_attn
                if (
                    host.is_kv_shared_layer
                    or host.is_sliding != (d not in GLOBALS)
                    or host.scaling != 1
                    or (host.num_heads, host.num_kv_heads, host.head_dim)
                    != (16, 8 if host.is_sliding else 2, 256 if host.is_sliding else 512)
                ):
                    raise ValueError("different TP1 Gemma attention geometry")
                stack.callback(
                    host.attn.register_forward_hook(self._diag_layer(state, active, d, host)).remove
                )

                def block(mod, args, out, depth=d):
                    h, residual = out
                    if (
                        residual is not None
                        or depth in active["block_hash"]
                        or h.shape != (len(row["ids"]), 2816)
                    ):
                        raise ValueError("bad or repeated decoder layer")
                    active["block_hash"][depth] = {
                        "prefix": signature(h[row["start"] : row["end"]]),
                        "last": signature(h[-1:]),
                    }

                stack.callback(layer.register_forward_hook(block).remove)
            arm = row["arm"]
            if arm in ("self_local", "external_local", "wrong_local", "all_local"):
                production = {
                    "self_local": "self_feed",
                    "external_local": "C0",
                    "wrong_local": "C0",
                    "all_local": "L0",
                }[arm]
                depths = DEPTHS if production == "L0" else GLOBALS
                sources = state["wrong" if arm == "wrong_local" else "match"]
                donors = {} if arm == "self_local" else {d: sources[d] for d in depths}
                ctx, active["complete"] = install_prefill(
                    inner,
                    self.model_runner,
                    ids=row["ids"],
                    nonce=nonce,
                    start=row["start"],
                    end=row["end"],
                    arm=production,
                    donors=donors,
                    kv_diffs=active["kv_diffs"],
                    observe=self._diag_local(state, active),
                )
                stack.enter_context(ctx)
            original = probe.model.compute_logits

            def logits(hidden):
                final = original(hidden)
                if "sampler" in active or final.shape != (1, 262144):
                    raise ValueError("different physical sampler shape")
                active["sampler"] = cpu(final)
                return final

            stack.callback(setattr, probe.model, "compute_logits", original)
            probe.model.compute_logits = logits
            return True
        except BaseException:
            stack.close()
            self._pilot_capture.active = None
            state["active"] = None
            raise

    @staticmethod
    def _diag_layer(state, active, d, host):
        row = active["row"]
        start, end = row["start"], row["end"]

        def inspect_layer(module, args, out):
            q, k, v = args
            if d in active["kv_hash"] or any(x.dtype != torch.bfloat16 for x in (q, k, v, out)):
                raise ValueError("different diagnostic layer dtype or repeated prefill")
            n = len(row["ids"])
            if (
                q.shape != out.shape
                or tuple(q.shape) != (n, host.num_heads * host.head_dim)
                or tuple(k.shape) != (n, host.num_kv_heads * host.head_dim)
                or k.shape != v.shape
            ):
                raise ValueError("different actual QKV shape")
            key = k.reshape(n, host.num_kv_heads, host.head_dim)
            val = v.reshape_as(key)
            pos = torch.arange(n, device=q.device)
            joint = EventKV(key, val, pos)
            sliced = EventKV(key[start:end], val[start:end], pos[start:end])
            active["kv_hash"][d] = {"K": signature(sliced.key), "V": signature(sliced.value)}
            idx = row["index"]
            if idx == 0 and d in GLOBALS:
                state["base"][d] = store_pair(sliced)
            if idx in range(1, 6) and d in GLOBALS:
                base = state["base"][d]
                ext = EventKV(
                    base.key.to(q.device), base.value.to(q.device), base.positions.to(q.device)
                )
                active["repeat_kv"][d] = event_differences(joint, ext, start, end)
            if idx in (6, 9):
                name = "match" if idx == 6 else "wrong"
                stored = store_pair(sliced)
                if d not in GLOBALS:
                    state[name][d] = stored
                else:
                    state[name + "_post"][d] = stored
            if idx in (0, 1):
                qry = q.reshape(n, host.num_heads, host.head_dim)
                ref = dense(
                    qry, joint, sliced, start, end, 1024 if host.is_sliding else None, host.scaling
                )
                active["calibration"][d] = error(out[end:].reshape_as(qry[end:]), ref)

        return inspect_layer

    @staticmethod
    def _diag_local(state, active):
        row = active["row"]
        start, end = row["start"], row["end"]
        arm = row["arm"]

        def observe(d, host, q, joint, ext, native, actual):
            if d in active["local"]:
                raise ValueError("repeated local reference")
            window = 1024 if host.is_sliding else None
            ref = dense(q, joint, ext, start, end, window, host.scaling)
            metrics = {
                "same_donor_dense": error(actual, ref),
                "partition_vs_native": error(actual, native),
            }
            if arm != "self_local" and d in GLOBALS:
                name = "wrong_post" if arm == "wrong_local" else "match_post"
                donor = state[name][d]
                metrics["replay_vs_captured"] = {
                    k: error(t, other.to(t.device))
                    for k, t, other in (("K", ext.key, donor.key), ("V", ext.value, donor.value))
                }
            if arm == "wrong_local":
                matched = state["match_post"][d]
                match = EventKV(
                    matched.key.to(q.device), matched.value.to(q.device), matched.positions.to(q.device)
                )
                metrics["wrong_vs_intended"] = error(
                    actual, dense(q, joint, match, start, end, window, host.scaling)
                )
            active["local"][d] = metrics
            if d == 6 or (arm == "all_local" and d == 1):
                active["witness"][d] = witness(
                    q, joint, ext, start, end, window, host.scaling, native, actual
                )

        return observe

    def _diag_take(self, state):
        a = state["active"]
        if a is None:
            raise ValueError("no pending diagnostic request")
        row = a["row"]
        try:
            p = self._pilot_capture.active["fields"]
            if (
                set(a["kv_hash"]) != set(DEPTHS)
                or set(a["block_hash"]) != set(DEPTHS)
                or ("complete" in a and not a["complete"]())
                or p["embed_ids"].flatten().tolist() != row["ids"]
                or p["position_ids"].flatten().tolist() != list(range(len(row["ids"])))
                or p["batch"]["bounds"] != [0, len(row["ids"])]
                or p["batch"]["computed"] != 0
                or p["sampler_argmax"] != int(a["sampler"].argmax())
            ):
                raise ValueError("missing layers or different physical input/output")
            if (
                p["pixels"]
                != {
                    "sha256": "d25592c017453390dbf97d4ffbe353796ed1c292e373a3c5e8e02cddd1420b5a",
                    "dtype": "torch.bfloat16",
                    "shape": [2520, 768],
                }
                or signature(p["patch_positions"].to(torch.int64))
                != "934c56f857c80d9b0b401aab88a02ba083e0260b922535150e9847071e3c74bc"
                or tuple(p["encoded_image"].shape) != (256, 2816)
            ):
                raise ValueError("wrong public optical input")
            if row["index"] in (6, 9):
                name = "match" if row["index"] == 6 else "wrong"
                s, e = row["start"], row["end"]
                for d in GLOBALS:
                    raw = p[f"raw_kv_{d}"]
                    if raw.dtype != torch.bfloat16 or raw.shape != (len(row["ids"]), 1024):
                        raise ValueError("invalid shared donor projection")
                    state[name][d] = (cpu(raw[s:e]), torch.arange(s, e))
                if set(state[name]) != set(DEPTHS):
                    raise ValueError("incomplete physical donor")
            result = {k: row[k] for k in ("arm", "row_id", "index", "source_id", "event")}
            result.update(
                nonce=a["nonce"],
                uid=p["batch"]["uid"],
                last_position=len(row["ids"]) - 1,
                argmax=p["sampler_argmax"],
                native_logits=p["native_logits"],
                sampler_logits=a["sampler"],
                input_ids_sha256=signature(p["embed_ids"]),
                vision_embedding_sha256=signature(p["encoded_image"]),
                embeddings_sha256=p["embeddings_sha256"],
            )
            for k in (
                "kv_hash",
                "block_hash",
                "repeat_kv",
                "calibration",
                "local",
                "witness",
                "kv_diffs",
            ):
                result[k] = a[k]
            stream = io.BytesIO()
            torch.save(result, stream)
            return stream.getvalue()
        finally:
            a["stack"].close()
            self._pilot_capture.active = None
            state["active"] = None
