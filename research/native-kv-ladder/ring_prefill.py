"""Install the multi-event read on one eager TP1 Gemma4 question prefill."""

from contextlib import ExitStack, contextmanager

import torch

from native_attention import DEPTHS, GLOBAL, EventKV
from ring_attention import attend_layer, receiver_positions


@contextmanager
def ring_prefill(inner, runner, *, ids, nonce, layout, captures):
    """captures[qualified EventRef][one-based depth] is borrowed for this one fenced request.

    Use inside an armed single-worker request. Exiting normally requires the projected output
    to have actually reached every original O projection. An exception always detaches hooks.
    """
    ids = tuple(ids)
    if (
        not layout.events
        or len(ids) != layout.local_tokens
        or not isinstance(nonce, str)
        or not nonce
        or len(inner.layers) != 30
        or set(captures) != {span.ref for span in layout.events}
        or any(set(layers) != set(DEPTHS) for layers in captures.values())
    ):
        raise ValueError("different receiver book or incomplete event30 mount")
    hosts = [layer.self_attn for layer in inner.layers]
    if len({id(host) for host in hosts}) != 30:
        raise ValueError("receiver attention modules are not independent")
    active = None

    def verify_request(module, args, kwargs):
        req_ids = list(runner.input_batch.req_ids)
        if len(req_ids) != 1:
            raise ValueError("expected one actual request")
        req = runner.requests[req_ids[0]]
        if (
            tuple(req.prompt_token_ids) != ids
            or req.sampling_params.max_tokens != 1
            or (req.sampling_params.extra_args or {}).get("native_kv_nonce") != nonce
            or list(map(int, runner.query_start_loc.np[:2])) != [0, len(ids)]
            or int(runner.input_batch.num_computed_tokens_cpu[0]) != 0
        ):
            raise ValueError(
                "receiver request ID, registered tokens or prefill differed"
            )

    consumed = []

    def start(depth):
        def begin(module, args, kwargs):
            nonlocal active
            if active is not None or depth != len(consumed) + 1:
                raise ValueError("repeated or out-of-order receiver layer")
            original = kwargs["positions"] if "positions" in kwargs else args[0]
            logical = receiver_positions(original, layout)
            active = {
                "depth": depth,
                "logical": logical,
                "rotated": False,
                "result": None,
            }
            if "positions" in kwargs:
                return args, {**kwargs, "positions": logical}
            return (logical, *args[1:]), kwargs

        return begin

    def witness_rotary(module, args):
        if (
            active is None
            or module is not hosts[active["depth"] - 1].rotary_emb
            or active["rotated"]
            or len(args) != 3
            or not torch.equal(args[0], active["logical"])
        ):
            raise ValueError(
                "rotary consumer did not receive the registered logical positions"
            )
        active["rotated"] = True

    def external(depth, host):
        def combine(module, args, out):
            if (
                active is None
                or active["depth"] != depth
                or not active["rotated"]
                or active["result"] is not None
                or len(args) != 3
                or any(x is None for x in args)
            ):
                raise ValueError("missing native Q/K/V or actual RoPE witness")
            q, k, v = args
            if (
                q.ndim != 2
                or out.shape != q.shape
                or out.dtype != q.dtype
                or q.shape != (len(ids), host.num_heads * host.head_dim)
            ):
                raise ValueError("unexpected native receiver output")
            q = q.reshape(len(ids), host.num_heads, host.head_dim)
            kv = EventKV(
                k.reshape(len(ids), host.num_kv_heads, host.head_dim),
                v.reshape(len(ids), host.num_kv_heads, host.head_dim),
                active["logical"],
            )
            external_kv = {ref: layers[depth] for ref, layers in captures.items()}
            joined = attend_layer(
                depth,
                q,
                kv,
                external_kv,
                layout,
                rotary=host.rotary_emb,
                scale=host.scaling,
                window=1024 if host.is_sliding else None,
            )
            # These header queries precede every external key. Preserve the native kernel result.
            merged = torch.cat(
                (out[: layout.prefix], joined[layout.prefix :].flatten(1)), dim=0
            )
            active["result"] = merged
            return merged

        return combine

    def downstream(depth):
        def consume(module, args):
            nonlocal active
            if (
                active is None
                or active["depth"] != depth
                or active["result"] is None
                or not args
                or args[0] is not active["result"]
            ):
                raise ValueError(
                    "O projection did not consume this layer's returned attention"
                )
            consumed.append(depth)
            active = None

        return consume

    with ExitStack() as stack:
        stack.callback(
            inner.register_forward_pre_hook(verify_request, with_kwargs=True).remove
        )
        # Gemma can share rotary module objects between layers. Register each object just once.
        for rotary in {id(host.rotary_emb): host.rotary_emb for host in hosts}.values():
            stack.callback(rotary.register_forward_pre_hook(witness_rotary).remove)
        for depth, host in enumerate(hosts, 1):
            heads, width = (2, 512) if depth in GLOBAL else (8, 256)
            if (
                host.is_kv_shared_layer
                or host.is_sliding != (depth not in GLOBAL)
                or (host.num_heads, host.num_kv_heads, host.head_dim, host.scaling)
                != (16, heads, width, 1.0)
            ):
                raise ValueError("unregistered Gemma4 topology")
            stack.callback(
                host.register_forward_pre_hook(start(depth), with_kwargs=True).remove
            )
            stack.callback(
                host.attn.register_forward_hook(external(depth, host)).remove
            )
            stack.callback(
                host.o_proj.register_forward_pre_hook(downstream(depth)).remove
            )
        yield
        if tuple(consumed) != DEPTHS or active is not None:
            raise ValueError("incomplete actual receiver consumption")
