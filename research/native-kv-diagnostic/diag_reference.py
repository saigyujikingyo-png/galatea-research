"""Independent dense attention for post-RoPE K/V and text-only suffix queries."""

import torch


def dense(q, joint, supplied, start, end, window, scale):
    keys = torch.cat((joint.key[:start], supplied.key, joint.key[end:]))
    vals = torch.cat((joint.value[:start], supplied.value, joint.value[end:]))
    pos = torch.cat((joint.positions[:start], supplied.positions, joint.positions[end:]))
    return dense_rows(q[end:], joint.positions[end:], keys, vals, pos, window, scale)


def dense_rows(queries, query_pos, keys, vals, key_pos, window, scale):
    n, heads, width = queries.shape
    kv_heads = keys.shape[1]
    if heads % kv_heads or keys.shape != vals.shape or keys.shape[-1] != width:
        raise ValueError("inconsistent grouped heads")
    group = heads // kv_heads
    flat = (
        queries.float()
        .reshape(n, kv_heads, group, width)
        .transpose(0, 1)
        .reshape(kv_heads, n * group, width)
    )
    scores = torch.bmm(flat, keys.float().permute(1, 2, 0)).reshape(kv_heads, n, group, -1) * scale
    age = query_pos[:, None] - key_pos[None, :]
    mask = age >= 0
    if window is not None:
        mask &= age < window
    if not mask.any(dim=-1).all():
        raise ValueError("uncovered dense reference query")
    weights = torch.softmax(scores.masked_fill(~mask[None, :, None, :], -torch.inf), dim=-1)
    out = torch.bmm(weights.reshape(kv_heads, n * group, -1), vals.float().transpose(0, 1))
    return out.reshape(kv_heads, n, group, width).transpose(0, 1).reshape(n, heads, width)


def error(observed, reference):
    if observed.shape != reference.shape or not observed.numel():
        raise ValueError("different attention output shapes")
    ref = reference.detach().float()
    diff = observed.detach().float() - ref
    if not torch.isfinite(diff).all() or not torch.isfinite(ref).all():
        raise ValueError("nonfinite attention output")
    peak, size = diff.abs().amax().item(), ref.abs().amax().item()
    norm, refnorm = torch.linalg.vector_norm(diff).item(), torch.linalg.vector_norm(ref).item()
    return {
        "rel_l2": norm / refnorm if refnorm else (0.0 if norm == 0 else None),
        "max_abs": peak,
        "max_relative": peak / size if size else (0.0 if peak == 0 else None),
        "reference_l2": refnorm,
        "reference_max_abs": size,
        "elements": ref.numel(),
    }


def witness(q, joint, ext, start, end, window, scale, native, partition):
    # All heads at the last text query; keep every original K/V position for an independent CPU softmax.
    def cpu(x):
        return x.detach().to("cpu", copy=True).contiguous()

    return {
        "q": cpu(q[-1:]),
        "query_pos": cpu(joint.positions[-1:]),
        "k": cpu(torch.cat((joint.key[:start], ext.key, joint.key[end:]))),
        "v": cpu(torch.cat((joint.value[:start], ext.value, joint.value[end:]))),
        "positions": cpu(torch.cat((joint.positions[:start], ext.positions, joint.positions[end:]))),
        "window": window,
        "scale": scale,
        "native": cpu(native[-1:]),
        "partition": cpu(partition[-1:]),
    }
