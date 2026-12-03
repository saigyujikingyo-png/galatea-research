"""Move admitted Gemma4 event K between coordinates using the receiver's actual rotary table."""
import torch

from native_attention import EventKV, validate_event


def relocate_event(source: EventKV, target_positions: torch.Tensor, rotary) -> EventKV:
    """Use the immutable encoder copy as the source on every mount. Positions label rows."""
    key = source.key
    if key.ndim != 3 or not key.is_floating_point():
        raise ValueError("expected floating native K with token, head and channel axes")
    n, heads, width = key.shape
    validate_event(source, heads, width, key)
    if (not n or target_positions.shape != (n,) or target_positions.dtype != torch.int64
            or target_positions.device != key.device or target_positions[0] < 0
            or not torch.all(target_positions[1:] > target_positions[:-1])):
        raise ValueError("target positions must be nonnegative, increasing and on the K device")
    # Gemma4 proportional RoPE uses cross-half pairs across the FULL head width.
    # Its unused angle pairs are exactly cos=1/sin=0 in the native table.
    if rotary.head_size != width or not rotary.is_neox_style:
        raise ValueError("rotary layout differs from the Gemma4 source")
    span = rotary.rotary_dim
    cache = rotary.cos_sin_cache
    if (not 0 < span <= width or span % 2 or cache.ndim != 2 or cache.shape[1] != span
            or cache.device != key.device or not cache.is_floating_point()
            or max(source.positions[-1].item(), target_positions[-1].item()) >= cache.shape[0]):
        raise ValueError("rotary table, device or registered position is incompatible")
    target = target_positions.clone()
    if torch.equal(source.positions, target):
        return EventKV(key, source.value, target)
    # vLLM matches the angle cache to the query precision. Only cast the selected
    # rows, so moving one event never copies the entire model's position table.
    old_cos, old_sin = cache.index_select(0, source.positions).to(key.dtype).float().chunk(2, -1)
    new_cos, new_sin = cache.index_select(0, target).to(key.dtype).float().chunk(2, -1)
    norm = old_cos.square() + old_sin.square()
    if not torch.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("invalid source position rotation")
    c = ((new_cos * old_cos + new_sin * old_sin) / norm).unsqueeze(1)
    s = ((new_sin * old_cos - new_cos * old_sin) / norm).unsqueeze(1)
    if not torch.isfinite(c).all() or not torch.isfinite(s).all():
        raise ValueError("invalid target position rotation")
    real, imag = key[..., :span].float().chunk(2, -1)
    rotated = torch.cat((real * c - imag * s, real * s + imag * c), -1).to(key.dtype)
    if span < width:
        rotated = torch.cat((rotated, key[..., span:]), -1)
    return EventKV(rotated, source.value, target)
