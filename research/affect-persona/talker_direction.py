"""Layer intervention on the real Qwen3-TTS talker. Synthetic matched text only.
No device, natural recording, speaker embedding, transcript or PCM is opened. Report codec logits.
"""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from qwen_tts import Qwen3TTSModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--model", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(8605)
    model = Qwen3TTSModel.from_pretrained(
        str(args.model),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).model.talker.eval()
    tx = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    nlayer = 13
    layer = model.model.layers[nlayer]
    # Same clause and final words under every condition; each contrasting prefix is one equal-length balanced pair.
    train = [
        "The green cup is here.",
        "The window is open.",
        "We can wait by the door.",
        "I see the bridge.",
        "The light is on.",
        "I found the wooden block.",
        "The kettle is ready.",
        "We have time.",
    ]
    held = [
        "The book is on the shelf.",
        "I left a note on the table.",
        "The box is empty.",
        "We can sit here.",
        "That sound came from the garden.",
        "The keys are beside the lamp.",
    ]
    conditions = [("soft", "loud"), ("slow", "fast")]
    delta = None
    state = None

    def intervene(m, a, out):
        nonlocal state
        h = out[0] if isinstance(out, tuple) else out
        state = h[0, -1].float().clone()
        if delta is None:
            return out
        new = h.clone()
        new[0, -1] = (h[0, -1].float() + delta).to(h.dtype)
        return (new, *out[1:]) if isinstance(out, tuple) else new

    hook = layer.register_forward_hook(intervene)

    @torch.no_grad()
    def forward(phrase, style, intervention=None):
        nonlocal state, delta
        encoded = tx(
            "Read in a " + style + " voice. " + phrase,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids.cuda()
        # The ordinary text projection into the frozen talker. No waveform or voice reference.
        emb = model.text_projection(model.get_text_embeddings()(encoded))
        delta = intervention
        try:
            result = model.model(inputs_embeds=emb, use_cache=False, return_dict=True)
            logits = model.codec_head(result.last_hidden_state[:, -1, :])[
                0, :2048
            ].float()
            return state.clone(), logits, int(encoded.shape[1])
        finally:
            delta = None

    try:
        directions = []
        for low, high in conditions:
            diffs = []
            for s in train:
                a, _, la = forward(s, low)
                b, _, lb = forward(s, high)
                if la != lb:
                    raise ValueError("unbalanced contrast token positions")
                diffs.append(b - a)
            directions.append(torch.stack(diffs).mean(0))
        gen = torch.Generator(device="cuda").manual_seed(781)
        rows = []
        for axis, (low, high) in enumerate(conditions):
            direction = directions[axis]
            random = torch.randn(direction.shape, generator=gen, device="cuda")
            random = (
                random - direction * (random @ direction) / direction.square().sum()
            )
            random = F.normalize(random, dim=0) * direction.norm()
            cos = {k: [] for k in ("trained", "reversed", "equalNormRandom")}
            sizes = {k: [] for k in cos}
            achieved = []
            for s in held:
                _, lo, la = forward(s, low)
                _, hi, lb = forward(s, high)
                if la != lb:
                    raise ValueError("unbalanced held-out pair")
                h0, base, _ = forward(s, "plain")
                _, zero, _ = forward(s, "plain", direction * 0.0)
                assert torch.equal(base, zero)
                reference = hi - lo
                for arm, vec in [
                    ("trained", direction),
                    ("reversed", -direction),
                    ("equalNormRandom", random),
                ]:
                    _, steered, _ = forward(s, "plain", vec)
                    shift = steered - base
                    cos[arm].append(float(F.cosine_similarity(reference, shift, dim=0)))
                    sizes[arm].append(float(shift.norm()))
                achieved.append(float(reference.norm()))
            rows.append(
                {
                    "pair": [low, high],
                    "heldClauses": len(held),
                    "directionNorm": float(direction.norm()),
                    "nativeLogitContrastNorm": statistics.mean(achieved),
                    "cosineToNaturalContrast": {
                        k: statistics.mean(v) for k, v in cos.items()
                    },
                    "shiftNorm": {k: statistics.mean(v) for k, v in sizes.items()},
                }
            )
        phrase = held[0]
        _, base, _ = forward(phrase, "plain")
        _, a, _ = forward(phrase, "plain", 0.5 * directions[0])
        _, b, _ = forward(phrase, "plain", 0.5 * directions[1])
        _, mix, _ = forward(phrase, "plain", 0.5 * (directions[0] + directions[1]))
        rel = float(
            ((mix - base) - (a - base) - (b - base)).norm()
            / ((a - base) + (b - base)).norm().clamp_min(1e-8)
        )
        result = {
            "format": "talker-contrast-study-v1",
            "layerZeroBased": nlayer,
            "input": "synthetic text projected into the frozen talker",
            "output": "first 2048 codec logits; no speech decoding or human perceptual judgement",
            "model": args.model.name,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "codeSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "directionsCosine": float(
                F.cosine_similarity(directions[0], directions[1], dim=0)
            ),
            "mixedLogitRelativeNonadditivity": rel,
            "rows": rows,
        }
        with (args.output / "talker-results.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
        print(json.dumps(result), flush=True)
    finally:
        hook.remove()


if __name__ == "__main__":
    main()
