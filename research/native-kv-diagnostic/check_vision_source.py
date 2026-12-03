"""CPU source checks for the exported v0.32.0 image and its square soft-token budgets."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace


def method(source, cls, name):
    tree = ast.parse(source)
    c = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == cls)
    fn = next(x for x in c.body if isinstance(x, ast.FunctionDef) and x.name == name)
    fn.decorator_list = []
    module = ast.Module(body=[fn], type_ignores=[])
    ns = {"math": math}
    exec(
        compile(
            "from __future__ import annotations\n" + ast.unparse(module),
            "<exported-vllm-method>",
            "exec",
        ),
        ns,
    )
    return ns[name]


def check(src):
    targets = (
        "vllm/model_executor/models/gemma4_mm.py",
        "vllm/model_executor/models/gemma4.py",
        "vllm/renderers/hf.py",
        "vllm/v1/worker/gpu_model_runner.py",
        "vllm/inputs/engine.py",
    )
    shas = {n: hashlib.sha256((src / n).read_bytes()).hexdigest() for n in targets}
    assert shas[targets[0]] == "21f216a93c2386ee37b983d5da788c685e8465d9c18356c48c3bda912087bdd4"
    assert shas[targets[1]] == "e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33"
    mm = (src / targets[0]).read_text()
    parse = method(mm, "Gemma4ForConditionalGeneration", "_parse_and_validate_image_input")
    try:
        parse(None, image_embeds=object())
    except AssertionError as exc:
        assert str(exc) == "Gemma4 does not support image_embeds."
    else:
        raise AssertionError("expected image_embeds rejection")
    obj = SimpleNamespace(
        get_hf_config=lambda: SimpleNamespace(
            vision_config=SimpleNamespace(
                patch_size=16, pooling_kernel_size=3, default_output_length=280
            )
        )
    )
    count = method(mm, "Gemma4ProcessingInfo", "_compute_num_soft_tokens")
    rows = []
    for budget, square, patches, valid in [
        (70, 384, 576, 64),
        (140, 528, 1089, 121),
        (280, 768, 2304, 256),
    ]:
        assert (
            count(obj, 192, 192, budget) == valid
            and square**2 // 256 == patches
            and patches == 9 * valid
        )
        rows.append(
            {
                "max_soft_tokens": budget,
                "square_side": square,
                "valid_patches": patches,
                "patch_capacity": 9 * budget,
                "actual_soft_tokens": valid,
                "bf16_payload_bytes": valid * 2816 * 2,
            }
        )
    hf = (src / targets[2]).read_text()
    runner = (src / targets[3]).read_text()
    assert "elif prompt_embeds_tensors:" in hf and "_apply_prompt_embeds_to_prompt" in hf
    assert 'if modality == "prompt_embeds"' in runner and "pos_info.extract_embeds_range()" in runner
    return {
        "runtime_scope": "CPU execution of two exported Gemma4 methods; renderer/runner branches inspected statically",
        "image_embeds": "rejected",
        "projection_width": 2816,
        "square_budgets": rows,
        "sha256": shas,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    print(json.dumps(check(p.parse_args().src), sort_keys=True, ensure_ascii=False))
