"""Build the small model-facing revision from its source and the immutable first input book."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from first_wave import PHYSICAL_INPUT_SHA, SELF_FEED_IDS, SELF_FEED_SHA, make_inputs
from pilot02 import encoded
from register import checked


BASELINE = "ca2ae73bdbfc886874136bd630d5d16afede9f66a38268e59e1ab020e4b8009f"
FIRST_DEVICE = "839d54564c2d153c81d9e2a72080e4ce72c6785d8f2e2164236559d6ecf3a87e"


def excerpt(source, names):
    text = source.read_text()
    parts = {}
    for node in ast.parse(text).body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
        if name in names:
            parts[name] = ast.get_source_segment(text, node)
    return "\n\n".join(parts[name] for name in names) + "\n"


def build(base, out):
    source = Path(__file__).resolve().parent
    checked(base/"MANIFEST.json", BASELINE)
    old = base/"device-candidate-01"
    original = json.loads(checked(old/"DEVICE.json", FIRST_DEVICE))
    book = checked(base/"wave-inputs.json", PHYSICAL_INPUT_SHA)
    rebuilt = make_inputs(base/"pilot02-book.json", base/"cpu-register.json")
    if book != encoded(rebuilt) or book != checked(old/"wave-inputs.json", PHYSICAL_INPUT_SHA):
        raise ValueError("the rebuilt input book differs from the original bytes")
    ids = {row["id"]: row for row in rebuilt["questions"]}
    panel = ("\n".join(SELF_FEED_IDS) + "\n").encode()
    if (hashlib.sha256(panel).hexdigest() != SELF_FEED_SHA or len(ids) != 32
            or len({ids[n]["event"] for n in SELF_FEED_IDS}) != 8
            or len({tuple(n.split("-")[1:]) for n in SELF_FEED_IDS}) != 8):
        raise ValueError("unbalanced or wrong self-feed panel")

    gate = "import hashlib\nimport json\nimport math\nimport torch\n\n"
    gate += excerpt(source/"pilot02.py", ("encoded",)) + excerpt(source/"register.py", ("checked",))
    gate += excerpt(source/"controls.py", ("C0_LIMITS", "LETTERS", "VOCAB", "c0_row"))
    wave = ("import hashlib\nimport inspect\nimport io\nimport math\nfrom uuid import uuid4\n"
            "from PIL import Image\nimport torch\nfrom native_attention import enabled_depths, GLOBAL\n"
            "from native_gate import c0_row, checked, encoded\n\n")
    wave += excerpt(source/"first_wave.py", ("PHYSICAL_INPUT_SHA", "SELF_FEED_IDS", "SELF_FEED_SHA",
                                           "compare_rows", "check_layer_differences", "evaluate"))
    content = {"first_wave.py": wave.encode(), "native_gate.py": gate.encode(), "wave-inputs.json": book,
               "event.png": checked(old/"event.png", original["files"]["event.png"]["sha256"])}
    for name in ("native_attention.py", "worker.py"):
        content[name] = (source/name).read_bytes()
    for name, data in content.items():
        if name.endswith(".py"):
            ast.parse(data)
    if content["native_gate.py"] != checked(old/"native_gate.py", original["files"]["native_gate.py"]["sha256"]):
        raise ValueError("the pre-registered four thresholds or comparison implementation changed")
    out.mkdir(exist_ok=False)
    for name, data in content.items():
        (out/name).write_bytes(data)
    manifest = {"scope": "r02 scientific device payload for the separately signed first window",
                "baseline_manifest_sha256": BASELINE, "baseline_device_sha256": FIRST_DEVICE,
                "physical_observer_sha256": original["physical_observer_sha256"],
                "input": {"blind": 8, "choice": 32, "self_feed": 8, "self_feed_ids_sha256": SELF_FEED_SHA,
                          "input_book_sha256": PHYSICAL_INPUT_SHA, "offline_answer_keys": 0},
                "request_caps": [112, 144, 208],
                "files": {k: {"bytes":len(v), "sha256":hashlib.sha256(v).hexdigest()} for k,v in content.items()}}
    (out/"DEVICE.json").write_bytes(encoded(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.base, args.out)
