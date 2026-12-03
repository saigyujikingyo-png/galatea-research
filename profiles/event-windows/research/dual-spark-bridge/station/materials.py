"""CPU registration of the finite physical inputs and the original TP1 recipe."""
import argparse
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import runpy
from collections.abc import Callable

from PIL import Image


BOOK = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
PNG = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
MODEL = "36009be8e6c9ed318fafa4e304cc9388bda3cef40ede058e901df8c693ef67b1"
REVISION = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
EXTENSION = "model.worker.DuplexWorker"
LIMITS = dict(ttl_ms=60000, warm_samples=100, duplex_samples=2,
              payload_tokens=385, evidence_mode="spark-roce-gpu")
SLOTS = (("raw5", "target"), ("event30", "target"), ("event30", "withdraw"))
SOURCE = "public-native-kv"
PINS = {
    "science/wave-inputs.json": BOOK,
    "science/event.png": PNG,
    "science/diag_plan.py": "b6d20adbb7631f7d9c55e081ef5d7b44047397d4d9942a8ecbf231ffb6272e33",
    "science/native_attention.py": "ae3b955ac0ca2b853c0007de5f297a43faa6a92f92e1666ea637d965ccc64bac",
    "kit/channels/pilot_worker.py": "908cc256c8d32277ba3b43f8b71df724db4e9b3ef5ef8d52889e4ec44bd14741",
    "kit/channels/pilot_inputs.py": "4e0953dbb20b434374692c223b8d74c1c53c9e12979afb382e90a198e6a4953d",
    "reference/diagnostic_entry.py": "639ced6094ffeda23cf00601abf17702c6ae5005acc4ae7092e6566235dc6522",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass
class Materials:
    rows: dict
    image: Image.Image
    registration: dict
    options: dict
    normal_responses: Callable

    def prompt(self, name, nonce):
        row = self.rows[name]
        return {"prompt_token_ids": list(row["lex"]), "multi_modal_data": {"image": self.image},
                "multi_modal_uuids": {"image": nonce}, "cache_salt": nonce}


def load(bundle, model="/models/gemma"):
    """Called on CPU before engine construction. Never consumes a physical request."""
    bundle = Path(bundle)
    for name, pin in PINS.items():
        path = bundle / name
        require(path.is_file() and not path.is_symlink() and sha(path.read_bytes()) == pin,
                "wrong frozen material " + name)
    original = runpy.run_path(str(bundle / "reference/diagnostic_entry.py"))
    science = runpy.run_path(str(bundle / "science/diag_plan.py"))
    pilot = runpy.run_path(str(bundle / "kit/channels/pilot_inputs.py"))
    model_files = {**pilot["ASSETS"], **pilot["SHARDS"],
                   "model.safetensors.index.json": original["MODEL_INDEX"]}
    require(sha(canonical(dict(revision=pilot["REV"], files=model_files))) == MODEL, "model inventory")
    book = json.loads((bundle / "science/wave-inputs.json").read_bytes())
    plan = science["plan"](book)
    require(len(book["capture"]) == 8 and len(book["questions"]) == 32, "original 8/32 public book")
    rows = {"target": book["capture"][science["MATCH"]], "withdraw": book["capture"][science["WRONG"]],
            "question": next(q for q in book["questions"] if q["id"] == science["ANCHOR"])}
    summary = {}
    for name, row in rows.items():
        original_row = plan[{"target": 6, "withdraw": 9, "question": 0}[name]]
        require(all(original_row[k] == row[k] for k in ("event", "start", "end", "ids", "lex")),
                "unregistered physical prefix or question")
        summary[name] = {"row": row.get("id", row["event"]), "event": row["event"],
                         "start": row["start"], "end": row["end"], "tokens": len(row["ids"]),
                         "lexical_tokens": len(row["lex"]), "ids_sha256": pilot["ids_sha"](row["ids"]),
                         "lex_sha256": pilot["ids_sha"](row["lex"])}
    with Image.open(io.BytesIO((bundle / "science/event.png").read_bytes())) as source:
        image = source.convert("RGB")
    options = original["engine_options"](model, EXTENSION)
    profile = original["engine_options"]("/models/gemma", EXTENSION)
    registration = dict(input_book_sha256=BOOK, image_sha256=PNG, model_sha256=MODEL,
                        model_revision=REVISION, model_files=model_files, source_id=SOURCE,
                        event_version=1, source_epoch=1, book_counts=[8, 32], rows=summary,
                        slots=SLOTS, limits=LIMITS, engine_options=profile, pinned_materials=PINS)
    return Materials(rows, image, registration, options, original["one_token_responses"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="staged bundle directory")
    args = parser.parse_args()
    print(canonical(load(args.bundle).registration).decode(), end="")
