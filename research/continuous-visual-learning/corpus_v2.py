"""New appearance families for readout-v2; original corpus and split remain intact."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from corpus import make_scene, SCENARIOS, SPLITS, FRAMES

SEED_BASE, SEED_STRIDE = 815701, 19997


def write_corpus(directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    manifest = {"schema": "synthetic-rgb-readout-v2", "frames": FRAMES,
                "seed_base": SEED_BASE, "seed_stride": SEED_STRIDE,
                "scope": "New synthetic appearances; oracle boxes; same authored tasks, not real-world semantics.", "scenes": []}
    for split, groups in SPLITS.items():
        for group in groups:
            for scenario in SCENARIOS:
                name = f"v2-group-{group:02}-{scenario}.npz"
                data = make_scene(SEED_BASE+group*SEED_STRIDE, scenario)
                data["query_absent"] = data["query_known"] & (scenario == "active_absent")
                with (directory/name).open("xb") as f:
                    np.savez_compressed(f, **data)
                manifest["scenes"].append({"file": name, "split": split, "group": group,
                    "scenario": scenario, "sha256": hashlib.sha256((directory/name).read_bytes()).hexdigest()})
    (directory/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return {"scenes": len(manifest["scenes"]), "manifest_sha256": hashlib.sha256((directory/"manifest.json").read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(write_corpus(parser.parse_args().output)))
