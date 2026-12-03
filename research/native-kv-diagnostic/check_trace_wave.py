"""Exercise the signed eight-row driver with CPU synthetic RPC, raw returns and guarded stop paths."""

import argparse
import asyncio
import hashlib
import io
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from trace_first_block import STAGES
from trace_plan import SHAPES, plan
from trace_wave import evaluate


def payload(row, rec, mode, stop_index):
    n = len(row["ids"])
    ordinary = "a" * 64
    s = {
        name: {
            "shape": [n, SHAPES.get(name, 2816)],
            "dtype": "torch.bfloat16",
            "sha256": [ordinary] * n,
        }
        for name in STAGES
    }
    if row["arm"] in ("trace_self", "trace_marker"):
        for name in ("hook_return", "o_input"):
            s[name]["sha256"][-1] = "b" * 64
        changed = [n - 1]
    else:
        changed = []
    comparisons = {}
    if row["index"] == stop_index:
        # The consumer reads a different bit pattern at the final physical token.
        s["o_input"]["sha256"][-1] = "c" * 64
        comparisons["o_input"] = [n - 1]
    if mode == "wrong_shape" and row["index"] == 2:
        s["query"]["shape"][1] = 17
    table = torch.zeros(262144, dtype=torch.float32)
    table[236799] = 3.0
    result = {k: row[k] for k in ("index", "arm", "row_id", "source_id", "event")}
    result.update(
        nonce=rec["nonce"],
        uid=rec["uid"] + "-cpu",
        last_position=n - 1,
        argmax=236799,
        ids_sha256=hashlib.sha256(
            torch.tensor(row["ids"], dtype=torch.int64).numpy().tobytes()
        ).hexdigest(),
        embeddings_sha256="ee18936a8687cd09c5467eef1860b3dd94513db15ef416eefd1bee4772379160",
        native_logits=table,
        sampler_logits=table,
        trace={
            "stages": s,
            "observed_routing_selection": None,
            "downstream_mismatches": comparisons,
            "intervention_ok": True,
            "downstream_checked": not comparisons,
            "modified_positions": changed,
        },
    )
    if mode == "wrong_id" and row["index"] == 2:
        result["uid"] = "unrelated-cpu-return"
    stream = io.BytesIO()
    torch.save(result, stream)
    return stream.getvalue()


async def run(device, root):
    book = json.loads((device / "wave-inputs.json").read_bytes())
    rows = plan(book)
    prior = ModuleType("vllm")
    prior.SamplingParams = lambda **kw: SimpleNamespace(**kw)
    sys.modules["vllm"] = prior
    report = {}
    cases = {
        "complete": ("complete", 8, 8),
        "boundary_trace_self": ("boundary_stop", 6, 6),
        "boundary_trace_marker": ("boundary_stop", 7, 7),
        "lost": ("interrupted", 3, 2),
        "wrong_shape": ("interrupted", 3, 2),
        "wrong_id": ("interrupted", 3, 2),
    }
    stops = {f"numerical_{i}": i for i in range(len(rows))}
    cases.update({mode: ("numerical_stop", i + 1, i + 1) for mode, i in stops.items()})
    for mode, expected in cases.items():
        stop_index = stops.get(mode)

        class Engine:
            def __init__(self):
                self.i = 0
                self.active = None

            async def collective_rpc(self, name, args):
                assert name == "native_trace"
                act, data = args
                if act == "attach":
                    return [
                        {
                            "model_class": "Gemma4ForConditionalGeneration",
                            "global_sites": [6, 12, 18, 24, 30],
                        }
                    ]
                if act == "detach":
                    return [True]
                if act == "arm":
                    assert self.active is None and data["index"] == self.i
                    self.active = data
                    self.i += 1
                    return [True]
                if act == "take":
                    rec = self.active
                    self.active = None
                    return [payload(rows[rec["index"]], rec, mode, stop_index)]
                raise ValueError(act)

            async def generate(self, prompt, sp, uid):
                rec = self.active
                assert (
                    sp.max_tokens == 1
                    and uid == rec["uid"]
                    and prompt["prompt_token_ids"] == rows[rec["index"]]["lex"]
                )
                if mode == "lost" and rec["index"] == 2:
                    raise RuntimeError("synthetic device interruption after intent")
                yield SimpleNamespace(
                    finished=True,
                    request_id=uid,
                    outputs=[SimpleNamespace(token_ids=[236799])],
                )

        out = root / mode
        guards = []

        def live(r, **kw):
            guards.append(kw)

        try:
            outcome = await evaluate(
                Engine(),
                book,
                device / "event.png",
                out,
                reservation="CPU fixture",
                assert_live=live,
                can_start_arm=lambda arm: mode != "boundary_" + arm,
            )
        except (ValueError, RuntimeError):
            if expected[0] != "interrupted":
                raise
            outcome = None
        status = json.loads((out / "wave-status.json").read_bytes())
        assert (status["outcome"], status["intents"], status["returned"]) == expected
        assert (
            outcome
            == {
                "complete": True,
                "boundary_stop": True,
                "numerical_stop": False,
                "interrupted": None,
            }[expected[0]]
        )
        records = [
            json.loads(line)
            for line in (out / "receipts.jsonl").read_bytes().splitlines()
        ]
        sent = [r for r in records if "request" in r]
        ret = [r for r in records if "returned" in r]
        assert (
            len({r["uid"] for r in sent}) == len(sent) == expected[1]
            and len(ret) == expected[2]
        )
        assert [r["row_id"] for r in sent] == [g["row_id"] for g in guards[1:]]
        assert [r["row_id"] for r in sent] == [
            row["row_id"] for row in rows[: len(sent)]
        ]
        assert [r["uid"] for r in ret] == [r["uid"] for r in sent[: len(ret)]]
        for receipt in ret:
            raw = (out / (receipt["returned"] + ".pt")).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == receipt["sha256"]

        passed = len(ret) - int(stop_index is not None)
        ordinary_path = out / "ordinary.json"
        assert ordinary_path.exists() == (passed >= 6)
        if ordinary_path.exists():
            ordinary = json.loads(ordinary_path.read_bytes())
            assert (
                len(ordinary["cold_against_warm"]) == 5
                and len(ordinary["within_warm"]) == 10
            )
        self_witness = (out / "trace_self.json").exists()
        marker_witness = (out / "trace_marker.json").exists()
        assert self_witness == (passed >= 7) and marker_witness == (passed == 8)
        fail_path = out / "downstream-failure.json"
        assert fail_path.exists() == (stop_index is not None)
        summary = {
            "outcome": status["outcome"],
            "intents": len(sent),
            "returns": len(ret),
            "passed": passed,
            "ordinary": ordinary_path.exists(),
            "self_witness": self_witness,
            "marker_witness": marker_witness,
        }
        if stop_index is not None:
            failed_row = rows[stop_index]
            failure = json.loads(fail_path.read_bytes())
            last = ret[-1]
            raw_path = out / (last["returned"] + ".pt")
            raw_result = torch.load(raw_path, weights_only=True, map_location="cpu")
            mismatches = {"o_input": [len(failed_row["ids"]) - 1]}
            assert not outcome and raw_result["trace"]["downstream_checked"] is False
            assert (
                raw_result["trace"]["downstream_mismatches"]
                == failure["mismatches"]
                == mismatches
            )
            assert failure["index"] == raw_result["index"] == stop_index
            assert failure["arm"] == raw_result["arm"] == failed_row["arm"]
            assert (
                status["row_id"]
                == last["row_id"]
                == raw_result["row_id"]
                == failed_row["row_id"]
            )
            assert (
                last["worker_uid"] == raw_result["uid"]
                and last["nonce"] == raw_result["nonce"]
            )
            assert sorted(p.name for p in out.glob("*.pt")) == sorted(
                r["returned"] + ".pt" for r in ret
            )
            summary.update(
                failed_index=stop_index,
                last_row_id=last["row_id"],
                last_archive=raw_path.name,
                last_archive_sha256=last["sha256"],
                failure_sha256=hashlib.sha256(fail_path.read_bytes()).hexdigest(),
                mismatches=mismatches,
            )
        report[mode] = summary
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False)
    print(json.dumps(asyncio.run(run(args.device, args.out)), sort_keys=True))
