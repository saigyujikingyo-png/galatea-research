"""CPU-only regression for member-specific teacher provenance and normalized-slot averaging."""
import copy
from pathlib import Path
import sys

# Run from either the original research checkout or the issued flat overlay.
from fixed_o300_records import source_kit
if __name__ == "__main__" and len(sys.argv) > 1:
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-kit", type=Path, required=True)
    source_kit(p.parse_args().source_kit)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dual-gemma-channels"))
import torch
from pilot_worker import tensor_sha
from cross_panel import TEACHERS, question, donor_text
from receiver_order_data import utf8_sha
from teacher_cross import make_wires


def controls():
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(20261130)
    events = ["event-0", "event-1"]
    case = {"pair": "pair", "events": events, "wires": torch.randn(2, 8, 16, generator=gen).bfloat16()}
    raw = {"left": "Which shape was filled?", "options": ["circle", "square"]}
    require_equal = (question(raw, "original"), question(raw, "reversed"), question(raw, "stem"))
    assert require_equal == ("Which shape was filled?\nA. circle\nB. square\n请只答 A 或 B。",
                             "Which shape was filled?\nA. square\nB. circle\n请只答 A 或 B。", raw["left"])
    members = [{"member": m, "event": event, "png_sha256": utf8_sha(event + "/PNG"),
                "rgb_sha256": utf8_sha(event + "/RGB"),
                "teacher_body_sha256": {t: utf8_sha(donor_text(raw, {"history": event}, t)) for t in TEACHERS}}
               for m, event in enumerate(events)]
    entry = {"pair": "pair", "members": members}
    donors = {}
    for t, mode in enumerate(TEACHERS):
        hidden = (torch.randn(2, 2, 16, generator=gen) * (12 if t == 1 else 1)).bfloat16()
        traces = []
        for m, member in enumerate(members):
            trace = {"kind": "donor", "pair": "pair", "event": events[m], "uid": f"{mode}/{m}",
                     "body_sha256": member["teacher_body_sha256"][mode], "expanded_ids_sha256": utf8_sha(f"{mode}/{m}"),
                     "hidden_sha256": {str(layer): tensor_sha(hidden[m, i:i+1]) for i, layer in enumerate((24, 30))}}
            traces.append(trace | {k: member[k] for k in ("png_sha256", "rgb_sha256")})
        donors[mode] = dict(pair="pair", events=events, teacher_h=hidden, donor_trace=traces)
    entry["tokens"] = {"teachers": [{t: {"expanded_ids_sha256": donors[t]["donor_trace"][m]["expanded_ids_sha256"]}
                                    for t in TEACHERS} for m in (0, 1)]}
    wires, sources = make_wires(case, donors, entry)
    for m in (0, 1):
        reference = ((wires["original"][m].double() + wires["reversed"][m].double()) / 2).bfloat16()
        assert torch.equal(wires["mean"][m], reference)
        assert sources["mean"][m]["parent_wire_sha256"] == [tensor_sha(wires[t][m]) for t in ("original", "reversed")]
        assert sources["mean"][m]["teacher_uids"] == [f"original/{m}", f"reversed/{m}"]
    def reject(changed, expected):
        try:
            make_wires(case, changed, entry)
        except ValueError as exc:
            assert expected in str(exc), str(exc)
        else:
            raise AssertionError("admitted " + expected)
    stale = copy.deepcopy(donors)
    stale["stem"]["donor_trace"][0]["body_sha256"] = members[0]["teacher_body_sha256"]["original"]
    reject(stale, "teacher context")
    crossed = copy.deepcopy(donors)
    crossed["reversed"]["teacher_h"] = crossed["reversed"]["teacher_h"].flip(0)
    reject(crossed, "teacher does not bind")
    ids = copy.deepcopy(donors)
    ids["reversed"]["donor_trace"][0]["expanded_ids_sha256"] = ids["original"]["donor_trace"][0]["expanded_ids_sha256"]
    reject(ids, "different registered tokens")
    return {"mean_members": 2, "stale_text_rejected": True, "crossed_member_rejected": True,
            "unchanged_physical_ids_rejected": True, "synthetic_only": True}


if __name__ == "__main__":
    import json
    print(json.dumps(controls(), sort_keys=True))
