"""Exercise the existing Core/LiveTurn with a generated LOOK and the original edge weights."""

import argparse
from dataclasses import asdict, replace
from io import BytesIO
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from PIL import Image
from safetensors.torch import load

from edge_tower import EdgeTower
from live_projection import edge_projection, project_look
from projected_input import Crop, ProjectionProfile, _verified_crops


def generated_look(call, fixture):
    import look_frame

    gaze = {"x": 0.7, "y": 0.3, "zoom": 2}
    command = call("look", id="live-project-science", gaze=gaze)
    im = Image.new("RGB", (320, 180), "#9db3cf")
    im.paste("#482318", (150, 20, 240, 100))
    im.paste("#3b936f", (201, 30, 223, 53))
    original = BytesIO()
    im.save(original, "JPEG")
    pair = look_frame.look_pair(original.getvalue(), gaze)
    values, known = look_frame.features(pair, gaze)
    frame = dict(
        source="synthetic",
        sourceEpoch="generated-live-look",
        sampleSeq=27,
        t=100,
        clock="edge-mono",
        width=im.width,
        height=im.height,
    )
    result = dict(
        ok=True,
        t=100,
        clock=frame["clock"],
        frame=frame,
        crop=pair["crop"],
        features=dict(
            sourceVersion="edge-visual-features/1",
            sourceEpoch=frame["sourceEpoch"],
            sampleSeq=frame["sampleSeq"],
            values=values,
            known=known,
        ),
        lightReference=None,
        images=[look_frame.data_url(pair[key]) for key in ("coarse", "detail")],
    )
    record = look_frame.look_envelope(result, {}, command["action"], command["nonce"], gaze, 100)
    return dict(record, body_id=fixture.BODY, session=fixture.SESSION, seq=4)


def run(args):
    import core_link
    import simulate_turn as fixture
    from realtime_edge import LiveTurn

    tower = EdgeTower(args.models, device="cpu")
    expected = ProjectionProfile(**json.loads(args.expected_profile.read_bytes())["profile"])
    scope = fixture.SCOPE
    ref = replace(fixture.REF, event_id="generated-panorama")
    log, accepted, captures = [], {}, []
    live = LiveTurn(
        scope,
        SimpleNamespace(role="A", session="cpu-generated"),
        allowed=lambda *a: True,
        stop=lambda *a: None,
        observe=log.append,
    )

    def lookup(s, r):
        return accepted[(s, r)]

    def register(s, r, original, current):
        from model.live_look import canonical, digest, look_identity

        receipt, blob = edge_projection(
            s, r, original, current, admitted_record=lookup, tower=tower, budgets=(70, 140)
        )
        metadata = lookup(s, r)
        assert (s, r) == (scope, ref) and current()
        assert receipt["look"] == look_identity(s, r, metadata)
        assert receipt["profile"] == asdict(expected)
        assert (len(blob), digest(blob)) == (receipt["bytes"], receipt["sha256"])
        decoded = load(blob)
        assert set(decoded) == {"0", "1"}
        crops = [(Crop(**m), decoded[str(i)]) for i, m in enumerate(receipt["crops"])]
        assert [c.source_sha256 for c, _ in crops] == [
            img["sha256"] for img in metadata["imageInput"]["images"]
        ]
        _, ids = _verified_crops(
            expected=expected,
            received=ProjectionProfile(**receipt["profile"]),
            scope=s.request_id,
            event_version=json.dumps(asdict(r), sort_keys=True),
            crops=crops,
        )
        assert len(set(ids)) == 2 and current()
        captures.append((crops, ids, receipt, digest(canonical(receipt))))
        with args.activations.open("xb") as f:
            f.write(blob)

    with fixture.core() as call:
        heard = core_link.heard_record(
            dict(
                content=fixture.WORDS,
                t_start=99.0,
                t_end=100.0,
                lang="zh",
                seq=11,
                track_id="synthetic-speaker",
                confidence=0.9,
                addressed=dict(value="to_her", confidence=0.95),
            ),
            True,
        )
        heard = dict(
            heard,
            iface="edge-perception/0.3",
            body_id=scope.body_id,
            session=scope.session,
            seq=2,
        )
        assert live.hear(
            heard,
            lambda row: call("hear", record=row)["ingress"],
            origin=fixture.SOURCE_REV,
        )
        record = generated_look(call, fixture)

        def admit(row):
            reply = call("seen", envelope=row)
            assert reply["record"] == row and reply["ingress"]["outcome"] == "ADMITTED"
            # Same trusted record constructor as PerceptualCycle.receive, bound to this exact admission.
            node = (
                "import fs from 'node:fs'; const m=await import(process.argv[1]);"
                "console.log(JSON.stringify(m.captureVisualEnvelope(JSON.parse(fs.readFileSync(0,'utf8'))).record))"
            )
            completed = subprocess.run(
                [args.node, "--input-type=module", "-e", node, str(args.core_contract)],
                input=json.dumps(row),
                capture_output=True,
                check=True,
                text=True,
            )
            accepted[scope, ref] = json.loads(completed.stdout)
            return reply["ingress"]

        assert live.see(record, admit, ref, register)
        assert not live.see(record, admit, ref, register) and len(captures) == 1

    crops, ids, edge_receipt, control_digest = captures[0]
    checked = {}

    def rejected(
        name,
        case,
        checks,
        expected_calls,
        expected_sink,
        sink_withdraw=False,
        scope_arg=scope,
        ref_arg=ref,
    ):
        seen, handed = [], []
        permits = iter(checks)

        def encode(image, budget):
            index = len(seen)
            seen.append(budget)
            crop, value = crops[index]
            return value, {"payload_sha256": crop.payload_sha256}

        def receive(s, r, m, p, c, current):
            handed.append((s, r))
            if sink_withdraw and not current():
                raise PermissionError("withdrawn at B admission")
            raise AssertionError("invalid frame reached registration")

        try:
            project_look(
                scope_arg,
                ref_arg,
                case,
                lambda: next(permits),
                admitted_record=lookup,
                budgets=(70, 140),
                tower=SimpleNamespace(profile=expected, encode=encode),
                capture=receive,
            )
        except (ValueError, PermissionError) as exc:
            assert (len(seen), len(handed)) == (expected_calls, expected_sink)
            checked[name] = dict(
                encodes=len(seen),
                capture_calls=len(handed),
                registered=0,
                error=type(exc).__name__,
            )
        else:
            raise AssertionError(name)

    rejected(
        "swapped_views",
        dict(record, images=list(reversed(record["images"]))),
        [True],
        0,
        0,
    )
    rejected(
        "stale_frame",
        dict(record, frame=dict(record["frame"], sampleSeq=26)),
        [True],
        0,
        0,
    )
    rejected("wrong_action_nonce", dict(record, nonce="0" * 32), [True], 0, 0)
    rejected("wrong_epoch", record, [True], 0, 0, ref_arg=replace(ref, epoch=ref.epoch + 1))
    rejected("withdrawn_before_read", record, [False], 0, 0)
    rejected("withdrawn_between_views", record, [True, True, False], 1, 0)
    rejected("withdrawn_before_handover", record, [True, True, True, False], 2, 0)
    rejected("withdrawn_at_receiver", record, [True, True, True, True, False], 2, 1, True)
    return dict(
        scope=asdict(scope),
        ref=asdict(ref),
        provenance="generated synthetic LOOK, original edge weights on CPU",
        frame=record["frame"],
        crop=record["crop"],
        core_seen=1,
        capture_calls=len(captures),
        profile=asdict(expected),
        views=[asdict(m) | {"rows": int(t.shape[0])} for m, t in crops],
        identifiers=ids,
        edge_receipt=edge_receipt,
        edge_control_sha256=control_digest,
        negative=checked,
        live_trace=[row["event"] for row in log],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("models", "expected-profile", "core-contract", "activations", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--node", required=True)
    args = p.parse_args()
    if args.out.exists() or args.activations.exists():
        raise FileExistsError("test needs fresh output files")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
