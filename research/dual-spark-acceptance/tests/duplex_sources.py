"""Manual same-clock transport receipts for the public reader. No transport or model is opened."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "offline"))
from latency import EXPECTED_REASON, duplex_valid, score
from trace_link import control_receipts, join


def fixture(hit=False, queued=False):
    rows = []
    stage, group = "wave0", "wave0-duplex-3"
    push_uid, cue_uid = group + "-kv", group + "-cue"

    def log(node, rec, **kw):
        rows.append(dict(node=node, clock_id="boot-" + node, stage_nonce=stage, record=rec, **kw))

    def send(node, ident, kind, parent, digest, size, posted, arrived, accepted, reply):
        peer = "B" if node == "A" else "A"
        hdr = dict(message_id=ident, kind=kind, in_reply_to=parent, sha256=digest * 64,
                   session=stage, source_id="public", version=1, epoch=2, expires_ms=10000)
        log(node, "tx_intent", header=hdr, body_bytes=size, frame_bytes=size + 32)
        log(node, "tx_complete", message_id=ident, posted_ns=posted)
        log(peer, "rx_arrived", header=hdr, arrived_ns=arrived, body_bytes=size, frame_bytes=size + 32)
        log(peer, "rx_accepted", message_id=ident, accepted_ns=accepted, reply_id=reply,
            device_readable=kind == "event")

    size = 385 * 10240
    log("B", "kv_ready", message_id="push", ready_ns=2700, uid=push_uid)
    log("A", "cue_intent", message_id="cue", uid=cue_uid)
    send("B", "push", "event", None, "a", size, 2800, 200, 400, "ack")
    send("A", "ack", "ready", "push", "a", 0, 410, 3200, 3230, None)
    send("A", "cue", "focus", None, "c", 80, 500 if queued else 250, 3100, 3150, "answer")
    send("B", "answer", "event" if hit else "miss", "cue", "d", size if hit else 0,
         3170, 550 if queued else 330, 680 if queued else 370, "ready-answer" if hit else None)
    spans = {push_uid: [200, 400], cue_uid: [100, 700]}
    claim = dict(host="A", clock_id="boot-A", spans=spans)
    shared = dict(pair_id=stage, mode="duplex", thermal="warm", status="ok", duplex_id=group,
                  overlap=claim, registered_as_event=False)
    tx = dict(**shared, uid=push_uid, peer_uid=cue_uid, route="kv5", event_message_id="push",
              initiator="B", peer="A", payload_tokens=385, payload_format="global_raw_bf16", tensor_bytes=size)
    rx = dict(**shared, uid=cue_uid, peer_uid=push_uid, route="recall" if hit else "cue",
              event_message_id="answer" if hit else None, cue_message_id="cue", initiator="A", peer="B",
              reencoded=False, cached_event_id="prior")
    return [tx, rx], rows


class DuplexTrace(unittest.TestCase):
    def test_miss_hit_and_queued(self):
        for hit in (False, True):
            for queued in (False, True):
                trials, records = fixture(hit, queued)
                aligned = join(trials[::-1], records[::-1])
                ns = 0 if queued else (120 if hit else 80)
                self.assertEqual([r["overlap_ns"] for r in aligned], [ns, ns])
                self.assertTrue(all(r["sidecar_matches"] is False for r in aligned))
                self.assertEqual(duplex_valid(aligned), ns > 0)
                got = score(aligned, [])
                self.assertEqual(got["coverage"]["kv5"]["concurrent"], ns > 0)
                self.assertEqual(got["groups"]["kv5/duplex/warm"]["attempts"], 1)

    def test_pair_identity_clock_and_partial(self):
        trials, records = fixture()
        for key, value in (("uid", "foreign"), ("peer_uid", "another"), ("pair_id", "other"),
                           ("duplex_id", "other"), ("request_id", "other")):
            changed = copy.deepcopy(trials)
            changed[0][key] = value
            with self.assertRaises(ValueError):
                join(changed, records)
        mixed = copy.deepcopy(records)
        next(r for r in mixed if r["record"] == "rx_arrived" and r["node"] == "A")["clock_id"] = "old"
        with self.assertRaises(ValueError):
            join(trials, mixed)
        alone = join(trials[:1], records)
        self.assertFalse(duplex_valid(alone))
        self.assertNotIn("overlap", alone[0])

    def test_control_denominators(self):
        base = dict(kind="wrong_donor", uid="one", source_id="stone")
        cases = [
            (dict(reason=EXPECTED_REASON["wrong_donor"], accepted=False, expected_reason_met=True,
                  outcome="expected_refusal"), "correct_refusal", "INCONCLUSIVE"),
            (dict(accepted=True, expected_reason_met=False, outcome="accepted"), "accepted", "FAILED_CONTROL"),
            (dict(accepted=False, reason="unrelated clock error", expected_reason_met=False,
                  outcome="different_refusal"), "wrong_reason", "FAILED_CONTROL"),
            (dict(accepted=None, reason="TimeoutError", expected_reason_met=None,
                  outcome="interrupted"), "interrupted", "INCONCLUSIVE"),
        ]
        for fields, key, decision in cases:
            result = score([], [dict(base, **fields)])
            got = result["negative_controls"]["wrong_donor"]
            self.assertEqual((got["attempts"], got[key], result["decision"]), (1, 1, decision))
        intent = dict(base, accepted=None, expected_reason_met=None, outcome="attempted")
        final = dict(base, **cases[1][0])
        journal = [dict(record="negative_intent", observation=intent), dict(record="negative", observation=final)]
        self.assertEqual(control_receipts([final], journal), [final])
        self.assertEqual(control_receipts([], journal), [final])
        self.assertEqual(score([], control_receipts([], journal))["decision"], "FAILED_CONTROL")
        self.assertEqual(score([], control_receipts([], journal[:1]))["negative_controls"]["wrong_donor"]["interrupted"], 1)
        with self.assertRaises(ValueError):
            control_receipts([dict(base, **cases[0][0])], journal)
        # Old control carrier used the reason string directly.
        legacy = score([], [dict(base, reason="differs from the trusted capture", accepted=False)])
        self.assertEqual(legacy["negative_controls"]["wrong_donor"]["correct_refusal"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
