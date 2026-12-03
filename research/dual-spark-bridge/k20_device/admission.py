"""K20 worker-side registration on the public worker's already verified station ISSUE."""
import json

from public_runner.donors import DonorCursor
from ring_inputs import digest
from .inputs import BOOK, DEVICE, SCIENCE, require, uid


class K20Donors(DonorCursor):
    """Apply the public cursor to this allocation's ordered text index on B."""
    def __init__(self, plan):
        super().__init__(plan["donor_schedule"][plan["worker_session"]], plan["donor_metadata"])
        self.index_sha = plan["donor_index_sha256"]

    def capture(self, binding, ids, physical_uid, nonce):
        receipt = super().capture(binding, ids, physical_uid, nonce)
        # DonorCursor validates the supplied metadata but labels its legacy A2/A3 index by default.
        return {**receipt, "public_index_sha256": self.index_sha}


def open_scope(issue, raw, role, session):
    """Call inside PublicWorker.open with local k20-allocation.json and its already verified local ISSUE."""
    require(digest(raw) == issue["k20_allocation_sha256"] and role in ("A", "B"), "unbooked K20 worker allocation")
    plan = json.loads(raw)
    require(plan["ticket"] == issue["ticket"] and plan["schema"] == "galatea.k20-device/1"
            and plan["science_manifest_sha256"] == issue["public_science_sha256"] == SCIENCE
            and plan["registration_sha256"] == BOOK and plan["device_sha256"] == DEVICE
            and session == plan["worker_session"] == uid(plan["ticket"], "session", plan["panel"])
            and set(plan["donor_schedule"]) == {session}, "another worker scope or book")
    return K20Donors(plan) if role == "B" else None
