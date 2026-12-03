"""Compare a first return and its lease to the independently supplied issue bindings."""
import re

from settled_inputs import TICKET, digest

import os
import re as _pin_re


def _site_pin(name):
    """Use a trusted release-site binding supplied separately from the return being scored."""
    value = os.environ["GALATEA_READER_" + name]
    if not _pin_re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("invalid external pin: " + name)
    return value


ROOT_ISSUE = _site_pin("ROOT_ISSUE")
ISSUE = _site_pin("ISSUE")
PACKAGE = _site_pin("PACKAGE")
RELEASE_MANIFEST = _site_pin("RELEASE_MANIFEST")
OPERATOR = "Codex"
OPERATOR_THREAD = "site-operator-thread"
AUTHORITY = _site_pin("AUTHORITY")

def custody(archive, member_bytes, used):
    names = set(archive.getnames())
    if not ({"lease.json", "raw-files.json"} & names):
        return None
    lease = member_bytes(archive, "lease.json")
    index = member_bytes(archive, "raw-files.json")
    used = {**used, "lease.json": lease}
    return lease, index, {k: {"bytes":len(v), "sha256":digest(v)} for k,v in used.items()}

def verified_pair(proofs, issue, contract, origin):
    """Use the physical package's own lease verification, with the checked first TAR for each node as evidence."""
    supplied = {role:(contract.parse(proof[0]),contract.parse(proof[1]))
                for role,proof in proofs.items() if proof is not None}
    # Original software fixtures predate these leases. A target or a fixture claiming either new pin always needs both.
    claims = any(doc.get("issue_sha256")==ISSUE or doc.get("package_sha256")==PACKAGE
                 for pair in supplied.values() for doc in pair)
    if origin == "synthetic" and not claims:
        return None
    contract.need(set(supplied)=={"A","B"}, "both signed public return leases and inventories are required")
    nodes = {}
    raw = {}
    for role,(lease,index) in supplied.items():
        raw[role] = proofs[role][0]
        for name,wanted in (("owner",OPERATOR),("owner_thread",OPERATOR_THREAD),
                            ("launcher",OPERATOR),("launcher_thread",OPERATOR_THREAD)):
            for doc in (lease,index):
                if name in doc:
                    contract.fields(doc,**{name:wanted})
        if "role" in lease:
            contract.fields(lease,role=role)
        contract.fields(index,ticket=TICKET,role=role,node=contract.HOSTS[role],issue_sha256=ISSUE,
                        package_sha256=PACKAGE,lease_sha256=digest(raw[role]))
        for name,spec in proofs[role][2].items():
            contract.need(index["files"].get(name)==spec,"first TAR consumed member differs: "+name)
        nodes[role] = {k:lease[k] for k in contract.PINS if k!="lease_sha256"}
        nodes[role]["lease_sha256"] = index["lease_sha256"]
    binding = dict(ticket=TICKET,issue_sha256=ISSUE,package_sha256=PACKAGE,nodes=nodes)
    leases,_,_ = contract.leases(issue,binding,raw,ISSUE)
    session = supplied["A"][1]["session"]
    contract.need(isinstance(session,str) and re.fullmatch("[0-9a-f]{32}",session),"invalid public return session")
    roles = {}
    for role,lease in leases.items():
        index = supplied[role][1]
        contract.fields(index,**contract.identity(role,binding,session,ISSUE))
        roles[role] = dict(node=lease["node"],owner=lease["owner"],owner_thread=lease["owner_thread"],
                           ledger_writer=lease["ledger_writer"],reservation=lease["number"],row_sha256=lease["row_sha256"],
                           peer_row_sha256=lease["peer_row_sha256"],lease_sha256=index["lease_sha256"],
                           inventory_sha256=digest(proofs[role][1]))
    return dict(session=session,roles=roles)
