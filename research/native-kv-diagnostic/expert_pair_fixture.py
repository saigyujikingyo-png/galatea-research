"""Physical-shaped synthetic receipts for differential tests of the unscored archive reader."""

import hashlib
import io
import json
import tarfile
from uuid import UUID

from expert_evidence import ASYNC_SOURCE, TAGS
from expert_repair import EXPERT_SOURCE_SHA256, PROFILES

BOOT = str(UUID(int=17))


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def hashed(blob):
    return hashlib.sha256(blob).hexdigest()


def processes(arm):
    base = 100 if arm == "stock" else 200
    return (
        dict(pid=1, birth_ticks=str(base + 1), boot_id=BOOT),
        dict(pid=22, birth_ticks=str(base + 2), boot_id=BOOT),
    )


def pack_host(
    destination, arm, science, ledger, *, prior=None, tracked=True, closed=True, fault=None, reservation_number=None
):
    tag = TAGS[arm]
    stock = arm == "stock"
    number = (100 if stock else 104) if reservation_number is None else reservation_number
    hour = "00" if stock else "01"

    def stamp(minutes, seconds=0):
        return f"2026-12-02T{hour}:{minutes:02d}:{seconds:02d}+00:00"

    line = f"{stamp(0)} RESERVED until {stamp(30)} | synthetic CPU ticket | Spark B | {tag}"
    lease = dict(
        ticket=tag,
        node="compute-3188.example.invalid",
        ledger_writer="Claude",
        number=number,
        utc=stamp(0),
        until=stamp(30),
        row=line,
        row_sha256=hashed(line.encode()),
    )
    if prior:
        lease["expert_stock_release"] = prior
    lease_sha = hashed(encoded(lease))
    cid = hashed((tag + "-cpu-container").encode())
    executor, worker = processes(arm)
    offset = 1100 if stock else 1200
    files = {
        "lease-pinned.json": encoded(lease),
        "worker-once.json": encoded(
            dict(ticket=tag, lease_sha256=lease_sha, row_sha256=lease["row_sha256"])
        ),
        "business-terminal.json": encoded(dict(ticket=tag)),
        **{"wave/" + k: v for k, v in science.items()},
    }
    if tracked:
        host = dict(
            pid=offset + 1, proc_birth_ticks=executor["birth_ticks"], cid=cid, host_boot_id=BOOT
        )
        files.update(
            {
                "stages/wave/cid.json": encoded(dict(cid=cid)),
                "stages/wave/process.json": encoded(host),
                "stages/wave/pid-inventory.json": encoded(
                    [
                        dict(
                            namespace_pid=p["pid"],
                            birth_ticks=p["birth_ticks"],
                            host_boot_id=BOOT,
                            namespace_boot_id=BOOT,
                            host_pid=offset + i + 1,
                        )
                        for i, p in enumerate((executor, worker))
                    ]
                ),
            }
        )
        if closed:
            files["stages/wave/terminal.json"] = encoded(
                dict(host, ticket=tag, container_wait_completed=True, container_wait_exit=0, exit=0)
            )
        requests = [r for r in ledger if "request" in r]
        returned = [r for r in ledger if "returned" in r]
        calls = [
            dict(
                executor,
                event="armed",
                source_sha256=ASYNC_SOURCE,
                method="vllm.v1.engine.async_llm.AsyncLLM.generate",
                ticket=tag,
                monotonic_ns=1,
            )
        ]
        phases = [dict(event="engine_init_enter", public_generate_calls=0, monotonic_ns=2)]
        if ledger and "model" in ledger[0]:
            option, _, extension, *_ = PROFILES[arm]
            files["engine-identity.json"] = encoded(
                dict(
                    worker=ledger[0]["model"],
                    worker_extension_sha256=EXPERT_SOURCE_SHA256,
                    effective=dict(
                        worker_extension_cls="expert_repair." + extension, moe_backend=option
                    ),
                    ticket_submissions_before_attach=0,
                    monotonic_ns=4,
                )
            )
            phases.append(dict(event="engine_init_return", public_generate_calls=0, monotonic_ns=3))
        if requests:
            phases.append(
                dict(
                    event="expert_first_generate",
                    prior_ticket_submissions=0,
                    uid=requests[0]["uid"],
                    nonce=requests[0]["nonce"],
                    monotonic_ns=5,
                )
            )
        calls.extend(
            dict(
                event="call",
                phase="evaluation",
                index=r["index"],
                uid=r["uid"],
                monotonic_ns=6 + r["index"],
            )
            for r in requests
        )
        if fault == "prior-generate" and requests:
            calls[1]["phase"] = "initialization"
        if closed:
            calls.append(dict(event="closed", calls=len(requests), monotonic_ns=20))
        files["expert-generates.jsonl"] = b"".join(map(encoded, calls))
        files["wave-timing.jsonl"] = b"".join(map(encoded, phases))
        files["expert-witness.jsonl"] = b"".join(
            encoded({k: r[k] for k in ("index", "uid", "worker_uid", "nonce", "sha256")})
            for r in returned
        )
        if fault == "wrong-worker-birth":
            inventory = json.loads(files["stages/wave/pid-inventory.json"])
            inventory[-1]["birth_ticks"] = "1234567"
            files["stages/wave/pid-inventory.json"] = encoded(inventory)
    if fault == "missing-original-cid":
        del files["stages/wave/cid.json"]
    manifest = {name: dict(bytes=len(b), sha256=hashed(b)) for name, b in files.items()}
    if fault == "corrupt-member":
        manifest["business-terminal.json"]["sha256"] = "0" * 64
    files["raw-files.json"] = encoded(dict(ticket=tag, files=manifest))
    with tarfile.open(destination, "x:") as tar:
        for name, b in files.items():
            field = tarfile.TarInfo(name)
            field.size = len(b)
            tar.addfile(field, io.BytesIO(b))
    with destination.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    clearance = destination.with_suffix(".clearance.json")
    release = destination.with_suffix(".release.json")
    clearance.write_bytes(
        encoded(
            dict(
                ticket=tag,
                node=lease["node"],
                lease_sha256=lease_sha,
                row_sha256=lease["row_sha256"],
                physically_clear=True,
                running_containers=[],
                compute=[],
                supervisor_alive_same_birth=False,
                worker_alive_same_birth=False,
                owned_stages={"wave": {"cid": cid}} if tracked and fault != "missing-original-cid" else {},
                # This is the Spark clock. Windows records the causally later receipt at stamp(14).
                utc=stamp(14, 12),
            )
        )
    )
    line = f"{stamp(14)} RELEASED | synthetic clearance | Spark B | {tag}"
    released = dict(
        ticket=tag,
        ledger_writer="Claude",
        state="RELEASED",
        number=number + 2,
        row=line,
        row_sha256=hashed(line.encode()),
        utc=stamp(14),
        clearance_sha256=hashed(clearance.read_bytes()),
    )
    released.update(
        node=lease["node"],
        reserved_number=number,
        reserved_row_sha256=lease["row_sha256"],
        raw_archive_sha256=sha,
    )
    release.write_bytes(encoded(released))
    binding = {
        k: released[k]
        for k in ("ticket", "state", "number", "utc", "row_sha256", "clearance_sha256")
    }
    return sha, (clearance, release, hashed(release.read_bytes())), binding
