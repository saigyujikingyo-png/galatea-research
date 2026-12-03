"""Consume original shadow receipts under their actual, separately sealed contract."""
from pathlib import Path

from shadow_contract import check, read, sha


COMMON = ("schema", "run", "arms", "initial", "inputs", "reference", "candidate",
          "plan_scope", "plan_content_sha256", "schedule", "local_steps", "stop_after",
          "seed", "threads", "cpu_fixture", "reserve_mib", "expert_cache_mib")
LATER_ENV = {"host_thread_settings", "cpu_affinity_count", "cpu_affinity_sha256"}


def hex_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_policy(policy):
    check(set(policy) == {"type", "sha256", "harness", "variants", "legacy", "job_sha256"},
          "invalid previously signed run policy")
    check(policy["type"] in ("issued-contract", "prepared-template") and hex_sha(policy["sha256"]),
          "missing prior material identity")
    check(policy["variants"] and len(set(policy["variants"])) == len(policy["variants"])
          and "original" in policy["variants"] and type(policy["legacy"]) is bool,
          "invalid reusable variants")
    check(isinstance(policy["harness"], dict) and "shadow_measure.py" in policy["harness"]
          and all(hex_sha(s) for s in policy["harness"].values()), "missing prior worker source")
    if policy["type"] == "prepared-template":
        check(hex_sha(policy["job_sha256"]) and not policy["legacy"], "missing original physical job")
    else:
        check(policy["job_sha256"] is None, "unexpected original job SHA on a pinned contract")


def bound(pair):
    path, digest = Path(pair[0]), pair[1]
    check(hex_sha(digest) and sha(path) == digest, "changed prior enrollment or independently sealed proof receipt")
    return read(path), digest


def matching_contract(old, current, policy):
    check(old["harness"] == policy["harness"] and all(old[k] == current[k] for k in COMMON)
          and old.get("expected_boards") == current.get("expected_boards"),
          "prior source, arm, device, checkpoint, cache, resources or signed steps differ")
    for variant in policy["variants"]:
        a = [v for v in old["variants"] if v["id"] == variant]
        b = [v for v in current["variants"] if v["id"] == variant]
        check(len(a) == len(b) == 1 and a == b, "prior arithmetic definition differs: " + variant)
        v = a[0]
        ops = (["route"] if v["route"] != "stock" else []) + (["qdq", "qdq_cuda"] if v["qdq"] else [])
        if v["route"] == "batched-exact":
            ops.append("batched")
        check(all(old["overlays"][k] == current["overlays"][k] for k in ops),
              "used operator bytes differ on the prior variant: " + variant)
        check([k for k in old["matrix"] if k["variant"] == variant] ==
              [k for k in current["matrix"] if k["variant"] == variant],
              "prior matrix membership differs: " + variant)


def same_environment(x, y):
    a, b = x["environment"], y["environment"]
    if a == b:
        return True
    if "__legacy_cpu_fields" not in x and "__legacy_cpu_fields" not in y:
        return False
    old, new = (x, y) if "__legacy_cpu_fields" in x else (y, x)
    a, b = old["environment"], new["environment"]
    n = old["__legacy_cpu_fields"]
    supplied = b.get("host_thread_settings", {})
    return (not (set(a) & LATER_ENV) and set(b) - set(a) == LATER_ENV and
            supplied.get("OMP_NUM_THREADS") == supplied.get("MKL_NUM_THREADS") == str(n) and
            all(k in b and b[k] == v for k, v in a.items()))


class PreviousReturns:
    def __init__(self, cfg, args):
        self.old, self.previous_sha, self.ready_sha, self.wire_sha = None, None, None, None
        self.cfg, self.policy, self.wire = cfg, cfg.get("reference_reuse"), None
        self.used = []
        prior = getattr(args, "prior_contract", None)
        ready = getattr(args, "prior_ready", None)
        proofs = getattr(args, "prior_proofs", None)
        if not prior:
            check(not ready and not proofs, "prior evidence needs its own contract")
            return
        check(self.policy is not None, "prior receipts were not allowed by the new signed contract")
        validate_policy(self.policy)
        self.old, self.previous_sha = bound(prior)
        matching_contract(self.old, cfg, self.policy)
        if self.policy["type"] == "prepared-template":
            check(ready and not proofs, "cloud reuse requires the original issued prepared.json and its SHA")
            record, self.ready_sha = bound(ready)
            check(record["status"] == "PREPARED_READ_ONLY" and record["original_run"] == cfg["run"]
                  and record["template_sha256"] == self.policy["sha256"]
                  and record["job_sha256"] == self.policy["job_sha256"]
                  and record["contract_sha256"] == self.previous_sha
                  and record["plan_sha256"] == cfg["inputs"]["plan"], "wrong prior physical preparation")
            for arm in cfg["arms"]:
                check(record["original"][arm]["checkpoint_sha256"] == cfg["initial"][arm]["sha256"] and
                      record["original"][arm]["uuid"].lower().removeprefix("gpu-") ==
                      cfg["expected_boards"][arm].lower().removeprefix("gpu-"),
                      "prior worker bound a different checkpoint or physical board")
        else:
            check(not ready and self.policy["sha256"] == self.previous_sha, "wrong original signed contract")
        if self.policy["legacy"]:
            check(proofs and type(cfg["threads"]) is int,
                  "legacy GPU evidence needs its independently sealed post-return proof inventory")
            self.wire, self.wire_sha = bound(proofs)
            check(self.wire["schema"] == "galatea.spark.shadow.wire-return.v1"
                  and self.wire["status"] == "RETURNED" and self.wire["device"] == "CPU"
                  and self.wire["model_requests"] == 0 and hex_sha(self.wire["source_lease_sha256"])
                  and hex_sha(self.wire["physical_release_sha256"]),
                  "invalid CPU readback of original physical proofs")
        else:
            check(not proofs, "ordinary original proof hashes are already in the worker return")

    def source(self, path, digest, current, current_sha):
        row, _ = bound((path, digest))
        if row["contract_sha256"] == current_sha:
            return current, current_sha
        check(self.old is not None and row["contract_sha256"] == self.previous_sha
              and row["key"]["variant"] in self.policy["variants"], "unenrolled prior receipt or comparison")
        return self.old, self.previous_sha

    def bind(self, path, digest, row):
        key = row["key"]
        name = "{arm}-{variant}-{mode}-{trial}".format(**key)
        self.used.append({"key": key, "complete_sha256": digest, "contract_sha256": self.previous_sha})
        if self.wire is None:
            return
        source = self.wire["proofs_sealed_after_physical_return"][key["arm"]][name]
        check(source["complete_sha256"] == digest and isinstance(source["cid"], str) and source["cid"],
              "post-return proofs belong to another physical process")
        check("proofs" not in row["training"] and not (set(row["environment"]) & LATER_ENV),
              "unexpected legacy worker schema")
        proofs = {}
        wanted = {str(s["step"]) for s in row["steps"] if s["proof_enabled"]}
        check(set(source["proofs"]) == wanted, "legacy proof count differs")
        for step, entry in source["proofs"].items():
            relative = f"training/proofs/{int(step):06d}.pt"
            real = path.parent / relative
            check(entry["relative"] == f"results/{name}/{relative}" and
                  entry["step_sha256"] == row["training"]["steps"][step] and
                  real.stat().st_size == entry["proof_bytes"] and sha(real) == entry["proof_sha256"],
                  "wrong prior same-process proof bytes or step")
            proofs[step] = entry["proof_sha256"]
        # These are separate authentication inputs in memory. The original receipt is never replaced.
        row["training"]["proofs"] = proofs
        row["__legacy_cpu_fields"] = self.cfg["threads"]

    def report(self):
        return {"contract_sha256": self.previous_sha, "prepared_sha256": self.ready_sha,
                "post_return_proofs_sha256": self.wire_sha, "reused": self.used,
                "earlier_environment_fields_unmeasured": sorted(LATER_ENV) if self.wire is not None else []}
