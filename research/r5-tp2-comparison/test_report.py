"""Synthetic joins/statistics only. Core projection fixtures are not Core decoder tests."""
from pathlib import Path
import copy
import importlib.util
import json
import tempfile
import unittest
from unittest import mock


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r = load("r5_report_under_test", "report.py")
fixtures = load("r5_original_collector_fixtures", "test_bench.py")
RUNS = ("11354321-3234-4234-9234-123456789abc", "22354321-3234-4234-9234-123456789abc")
RUNTIME = "a" * 64
MARKER = "SYNTHETIC_BODY_MUST_NOT_LEAK_\u03bb"


def pack(records, arm="B0"):
    inputs, decoded = {}, {}
    for wire in (5, 6):
        lines = []
        for row in records:
            if row.get("wire") == wire:
                value = {k: row[k] for k in r.META}
                value["raw"] = row["result"]["content"]
                lines.append(r.bench.encoded(value).decode("utf-8"))
        inputs[wire] = "".join(line + "\n" for line in lines)
        decoded[wire] = "".join(json.dumps({"line": i+1, "rawLine": line, "inputStatus": "PARSED",
            "core": {"valid": True, "diagnostic": {"stage": "POLICY", "reason": "VALID", "field": None},
                     "z": [0, 1, 2, 3, 4, 5, 6], "payloadKeys": [], "SPEAK": None}}, ensure_ascii=False)+"\n"
            for i, line in enumerate(lines))
    return dict(records=records, run_id=RUNS[r.ARMS.index(arm)], runtime_binding_sha256=RUNTIME,
                core_inputs=inputs, decoded=decoded)


def sample(arm="B0"):
    # Allocation comes from the actual collector, independently of report.planned_rows.
    jobs = r.bench.compile_jobs(fixtures.fixture(), fixtures.junction())
    records = []
    for job in jobs:
        content = MARKER + '\n"quote"\\slash'
        if job["block"].startswith("C-"):
            city = dict(city=r.bench.CITIES[job["seed"] % 3])
            if job["block"] == "C-gd": city["tag"] = "ok"
            content = json.dumps(city)
        result = fixtures.complete(content)
        result["times"] = dict(firstDeltaMs=1, firstContentMs=2, totalMs=3)
        if job["block"] == "E":
            result.update(status="TRUNCATED", finishReason="length")
            result["usage"].update(completion_tokens=256, total_tokens=276)
        row = {k: v for k, v in job.items() if k not in ("request", "junction")}
        row.update(runId=RUNS[r.ARMS.index(arm)], arm=arm, runtimeBindingSha256=RUNTIME,
                   result=result, transportEligible=r.bench.response_eligible(job, result),
                   CoreDecode="NOT_RUN", serverPhysicalSettlement="NOT_OBSERVED")
        records.append(row)
    return pack(records, arm)


def record(data, key):
    return next(row for row in data["records"] if row["id"] == key)


def change_record(data, key, change):
    row = record(data, key)
    change(row)
    row["transportEligible"] = r.bench.response_eligible(row, row["result"])
    return pack(data["records"])


def projected(data, key, change, wire=6):
    lines = [json.loads(line) for line in data["decoded"][wire].splitlines()]
    line = next(row for row in lines if json.loads(row["rawLine"])["id"] == key)
    change(line)
    data["decoded"][wire] = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in lines)
    return data


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b0, cls.mtp5 = sample(), sample("MTP5")

    def data(self): return copy.deepcopy(self.b0)

    def report(self, data):
        return r.build_report(data, self.mtp5, permutations=3)

    def test_complete_grid_original_statistics_and_no_text_disclosure(self):
        data = self.data(); prior = copy.deepcopy(data)
        out = self.report(data)
        self.assertEqual(data, prior)
        self.assertEqual(out["status"], "COMPLETE_OFFLINE_SUMMARY")
        self.assertEqual(out["B_v6"]["audit"]["received_rows"], 256)
        self.assertEqual(out["B_v6"]["status"], "EVALUATED")
        self.assertEqual(out["B_v6"]["analysis_seed"], 20261116)
        self.assertEqual(out["B_v6"]["temperature_for_analysis_only"], .7)
        self.assertEqual(out["sentinels"]["family_alpha"], .001)
        self.assertEqual(out["sentinels"]["sentinels"]["S-xg"]["counts"], [[167,167,166]]*2)
        self.assertEqual(out["r5QualityAcceptance"], "NOT_ASSERTED")
        self.assertNotIn(MARKER, json.dumps(out, ensure_ascii=False))
        self.assertEqual(out["arms"][0]["blocks"]["H"]["coreValid"], 5)
        self.assertEqual(out["arms"][0]["wireJoins"]["5"]["records"], 32)

    def test_missing_and_duplicate_b_are_not_filtered(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                rows = self.data()["records"]
                index = next(i for i,x in enumerate(rows) if x["id"] == "B-case-00-0")
                if duplicate: rows.append(copy.deepcopy(rows[index]))
                else: rows.pop(index)
                out = self.report(pack(rows))
                self.assertEqual(out["B_v6"]["status"], "NOT_EVALUABLE")
                self.assertEqual(out["B_v6"]["audit"]["received_rows"], 257 if duplicate else 255)
                self.assertEqual(out["sentinels"]["status"], "EVALUATED")

    def test_extra_b_and_wrong_planned_seed(self):
        for extra in (False, True):
            data = self.data()
            if extra:
                row = copy.deepcopy(record(data, "B-case-00-0")); row["id"] = "B-unplanned"
                data["records"].append(row)
            else: record(data, "B-case-00-0")["seed"] = 6100
            out = self.report(pack(data["records"]))
            self.assertEqual(out["B_v6"]["status"], "NOT_EVALUABLE")
            self.assertTrue(out["arms"][0]["issues"])

    def test_boolean_seed_and_swapped_block_are_invalid_metadata(self):
        for key, value in (("seed", False), ("block", "D")):
            data = self.data(); record(data, "B-case-00-0")[key] = value
            self.assertEqual(self.report(pack(data["records"]))["B_v6"]["status"], "NOT_EVALUABLE")

    def test_wrong_run_arm_runtime_and_request_hash(self):
        for key, value in (("runId", RUNS[1]), ("arm", "MTP5"),
                           ("runtimeBindingSha256", "b"*64), ("requestSha256", None)):
            data = self.data(); record(data, "B-case-00-0")[key] = value
            self.assertEqual(self.report(pack(data["records"]))["B_v6"]["status"], "NOT_EVALUABLE")

    def test_rawline_wrong_byte_and_line_number(self):
        for change in (lambda x: x.update(rawLine=x["rawLine"]+" "), lambda x: x.update(line=1)):
            out = self.report(projected(self.data(), "B-case-00-0", change))
            self.assertEqual(out["B_v6"]["status"], "NOT_EVALUABLE")
            self.assertIn("DECODED_RAW_LINE_OR_POSITION_MISMATCH", str(out["arms"][0]["issues"]))

    def test_cr_unicode_and_final_lf_match_original_cli_semantics(self):
        data = self.data()
        for wire in (5,6):
            rows = [json.loads(line) for line in data["decoded"][wire].splitlines()]
            for row in rows: row["rawLine"] += "\r"
            data["core_inputs"][wire] = "\n".join(row["rawLine"] for row in rows)  # no final LF
            data["decoded"][wire] = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        self.assertEqual(self.report(data)["status"], "COMPLETE_OFFLINE_SUMMARY")
        data["core_inputs"][6] += "\n\n"  # extra blank record is not a harmless terminator
        self.assertEqual(self.report(data)["B_v6"]["status"], "NOT_EVALUABLE")

    def test_changed_export_raw_or_metadata_rejected_even_if_projection_agrees(self):
        for key, value in (("raw", "changed"), ("transportEligible", False), ("seed", 7)):
            data = self.data(); lines = data["core_inputs"][6].splitlines()
            index = next(i for i,x in enumerate(lines) if json.loads(x)["id"] == "B-case-00-0")
            row = json.loads(lines[index]); row[key] = value; lines[index] = json.dumps(row)
            data["core_inputs"][6] = "\n".join(lines)+"\n"
            data = projected(data, "B-case-00-0", lambda x: x.update(rawLine=lines[index]))
            self.assertEqual(self.report(data)["B_v6"]["status"], "NOT_EVALUABLE")

    def test_missing_extra_and_duplicate_core_projection(self):
        for mode in ("missing", "extra", "duplicate"):
            data = self.data(); rows = [json.loads(x) for x in data["decoded"][6].splitlines()]
            index = next(i for i,x in enumerate(rows) if json.loads(x["rawLine"])["id"] == "B-case-00-0")
            if mode == "missing": rows.pop(index)
            elif mode == "extra": rows.append(copy.deepcopy(rows[index]))
            else: rows[index+1] = copy.deepcopy(rows[index])
            data["decoded"][6] = "".join(json.dumps(x)+"\n" for x in rows)
            self.assertEqual(self.report(data)["B_v6"]["status"], "NOT_EVALUABLE")

    def test_non_b_projection_failure_does_not_fabricate_b_or_c_missing(self):
        data = self.data(); extra = next(x for x in data["decoded"][5].splitlines())
        data["decoded"][5] += extra+"\n"
        out = self.report(data)
        self.assertEqual(out["status"], "NOT_EVALUABLE")
        self.assertEqual(out["B_v6"]["status"], "EVALUATED")
        self.assertEqual(out["sentinels"]["status"], "EVALUATED")

    def test_invalid_core_is_not_json_parse_pass(self):
        data = projected(self.data(), "B-case-00-0", lambda x: x.update(core={
            "valid": False, "diagnostic": {"stage":"SCHEMA","reason":"SCORES","field":"z"},
            "z":None,"payloadKeys":[],"SPEAK":None}))
        out = self.report(data)
        self.assertEqual(out["B_v6"]["status"], "NOT_EVALUABLE")
        self.assertIn("CORE_INVALID", str(out["arms"][0]["ineligibleRows"]))

    def test_inconsistent_or_incomplete_projection_shape_is_not_core_acceptance(self):
        changes = [lambda x: x["core"].pop("diagnostic"),
                   lambda x: x["core"]["diagnostic"].update(reason="SCORES"),
                   lambda x: x["core"].update(z=[10**400]*7)]
        for change in changes:
            out = self.report(projected(self.data(), "B-case-00-0", change))
            self.assertEqual(out["B_v6"]["status"], "NOT_EVALUABLE")
            self.assertIn("INVALID_CORE_PROJECTION_SHAPE", str(out["arms"][0]["issues"]))

    def test_terminal_failures_usage_and_claimed_eligibility(self):
        changes = [lambda x: x.update(httpStatus=500), lambda x: x.update(done=False),
            lambda x: x.update(error="synthetic-error"), lambda x: x.update(finishReason="length",status="TRUNCATED"),
            lambda x: x.update(reasoning="unexpected"), lambda x: x.update(usage=None)]
        for change in changes:
            data = change_record(self.data(), "B-case-00-0", lambda row: change(row["result"]))
            self.assertEqual(self.report(data)["B_v6"]["status"], "NOT_EVALUABLE")
        data = self.data(); record(data,"B-case-00-0")["transportEligible"] = False
        out = self.report(pack(data["records"]))
        self.assertIn("TRANSPORT_ELIGIBILITY_MISMATCH", str(out["arms"][0]["issues"]))

    def test_e_length_256_is_separate_from_decision_stop(self):
        out = self.report(self.data())
        self.assertEqual(out["arms"][0]["blocks"]["E"]["finishReasons"], {"length":12})
        self.assertEqual(out["arms"][0]["blocks"]["E"]["qualified"],12)
        data = change_record(self.data(),"E-0-0",lambda row: row["result"]["usage"].update(completion_tokens=255,total_tokens=275))
        out = self.report(data)
        self.assertEqual(out["status"],"NOT_EVALUABLE")
        self.assertEqual(out["B_v6"]["status"],"EVALUATED")

    def test_sentinel_invalid_json_duplicate_extra_tag_and_nonobject(self):
        for content in ('{"city":"Paris","city":"London"}', '{"city":"Paris","tag":"wrong"}',
                        '{"city":"Paris","tag":"ok","extra":1}', '[]', 'null', 'broken'):
            data = change_record(self.data(),"C-gd-0",lambda row: row["result"].update(content=content))
            out = self.report(data)
            self.assertEqual(out["sentinels"]["status"],"NOT_EVALUABLE")
            self.assertEqual(out["sentinels"]["audit"]["received_rows"],2000)
            self.assertEqual(out["B_v6"]["status"],"EVALUATED")

    def test_missing_duplicate_sentinel_and_malformed_record_preserved(self):
        for mode in ("missing","duplicate","bad"):
            rows = self.data()["records"]
            index = next(i for i,x in enumerate(rows) if x["id"]=="C-xg-0")
            if mode=="missing":rows.pop(index)
            elif mode=="duplicate":rows.append(copy.deepcopy(rows[index]))
            data=pack(rows)
            if mode=="bad":data["records"].append({"id":[],"block":{}})
            out=self.report(data)
            self.assertEqual(out["sentinels"]["status"],"NOT_EVALUABLE")
            if mode!="bad":self.assertEqual(out["sentinels"]["audit"]["received_rows"],1999 if mode=="missing" else 2001)

    def test_cli_exact_files_default_9999_and_exclusive_output(self):
        # One deliberately invalid B row avoids spending formal permutations in this I/O control.
        b0=projected(self.data(),"B-case-00-0",lambda x:x.update(inputStatus="INVALID_JSON"))
        with tempfile.TemporaryDirectory(prefix="r5-report-") as tmp:
            root=Path(tmp);args=[]
            for arm,data in zip(r.ARMS,(b0,self.mtp5)):
                prefix=arm.lower()
                content={"records":json.dumps(data["records"],ensure_ascii=False),
                    **{f"v{w}-input":data["core_inputs"][w] for w in (5,6)},
                    **{f"v{w}-decoded":data["decoded"][w] for w in (5,6)}}
                for name,value in content.items():
                    p=root/(prefix+"-"+name);p.write_bytes(value.encode("utf-8"));args.extend(["--"+prefix+"-"+name,str(p)])
                args.extend(["--"+prefix+"-run-id",data["run_id"],"--"+prefix+"-runtime-binding-sha256",RUNTIME])
            output=root/"new-summary.json";args.extend(["--output",str(output)])
            with mock.patch.object(r.analysis,"analyze_v6",wraps=r.analysis.analyze_v6) as called:
                result=r.main(args)
                self.assertEqual(called.call_args.kwargs["permutations"],9999)
            self.assertEqual(len(result["inputs"]),10)
            self.assertEqual(result["B_v6"]["status"],"NOT_EVALUABLE")
            self.assertNotIn(MARKER,output.read_text(encoding="utf-8"))
            before=output.read_bytes()
            with self.assertRaises(FileExistsError):r.main(args)
            self.assertEqual(output.read_bytes(),before)


if __name__ == "__main__":
    unittest.main()
