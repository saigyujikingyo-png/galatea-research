"""Targeted CPU regressions for the right-cache-content-positive-02 offline reader."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import content_score as reader


THREAD = "deployment-ebc25987700d"
DESCRIPTION = ("Public content control. 16 free-name requests followed by 32 choice requests in two display "
               "orders. Zero updates. Sole launcher Cedar. Ledger writer Claude.")
TEST_UUID = "00000000-1111-2222-3333-444444444444"
START = "2026-12-01T23:58:57.543210+00:00"
END = "2026-12-02T00:38:57.543210+00:00"


class BookingTest(unittest.TestCase):
    def read(self, predecessor=2725, predecessor_sha="e" * 64, *, start=START, end=END,
             description=DESCRIPTION, row_ticket=reader.TICKET, lease_patch=None):
        row = f"{start} RESERVED until {end} | {description} | Spark B | {row_ticket}"
        row_sha = hashlib.sha256(row.encode()).hexdigest()
        lease = {
            "ticket": reader.TICKET, "owner": "Cedar", "owner_thread": THREAD,
            "ledger_writer": "Claude", "node": "compute-3188.example.invalid", "gpu_uuid": TEST_UUID,
            "physical_directory": f"site-data/project/{reader.TICKET}/physical-01",
            "manifest_sha256": "25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538",
            "input_book_sha256": "b" * 64, "package_sha256": "c" * 64,
            "utc": start, "until": end, "row": row, "row_sha256": row_sha,
            "number": predecessor + 1, "previous_release_number": predecessor,
            "previous_release_sha256": predecessor_sha,
        }
        lease.update(lease_patch or {})
        with TemporaryDirectory() as directory, patch.object(reader, "GPU_UUID_SHA256", reader.sha(TEST_UUID.encode())):
            job = Path(directory)
            (job / "lease.json").write_text(json.dumps(lease), encoding="utf-8")
            return reader.read_lease(job, row_sha, "b" * 64, "c" * 64)[0]

    def test_lease_identity(self):
        wrong = {"owner": "Hopper", "owner_thread": THREAD[:-1] + "0", "ledger_writer": "Cedar",
                 "ticket": "right-cache-content-positive-01", "node": "spark-other",
                 "physical_directory": "/other/physical-01",
                 "gpu_uuid": "00000000-1111-2222-3333-444444444445"}
        for key, value in wrong.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read(lease_patch={key: value})

    def test_booking_row(self):
        for description in (DESCRIPTION + " ", " " + DESCRIPTION, DESCRIPTION[:-1],
                            DESCRIPTION.replace("Cedar", "Hopper"), DESCRIPTION + " | extra"):
            with self.subTest(description=description), self.assertRaises(ValueError):
                self.read(description=description)
        with self.assertRaises(ValueError):
            self.read(row_ticket="right-cache-content-positive-01")
        with self.assertRaises(ValueError):
            self.read(lease_patch={"until": "2026-12-02T00:39:57.543210+00:00"})

    def test_exact_utc_interval(self):
        self.assertEqual(self.read()["utc"], START)
        self.assertEqual(self.read(end=END.replace("+00:00", "Z"))["utc"], START)
        for end in (END.replace("543210", "543209"), END.replace("543210", "543211"), START,
                    END.replace("543210", "5432101"), END.replace("+00:00", ""),
                    END.replace("00:38", "01:38").replace("+00:00", "+01:00")):
            with self.subTest(end=end), self.assertRaises(ValueError):
                self.read(end=end)

    def test_signed_issue_mismatches(self):
        expected = {"launcher": "Cedar", "launcher_thread": THREAD, "ledger_writer": "Claude",
                    "window_minutes": 40, "reservation_text": DESCRIPTION}
        identity = {"ticket": reader.TICKET, "phase0_contract_sha256": reader.CONTRACT_SHA256,
                    "phase0_reference_sha256": reader.SCIENCE_SHA256, "phase0_book_sha256": reader.BOOK_SHA256}
        wrong = {"launcher": "Hopper", "launcher_thread": THREAD[:-1], "ledger_writer": "Cedar",
                 "window_minutes": 41, "reservation_text": DESCRIPTION + " "}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for key, value in [*wrong.items(), ("window_minutes", 40.0), ("ticket", "right-cache-content-positive-01")]:
                for omit in (False, True):
                    issue = {**identity, **expected, key: value}
                    if omit:
                        del issue[key]
                    raw = json.dumps(issue).encode()
                    (root / "ISSUE.json").write_bytes(raw)
                    with self.subTest(key=key, value=value, omit=omit), self.assertRaisesRegex(ValueError, "wrong " + key):
                        reader.score(root, root / "run-book.json", root, book_sha256=reader.BOOK_SHA256,
                                     issue_sha256=reader.sha(raw), package_sha256="1" * 64, row_sha256="2" * 64,
                                     lease_sha256="3" * 64, free_sha256="4" * 64, choice_sha256="5" * 64)

    def test_previous_release(self):
        release = "d45d84107303bd10fc90f66d05be04ee434850ab57299809e03b0d7dd26026c0"
        self.assertEqual(self.read(2723, release)["previous_release_number"], 2723)
        self.assertEqual(self.read(2725, "e" * 64)["previous_release_number"], 2725)
        for number, digest in [(2721, release), (2723, "e" * 64), (2725, "invalid")]:
            with self.subTest(number=number), self.assertRaises(ValueError):
                self.read(number, digest)


class ScienceBindingTest(unittest.TestCase):
    def test_rejects_unregistered_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = Path(os.environ.get("CONTENT02_SCIENCE_DIR", reader.SCIENCE_DIR))
            (root / "PHASES.md").write_bytes((original / "PHASES.md").read_bytes())
            (root / "pilot02.py").write_text('raise AssertionError("unexpected execution")')
            with self.assertRaises(ValueError):
                reader.load_science(root)

    def test_affirmative_cases_from_bound_reference(self):
        science = reader.load_science(Path(os.environ.get("CONTENT02_SCIENCE_DIR", reader.SCIENCE_DIR)))
        gold = "纸藤套"
        mappings = science.approved_mappings("保管员：芦纹章交存纸藤套。\n保管员：星纹章交存绒布袋。")
        cases = [
            ("  纸藤套\n", "stop", (True, True)),
            ("答案是纸藤套。", "stop", (False, True)),
            ("芦纹章交存纸藤套。", "stop", (False, True)),
            ("星纹章交存纸藤套。", "stop", (False, False)),
            ("不是纸藤套", "stop", (False, False)),
            ("也许是纸藤套", "stop", (False, False)),
            ("“答案是纸藤套”是错的", "stop", (False, False)),
            ("纸藤套、绒布袋", "stop", (False, False)),
            ("纸藤套、纸藤套", "stop", (False, False)),
            ("纸藤套", "length", (False, False)),
        ]
        for text, finish, expected in cases:
            with self.subTest(text=text, finish=finish):
                self.assertEqual(science.classify(text, gold, finish, mappings), expected)

    def test_old_book_cannot_reach_scoring(self):
        old_book = "e19c6341197ee5cb6ff65d73c7cb50d263f694eff6e1619db05486a14de9b645"
        absent = Path("absent")
        with self.assertRaisesRegex(ValueError, "frozen 02 input book"):
            reader.score(absent, absent, absent, book_sha256=old_book, package_sha256="1" * 64,
                         issue_sha256="2" * 64, free_sha256="3" * 64, choice_sha256="4" * 64,
                         row_sha256="5" * 64, lease_sha256="6" * 64)

if __name__ == "__main__":
    unittest.main()
