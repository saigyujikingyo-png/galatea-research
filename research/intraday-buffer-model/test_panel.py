"""Synthetic regressions for the frozen model panel and evidence verifier."""
import tempfile
from pathlib import Path
import json
import unittest

from aggregate import read_prior
from panel import ARMS, controls, render, select, study_panel
from run import prepare


class CharacterTokenizer:
    """One code point per ID; implements exactly the boundaries used here."""
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(c) for c in ids)

    def apply_chat_template(self, turns, **kwargs):
        return "<" + turns[0]["content"] + ">"


def toy_rows():
    rows = []
    for family in range(6):
        for answerable in (True, False):
            for pos in range(4):
                query, options = "Where?", ["Alder", "Beech", "Cedar", "Unknown"]
                ctx = "I saw a numbered container."
                payload = {"context":ctx, "prompt":render(query,options,ctx)}
                rows.append({"split":"holdout", "family":str(family), "answerable":answerable,
                             "case_id":f"{family}-{answerable}-{pos}", "gold_index":pos, "options":options,
                             "query":query, "arms":{arm:dict(payload) for arm in ARMS}})
    return rows


class PanelTests(unittest.TestCase):
    def test_balanced_selection_independent_of_file_order(self):
        rows=toy_rows()
        chosen, meta=select(rows)
        self.assertEqual(meta["positions"], (3,3,3,3))
        self.assertEqual([r["case_id"] for r in chosen], [r["case_id"] for r in select(rows[::-1])[0]])
        panel,_=study_panel(rows)
        self.assertEqual(set(r["case_id"] for r in panel), set(r["case_id"] for r in chosen))
        self.assertEqual(len(panel),49)
        self.assertEqual(panel[-1]["repeat_of"], [chosen[0]["case_id"],"buffer"])

    def test_labels_do_not_enter_prompts_and_tampering_is_rejected(self):
        rows=toy_rows()
        chosen,_=select(rows)
        chosen[0]["arms"]["recent"]["prompt"]+="\nGold B"
        with self.assertRaisesRegex(ValueError,"reconstruction"):
            study_panel(rows)
        self.assertTrue(all("gold" not in r["arms"]["buffer"]["prompt"] for r in rows))

    def test_full_history_has_independent_budget(self):
        tok=CharacterTokenizer()
        with self.assertRaisesRegex(ValueError,"token budget"):
            prepare(tok,"x"*310)
        plain,_,ids,candidates=prepare(tok,"x"*310,full_history=True)
        self.assertEqual((len(plain),len(ids),candidates),(310,312,[65,66,67,68]))
        self.assertEqual(len(prepare(tok,"x"*300)[0]),300)

    def test_control_changes_only_memory_and_rotates_unknown(self):
        panel,_=controls()
        for i in range(4):
            red,blue,absent=panel[i*3:i*3+3]
            self.assertEqual(red["prompt"].replace("in the red tray.","in the blue tray."),blue["prompt"])
            self.assertNotEqual(red["gold_index"],blue["gold_index"])
            self.assertFalse(absent["answerable"])
        self.assertEqual({x["gold_index"] for x in panel[:-1] if not x["answerable"]},{0,1,2,3})

    def test_reused_trace_must_match_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            prev=Path(tmp)/"previous"; current=Path(tmp)/"current"
            prev.mkdir(); current.mkdir()
            (current/"plan.json").write_text(json.dumps({"reused":{"rows_sha256":"wrong"}}))
            (prev/"rows.jsonl").write_text("different")
            with self.assertRaisesRegex(ValueError,"source of recovered"):
                read_prior(current,prev)


if __name__=="__main__":
    unittest.main()
