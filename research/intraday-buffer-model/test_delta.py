"""Regression controls for prompt reuse and the version-fixed case identity."""
from copy import deepcopy
import unittest

from delta import compare
from panel import ARMS, render


def fixture(context="Three notes were read."):
    query="What was read?"
    options=["two", "three", "four", "unknown"]
    payload={"context":context, "prompt":render(query,options,context)}
    row={"case_id":"m","family":"room","split":"holdout","day_id":"d","scenario":"notes",
         "query":query,"options":options,"gold_index":1,"answerable":True,
         "perceived_answer":"three","world_answer":"three","arms":{a:dict(payload) for a in ARMS}}
    return {"m":row}


class DeltaTests(unittest.TestCase):
    def test_identical_bytes_reuse_every_arm(self):
        changed,same=compare(fixture(),fixture())
        self.assertEqual(changed,[])
        self.assertEqual(same,dict.fromkeys(ARMS,1))

    def test_only_the_changed_complete_prompt_is_selected(self):
        old,target=fixture(),fixture()
        target["m"]["arms"]["buffer"]=fixture("Different evidence.")["m"]["arms"]["buffer"]
        changed,same=compare(old,target)
        self.assertEqual([(r["case_id"],r["arm"]) for r in changed],[("m","buffer")])
        self.assertEqual(same,{"recent":1,"lexical":1,"buffer":0,"full":1})

    def test_same_wording_cannot_change_gold_or_perception(self):
        for field,value in (("gold_index",0),("perceived_answer","two")):
            new=fixture()
            new["m"][field]=value
            with self.assertRaisesRegex(ValueError,"identity"):
                compare(fixture(),new)

    def test_source_prompt_and_unchanged_arms_are_checked(self):
        changed=fixture()
        changed["m"]["arms"]["recent"]=fixture("Another text.")["m"]["arms"]["recent"]
        with self.assertRaisesRegex(ValueError,"out-of-scope"):
            compare(fixture(),changed)
        tampered=deepcopy(changed)
        tampered["m"]["arms"]["recent"]["prompt"]+=" A"
        with self.assertRaisesRegex(ValueError,"prompt differs"):
            compare(fixture(),tampered)
