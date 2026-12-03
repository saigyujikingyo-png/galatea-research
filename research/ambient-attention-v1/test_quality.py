"""Synthetic aggregation fixtures only; never import torch, load a model, train or score it."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from quality import summarize,sha


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


class HeldoutBinding(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="ambient-quality-")
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.scores=self.root/"scores"
        self.data_sha=hashlib.sha256(b"synthetic heldout fixture").hexdigest()
        self.dev_sha=hashlib.sha256(b"different synthetic dev fixture").hexdigest()
        self.manifest_path=self.root/"data/test.json"
        self.manifest={"split":"test","count":144,"sha256":self.data_sha,
                       "episodes":[{"seed":38001+i} for i in range(144)]}
        write(self.manifest_path,self.manifest)
        models={}
        for seed in (17,29):
            for arm in ("full","rms_only","no_query","reset_state"):
                name=f"{arm}-{seed}";model=self.root/"runs"/name/"model.pt"
                model.parent.mkdir(parents=True)
                model.write_bytes(("synthetic bytes, not model weights: "+name).encode())
                digest=sha(model);models[name]=digest
                write(model.parent/"result.json",{"initialDev":{},"dev":{},
                      "peakAllocatedBytes":0,"wallSeconds":0})
                write(self.root/"runs"/("cold-"+name+".json"),{"status":"PASS"})
                self.set_score(name,{"status":"COMPLETE","modelSha256":digest,"dataSha256":self.data_sha,
                    "metrics":{"active":{"recall":.9,"f1":.9 if arm!="no_query" else .5,"falsePositiveRate":.01},
                               "passive":{"recall":.8,"f1":.8 if arm!="reset_state" else .5,"falsePositiveRate":.02}},
                    "absentQuery":{"falseFocusRate":.05},"consumer":{}})
        write(self.root/"frozen-models-before-test.json",{"models":models})

    def score_path(self,name):return self.scores/("score-"+name)/"result.json"
    def set_score(self,name,value):write(self.score_path(name),value)
    def change_score(self,name,**changes):
        value=json.loads(self.score_path(name).read_text());value.update(changes);self.set_score(name,value)
    def aggregate(self,**kwargs):return summarize(self.root,self.scores,**kwargs)

    def test_completed_original_holdout_is_accepted_with_provenance(self):
        result=self.aggregate()
        self.assertEqual(result["quality"],"PASS")
        self.assertEqual(len(result["models"]),8)
        self.assertEqual(result["heldout"],{"manifestSha256":sha(self.manifest_path),
            "split":"test","count":144,"dataSha256":self.data_sha})

    def test_same_weights_on_dev_cannot_enter_heldout_gate(self):
        self.change_score("full-17",dataSha256=self.dev_sha)
        with self.assertRaisesRegex(RuntimeError,"WRONG_TEST_DATA full-17"):self.aggregate()

    def test_every_score_must_be_complete(self):
        for status in ("RUNNING","FAILED",None):
            with self.subTest(status=status):
                self.change_score("reset_state-29",status=status)
                with self.assertRaisesRegex(RuntimeError,"SCORE_NOT_COMPLETE reset_state-29"):self.aggregate()
        value=json.loads(self.score_path("reset_state-29").read_text());del value["status"]
        self.set_score("reset_state-29",value)
        with self.assertRaisesRegex(RuntimeError,"SCORE_NOT_COMPLETE"):self.aggregate()

    def test_each_score_binds_its_data_hash(self):
        self.change_score("reset_state-29",dataSha256="0"*64)
        with self.assertRaisesRegex(RuntimeError,"WRONG_TEST_DATA reset_state-29"):self.aggregate()

    def test_dev_manifest_is_rejected_even_if_scores_match_it(self):
        self.manifest.update(split="dev",sha256=self.dev_sha)
        write(self.manifest_path,self.manifest)
        for name in json.loads((self.root/"frozen-models-before-test.json").read_text())["models"]:
            self.change_score(name,dataSha256=self.dev_sha)
        with self.assertRaisesRegex(RuntimeError,"TEST_MANIFEST_SPLIT"):self.aggregate()

    def test_manifest_count_must_match_frozen_study(self):
        for count in (96,143,145,144.0,"144"):
            with self.subTest(count=count):
                self.manifest["count"]=count;write(self.manifest_path,self.manifest)
                with self.assertRaisesRegex(RuntimeError,"TEST_MANIFEST_COUNT"):self.aggregate()

    def test_declared_count_must_match_actual_episode_entries(self):
        self.manifest["episodes"].pop();write(self.manifest_path,self.manifest)
        with self.assertRaisesRegex(RuntimeError,"TEST_MANIFEST_COUNT"):self.aggregate()

    def test_manifest_data_hash_is_required_and_well_formed(self):
        for value in (None,"", "z"*64):
            with self.subTest(value=value):
                self.manifest["sha256"]=value;write(self.manifest_path,self.manifest)
                with self.assertRaisesRegex(RuntimeError,"TEST_MANIFEST_DATA_HASH"):self.aggregate()

    def test_external_original_manifest_with_exact_byte_pin(self):
        external=self.root/"archived-original-test.json";write(external,self.manifest)
        result=self.aggregate(test_manifest=external,test_manifest_sha256=sha(external))
        self.assertEqual(result["quality"],"PASS")
        self.assertEqual(result["heldout"]["manifestSha256"],sha(external))

    def test_changed_external_manifest_fails_original_byte_pin(self):
        external=self.root/"archived-original-test.json";write(external,self.manifest)
        original=sha(external)
        self.manifest["sha256"]=self.dev_sha;write(external,self.manifest)
        with self.assertRaisesRegex(RuntimeError,"TEST_MANIFEST_HASH"):
            self.aggregate(test_manifest=external,test_manifest_sha256=original)

    def test_external_manifest_requires_explicit_byte_pin(self):
        with self.assertRaisesRegex(RuntimeError,"EXTERNAL_TEST_MANIFEST_REQUIRES_SHA256"):
            self.aggregate(test_manifest=self.manifest_path)

    def test_missing_default_manifest_cannot_report_a_quality_result(self):
        self.manifest_path.rename(self.manifest_path.with_name("archived.json"))
        with self.assertRaises(FileNotFoundError):self.aggregate()


if __name__=="__main__":unittest.main(verbosity=2)
