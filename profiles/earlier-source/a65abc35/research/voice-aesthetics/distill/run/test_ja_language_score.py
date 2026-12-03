"""Synthetic four-arm renders and local ASR output. No model or hardware required."""
import hashlib
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ja_language_score as score
import lang_gate


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def jsonl(path, rows):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


def digest(body):
    return hashlib.sha256(body).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.panel = self.root / "panel.json"
        self.assets = self.root / "assets.json"
        self.asr = self.root / "asr"
        self.model = self.root / "whisper"
        self.model.mkdir()
        model_files = {}
        for name in ("config.json", "generation_config.json", "preprocessor_config.json",
                     "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            body = b"synthetic weights" if name.endswith(".safetensors") else b"{}"
            (self.model / name).write_bytes(body)
            model_files[name] = digest(body)
        self.terms = Path(lang_gate.textnorm.__file__).with_name("ja_terms.json")
        write(self.assets, {"master_sha256":"d"*64, "whisper": {"files": model_files}, "terms_sha256": digest(self.terms.read_bytes())})
        self.items = [{"id": "p0", "text": "ねこ", "seed": 17},
                      {"id": "p1", "text": "さかな", "seed": 29},
                      {"id": "p2", "text": "…", "seed": 41}]
        self.make_renders()

    def make_renders(self):
        write(self.panel, {"schema":"galatea.ja-language-panel.v1","items":self.items})
        for arm in score.ARMS:
            folder = self.root / arm
            (folder/"wav").mkdir(parents=True, exist_ok=True)
            rows, jobs = [], []
            model, condition = arm.split("-")
            language = "Auto" if condition=="auto" else "Japanese"
            speaker = (dict(mode="x_vector_only",dimension=2048,master_sha256="d"*64,xvector_sha256="a"*64)
                       if model=="base" else dict(mode="custom_voice",name="galatea_vd_d1",row=3000,
                                                  row_sha256="b"*64,style=[0]*4,effective_origin_sha256="c"*64))
            fixed=dict(read(lang_gate.VA/"candidates.json")["sampling"]["qwen_default"]); fixed.pop("source")
            sub=dict(do_sample=fixed["subtalker_dosample"],temperature=fixed["subtalker_temperature"],
                     top_k=fixed["subtalker_top_k"],top_p=fixed["subtalker_top_p"],max_new_tokens=15)
            talk=dict(fixed,max_new_tokens=64,min_new_tokens=2,eos_token_id=17)
            controls=dict(non_streaming_mode=True,model=model,language=language,sampling=fixed,
                          audio_format="WAV mono PCM_16 24000Hz", sources={"synthetic":"fixture"},
                          frontend_lf=lang_gate.textnorm.module_sha256(),candidates_sha256=score.file_sha(lang_gate.VA/"candidates.json"),
                          runtime=dict(device="cpu",cuda=None,attention="synthetic",dtype="float32",qwen_version=None,
                                       qwen_python_sources_sha256="a"*64,sdk_sources={"a":"a"*64},versions={},
                                       sdk_non_streaming_defaults={},codec_decoder={"dtype":"fixture","attention":"fixture"},codec_prefills={"Auto":[1,2,4],"Japanese":[3,2,5,4]},speaker=speaker,generate_defaults={}))
            for i, item in enumerate(self.items):
                path = folder / "wav" / (item["id"]+".wav")
                with wave.open(str(path), "wb") as w:
                    w.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                    w.writeframes((i + score.ARMS.index(arm)).to_bytes(2, "little") * 240)
                norm = lang_gate.textnorm.normalize(item["text"], "ja")
                rows.append({"id":item["id"],"seed":item["seed"],"language":"Auto" if arm.endswith("auto") else "Japanese",
                             "text_sha256":digest(item["text"].encode()),"normalized_text_sha256":digest(norm.encode()),
                             "file":"wav/"+path.name,"wav_sha256":digest(path.read_bytes()),"cap":64, "cap_hit":i==1,
                             "codec_frames":63 if i==1 else 12,"samples":240,"sample_rate":24000,"seconds":.01,
                             "subtalker_calls":63 if i==1 else 12, "talker_steps":64 if i==1 else 13, "natural_eos":i!=1,
                             "final_codec_id":17 if i!=1 else 18, "codec_groups":16, "effective_speaker_sha256":"a"*64 if model=="base" else "c"*64,
                             "talker":talk,"subtalker":sub,"talker_hf":dict(talk,num_beams=1,num_return_sequences=1),
                             "subtalker_hf":dict(sub,num_beams=1,num_return_sequences=1), "input_ids_sha256":digest(norm.encode()),
                             "codec_language_prefill":[1,2,4] if language=="Auto" else [3,2,5,4]})
                jobs.append({"job_id":item["id"],"path":"/previous-host/outputs/"+arm+"/wav/"+path.name,
                             "text":norm,"lang":"ja","seconds":.01})
            write(folder/"render.json", {"schema":"galatea.ja-language-render.v1","arm":arm, "complete":True, **controls,
                                        "panel_sha256":digest(self.panel.read_bytes()),"assets_sha256":digest(self.assets.read_bytes()),
                                        "rows":rows})
            jsonl(folder/"items-ja.jsonl", jobs)

    def transcribe(self, effect=None):
        def fake(args):
            rows = [json.loads(x) for x in Path(args.items).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 4 * len(self.items))
            self.assertEqual(len({row["job_id"] for row in rows}), len(rows))
            self.assertEqual(Path(args.asr_model), self.model)
            self.assertEqual(args.device, "cpu")
            self.assertFalse(args.force_scores)
            out = []
            for row in rows:
                path = Path(row["path"])
                arm = path.parents[1].name
                self.assertTrue(path.is_file())
                transcript = row["text"]
                if (arm, path.stem) == ("base-auto","p1"):
                    transcript = ""
                if (arm, path.stem) == ("epoch8-japanese","p0"):
                    transcript = "あめあめあめ"
                out.append({"job_id":row["job_id"],"language":"ja","engine":"whisper","seconds":.01,
                            "transcript":transcript,"lid":[["ja",.95]]})
            if effect:
                effect(out)
            jsonl(Path(args.out), out)
        with patch.object(lang_gate.qc_ja, "cmd_asr", side_effect=fake) as called:
            score.transcribe(self.panel,self.assets,self.root,self.model,self.asr,"cpu")
            self.assertEqual(called.call_count, 1)

    def scored(self):
        return score.score(self.panel,self.assets,self.root,self.asr,self.terms)

    def test_public_commands_real_files_one_asr_batch_and_independent_counts(self):
        self.transcribe()
        out=self.root/"scores.json"
        with patch.object(score,"reading_identity",return_value={"synthetic":"test"}), \
             patch.object(lang_gate.ja_reading,"pron",side_effect=lambda x:x):
            rc=score.main(["score","--panel",str(self.panel),"--assets",str(self.assets),"--renders",str(self.root),
                           "--asr-dir",str(self.asr),"--terms",str(self.terms),"--out",str(out)])
        self.assertEqual(rc,0)
        r=read(out)
        self.assertEqual((r["items"],r["scorable_items"],r["source_units"]), (3,2,5))
        self.assertEqual(r["arms"]["base-auto"]["raw_edits"],3)
        self.assertEqual(r["arms"]["base-auto"]["empty_transcripts"],1)
        self.assertEqual(r["arms"]["epoch8-japanese"]["raw_edits"],6)
        self.assertEqual(r["arms"]["epoch8-japanese"]["capped_edits"],2)
        self.assertEqual(r["arms"]["base-auto"]["cap_hits"],1)
        c=r["contrasts"]
        self.assertAlmostEqual(c["base_japanese_minus_auto"]["capped"]["difference"],-.6)
        self.assertAlmostEqual(c["epoch8_japanese_minus_auto"]["capped"]["difference"],.4)
        self.assertAlmostEqual(c["epoch8_effect_minus_base_effect"]["capped"]["difference"],1.)
        self.assertAlmostEqual(c["epoch8_effect_minus_base_effect"]["raw"]["difference"],1.8)
        self.assertEqual(c["epoch8_effect_minus_base_effect"]["capped"]["ci90"],[1.,1.])
        self.assertEqual(len(r["rows"]),12)
        zero=[row for row in r["rows"] if row["id"]=="p2"]
        self.assertEqual(len(zero),4)
        self.assertTrue(all(x["source_units"]==0 and not x["scorable"] for x in zero))

    def test_all_zero_source_keeps_rows_without_rate(self):
        self.items=[self.items[2]]
        self.make_renders()
        self.transcribe()
        with patch.object(score,"reading_identity",return_value={"synthetic":"test"}), \
             patch.object(lang_gate.ja_reading,"pron",side_effect=lambda x:x):
            r=self.scored()
        self.assertEqual((r["items"],r["scorable_items"],r["source_units"]), (1,0,0))
        self.assertIsNone(r["arms"]["base-auto"]["raw_rate"])
        self.assertIsNone(r["contrasts"]["base_japanese_minus_auto"]["capped"]["ci90"])
        self.assertEqual(len(r["rows"]),4)

    def test_render_manifest_wrong_arm_seed_digest_cap_or_missing_member(self):
        file=self.root/"epoch8-japanese"/"render.json"
        orig=file.read_bytes()
        def wrong(name,value): return lambda r:r["rows"][0].__setitem__(name,value)
        cases=[lambda r:r.update(arm="base-japanese"),lambda r:r.update(complete=False),
               lambda r:r["rows"].pop(),lambda r:r["rows"].append(r["rows"][0]),
               wrong("language","Auto"),wrong("seed",42),wrong("normalized_text_sha256","0"*64),
               wrong("text_sha256","0"*64),wrong("wav_sha256","0"*64),
               wrong("file","../base-japanese/wav/p0.wav"),wrong("cap_hit",1)]
        for mutate in cases:
            with self.subTest(case=str(mutate)):
                d=json.loads(orig)
                mutate(d)
                write(file,d)
                with self.assertRaises(ValueError):
                    score.read_inputs(self.panel,self.assets,self.root)
        file.write_bytes(orig)

    def test_items_cannot_borrow_other_arm_or_text(self):
        path=self.root/"base-auto"/"items-ja.jsonl"
        rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        initial=rows[0].copy()
        for change in ({"path":"/old/base-japanese/wav/p0.wav"},{"text":"さかな"},{"lang":"zh"}):
            rows[0]={**initial,**change}; jsonl(path,rows)
            with self.assertRaises(ValueError): score.read_inputs(self.panel,self.assets,self.root)

    def test_asr_wrong_missing_extra_or_duplicate_rejected_before_receipt(self):
        for action in ("wrong","missing","duplicate","language","recognizer","seconds"):
            self.asr=self.root/("asr-"+action)
            def alter(rows):
                if action=="wrong": rows[0]["job_id"]="foreign"
                if action=="missing": rows.pop()
                if action=="duplicate": rows.append(rows[0])
                if action=="language": rows[0]["language"]="auto"
                if action=="recognizer": rows[0]["engine"]="unregistered"
                if action=="seconds": rows[0]["seconds"]=1.0
            with self.subTest(action=action),self.assertRaises(ValueError): self.transcribe(alter)
            self.assertFalse((self.asr/"receipt.json").exists())

    def test_replacement_after_recognition_and_model_substitution(self):
        self.transcribe()
        wav=self.root/"base-auto"/"wav"/"p0.wav"
        body=wav.read_bytes()
        wav.write_bytes(body[:-2]+b"\x07\x00")
        with self.assertRaises(ValueError): self.scored()
        wav.write_bytes(body)
        raw=self.asr/"asr.jsonl"
        raw.write_bytes(raw.read_bytes()+b"\n")
        with self.assertRaises(ValueError): self.scored()
        self.asr=self.root/"unbound"
        (self.model/"model.safetensors").write_bytes(b"other")
        with self.assertRaises(ValueError): self.transcribe()
        self.assertFalse(self.asr.exists())

    def test_resume_only_missing_after_crash_and_idempotent_finalization(self):
        total=4*len(self.items)
        def interrupt(args):
            rows=lang_gate.read_jsonl(args.items)
            with Path(args.out).open("wb") as f:
                r=rows[0]
                f.write(score.json_bytes({"job_id":r["job_id"],"engine":"whisper","language":"ja","seconds":.01,"transcript":""}))
                f.write(b'{"job_id":"')
            raise RuntimeError("synthetic loss after one flushed row")
        with patch.object(lang_gate.qc_ja,"cmd_asr",side_effect=interrupt),self.assertRaises(RuntimeError):
            score.transcribe(self.panel,self.assets,self.root,self.model,self.asr,"cpu")
        self.assertFalse((self.asr/"receipt.json").exists())
        def finish(args):
            rows=lang_gate.read_jsonl(args.items)
            self.assertEqual(len(rows),total-1)
            jsonl(Path(args.out),[{"job_id":r["job_id"],"engine":"whisper","language":"ja","seconds":.01,
                                   "transcript":r["text"]} for r in rows])
        with patch.object(lang_gate.qc_ja,"cmd_asr",side_effect=finish):
            receipt=score.transcribe(self.panel,self.assets,self.root,self.model,self.asr,"cpu")
        self.assertTrue(receipt["complete"])
        self.assertEqual([(t["planned"],t["complete_rows"],t["incomplete_tail"]) for t in receipt["attempts"]],
                         [(total,1,True),(total-1,total-1,False)])
        with patch.object(lang_gate.qc_ja,"cmd_asr",side_effect=AssertionError("replayed ASR")), \
             patch.object(score,"verify_whisper",side_effect=AssertionError("read completed model")):
            self.assertEqual(receipt,score.transcribe(self.panel,self.assets,self.root,self.model,self.asr,"cpu"))
            # Simulate the publication window after all original rows are safe.
            (self.asr/"receipt.json").unlink()
            self.assertEqual(receipt,score.transcribe(self.panel,self.assets,self.root,self.model,self.asr,"cpu"))

    def test_effective_settings_and_speaker_mismatches(self):
        file=self.root/"epoch8-japanese"/"render.json"
        original=read(file)
        cases=(lambda d:d.update(non_streaming_mode=False),lambda d:d["runtime"].update(device="other"),
               lambda d:d["runtime"]["speaker"].update(mode="x_vector_only"),
               lambda d:d["rows"][0].update(talker_steps=64),lambda d:d["rows"][0].update(input_ids_sha256="0"*64),
               lambda d:d["rows"][0]["talker_hf"].update(top_p=.25),lambda d:d["rows"][0].update(codec_language_prefill=[1,2,4]))
        for fn in cases:
            obj=json.loads(json.dumps(original));fn(obj);write(file,obj)
            with self.assertRaises(ValueError): score.read_inputs(self.panel,self.assets,self.root)

    def test_external_or_additional_dictionary_is_not_the_frozen_tagger(self):
        root=self.root/"package"; root.mkdir()
        correct={"filename":str(root/"sys.dic"),"charset":"utf8","size":3,"version":102}
        external=dict(correct,filename=str(self.root/"other"/"sys.dic"))
        self.assertEqual(score.loaded_dictionary(root,root,[correct])["size"],3)
        for declared,rows in ((root,[external]),(root,[correct,external]),(self.root,[correct])):
            with self.assertRaises(ValueError):
                score.loaded_dictionary(root,declared,rows)
        class Wrong:
            version="0.0"
        with patch.object(score.importlib.metadata,"distribution",return_value=Wrong()),self.assertRaises(ValueError):
            score.reading_identity()

    def test_terms_binding_and_concurrent_writer(self):
        with score.writer(self.asr),self.assertRaises(OSError):
            score.transcribe(self.panel,self.assets,self.root,self.model,self.asr,"cpu")
        self.transcribe()
        bad=self.root/"wrong-terms.json";write(bad,{})
        with self.assertRaises(ValueError):
            score.score(self.panel,self.assets,self.root,self.asr,bad)

    def test_empty_or_duplicate_panel_is_rejected(self):
        panel=read(self.panel)
        for items in ([], [panel["items"][0],panel["items"][0]]):
            write(self.panel,{**panel,"items":items})
            with self.assertRaises(ValueError): score.read_inputs(self.panel,self.assets,self.root)


if __name__ == "__main__":
    unittest.main()
