import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image
import detail
import benchmark


class CropTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        yy, xx = np.indices((384, 640))
        self.rgb = np.stack([xx % 256, yy % 256, (xx*17+yy*31) % 256], -1).astype(np.uint8)
        path = self.root/'source.png'
        Image.fromarray(self.rgb).save(path)
        self.row = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "crop": [93, 47, 401, 211]}

    def test_exact_high_resolution_pixels_and_parent_mapping(self):
        crop = detail.read_crop(self.root, self.row)
        np.testing.assert_array_equal(np.asarray(crop.image), self.rgb[47:258,93:494])
        self.assertEqual(crop.parent_size, (640, 384))
        self.assertEqual(crop.reference()["scope"], "local_crop")
        self.assertEqual(detail.map_box_to_parent([1, 2, 101, 102], crop), [94,49,194,149])

    def test_boundary_crop_keeps_last_row_and_column(self):
        row = {**self.row, "crop": [631, 377, 9, 7]}
        crop = detail.read_crop(self.root,row)
        np.testing.assert_array_equal(np.asarray(crop.image),self.rgb[377:,631:])
        self.assertEqual(detail.map_box_to_parent([0,0,9,7],crop),[631,377,640,384])

    def test_mutated_source_and_outside_crop_rejected(self):
        with self.assertRaises(ValueError):
            detail.read_crop(self.root,{**self.row,"sha256":"0"*64})
        with self.assertRaises(ValueError):
            detail.read_crop(self.root,{**self.row,"crop":[639,383,2,2]})
        crop=detail.read_crop(self.root,self.row)
        with self.assertRaises(ValueError):
            detail.map_box_to_parent([0,0,402,211],crop)

    def test_both_arms_receive_same_original_crop(self):
        a=detail.read_crop(self.root,self.row)
        b=detail.read_crop(self.root,self.row)
        self.assertEqual(a.reference(),b.reference())
        self.assertEqual(a.image.tobytes(),b.image.tobytes())


class ProcessorTests(unittest.TestCase):
    def backend(self,name):
        import torch
        b=detail.Backend.__new__(detail.Backend)
        b.name,b.device,b.dtype,b.torch=name,"cpu",torch.float32,torch
        b.model=SimpleNamespace(config=SimpleNamespace(image_token_id=17))
        return b

    def test_smol_actual_processor_no_split_and_integer_tokens(self):
        import torch
        from transformers import Idefics3ImageProcessor
        native=Idefics3ImageProcessor(size={"longest_edge":2048},max_image_size={"longest_edge":512},
                                     do_image_splitting=True)
        class Processor:
            def apply_chat_template(self,messages,**kw):
                self.messages=messages
                return "image query"
            def __call__(self,*,images,text,return_tensors,**kw):
                self.kw=kw
                result=native(images,return_tensors=return_tensors,**kw)
                result["input_ids"]=torch.full((1,64),17,dtype=torch.int64)
                result["attention_mask"]=torch.ones((1,64),dtype=torch.int64)
                return result
        b=self.backend("smol");b.processor=Processor()
        image=Image.new("RGB",(900,650),(13,80,140))
        crop=detail.Crop(image,"a"*64,image.size,(0,0,*image.size),"b"*64)
        batch,trace=b.prepare(crop,"describe")
        self.assertEqual(trace["pixel_shape"],(1,1,3,512,512))
        self.assertEqual(trace["image_tokens"],64)
        self.assertEqual(batch["input_ids"].dtype,torch.int64)
        self.assertFalse(b.processor.kw["do_image_splitting"])
        self.assertEqual(b.processor.kw["size"],{"longest_edge":512})

    def test_florence_actual_native_pixel_size_and_task(self):
        import torch
        from transformers import CLIPImageProcessor
        native=CLIPImageProcessor(size={"height":768,"width":768},do_center_crop=False,
            image_mean=[.485,.456,.406],image_std=[.229,.224,.225])
        class Processor:
            image_seq_length=577
            def __call__(self,*,images,text,return_tensors):
                self.task=text
                result=native(images,return_tensors=return_tensors)
                result["input_ids"]=torch.ones((1,5),dtype=torch.int64)
                result["attention_mask"]=torch.ones((1,5),dtype=torch.int64)
                return result
        b=self.backend("florence");b.processor=Processor()
        image=Image.new("RGB",(900,650),(13,80,140))
        batch,trace=b.prepare(detail.Crop(image,"a"*64,image.size,(0,0,*image.size),"b"*64),"ocr")
        self.assertEqual(b.processor.task,"<OCR>")
        self.assertEqual(trace["pixel_shape"],(1,3,768,768))
        self.assertEqual(trace["image_tokens"],577)
        self.assertNotIn("attention_mask",batch)
        self.assertEqual(batch["input_ids"].dtype,torch.int64)

    def test_loading_mismatch_is_reported_and_not_accepted(self):
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM
        tiny=torch.nn.Linear(2,2)
        events=[]
        bad={"missing_keys":["vision.weight"],"unexpected_keys":[],"mismatched_keys":[],"error_msgs":[]}
        with patch.object(AutoProcessor,"from_pretrained",return_value=object()), \
             patch.object(AutoModelForCausalLM,"from_pretrained",return_value=(tiny,bad)):
            with self.assertRaises(ValueError):
                detail.Backend("florence","synthetic-unused-path",device="cpu",report=events.append)
        self.assertEqual(events[0]["info"]["missing_keys"],["vision.weight"])
        self.assertEqual(events[0]["parameters_before_device_move"]["unique_parameter_numel"],6)

    def test_unexpected_tiling_cannot_pass_as_single_image(self):
        import torch
        b=self.backend("smol")
        class Processor:
            def apply_chat_template(self,*a,**kw):return "x"
            def __call__(self,**kw):
                return {"pixel_values":torch.zeros((1,2,3,512,512)),"input_ids":torch.full((1,128),17)}
        b.processor=Processor()
        image=Image.new("RGB",(20,20))
        with self.assertRaises(ValueError):
            b.prepare(detail.Crop(image,"a"*64,image.size,(0,0,20,20),"b"*64),"describe")

    def test_preprocessing_expiry_never_starts_generate(self):
        b=self.backend("smol")
        times=iter([0.,6.])
        b.clock=lambda:next(times)
        b.prepare=lambda *_:({}, {"test":"synthetic"})
        image=Image.new("RGB",(20,20))
        result=b.infer(detail.Crop(image,"a"*64,image.size,(0,0,20,20),"b"*64),"describe")
        self.assertEqual(result["status"],"timeout")
        self.assertEqual(result["generated_tokens"],0)
        self.assertEqual(result["elapsed_ms"],6000.)

    def test_generation_cap_does_not_force_eos_and_decode_counts_toward_deadline(self):
        import torch
        for decode_end, expected in [(1.0, "truncated"), (6.0, "timeout")]:
            b=self.backend("smol"); now=[0.]; b.clock=lambda:now[0]
            b.prepare=lambda *_:({"input_ids":torch.tensor([[3,4]])}, {"test":"synthetic"})
            def generate(**kwargs):
                self.assertIn("forced_eos_token_id",kwargs)
                self.assertIsNone(kwargs["forced_eos_token_id"])
                return torch.tensor([[3,4,7,8]])
            def decode(*args,**kwargs):
                now[0]=decode_end
                return ["partial text"]
            b.model=SimpleNamespace(generate=generate,generation_config=SimpleNamespace(eos_token_id=2))
            b.processor=SimpleNamespace(batch_decode=decode)
            image=Image.new("RGB",(20,20))
            r=b.infer(detail.Crop(image,"a"*64,image.size,(0,0,20,20),"b"*64),"describe")
            self.assertEqual(r["status"],expected)
            self.assertEqual(r["elapsed_ms"],decode_end*1000)
            self.assertFalse(r["eos"])

    def test_legacy_cache_adaptation_is_instance_local_and_keeps_weights(self):
        import torch
        class Language(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.tensor([2.0]))
            def _supports_default_dynamic_cache(self):return True
        a,b=Language(),Language();owner=SimpleNamespace(language_model=a)
        original=a.weight
        result=detail.configure_florence_legacy_cache(owner)
        self.assertFalse(a._supports_default_dynamic_cache())
        self.assertTrue(b._supports_default_dynamic_cache())
        self.assertIs(a.weight,original)
        self.assertEqual(result["florence_cache"],"legacy_tuple")


class MeasurementTests(unittest.TestCase):
    def test_actual_parameter_aliases_and_dtype_are_preserved(self):
        import torch
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a=torch.nn.Parameter(torch.ones(3,dtype=torch.float32))
                self.b=self.a
                self.c=torch.nn.Parameter(torch.ones(2,dtype=torch.float64))
        report=detail.parameter_report(Tiny())
        self.assertEqual(report["unique_parameter_numel"],5)
        self.assertEqual(report["tied_parameter_names"],[["a","b"]])
        self.assertEqual(report["dtype_numel"],{"torch.float32":3,"torch.float64":2})
        self.assertEqual(report["device_numel"],{"cpu":5})

    def test_eos_not_just_nonempty_text(self):
        self.assertTrue(detail.eos_reached([4,2],2))
        self.assertTrue(detail.eos_reached([4,9],[2,9]))
        self.assertFalse(detail.eos_reached([4,8],2))
        self.assertFalse(detail.eos_reached([],2))

    def test_late_or_partial_answer_not_scored_as_success(self):
        for state in ["truncated","timeout","cancelled"]:
            self.assertFalse(benchmark.score({"status":state,"text":"CUP"},{"aliases":["cup"]})["eligible"])
        self.assertTrue(benchmark.score({"status":"complete","text":"A blue cup."},{"aliases":["cup"]})["target_mentioned"])
        self.assertFalse(benchmark.score({"status":"complete","text":"cupboard"},{"aliases":["cup"]})["target_mentioned"])

    def test_ocr_empty_and_character_errors_remain_distinct(self):
        a=benchmark.score({"status":"complete","text":"NONE"},{"text":""})
        b=benchmark.score({"status":"complete","text":"AB 13"},{"text":"AB 12"})
        self.assertTrue(a["ocr_exact"])
        self.assertEqual(a["ocr_characters"],0)
        self.assertEqual(b["ocr_edits"],1)
        self.assertFalse(b["ocr_exact"])

    def test_slow_worker_drops_slots_without_catchup_or_false_two_hz(self):
        now=[0.]
        rows=[{"id":"case","task":"describe"}]
        class Slow:
            def infer(self,*args,**kwargs):
                now[0]+=1.
                return {"status":"complete"}
        output=[]
        with patch.object(benchmark,"read_crop",return_value=None):
            result=benchmark.run_load(Slow(),rows,None,output.append,start=0.,
                clock=lambda:now[0],sleep=lambda n:now.__setitem__(0,now[0]+n))
        self.assertEqual(result["attempted"],60)
        self.assertEqual(result["missed"],60)
        self.assertEqual([r["slot"] for r in output],list(range(0,120,2)))
        self.assertEqual([r["due_s"] for r in output],[float(i) for i in range(60)])

    def test_already_ended_load_does_not_infer(self):
        output=[]
        with patch.object(benchmark,"read_crop",return_value=None):
            result=benchmark.run_load(None,[{"id":"case","task":"ocr"}],None,output.append,
                                      start=0.,clock=lambda:61.,sleep=lambda _:None)
        self.assertEqual(result["attempted"],0)
        self.assertEqual(result["missed"],120)
        self.assertEqual(output,[])


if __name__=="__main__":
    unittest.main()
