"""Fit a small acoustic control direction on synthetic speech. Apply it directly
to the deployed causal codec decoder before waveform synthesis. Gold literals
and generated acoustic codes stay independent of the prosody experiment.
"""
import argparse, hashlib, io, json, sys, subprocess, threading, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from PIL import Image
import sherpa_onnx


def synth_voice(root):
    root.mkdir(); sub=root/"lab";sub.mkdir()
    text="Sometimes I take a little longer to finish my thought. It is a sunny day."
    pcm=subprocess.check_output(["espeak-ng","--stdout","-v","en-us","-p","52","-s","150",text])
    path=sub/"ref.wav";path.write_bytes(pcm)
    h=hashlib.sha256(pcm).hexdigest()
    (sub/"ref-en.json").write_text(json.dumps(dict(file="lab/ref.wav",sha256=h,text=text)))
    (root/"manifest.json").write_text(json.dumps({"voices":[{"id":"lab","reference_clip":{"file":"lab/ref.wav","sha256":h}}]}))
    cfg={k:{"reference":"lab/ref.wav","mode":"x-vector"} for k in ("zh","en","ja")}
    (root/"current.json").write_text(json.dumps({"current_voice":"lab","per_language":cfg}))


def descriptor(a):
    a=a.astype(np.float64)
    rms=np.sqrt(np.mean(a*a)+1e-12)
    w=np.hanning(len(a)); spec=abs(np.fft.rfft(a*w))**2
    high=spec[len(spec)//4:].sum()/(spec.sum()+1e-12)
    r=np.correlate((a*w)[::3],(a*w)[::3],"full")[len(a[::3])-1:]
    idx=24+int(np.argmax(r[24:115]))
    return [np.log(rms),np.log(8000/idx),np.log(high+1e-6)]


def main():
    ap=argparse.ArgumentParser();ap.add_argument("model");ap.add_argument("vision");ap.add_argument("asr");ap.add_argument("out",type=Path)
    args=ap.parse_args()
    from tts_stream import Speaker
    from vision_only import load_visual
    assets=Path("synthetic-voice");synth_voice(assets)
    s=Speaker(args.model,str(assets),packet=(2,4),log=lambda *a:None)
    rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(Path(args.asr)/"model.int8.onnx"),tokens=str(Path(args.asr)/"tokens.txt"),language="zh",use_itn=True,num_threads=2)
    layer=s.dec.dec.pre_conv
    captured=[];control=None;directions=None
    def hook(module,inputs,result):
        if control is None: captured.append(result[0].detach().float().cpu().numpy())
        if control is None or directions is None:return result
        delta=directions @ result.new_tensor(control)
        return result+delta[None,:,None]
    handle=layer.register_forward_hook(hook)
    pairs=[];metrics=[]
    def say(text,collect=False):
        start=time.perf_counter();blocks=[];first=[]
        def sink(a,k0,k1):
            if not first:first.append(1000*(time.perf_counter()-start))
            blocks.append(a.copy())
            if collect and captured:
                x=captured[-1][:,-(k1-k0):].T;captured.clear()
                for j,vec in enumerate(x):
                    segment=a[j*1920:(j+1)*1920]
                    if len(segment)==1920 and np.max(np.abs(segment))>.015:pairs.append((vec,descriptor(segment)))
        s.say(text,"zh",sink,cancelled=lambda:False,seed=199)
        if not blocks:raise RuntimeError("no acoustic packets")
        audio=np.concatenate(blocks)
        return audio,first[0]
    corpus=["海边吹过一阵风。","今天早上天气不错。","这个小盒子有不同的颜色。"]
    for text in corpus:say(text,True)
    if len(pairs)<12:raise RuntimeError("insufficient acoustic anchors")
    X,Y=(np.stack(z) for z in zip(*pairs)); scale=X.std(0)+1e-5
    corr=((X-X.mean(0))/scale).T@((Y-Y.mean(0))/(Y.std(0)+1e-5))/len(X)
    directions=torch.tensor(.22*scale[:,None]*np.clip(corr,-1,1),device="cuda",dtype=next(layer.parameters()).dtype)
    handle.remove();captured.clear()
    vision,prep=load_visual(Path(args.vision),"cuda")
    pix=prep(images=[Image.new("RGB",(224,224),(41,65,97))],return_tensors="pt")
    pv=pix.pixel_values.to("cuda",torch.float16);grid=pix.image_grid_thw.to("cuda")
    def vision_task(stop,elapsed):
        with torch.inference_mode():
            while not stop.is_set():
                t=time.perf_counter();vision(pv,grid_thw=grid);torch.cuda.synchronize()
                elapsed.append((time.perf_counter()-t)*1000)
                stop.wait(max(0.,.05-(time.perf_counter()-t)))
    target=[("name","我叫陆琪。","陆琪"),("number","编号一零七。","107"),("negation","不用开门。","不"),
            ("correction","是钥匙，不是杯子。","钥匙")]
    def clean(s):
        import re,unicodedata
        s=re.sub(r"<\|[^|]*\|>","",s)
        return "".join(x for x in unicodedata.normalize("NFKC",s) if x.isalnum()).replace("一零七","107").replace("幺零七","107")
    handle=layer.register_forward_hook(hook)
    perf=[]
    try:
        for concurrent in (False,True):
            stop=threading.Event(); vt=[]
            worker=threading.Thread(target=vision_task,args=(stop,vt)) if concurrent else None
            if worker:worker.start()
            try:
                for kind,text,anchor in target:
                    for arm,vec in (("baseline",(0,0,0)),("vector",(.7,-.45,.35))):
                        control=vec
                        audio,first=say(text)
                        sig=resample_poly(audio,2,3).astype("float32")
                        stream=rec.create_stream();stream.accept_waveform(16000,sig);rec.decode_stream(stream)
                        actual=clean(stream.result.text)
                        metrics.append(dict(kind=kind,co_run=concurrent,arm=arm,first_pcm_ms=first,seconds=len(audio)/24000,
                            transcript=actual,exact=(actual==clean(text)),anchor=(clean(anchor) in actual),
                            rms=float(np.sqrt(np.mean(audio**2))),pcm_sha=hashlib.sha256(audio.tobytes()).hexdigest()))
            finally:
                stop.set()
                if worker:worker.join()
            if vt:perf=np.percentile(vt,[50,95]).tolist()
    finally:handle.remove()
    report=dict(calibration_frames=len(pairs),rows=metrics,vision_p50_p95_ms=perf,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    args.out.write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
    print(json.dumps(dict(cases=len(metrics),literal_exact=sum(r["exact"] for r in metrics),
                          vision_p50_p95_ms=perf,peak_allocated_mib=report["peak_allocated_mib"])))
if __name__=="__main__":main()
