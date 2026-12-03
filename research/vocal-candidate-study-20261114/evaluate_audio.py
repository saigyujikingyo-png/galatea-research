"""Offline descriptors, not a naturalness, identity or musical-quality oracle."""
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
from protocol import character_error,validate_evaluation_binding

def acoustic_descriptors(wave,sr):
    import librosa
    x=np.asarray(wave,dtype=np.float64).reshape(-1)
    if not len(x) or not np.isfinite(x).all():raise ValueError('invalid waveform')
    y=librosa.resample(x,orig_sr=sr,target_sr=22050) if sr!=22050 else x
    hop=256
    f0,voiced,prob=librosa.pyin(y,fmin=65,fmax=880,sr=22050,frame_length=2048,hop_length=hop,fill_na=np.nan)
    rms=librosa.feature.rms(y=y,frame_length=2048,hop_length=hop)[0]
    finite=f0[np.isfinite(f0)]
    notes=69+12*np.log2(f0/440)
    # A slow glide must not count as a held note merely because each step is small.
    best=0;window=[]
    for value in notes:
        if not np.isfinite(value):window=[];continue
        window.append(float(value))
        while max(window)-min(window)>0.5:window.pop(0)
        best=max(best,len(window))
    return {'duration_seconds':len(x)/sr,'rms_dbfs':20*math.log10(max(1e-12,float(np.sqrt(np.mean(x*x))))),'clipped_fraction':float(np.mean(abs(x)>=1)), 'quiet_frame_fraction_below_minus50_dbfs':float(np.mean(rms<10**(-50/20))), 'pyin_voiced_frame_fraction':float(np.mean(voiced)),'pyin_f0_median_hz':float(np.median(finite)) if len(finite) else None,'pyin_f0_p10_p90_hz':[float(q) for q in np.quantile(finite,[.1,.9])] if len(finite) else None,'pitch_range_within_half_semitone_longest_seconds':best*hop/22050,'limitations':'F0 has octave/unvoiced errors; stable pitch is not proof of singing or score accuracy.'}

def cpu_asr_file(asr, wavepath):
    """Single complete file through the pinned recognizer; no AutoModel.cuda()."""
    import torch
    # The bundled AutoModel.inference unconditionally calls cuda(), even when
    # configured for CPU. Its model.inference accepts the same single-file batch.
    # Allocate a fresh streaming cache for each independent generated sample.
    kwargs=dict(asr.kwargs,device='cpu',cache={},is_final=True)
    with torch.no_grad():
        prediction,_=asr.model.inference(data_in=[str(wavepath)],key=[wavepath.stem],**kwargs)
    return prediction

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--step-source',type=Path,required=True);ap.add_argument('--step-weights',type=Path,required=True);ap.add_argument('--tokenizer-weights',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--plan',type=Path,default=Path(__file__).with_name('plan.json'));a=ap.parse_args()
    def filehash(f):
        h=hashlib.sha256()
        with f.open('rb') as stream:
            for block in iter(lambda:stream.read(1048576),b''):h.update(block)
        return h.hexdigest()
    plan=json.loads(a.plan.read_text(encoding='utf8'))
    receipts=[]
    for f in sorted(a.batch.glob('*/audio/receipt.json')):
        receipt=json.loads(f.read_text());binding=validate_evaluation_binding(a.plan,a.reference,receipt);receipts.append((f,receipt))
    if not receipts:raise ValueError('no bound generation receipts')
    weights={'campplus':a.step_weights/'CosyVoice-300M-25Hz/campplus.onnx','paraformer':a.tokenizer_weights/'dengcunqin/speech_paraformer-large_asr_nat-zh-cantonese-en-16k-vocab8501-online/model.pt'}
    actual={k:filehash(f) for k,f in weights.items()}
    if actual!=plan['evaluation_weight_sha256']:raise ValueError('evaluation weights mismatch')
    evaluator_pins={'weights_sha256':actual,'source_sha256':{str(f.relative_to(a.step_source)):filehash(f) for f in sorted((a.step_source/'funasr_detach').rglob('*.py'))},'scripts_sha256':{n:filehash(Path(__file__).with_name(n)) for n in ['evaluate_audio.py','protocol.py']},**binding}
    import soundfile as sf,torch,torchaudio,onnxruntime
    evaluator_pins['runtime']={'torch':torch.__version__,'numpy':np.__version__,'onnxruntime':onnxruntime.__version__}
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    session=onnxruntime.InferenceSession(str(a.step_weights/'CosyVoice-300M-25Hz/campplus.onnx'),providers=['CPUExecutionProvider'])
    def embed(w,sr):
        x=torch.tensor(w,dtype=torch.float32).reshape(1,-1)
        if sr!=16000:x=torchaudio.functional.resample(x,sr,16000)
        f=torchaudio.compliance.kaldi.fbank(x,num_mel_bins=80,dither=0,sample_frequency=16000);f-=f.mean(dim=0,keepdim=True)
        e=session.run(None,{session.get_inputs()[0].name:f[None].numpy()})[0].reshape(-1)
        return e/max(1e-12,float(np.linalg.norm(e)))
    ref,sr=sf.read(a.reference,dtype='float32');ref=ref.mean(axis=1) if ref.ndim==2 else ref;ref_e=embed(ref,sr)
    sys.path.insert(0,str(a.step_source))
    from funasr_detach import AutoModel
    asr=AutoModel(model=str(a.tokenizer_weights/'dengcunqin/speech_paraformer-large_asr_nat-zh-cantonese-en-16k-vocab8501-online'),device='cpu',disable_update=True)
    asr.model.to('cpu').eval()
    results=[];a.output.mkdir(exist_ok=False)
    for f,receipt in receipts:
        item={'receipt':str(f.relative_to(a.batch)),'source_status':receipt['status'],'jobs':[]};results.append(item)
        for job in receipt['jobs']:
            if job.get('status')!='GENERATED':continue
            wavepath=f.parent/job['file'];w,sr=sf.read(wavepath,dtype='float32')
            if hashlib.sha256(wavepath.read_bytes()).hexdigest()!=job['sha256']:raise ValueError('wave source changed')
            metrics=acoustic_descriptors(w,sr);metrics['reference_speaker_cosine']=float(np.dot(ref_e,embed(w,sr)))
            prediction=cpu_asr_file(asr,wavepath)
            transcript=''.join(v.get('text','') for v in prediction)
            # Control annotations are not target lyrics.
            text=job['rendered_text'].removeprefix('[singing] ').removeprefix('(哼唱)')
            metrics['asr_text']=transcript;metrics['cer_diagnostic']=character_error(text,transcript)
            item['jobs'].append({'id':job['id'],'wave_sha256':job['sha256'],**metrics})
            (a.output/'descriptors.json').write_text(json.dumps({'binding':evaluator_pins,'results':results,'quality_acceptance':'NOT_ASSESSED','speaker_metric_limit':'speech-trained campplus; cosine is a descriptive comparison, not proof of same singing identity','asr_metric_limit':'speech ASR may misrecognize songs; CER is diagnostic only'},ensure_ascii=False,indent=2))
            print(job['id'],json.dumps(metrics,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
