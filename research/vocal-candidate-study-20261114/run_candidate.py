"""Finite file-only candidate inference. All paths supplied by the owner runner.
No microphone, speaker, service or training operation is performed.
"""
import argparse,contextlib,gc,hashlib,json,os,random,resource,signal,sys,time,traceback
from pathlib import Path
from protocol import unique_jobs,trim_terminal,timing_summary

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def seed_all(seed,torch,np):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def load_adapter(args,plan,torch):
    cap=plan['max_new_tokens']
    if args.model=='qwen':
        from qwen_tts import Qwen3TTSModel
        model=Qwen3TTSModel.from_pretrained(str(args.weights),device_map='cuda:0',dtype=torch.bfloat16,attn_implementation='sdpa')
        prompt=model.create_voice_clone_prompt(ref_audio=str(args.reference),x_vector_only_mode=True)
        def emit(text):
            waves,sr=model.generate_voice_clone(text=text,language='Chinese',voice_clone_prompt=prompt,max_new_tokens=cap,do_sample=True)
            # Public SDK returns PCM without its stopping-token record.
            return waves[0],sr,{'termination':'SDK_NOT_EXPOSED','max_new_tokens':cap,'native_singing_control':False}
        return emit,{'kind':'Qwen official SDK batch/x-vector; current baseline checkpoint and zh reference mode','streaming':False}
    if args.model=='fish':
        sys.path.insert(0,str(args.source))
        from fish_speech.models.text2semantic.inference import init_model,load_codec_model,encode_audio,decode_to_audio,generate_long
        from loguru import logger
        load_status=[]
        sink=logger.add(lambda msg:load_status.append(str(msg)) if 'Model weights loaded - Status:' in str(msg) else None)
        # BF16 constructor avoids an unnecessary FP32 random-parameter RAM peak.
        old_dtype=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            model,decode=init_model(args.weights,'cuda',torch.bfloat16,compile=False)
        finally:torch.set_default_dtype(old_dtype);logger.remove(sink)
        if len(load_status)!=1 or 'All keys matched successfully' not in load_status[0]:
            raise RuntimeError('Fish checkpoint keys not all matched: '+str(load_status))
        if any(x.is_meta for x in model.parameters()):raise RuntimeError('unmaterialized Fish parameter')
        with torch.device('cuda'):model.setup_caches(max_batch_size=1,max_seq_len=model.config.max_seq_len,dtype=torch.bfloat16)
        codec=load_codec_model(args.weights/'codec.pth','cuda',torch.bfloat16)
        tokens=encode_audio(args.reference,codec,'cuda').cpu()
        def emit(text):
            chunks=[]
            for response in generate_long(model=model,device='cuda',decode_one_token=decode,text=text,num_samples=1,max_new_tokens=cap,temperature=0.7,top_p=0.7,top_k=30,compile=False,iterative_prompt=False,prompt_text=[args.reference_text],prompt_tokens=[tokens]):
                if response.action=='sample':chunks.append(response.codes)
                elif response.action!='next':raise RuntimeError('Fish unexpected response '+str(response.action))
            if not chunks:raise RuntimeError('no Fish audio codes')
            codes=torch.cat(chunks,dim=1)
            wave=decode_to_audio(codes.to('cuda'),codec).cpu().float().numpy()
            # This generator logs EOS/cap details but does not expose them in GenerateResponse.
            return wave,codec.sample_rate,{'termination':'GENERATOR_NOT_EXPOSED_SEE_LOG','code_frames':int(codes.shape[1]),'max_new_tokens':cap}
        return emit,{'kind':'Fish official S2-Pro eager BF16; BF16 allocation before exact pretrained assignment','streaming':False,'all_checkpoint_keys_matched':True,'context':model.config.max_seq_len}
    if args.model=='step':
        sys.path.insert(0,str(args.source));os.chdir(args.source)
        from tokenizer import StepAudioTokenizer
        from tts import StepAudioTTS,RepetitionAwareLogitsProcessor,LogitsProcessorList
        class CloneOnly(StepAudioTTS):
            def register_speakers(self):self.speakers_info={}
        encoder=StepAudioTokenizer(str(args.tokenizer_weights))
        model=CloneOnly(str(args.weights),encoder)
        code,token,length,feat,feat_len,embedding=model.preprocess_prompt_wav(str(args.reference))
        feat=feat.to(torch.bfloat16);embedding=embedding.to(torch.bfloat16)
        def emit(text):
            prefix=model.tokenize(text,args.reference_text,'',code)
            output=model.llm.generate(torch.tensor([prefix],device='cuda',dtype=torch.long),max_new_tokens=cap,temperature=0.7,do_sample=True,logits_processor=LogitsProcessorList([RepetitionAwareLogitsProcessor()]))
            ids,ending=trim_terminal(output[0,len(prefix):].tolist(),model.llm.generation_config.eos_token_id)
            if not ids or min(ids)<65536:raise RuntimeError('non-audio output in Step sequence')
            music=model.detect_instruction_name(text) in ('RAP','哼唱')
            decoder=model.music_cosy_model if music else model.common_cosy_model
            wave=decoder.token_to_wav_offline(torch.tensor([ids],device='cuda')-65536,feat,feat_len,token,length,embedding)
            return wave.float().cpu().squeeze().numpy(),22050,{'termination':ending,'code_frames':len(ids),'max_new_tokens':cap,'decoder':'music' if music else 'speech'}
        return emit,{'kind':'Step official clone-only models; bounded generation and EOS-aware final-token handling','streaming':False,'tokenizer_onnx_providers':encoder.ort_session.get_providers()}
    raise ValueError(args.model)

def main():
    ap=argparse.ArgumentParser()
    for name in ['model','source','weights','reference','reference-text','output']:ap.add_argument('--'+name,required=True)
    ap.add_argument('--tokenizer-weights',default='');ap.add_argument('--plan',type=Path,default=Path(__file__).with_name('plan.json'))
    args=ap.parse_args()
    for n in ['source','weights','reference','output','tokenizer_weights']:setattr(args,n,Path(getattr(args,n)))
    plan=json.loads(args.plan.read_text(encoding='utf8'));out=args.output;out.mkdir(exist_ok=False)
    receipt={'model':args.model,'plan_sha256':sha(args.plan),'reference_sha256':sha(args.reference),'started':time.time(),'jobs':[],'status':'RUNNING'}
    def save():
        temp=out/'receipt.tmp';temp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2));temp.replace(out/'receipt.json')
    save()
    try:
        if receipt['reference_sha256']!=plan['reference_sha256']:raise ValueError('reference mismatch')
        import numpy as np,soundfile as sf,torch
        torch.set_num_threads(4);torch.set_num_interop_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        start=time.perf_counter()
        with torch.inference_mode():emit,info=load_adapter(args,plan,torch)
        torch.cuda.synchronize();receipt.update(adapter=info,load_seconds=time.perf_counter()-start,load_gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),load_gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),pid=os.getpid())
        save()
        for job in unique_jobs(plan,args.model):
            row=dict(id=job['id'],seed=job['seed'],case=job['case']['id'],mode=job['case']['mode'],rendered_text=job['text'],status='RUNNING')
            receipt['jobs'].append(row);save()
            if 'alias_of' in job:
                row.update(status='ALIASED_IDENTICAL_CALL',alias_of=job['alias_of'],native_singing_control=False);save();continue
            def expired(signum,frame):raise TimeoutError('per-case 300 second limit')
            signal.signal(signal.SIGALRM,expired);signal.alarm(plan['per_case_wall_seconds'])
            seed_all(job['seed'],torch,np);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            with torch.inference_mode():wave,sr,detail=emit(job['text'])
            torch.cuda.synchronize();elapsed=time.perf_counter()-start;signal.alarm(0)
            wave=np.asarray(wave,dtype=np.float32).reshape(-1)
            if not len(wave) or not np.isfinite(wave).all():raise ValueError('empty or non-finite audio')
            file=out/(job['id']+'.wav');sf.write(file,wave,sr,subtype='FLOAT')
            row.update(status='GENERATED',file=file.name,sha256=sha(file),sample_rate=sr,samples=len(wave),peak=float(np.max(np.abs(wave))),rms=float(np.sqrt(np.mean(wave.astype(np.float64)**2))),clipped_fraction=float(np.mean(np.abs(wave)>=1)),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),process_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,**timing_summary(elapsed,len(wave),sr),**detail)
            save();print(json.dumps(row,ensure_ascii=False),flush=True)
        receipt['mixed_outputs']=[]
        for seed in plan['seeds']:
            parts=[];bindings=[];rate=None;offset=0
            for kind in ['mixed-speech','mixed-sing']:
                row=next(x for x in receipt['jobs'] if x['id']==f'{args.model}-{kind}-{seed}')
                if row['status']!='GENERATED':raise ValueError('missing mixed component')
                wav,sr=sf.read(out/row['file'],dtype='float32')
                if rate is not None:
                    if sr!=rate:raise ValueError('mixed component sample-rate mismatch')
                    gap=np.zeros(round(rate*plan['mixed_gap_seconds']),dtype=np.float32);parts.append(gap);offset+=len(gap)
                rate=sr;bindings.append({'component':row['id'],'sha256':row['sha256'],'start_sample':offset,'end_sample':offset+len(wav)});parts.append(wav);offset+=len(wav)
            file=out/f'{args.model}-mixed-{seed}.wav';sf.write(file,np.concatenate(parts),rate,subtype='FLOAT')
            receipt['mixed_outputs'].append({'seed':seed,'file':file.name,'sha256':sha(file),'sample_rate':rate,'samples':offset,'parts':bindings,'gap_seconds':plan['mixed_gap_seconds'],'kind':'explicit concatenation of independently generated segments; no transition smoothing or streaming claim'})
        receipt['status']='GENERATED_ALL_CASES_NOT_QUALITY_ACCEPTED'
    except BaseException as error:
        receipt.update(status='FAILED',error=repr(error),traceback=traceback.format_exc())
        if receipt['jobs'] and receipt['jobs'][-1]['status']=='RUNNING':receipt['jobs'][-1].update(status='FAILED',error=repr(error))
        print(traceback.format_exc(),flush=True)
    finally:
        signal.alarm(0);receipt['ended']=time.time();save()
    return 0 if receipt['status']=='GENERATED_ALL_CASES_NOT_QUALITY_ACCEPTED' else 1
if __name__=='__main__':sys.exit(main())
