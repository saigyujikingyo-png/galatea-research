"""Pure experiment protocol helpers; no models, devices, or network."""
import math
import unicodedata

def render_text(model,case):
    if model not in ('qwen','fish','step'): raise ValueError('unknown model')
    if case['mode'] not in ('speech','sing'): raise ValueError('unknown mode')
    prefix = {'qwen':'','fish':'[singing] ','step':'(哼唱)'}[model] if case['mode']=='sing' else ''
    return prefix+case['text']

def unique_jobs(plan,model):
    """Qwen unsupported singing aliases identical speech, never fabricates a call."""
    jobs=[];seen={}
    for seed in plan['seeds']:
        for case in plan['cases']:
            text=render_text(model,case); key=(seed,text)
            name=f"{model}-{case['id']}-{seed}"
            if key in seen:
                jobs.append(dict(id=name,alias_of=seen[key],case=case,seed=seed,text=text))
            else:
                seen[key]=name;jobs.append(dict(id=name,case=case,seed=seed,text=text))
    return jobs

def trim_terminal(ids,eos):
    """Remove only an observed EOS; caps must retain the final audio token."""
    eos=set(eos if isinstance(eos,(tuple,list,set)) else [eos])
    done=bool(ids) and ids[-1] in eos
    return (ids[:-1] if done else ids[:]), ('eos' if done else 'cap_or_non_eos')

def normalized_text(s):
    return ''.join(c.lower() for c in unicodedata.normalize('NFKC',s) if unicodedata.category(c)[0] in 'LN')

def character_error(reference,hypothesis):
    a,b=normalized_text(reference),normalized_text(hypothesis)
    if not a: raise ValueError('empty reference')
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1):q.append(min(q[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=q
    return {'edits':d[-1],'reference_characters':len(a),'cer':d[-1]/len(a)}

def timing_summary(elapsed,samples,sample_rate):
    if not math.isfinite(elapsed) or elapsed<0 or samples<=0 or sample_rate<=0:raise ValueError('invalid timing')
    seconds=samples/sample_rate
    return {'audio_seconds':seconds,'batch_ready_seconds':elapsed,'rtf':elapsed/seconds,'streaming_first_pcm_seconds':None}


def validate_evaluation_binding(plan_path,reference_path,receipt):
    import hashlib,json
    plan_bytes=plan_path.read_bytes();plan=json.loads(plan_bytes)
    plan_sha=hashlib.sha256(plan_bytes).hexdigest()
    ref_sha=hashlib.sha256(reference_path.read_bytes()).hexdigest()
    if receipt.get('plan_sha256')!=plan_sha:raise ValueError('generation plan mismatch')
    if receipt.get('reference_sha256')!=ref_sha or plan.get('reference_sha256')!=ref_sha:raise ValueError('reference mismatch')
    if receipt.get('model') not in plan['models']:raise ValueError('unknown receipt model')
    return {'plan_sha256':plan_sha,'reference_sha256':ref_sha}
