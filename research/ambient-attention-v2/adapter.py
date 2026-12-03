"""Small Python A12 boundary; hidden state and source masks remain edge-local."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from data import CLASSES,SR,STEP_SAMPLES
from model import AmbientNet,AttentionRuntime


def binding():
    preprocess=hashlib.sha256(Path(__file__).with_name('data.py').read_bytes()).hexdigest()
    value={'classes':list(CLASSES),'sampleRate':SR,'windowSamples':STEP_SAMPLES,'preprocessSha256':preprocess}
    value['classBindingSha256']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return value


class AmbientFeatureAdapter:
    def __init__(self,checkpoint,producer_epoch,clock_domain='edge-audio-samples',device='cpu'):
        if not isinstance(producer_epoch,str) or not producer_epoch:raise ValueError('EPOCH')
        path=Path(checkpoint);package=torch.load(path,map_location='cpu',weights_only=True)
        expected=binding()
        if package.get('format')!='ambient-attention-research-v2' or package.get('binding')!=expected:raise ValueError('MODEL_BINDING')
        self.model=AmbientNet(package['arm']);self.model.load_state_dict(package['state']);self.model.to(device).eval()
        self.runtime=AttentionRuntime(self.model);self.epoch=producer_epoch;self.clock=clock_domain;self.next_sample=None
        self.binding={**expected,'modelSha256':hashlib.sha256(path.read_bytes()).hexdigest()}

    def push(self,pcm,*,sample_start,query=None,valid=True):
        if type(sample_start) is not int or sample_start<0:raise ValueError('SAMPLE_START')
        if self.next_sample is not None and sample_start!=self.next_sample:raise ValueError('SAMPLE_SEQUENCE')
        x=np.asarray(pcm,dtype=np.float32)
        if x.shape!=(STEP_SAMPLES,) or not np.isfinite(x).all():raise ValueError('PCM_WINDOW')
        result=self.runtime.push(x,query=query,valid=valid)
        self.next_sample=sample_start+STEP_SAMPLES
        return {'seq':result['seq'],'producerEpoch':self.epoch,'sampleStart':sample_start,'sampleEnd':self.next_sample,
            'clock':{'domain':self.clock,'sampleRate':SR},'valid':bool(valid),
            'binding':{**{k:self.binding[k] for k in ('modelSha256','preprocessSha256','classBindingSha256')},'classes':list(self.binding['classes'])},
            'values':result['backgroundPresence']+result['activeAttention']+result['passiveAttention']}
