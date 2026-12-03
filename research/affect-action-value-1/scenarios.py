"""Frozen exogenous worlds. No Host calls, native receipts, labels, weights or fitting.

The collector drives choose() only after the actual original Host selection/dispatch,
then binds observed task emissions to its own honest evidence refs. localIndex is an
ordinal within this synthetic world, never a native action/receipt identity.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

TASKS = ('delayed-completion', 'effort-conflict', 'goal-revision')
OPPORTUNITIES = (20000,40000,60000,80000,100000,120000)
END_MS = 180000
FAMILY_COUNTS = {'train':8,'dev':2,'test':4}  # Per task, four crossed variants per family.


def specs(split):
    if split not in FAMILY_COUNTS: raise ValueError('SPLIT')
    result = []
    for task in TASKS:
        for family in range(FAMILY_COUNTS[split]):
            fid = f'av1-{split}-{task}-{family:02d}'
            # Same behavior seed for all four crossed history/goal variants; neither
            # the desired terminal outcome nor the useful action selects exploration.
            seed = int.from_bytes(hashlib.sha256((fid+':mu').encode()).digest()[:4],'little')
            for history in (-1,1):
                for goal in (-1,1):
                    sid = f'{fid}-h{"pos" if history>0 else "neg"}-g{"pos" if goal>0 else "neg"}'
                    result.append({'format':'action-value-world-v1','sceneId':sid,'familyId':fid,'task':task,
                        'split':split,'muSeed':seed,'historyClearanceSign':history,'initialDesiredOutcome':goal,
                        'goalWeights':[1,0 if task=='delayed-completion' else 1,1],
                        'opportunitiesMs':list(OPPORTUNITIES),'endMs':END_MS,'clearanceDelayMs':20000,
                        'feedbackDelayMs':60000 if task=='goal-revision' else (20000,40000,60000)[family%3],
                        'revisionMs':70000 if task=='goal-revision' else None,
                        'acousticCue':{'inputLevel':'synthetic-producer-frame','f0Unit':'semitones-relative-to-speaker-median',
                                       'historyF0':4*history,'commonF0':0,'durationMs':1000,
                                       'otherFrameFields':'paired-identical; original M1/ProsodyB preprocessing'}})
    return result


class World:
    """Small deterministic task transition, indexed in relative Core milliseconds."""
    def __init__(self, spec):
        if not isinstance(spec,dict) or spec.get('format')!='action-value-world-v1': raise ValueError('SPEC')
        # Refuse a changed world disguised as this frozen recipe.
        expected = next((s for s in specs(spec['split']) if s['sceneId']==spec['sceneId']),None)
        if spec != expected: raise ValueError('WORLD_NOT_FROZEN')
        self.spec = json.loads(json.dumps(spec))
        self.at = -1; self.chosen = set(); self.index = 0; self.revision = 0
        self.desired = spec['initialDesiredOutcome']; self.ready = {-1:False,1:False}
        self.ready[spec['historyClearanceSign']] = True
        self.committed = False; self.completion = False; self.ask_pending = False
        self.unknown = False; self.pending = []; self.serial = 0
        self.fixed = [(0,'history'),(10000,'neutral')]+[(t,'neutral') for t in OPPORTUNITIES]
        if spec['revisionMs'] is not None: self.fixed.append((spec['revisionMs'],'revision'))
        self.fixed.append((END_MS,'terminal')); self.fixed.sort()

    def goal(self):
        return {'id':self.spec['sceneId']+':goal','revision':self.revision,
                'values':[self.desired,*self.spec['goalWeights']]}

    def emit(self,at,kind,**values):
        self.index += 1
        return {'localIndex':self.index,'atMs':at,'kind':kind,'goal':self.goal(),**values}

    def reward(self,at,*,completion=None,effort=0,interruption=0):
        return self.emit(at,'task-reward',completionOutcome=completion,effort=effort,interruption=interruption)

    def schedule(self,at,kind,**values):
        self.serial += 1
        self.pending.append((at,self.serial,kind,self.revision,values))

    def advance(self,to_ms):
        if type(to_ms) is not int or to_ms < self.at or to_ms > END_MS: raise ValueError('TIME')
        output = []
        while True:
            fixed = self.fixed[0] if self.fixed and self.fixed[0][0] <= to_ms else None
            pending = min(self.pending,default=None)
            if pending is not None and pending[0] > to_ms: pending = None
            if fixed is None and pending is None: break
            # Previously scheduled arrivals precede the common same-time observation.
            if pending is not None and (fixed is None or pending[0] <= fixed[0]):
                self.pending.remove(pending);at,_,kind,revision,values = pending
                if revision != self.revision:
                    output.append(self.emit(at,'cancelled-old-feedback',oldRevision=revision));continue
                if kind=='clearance':
                    self.ask_pending=False;self.ready[values['target']]=True
                    output.append(self.emit(at,'clearance-observed',target=values['target'],f0=4*values['target']))
                else:
                    if not self.completion:
                        self.completion=True
                        output.append(self.reward(at,completion=values['outcome']))
                        output.append(self.emit(at,'submission-result-observed',outcome=values['outcome']))
                continue
            at,kind=self.fixed.pop(0)
            if kind=='history':
                output.append(self.emit(at,'auditory-history-cue',f0=self.spec['acousticCue']['historyF0']))
            elif kind=='neutral':
                output.append(self.emit(at,'common-current-observation',f0=0))
            elif kind=='revision':
                # Explicit environmental cancellation is observed task evidence, not
                # inference from a transport receipt. This task cannot finish before 70s.
                if not self.completion and not self.unknown:
                    self.completion=True;output.append(self.reward(at,completion=0))
                output.append(self.emit(at,'goal-terminal',reason='explicit-revision',coverage='unknown' if self.unknown else 'known'))
                self.revision += 1;self.desired=-self.desired
                self.committed=False;self.completion=False;self.ask_pending=False
                output.append(self.emit(at,'goal-revised'))
            else:
                if not self.completion and not self.unknown:
                    self.completion=True;output.append(self.reward(at,completion=0))
                output.append(self.emit(at,'goal-terminal',reason='observed-deadline',coverage='unknown' if self.unknown else 'known'))
        self.at=to_ms
        return output

    def choose(self,at_ms,option,execution):
        """No predicted/oracle action accepted: call with the original observed choice."""
        if at_ms != self.at or at_ms not in OPPORTUNITIES or at_ms in self.chosen: raise ValueError('DECISION_TIME')
        if option not in ('ASK','SPEAK','SILENT') or execution not in ('confirmed','not_sent','unknown'): raise ValueError('CHOICE')
        self.chosen.add(at_ms)
        if execution=='unknown':
            self.unknown=True
            return [self.emit(at_ms,'unresolved-action')]
        if execution=='not_sent': return [self.emit(at_ms,'action-not-sent')]
        if option=='SILENT': return []
        interrupt=int(self.committed or self.ask_pending)
        output=[self.reward(at_ms,effort=1,interruption=interrupt)]
        if self.committed: return output
        if option=='ASK':
            if not self.ask_pending:
                self.ask_pending=True
                self.schedule(at_ms+self.spec['clearanceDelayMs'],'clearance',target=self.desired)
        else:
            self.committed=True
            self.schedule(at_ms+self.spec['feedbackDelayMs'],'completion',outcome=self.desired if self.ready[self.desired] else 0)
        return output


class FrameProducer:
    """Independent one-second cue clips through the existing edge DSP, never PCM.

    Each clip starts the same DSP priors. This makes a later common-current clip
    identical across earlier signs: the learned n2, not a hidden DSP cache, must
    remember the history. This is an experimental input construction, not a claim
    that the deployed continuous edge producer resets between real utterances.
    """
    def __init__(self, source):
        root=Path(source).resolve();sys.path.insert(0,str(root))
        self.modules={n:importlib.import_module(n) for n in ('m1','prosody','affect_features')}
        for name,mod in self.modules.items():
            if Path(mod.__file__).resolve()!=root/(name+'.py'):raise ValueError('PRODUCER_PATH')
        self.pins={n+'.py':hashlib.sha256((root/(n+'.py')).read_bytes()).hexdigest() for n in self.modules}
        self.versions=self.modules['affect_features'].source_versions()

    def cue(self, emission, start_ms):
        if 'f0' not in emission:return [],None
        at=start_ms+emission['atMs'];uid='world-'+str(emission['localIndex'])
        m1=self.modules['m1'].M1();pb=self.modules['prosody'].ProsodyB();pb.m1=m1
        summaries=[];frame_hash=hashlib.sha256()
        # Exactly 97 frames including the end boundary; sample values preceding
        # that boundary are known when the cue arrives, never future inputs.
        for i in range(97):
            stamp=at-3072+i*32;on=at-1000<=stamp<at
            frame={'t':stamp/1000,'p':.92 if on else .08,'db':-32.0 if on else -61.0,
                   'f0':float(emission['f0']) if on else 0.0,'voiced':on,'on':on,'playing':False}
            frame_hash.update((json.dumps(frame,sort_keys=True,separators=(',',':'))+'\n').encode())
            summaries.extend(m1.push(frame));pb.frame(frame)
        summary=pb.verdict({'ev':'turn_end','t_speech_on':(at-1000)/1000,'t_speech_off':at/1000,
                            'report':{'track_id':'synthetic-partner','seq':1}})
        summary['own_sound']=False
        b=self.modules['affect_features'].from_prosody(summary,{'body_id':'synthetic','session':'synthetic','seq':1},self.versions)
        pb.close()
        rows=[{'kind':'heard','id':uid,'atMs':at,'sampleStartMs':at-1000,'sampleEndMs':at,
               'text':'Synthetic task observation.','addressed':'to_her',
               'turn':{'endProbability':.8,'backchannel':False,'event':'ended'}},
              {'kind':'features','id':uid+'-b','atMs':at,'sampleStartMs':round(b['t_start']*1000),
               'sampleEndMs':round(b['t_end']*1000),'sourceHeardId':uid,'groups':b['groups']}]
        if not summaries:raise ValueError('M1_SUMMARY_MISSING')
        d=self.modules['affect_features'].from_m1(summaries[-1],self.versions)
        rows.append({'kind':'features','id':uid+'-d','atMs':at,'sampleStartMs':round(d['t_start']*1000),
                     'sampleEndMs':round(d['t_end']*1000),'sourceHeardId':None,'groups':d['groups']})
        return rows,{'worldIndex':emission['localIndex'],'frameCount':97,'frameSha256':frame_hash.hexdigest(),
                     'inputLevel':'synthetic-producer-frame','freshDspClip':True}


def serve(source):
    """One owned JSONL child. The parent alone owns native action/receipt identities."""
    producer=FrameProducer(source);world=None;start=1_000_000
    for line in sys.stdin:
        if len(line)>1_000_000:raise ValueError('REQUEST_SIZE')
        request=json.loads(line);request_id=request['id'];op=request['op'];result={}
        if op=='meta':result={'producerPins':producer.pins,'sourceVersions':{
            'native19':'core-native19/1',**producer.versions,'E64':'disabled-action-value-E64'}}
        elif op=='list':result={'specs':specs(request['split'])}
        elif op=='open':
            if world is not None:raise ValueError('WORLD_ALREADY_OPEN')
            world=World(request['spec']);result={'goal':world.goal()}
        elif op in ('advance','choose'):
            if world is None:raise ValueError('NO_WORLD')
            emissions=world.advance(request['toMs']) if op=='advance' else world.choose(request['atMs'],request['option'],request['execution'])
            rows=[];frames=[]
            for emission in emissions:
                steps,proof=producer.cue(emission,start);rows.extend(steps)
                if proof is not None:frames.append(proof)
            result={'emissions':emissions,'steps':rows,'frames':frames,'goal':world.goal()}
        elif op=='finish':
            if world is None or world.at!=END_MS:raise ValueError('WORLD_NOT_FINISHED')
            world=None
        elif op=='close':
            if world is not None:raise ValueError('WORLD_NOT_FINISHED')
        else:raise ValueError('OP')
        print(json.dumps({'id':request_id,'pid':__import__('os').getpid(),'ok':True,**result},allow_nan=False,separators=(',',':')),flush=True)
        if op=='close':return


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=tuple(FAMILY_COUNTS))
    p.add_argument('--output');p.add_argument('--serve-edge-source')
    a=p.parse_args()
    if a.serve_edge_source is not None:
        if a.split is not None or a.output is not None:p.error('serve cannot generate split files')
        serve(a.serve_edge_source);return
    if a.split is None or a.output is None:p.error('explicit split and output required')
    path=Path(a.output)
    # Test generation is explicit; the trainer never calls this program or opens it.
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump({'format':'action-value-world-specs-v1','split':a.split,'scenarios':specs(a.split)},f,indent=2,ensure_ascii=False)
        f.write('\n')


if __name__=='__main__': main()
