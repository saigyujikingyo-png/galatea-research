"""One finite sequential edge batch. No retries, installs, services, sensors or playback."""
import argparse, hashlib, json, os, signal, subprocess, sys, time, threading
from pathlib import Path


def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def birth(pid):return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
def admission():
    mem={r.split(':')[0]:int(r.split()[1]) for r in Path('/proc/meminfo').read_text().splitlines()}
    def smi(*args):return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=15).strip()
    gpu=smi('--query-gpu=name,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits')
    processes=smi('--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits')
    return {'at':time.time(),'host':os.uname().nodename,'uid':os.getuid(),'gpu':gpu,
            'computeProcesses':processes,'memAvailableKiB':mem['MemAvailable']}


def check_admission(info):
    row=info['gpu'].splitlines()
    if len(row)!=1 or 'RTX PRO 4000' not in row[0]:raise RuntimeError('WRONG_GPU')
    columns=[s.strip() for s in row[0].split(',')]
    if info['computeProcesses']:raise RuntimeError('GPU_OCCUPIED')
    if int(columns[3])<20000:raise RuntimeError('GPU_MARGIN')
    if info['memAvailableKiB']<22*1024*1024:raise RuntimeError('RAM_MARGIN')


SAMPLE_SECONDS=.5
OWN_RSS_LIMIT=4*1024**3
SYSTEM_RESERVE_KIB=16*1024**2


def process_record(pid):
    try:raw=Path(f'/proc/{pid}/stat').read_text()
    except FileNotFoundError:return None
    fields=raw.rsplit(')',1)[1].split()
    return {'pid':pid,'birth':fields[19],'ppid':int(fields[1]),'pgid':int(fields[2]),
            'sid':int(fields[3]),'state':fields[0],'rssBytes':max(0,int(fields[21]))*os.sysconf('SC_PAGE_SIZE')}


def session_records(sid):
    rows=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            if path.stat().st_uid!=os.getuid():continue
            row=process_record(int(path.name))
        except FileNotFoundError:continue
        if row is not None and row['sid']==sid:rows.append(row)
    return rows


def available_kib():
    for row in Path('/proc/meminfo').read_text().splitlines():
        if row.startswith('MemAvailable:'):return int(row.split()[1])
    raise RuntimeError('MEM_AVAILABLE_MISSING')


def live(row):return row['state'] not in ('Z','X')


class OwnedSession:
    """A start_new_session child; no command-name or foreign process control."""
    def __init__(self,original):
        if original['sid']!=original['pid'] or original['pgid']!=original['pid'] or original['ppid']!=os.getpid():
            raise RuntimeError('CHILD_SESSION_BINDING')
        self.original=original.copy();self.known={(original['pid'],original['birth'])};self.lock=threading.Lock()
    def members(self):
        with self.lock:
            rows=session_records(self.original['sid'])
            if rows and not any((r['pid'],r['birth']) in self.known for r in rows):raise RuntimeError('SESSION_IDENTITY_UNKNOWN')
            self.known.update((r['pid'],r['birth']) for r in rows)
            return rows
    def signal(self,sig):
        sent=[]
        for original in self.members():
            if not live(original):continue
            try:fd=os.pidfd_open(original['pid'])
            except ProcessLookupError:continue
            try:
                current=process_record(original['pid'])
                keys=('pid','birth','pgid','sid')
                if current is None:continue
                if any(current[k]!=original[k] for k in keys):raise RuntimeError('SIGNAL_IDENTITY_CHANGED')
                signal.pidfd_send_signal(fd,sig)
                sent.append({k:original[k] for k in keys})
            except ProcessLookupError:pass
            finally:os.close(fd)
        return sent


class ResourceWatch:
    """Observe the runner and its sole current session at a nominal 0.5s cadence."""
    def __init__(self,path,runner):
        self.runner=runner;self.session=None;self.entry=None;self.lock=threading.Lock()
        self.stop_event=threading.Event();self.thread=None;self.trip=None
        self.summary={'samples':0,'maxOwnedRssBytes':0,'minMemAvailableKiB':None,'violation':None}
        self.stream=Path(path).open('x',encoding='utf8')
    def sample(self):
        with self.lock:
            runner=process_record(self.runner['pid'])
            if runner is None or runner['birth']!=self.runner['birth']:raise RuntimeError('RUNNER_IDENTITY_UNKNOWN')
            members=self.session.members() if self.session else []
            row={'at':time.time(),'monotonic':time.monotonic(),'runner':runner,'session':members,
                 'ownedRssBytes':runner['rssBytes']+sum(r['rssBytes'] for r in members),'memAvailableKiB':available_kib()}
            for summary in (self.summary, self.entry['resourceWatch'] if self.entry else None):
                if summary is None:continue
                summary['samples']+=1;summary['maxOwnedRssBytes']=max(summary['maxOwnedRssBytes'],row['ownedRssBytes'])
                old=summary['minMemAvailableKiB'];summary['minMemAvailableKiB']=row['memAvailableKiB'] if old is None else min(old,row['memAvailableKiB'])
            reason='OWNED_RSS_LIMIT' if row['ownedRssBytes']>OWN_RSS_LIMIT else ('SYSTEM_MEMORY_RESERVE' if row['memAvailableKiB']<SYSTEM_RESERVE_KIB else None)
            if reason and self.trip is None:self.trip=reason;self.summary['violation']={'reason':reason,**row}
            self.stream.write(json.dumps(row,allow_nan=False)+'\n');self.stream.flush()
    def check(self):
        if self.trip:raise RuntimeError(self.trip)
    def _loop(self):
        due=time.monotonic()+SAMPLE_SECONDS
        while not self.stop_event.wait(max(0,due-time.monotonic())):
            try:self.sample()
            except Exception as error:
                with self.lock:
                    if self.trip is None:self.trip='RESOURCE_OBSERVATION_UNKNOWN'
                    self.summary['observationError']=repr(error)
                return
            due=max(due+SAMPLE_SECONDS,time.monotonic())
    def start(self):
        self.sample();self.check()
        self.thread=threading.Thread(target=self._loop,name='ambient-resource-watch',daemon=True);self.thread.start()
    def attach(self,session,entry):
        with self.lock:
            if self.session is not None:raise RuntimeError('SESSION_STILL_ATTACHED')
            self.session=session;self.entry=entry
            entry['resourceWatch']={'samples':0,'maxOwnedRssBytes':0,'minMemAvailableKiB':None}
        self.sample();self.check()
    def detach(self):
        with self.lock:self.session=None;self.entry=None
    def stop(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=2)
        if self.thread and self.thread.is_alive():raise RuntimeError('RESOURCE_WATCH_STOP_UNKNOWN')
        self.stream.close()


def settle(child,session,batch_deadline):
    record={'status':'UNKNOWN','signals':[]}
    try:
        for sig in (signal.SIGTERM,signal.SIGKILL):
            record['signals'].append({'signal':int(sig),'identities':session.signal(sig)})
            until=min(time.monotonic()+10,batch_deadline)
            while True:
                rows=session.members();child.poll()
                if not any(live(r) for r in rows) and child.returncode is not None:
                    record.update(status='SETTLED_NO_LIVE_OWNED_PROCESSES',exit=child.returncode,zombies=[r for r in rows if not live(r)])
                    return record
                if time.monotonic()>=until:break
                time.sleep(max(0,min(SAMPLE_SECONDS,until-time.monotonic())))
        record['remaining']=session.members();record['exit']=child.poll()
    except Exception as error:record['error']=repr(error)
    return record



def main(root):
    root=Path(root).resolve();source=Path(__file__).resolve().parent
    if not root.is_dir() or not (root/'INDEX.md').is_file():raise RuntimeError('BATCH_ROOT')
    result=root/'batch-result.json'
    if result.exists():raise RuntimeError('ALREADY_FINISHED_NO_REPLAY')
    record={'started':time.time(),'pid':os.getpid(),'pidBirth':birth(os.getpid()),'runs':[],
            'testOpened':False,'scope':'synthetic auditory research; no production activation',
            'resourcePolicy':{'startMinAvailableKiB':22*1024**2,'systemReserveKiB':SYSTEM_RESERVE_KIB,
                              'maxOwnedRssBytes':OWN_RSS_LIMIT,'sampleSeconds':SAMPLE_SECONDS}}
    deadline=time.monotonic()+1800
    watch=None
    env=dict(os.environ)
    for k in ('TEMP','TMP','TMPDIR'):env[k]=str(root/'tmp')
    env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    env.pop('CUDA_VISIBLE_DEVICES',None)
    (root/'logs').mkdir(exist_ok=False);(root/'runs').mkdir(exist_ok=False)
    def admit(name):
        info=admission()
        save(root/'logs'/('admission-'+name+'.json'),info)
        check_admission(info)
        return info
    def execute(name,args,timeout=600,gpu=True):
        remaining=deadline-time.monotonic()
        watch.check()
        if remaining<=20:raise RuntimeError('BATCH_DEADLINE')
        info=admit(name) if gpu else {'at':time.time(),'cpuOnly':True}
        watch.check()
        if deadline-time.monotonic()<=20:raise RuntimeError('BATCH_DEADLINE')
        with (root/'logs'/f'{name}.stdout.txt').open('x') as stdout,(root/'logs'/f'{name}.stderr.txt').open('x') as stderr:
            child_env=dict(env)
            if not gpu:child_env['CUDA_VISIBLE_DEVICES']='-1'
            child=subprocess.Popen([sys.executable,*args],cwd=source,env=child_env,stdout=stdout,stderr=stderr,start_new_session=True)
            entry={'name':name,'command':[sys.executable,*args],'pid':child.pid,'admission':info,'consumed':True}
            record['runs'].append(entry);session=None
            try:
                original=process_record(child.pid)
                if original is None:raise RuntimeError('CHILD_BIRTH_NOT_OBSERVED')
                session=OwnedSession(original)
                entry.update(pidBirth=original['birth'],pgid=original['pgid'],sid=original['sid'])
                save(root/'batch-progress.json',record)
                watch.attach(session,entry)
                # Existing 10s TERM + 10s KILL settlement fits inside the original batch deadline.
                child_deadline=min(time.monotonic()+timeout,deadline-20)
                while True:
                    watch.check();left=child_deadline-time.monotonic()
                    if left<=0:raise RuntimeError('CHILD_DEADLINE: '+name)
                    try:code=child.wait(timeout=min(SAMPLE_SECONDS,left));break
                    except subprocess.TimeoutExpired:pass
                watch.sample();watch.check()
                if any(live(r) for r in session.members()):raise RuntimeError('CHILD_LEFT_SESSION_MEMBERS')
            except BaseException as error:
                entry['failure']=repr(error)
                entry['settlement']=settle(child,session,deadline) if session else {
                    'status':'UNKNOWN','error':'CHILD_IDENTITY_NOT_BOUND_NO_SIGNAL','exit':child.poll()}
                entry['exit']=child.returncode;entry['ended']=time.time();save(root/'batch-progress.json',record)
                raise
            finally:watch.detach()
            entry['exit']=code;entry['ended']=time.time();save(root/'batch-progress.json',record)
            print(json.dumps({'name':name,'exit':code,'seconds':entry['ended']-info['at']}),flush=True)
            if code:raise RuntimeError('CHILD_FAILED: '+name)
    try:
        record['admission']=admit('batch');save(root/'batch-progress.json',record)
        if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
            raise RuntimeError('LINUX_PIDFD_REQUIRED')
        runner=process_record(os.getpid())
        if runner is None:raise RuntimeError('RUNNER_IDENTITY_UNKNOWN')
        watch=ResourceWatch(root/'logs/resources.jsonl',runner);watch.start()
        execute('mechanics',['test_mechanics.py'],120,gpu=False)
        execute('quality-mechanics',['test_quality.py'],120,gpu=False)
        execute('runner-mechanics',['test_run_batch.py'],120,gpu=False)
        frozen_source=json.loads((root/'source-freeze.json').read_text(encoding='utf8'))
        for name,digest in frozen_source['files'].items():
            if sha(source/name)!=digest:raise RuntimeError('FROZEN_SOURCE_CHANGED '+name)
        for name,digest in frozen_source['data'].items():
            if sha(root/'data'/name)!=digest:raise RuntimeError('FROZEN_DATA_CHANGED '+name)
        if (root/'data/test.npz').exists():raise RuntimeError('TEST_ALREADY_OPEN')
        arms=('A','B','C','D');seeds=(73,101,137)
        for seed in seeds:
            for arm in arms:
                name=f'{arm}-{seed}'
                execute(name,['train.py','fit','--train',str(root/('data/train-ordinary.npz' if arm=='A' else 'data/train-hard.npz')),'--dev',str(root/'data/dev.npz'),
                    '--arm',arm,'--seed',str(seed),'--steps','600','--out',str(root/'runs'/name)],600)
        models={f'{arm}-{seed}':sha(root/'runs'/f'{arm}-{seed}'/'model.pt') for seed in seeds for arm in arms}
        save(root/'frozen-models-before-test.json',{'models':models,'at':time.time(),'testOpened':False})
        for name in models:
            execute('cold-'+name,['verify_checkpoint.py','--model',str(root/'runs'/name/'model.pt'),
                '--dev',str(root/'data/dev.npz'),'--out',str(root/'runs'/('cold-'+name+'.json'))],120,gpu=False)
        execute('prepare-test',['data.py','test',str(root/'data/test.npz')],180,gpu=False)
        record['testOpened']=True;save(root/'batch-progress.json',record)
        for name,digest in models.items():
            model=root/'runs'/name/'model.pt'
            if sha(model)!=digest:raise RuntimeError('MODEL_CHANGED')
            execute('score-'+name,['train.py','score','--model',str(model),'--data',str(root/'data/test.npz'),
                '--out',str(root/'runs'/('score-'+name)),'--gpu'],300)
        for seed in seeds:
            execute('stream-'+str(seed),['stream_demo.py','--model',str(root/'runs'/f'D-{seed}'/'model.pt'),
                '--out',str(root/'runs'/f'stream-{seed}'),'--gpu'],180)
        execute('quality',['quality.py','--root',str(root),'--out',str(root/'quality.json')],60,gpu=False)
        watch.sample();watch.check();record['status']='COMPLETE'
    except BaseException as error:
        record['status']='FAILED_OR_BLOCKED';record['error']=str(error)
        raise
    finally:
        if watch:
            try:watch.stop()
            except Exception as error:
                record['status']='FAILED_OR_BLOCKED';record['watchStopError']=repr(error)
            record['resources']=watch.summary
            if watch.trip:
                record['status']='FAILED_OR_BLOCKED';record.setdefault('error',watch.trip)
        record['ended']=time.time();record['wallSeconds']=record['ended']-record['started']
        save(result,record)
        if sys.exc_info()[0] is None and (record.get('watchStopError') or (watch and watch.trip)):
            raise RuntimeError(record.get('watchStopError') or watch.trip)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)
