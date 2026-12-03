"""One finite sequential edge batch. No retries, installs, services, sensors or playback."""
import argparse, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path


def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def birth(pid):return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
def admission():
    mem={r.split(':')[0]:int(r.split()[1]) for r in Path('/proc/meminfo').read_text().splitlines()}
    def smi(*args):return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=15).strip()
    gpu=smi('--query-gpu=name,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits')
    processes=smi('--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits')
    row=gpu.splitlines()
    if len(row)!=1 or 'RTX PRO 4000' not in row[0]:raise RuntimeError('WRONG_GPU')
    columns=[s.strip() for s in row[0].split(',')]
    if processes:raise RuntimeError('GPU_OCCUPIED: '+processes)
    if int(columns[3])<20000:raise RuntimeError('GPU_MARGIN')
    if mem['MemAvailable']<24*1024*1024:raise RuntimeError('RAM_MARGIN')
    return {'at':time.time(),'host':os.uname().nodename,'uid':os.getuid(),'gpu':gpu,
            'computeProcesses':processes,'memAvailableKiB':mem['MemAvailable']}


def main(root):
    root=Path(root).resolve();source=Path(__file__).resolve().parent
    if not root.is_dir() or not (root/'INDEX.md').is_file():raise RuntimeError('BATCH_ROOT')
    result=root/'batch-result.json'
    if result.exists():raise RuntimeError('ALREADY_FINISHED_NO_REPLAY')
    record={'started':time.time(),'pid':os.getpid(),'pidBirth':birth(os.getpid()),'runs':[],
            'testOpened':False,'scope':'synthetic auditory research; no production activation'}
    deadline=time.monotonic()+5400
    env=dict(os.environ)
    for k in ('TEMP','TMP','TMPDIR'):env[k]=str(root/'tmp')
    env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    env.pop('CUDA_VISIBLE_DEVICES',None)
    (root/'logs').mkdir(exist_ok=False);(root/'runs').mkdir(exist_ok=False)
    def execute(name,args,timeout=600,gpu=True):
        remaining=deadline-time.monotonic()
        if remaining<=0:raise RuntimeError('BATCH_DEADLINE')
        info=admission() if gpu else {'at':time.time(),'cpuOnly':True}
        with (root/'logs'/f'{name}.stdout.txt').open('x') as stdout,(root/'logs'/f'{name}.stderr.txt').open('x') as stderr:
            child_env=dict(env)
            if not gpu:child_env['CUDA_VISIBLE_DEVICES']='-1'
            child=subprocess.Popen([sys.executable,*args],cwd=source,env=child_env,stdout=stdout,stderr=stderr,start_new_session=True)
            identity=birth(child.pid)
            entry={'name':name,'command':[sys.executable,*args],'pid':child.pid,'pidBirth':identity,'admission':info}
            record['runs'].append(entry);save(root/'batch-progress.json',record)
            try:code=child.wait(timeout=min(timeout,remaining))
            except subprocess.TimeoutExpired:
                entry['timeout']=True
                # Only this child's session; no broad name-based termination.
                if child.poll() is None and birth(child.pid)==identity:
                    os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if child.poll() is None and birth(child.pid)==identity:os.killpg(child.pid,signal.SIGKILL)
                    child.wait(timeout=10)
                entry['exit']=child.returncode;save(root/'batch-progress.json',record)
                raise RuntimeError('CHILD_DEADLINE: '+name)
            entry['exit']=code;entry['ended']=time.time();save(root/'batch-progress.json',record)
            print(json.dumps({'name':name,'exit':code,'seconds':entry['ended']-info['at']}),flush=True)
            if code:raise RuntimeError('CHILD_FAILED: '+name)
    try:
        record['admission']=admission();save(root/'batch-progress.json',record)
        execute('mechanics',['test_mechanics.py'],120,gpu=False)
        arms=('full','rms_only','no_query','reset_state');seeds=(17,29)
        for seed in seeds:
            for arm in arms:
                name=f'{arm}-{seed}'
                execute(name,['train.py','fit','--train',str(root/'data/train.npz'),'--dev',str(root/'data/dev.npz'),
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
                '--out',str(root/'runs'/('score-'+name)),'--gpu'],180)
        for seed in seeds:
            execute('stream-'+str(seed),['stream_demo.py','--model',str(root/'runs'/f'full-{seed}'/'model.pt'),
                '--out',str(root/'runs'/f'stream-{seed}'),'--gpu'],180)
        execute('quality',['quality.py','--root',str(root),'--out',str(root/'quality.json')],60,gpu=False)
        record['status']='COMPLETE'
    except Exception as error:
        record['status']='FAILED_OR_BLOCKED';record['error']=str(error)
        raise
    finally:
        record['ended']=time.time();record['wallSeconds']=record['ended']-record['started']
        save(result,record)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);main(p.parse_args().root)
