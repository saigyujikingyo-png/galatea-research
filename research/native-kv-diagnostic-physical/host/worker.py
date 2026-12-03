"""Cedar host worker: one container, host watchdog, raw return. No scientific/runtime CUDA guard."""
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback
import host_common as hc
from host_common import TAG, OWNER, OWNER_THREAD, LEDGER_WRITER, NODE, GPU_UUID, IMAGE, JOB, STAGED, MODEL
from host_common import now, sha, doc, put, put_bytes, run, require, digest, regular, present, sync_directory
STAGES=('wave',)
CONSUMED=hc.CONSUMED
CTX=None


def guard(stage=None, *, active=True, archived=False, device=False, snapshot=False):
    global CTX
    require(not sys.flags.optimize,'assertion checks must remain enabled')
    CTX=hc.guard(active=active,archived=archived)
    if device:require(run('nvidia-smi','--query-gpu=uuid','--format=csv,noheader')==GPU_UUID,'wrong actual GPU')
    lease=CTX['lease']
    if active:require(hc.clock(lease['utc'])<=now()<hc.clock(lease['until']) and not present(JOB/'STOP'),'STOP/window changed during qualification')
    return (lease,CTX['lease_raw'],CTX['lease_sha256']) if snapshot else lease


def mount(source,target,mode):
    require(source.exists(),'missing mount: '+str(source))
    return ['-v',str(source)+':'+str(target)+':'+mode]


def available():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))


def supervisor_handoff(lease_sha=None):
    claim_path = regular(JOB/'supervisor-once.json')
    require(sha(claim_path) == os.environ.get('CEDAR_SUPERVISOR_CLAIM_SHA256'), 'different supervisor claim')
    claim = doc(claim_path)
    pid = int(os.environ.get('CEDAR_SUPERVISOR_PID', '0'))
    born = os.environ.get('CEDAR_SUPERVISOR_BIRTH')
    require(pid > 0 and os.getppid() == pid and claim.get('pid') == pid and claim.get('birth_ticks') == born and
            (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19] == born,
            'worker requires its live named supervisor parent')
    require(claim.get('ticket') == TAG and claim.get('owner') == OWNER and claim.get('owner_thread') == OWNER_THREAD and
            claim.get('ledger_writer') == LEDGER_WRITER and claim.get('node') == 'compute-3188.example.invalid' and
            claim.get('lease_sha256') == os.environ.get('CEDAR_CLAIMED_LEASE_SHA256') == (lease_sha if lease_sha is not None else hashlib.sha256(regular(JOB/'lease.json').read_bytes()).hexdigest()) and
            claim.get('row_sha256') == doc(JOB/'lease-witness.json').get('row_sha256') and
            claim.get('worker_sha256') == os.environ.get('CEDAR_EXECUTED_WORKER_SHA256') == sha(Path(__file__).resolve()),
            'supervisor claim does not bind the executed worker/lease')
    return claim


def live_fence():
    claim=supervisor_handoff()
    raw=regular(JOB/'lease-pinned.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==claim['lease_sha256'],'pinned lease changed')
    lease=json.loads(raw)
    require(hc.clock(lease['utc'])<=now() and (hc.clock(lease['until'])-now()).total_seconds()>=CTX['issue']['minimum_start_seconds'] and
            not present(JOB/'STOP'),'insufficient signed start seconds or STOP before diagnostic start')


def argv(lease):
    issue=CTX['issue'];pins=CTX['pins']
    require(sha(JOB/'lease-pinned.json')==pins['LEASE'],'wrong pinned lease mount')
    command=['docker','create','--name',TAG+'-wave','--hostname',NODE,
             '--label','galatea.ticket='+TAG,'--label','galatea.phase=wave',
             '--pull','never','--network','none','--ipc','host','--cap-drop','ALL',
             '--security-opt','no-new-privileges','--oom-score-adj','1000','--pids-limit','2048',
             '--tmpfs','/tmp:rw,exec,size=8g','--user',f'{os.getuid()}:{os.getgid()}',
             '--gpus','device='+GPU_UUID,'-w','/operator','--entrypoint','python3']
    env={'HOME':'/tmp','HF_HOME':'/tmp/hf','XDG_CACHE_HOME':'/tmp/.cache','CUDA_CACHE_PATH':'/tmp/cuda',
         'TRITON_CACHE_DIR':'/tmp/triton','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
         'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
         'OPENBLAS_NUM_THREADS':'1','VLLM_USE_V2_MODEL_RUNNER':'0','VLLM_USAGE_STATS_NO_USAGE_STATS':'1',
         'VLLM_CACHE_ROOT':'/tmp/vllm','VLLM_HOST_IP':'127.0.0.1','MASTER_ADDR':'127.0.0.1','GLOO_SOCKET_IFNAME':'lo',
         'USER':'site-operator','LOGNAME':'site-operator','TMPDIR':'/tmp','TMP':'/tmp','TEMP':'/tmp',
         'PYTHONPATH':'/operator:/science:/kit/channels:/reference','LADDER_TAG':TAG,
         'CEDAR_OPERATOR':OWNER,'CEDAR_OWNER_THREAD':OWNER_THREAD,'LADDER_JOB':'/job','LADDER_OUT':'/job/wave',
         'LADDER_ISSUE':'/operator/ISSUE.json','LADDER_LEASE':'/lease.json','LADDER_QUALIFIED':'/qualified.json',
         'LADDER_MODEL':'/models/gemma','LADDER_INPUTS':'/science/wave-inputs.json','LADDER_EXPECTED_UUID':GPU_UUID}
    for name,value in pins.items():env['LADDER_'+name+'_SHA256']=value
    for name,value in env.items():command+=['-e',name+'='+value]
    for name in ('science','operator','kit','reference'):command+=mount(STAGED/name,'/'+name,'ro')
    command+=mount(MODEL,'/models/gemma','ro')+mount(STAGED/'qualified.json','/qualified.json','ro')
    command+=mount(JOB,'/job','rw')+mount(JOB/'lease-pinned.json','/lease.json','ro')
    return command+[IMAGE,'-B','/operator/diagnostic_entry.py','run']


def capture_processes(cid,known):
    info=subprocess.run(['docker','top',cid,'-eo','pid,comm'],capture_output=True,text=True,timeout=20)
    for line in info.stdout.splitlines()[1:]:
        cols=line.split(None,1)
        if len(cols)!=2 or not cols[0].isdecimal():continue
        hostpid=int(cols[0]);base=Path('/proc')/cols[0]
        try:
            birth=base.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]
            nsp=next(l for l in base.joinpath('status').read_text().splitlines() if l.startswith('NSpid:')).split()
        except (OSError,StopIteration,IndexError):continue
        key=(hostpid,birth)
        if key not in known:known[key]={'host_pid':hostpid,'namespace_pid':int(nsp[-1]),'birth_ticks':birth,'comm':cols[1],'observed_utc':now().isoformat()}


def inspect_owned(stage):
    out = JOB/'stages'/stage
    intent = doc(out/'intent.json')
    known = None
    try:
        candidate = doc(out/'cid.json')['cid']
        if digest(candidate):
            known = candidate
    except (OSError, ValueError, KeyError, TypeError):
        pass
    info = json.loads(run('docker','inspect','--format','{{json .}}',known or TAG+'-'+stage))
    require(digest(info['Id']) and (known is None or known == info['Id']) and
            info['Name'] == '/'+TAG+'-'+stage and info['Image'] == IMAGE and
            info['Config']['Labels'].get('galatea.ticket') == TAG and
            info['Config']['Labels'].get('galatea.phase') == stage and
            dt.datetime.fromisoformat(info['Created']) >= dt.datetime.fromisoformat(intent['utc']),
            'container is not the new owned container of this intent')
    return info


def reconcile(stage):
    """No evidence write is a prerequisite to stopping a verified owned container."""
    out = JOB/'stages'/stage
    if not (out/'intent.json').is_file():
        return
    result = {'ticket':TAG, 'stage':stage, 'status':'UNKNOWN', 'utc':now().isoformat()}
    try:
        info = inspect_owned(stage)
        cid = info['Id']
        result.update(cid=cid, state_before=info['State'])
        if info['State']['Running']:
            try:
                put(out/'failure-stop-intent.json', {'cid':cid,'ticket':TAG,'stage':stage,'utc':now().isoformat()})
            except OSError as exc:
                result['intent_write_error'] = repr(exc)
            try:
                run('docker','stop','--time','25',cid,timeout=50)
            except Exception as exc:
                result['stop_error'] = repr(exc)
            after = inspect_owned(stage)
            require(after['Id'] == cid, 'container changed during stop')
            info = after
        state = info['State']
        if not state['Running'] and state.get('Status') in ('exited','dead'):
            waited=int(run('docker','wait',info['Id'],timeout=25))
            require(waited==state['ExitCode'],'recovery wait disagrees with actual container exit')
            result['container_wait_completed']=True;result['container_wait_exit']=waited
        result.update(state_after=state,
                      status='SETTLED' if not state['Running'] and state.get('Status') in ('exited','dead') else 'UNKNOWN')
    except Exception as exc:
        result['failure'] = repr(exc)
    if not present(out/'reconcile.json'):
        put(out/'reconcile.json', result)
    return result


def physical(stage, lease, parents):
    try:
        return _physical(stage, lease, parents)
    except BaseException:
        # Reconciliation is not a retry or a new request; preserve the original exception.
        try:
            reconcile(stage)
        except Exception as cleanup_error:
            put(JOB/'stages'/stage/'reconcile-error.json', {'failure':repr(cleanup_error),'utc':now().isoformat()})
        raise


def make_command(lease):
    return argv(lease)


def _physical(stage,lease,parents):
    require(stage=='wave' and not parents,'exactly one business container')
    out=JOB/'stages/wave';out.mkdir()
    require(not present(JOB/'wave'),'prior science output must never be resumed')
    require(not run('docker','ps','-q') and not run('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'),'another active GPU/container')
    command=make_command(lease)
    put(out/'intent.json',{'ticket':TAG,'stage':stage,'utc':now().isoformat(),'argv':command,
                         'issue_sha256':CTX['pins']['ISSUE'],'lease_sha256':CTX['pins']['LEASE']})
    live_fence()
    cid=run(*command,timeout=85)
    require(digest(cid),'invalid actual container ID')
    put(out/'cid.json',{'cid':cid,'utc':now().isoformat()})
    info=inspect_owned(stage)
    require(info['Id']==cid,'created container identity differs')
    live_fence()
    put(out/'start-once.json',{'cid':cid,'utc':now().isoformat()})
    run('docker','start',cid,timeout=80)
    started_mono=time.monotonic();last_wall=now();until=hc.clock(lease['until'])
    # Both actual target UTC and monotonic elapsed time can stop; neither extends the lease.
    stop_mono=started_mono+max(0,(until-last_wall).total_seconds()-90)
    pid=int(run('docker','inspect','--format','{{.State.Pid}}',cid))
    born=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
    put(out/'process.json',{'cid':cid,'pid':pid,'proc_birth_ticks':born,'utc':now().isoformat()})
    processes={};floor=available();stopping=False;stop_reason=None
    while True:
        state=json.loads(run('docker','inspect','--format','{{json .State}}',cid))
        if not state['Running']:
            require(state.get('Status') in ('exited','dead'),'ambiguous created/restarting container is UNKNOWN')
            break
        capture_processes(cid,processes)
        wall=now();floor=min(floor,available())
        reason=('STOP' if present(JOB/'STOP') else 'actual UTC return reserve' if (until-wall).total_seconds()<=90
                else 'target clock regressed' if wall<last_wall else 'monotonic deadline' if time.monotonic()>=stop_mono
                else 'host RAM floor' if floor<12288*1024 else None)
        last_wall=wall
        if reason and not stopping:
            stopping=True;stop_reason=reason
            verified=inspect_owned(stage)
            require(verified['Id']==cid,'watchdog container identity differs')
            try:put(out/'stop-intent.json',{'cid':cid,'reason':reason,'actual_utc':wall.isoformat(),'until':lease['until'],'return_reserve_seconds':90})
            except OSError:pass
            # A bounded Docker stop targets only the verified own CID; it is not a request retry.
            run('docker','stop','--time','20',cid,timeout=45)
        time.sleep(1)
    waited=int(run('docker','wait',cid,timeout=25))
    require(waited==state['ExitCode'],'container wait differs from inspected exit')
    put(out/'pid-inventory.json',list(processes.values()))
    with (out/'container.log').open('xb') as log:
        subprocess.run(['docker','logs',cid],stdout=log,stderr=subprocess.STDOUT,timeout=90,check=True)
    terminal={'ticket':TAG,'stage':stage,'cid':cid,'pid':pid,'proc_birth_ticks':born,
              'started':state['StartedAt'],'finished':state['FinishedAt'],'exit':state['ExitCode'],
              'oom':state['OOMKilled'],'container_wait_completed':True,'container_wait_exit':waited,
              'stop_reason':stop_reason,'wall_seconds':time.monotonic()-started_mono,
              'min_host_mem_available_kib':floor}
    put(out/'terminal.json',terminal)
    return terminal


def archive(completed):
    entries=[JOB/'lease-pinned.json',JOB/'lease-witness.json',JOB/'worker-once.json',JOB/'business-terminal.json']
    if (JOB/'lease.json').is_file():entries.append(JOB/'lease.json')
    for name in ('wave-timing.jsonl','wave-started.json','wave-terminal.json','wave-admission-memory.json',
                 'cuda-checks.jsonl','arm-admission.jsonl','engine-config.json','engine-identity.json',
                 'wave-rejected-responses.jsonl'):
        candidate=JOB/name
        if candidate.is_file():
            require(not candidate.is_symlink(),'indirect top-level return artifact')
            entries.append(candidate)
    for stage in STAGES:
        root=JOB/stage
        if root.is_dir():
            entries.extend(sorted(f for f in root.rglob('*') if f.is_file()))
        f=JOB/(stage+'-receipt.json')
        if f.is_file():entries.append(f)
        p=JOB/'stages'/stage
        if p.is_dir():
            entries.extend(sorted(f for f in p.iterdir() if f.is_file()))
    # One immutable byte snapshot drives metadata, stage references and TAR contents.
    payloads={regular(p).relative_to(JOB).as_posix():p.read_bytes() for p in entries}
    table={name:{'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)} for name,raw in payloads.items()}
    refs={stage:{'wave_status_sha256':table[stage+'/wave-status.json']['sha256'] if stage+'/wave-status.json' in table else None,
                 'receipt_sha256':table[stage+'-receipt.json']['sha256']}
          for stage in STAGES if stage+'-receipt.json' in table}
    index={'ticket':TAG,'complete':completed,'stages':refs,'files':table}
    index_raw=json.dumps(index,indent=2,sort_keys=True).encode('utf-8')
    idx=JOB/'raw-files.json'
    with idx.open('xb') as stream:
        stream.write(index_raw);stream.flush();os.fsync(stream.fileno())
    index_sha=hashlib.sha256(index_raw).hexdigest()
    payloads['raw-files.json']=index_raw
    dest=JOB/'raw-return.tar'
    with dest.open('xb') as f:
        with tarfile.open(fileobj=f,mode='w',format=tarfile.GNU_FORMAT) as tar:
            for name,raw in payloads.items():
                member=tarfile.TarInfo(name);member.size=len(raw);member.mode=0o400
                tar.addfile(member,io.BytesIO(raw))
        f.flush();os.fsync(f.fileno())
    with tarfile.open(dest,'r:') as tar:
        actual={member.name:{'sha256':hashlib.file_digest(tar.extractfile(member),'sha256').hexdigest(),
                             'bytes':member.size} for member in tar if member.isfile()}
    assert actual=={**table,'raw-files.json':{'sha256':index_sha,'bytes':len(index_raw)}}, 'TAR differs from its recorded byte snapshot'
    put(JOB/'raw-archive.json',{'file':'raw-return.tar','sha256':sha(dest),'bytes':dest.stat().st_size,
        'members':len(payloads),'verified_members':len(actual),'complete':completed,'stages':refs,
        'member_index_sha256':index_sha,'unscored':True})


def main():
    lease,raw,verified_sha=guard(device=True,snapshot=True)
    claim=supervisor_handoff(verified_sha)
    for name in CONSUMED:
        if name not in ('host-child.json','stdout.log','stderr.log'):
            require(not present(JOB/name),'prior consumption/UNKNOWN: '+name)
    require(regular(JOB/'lease-pinned.json').read_bytes()==raw,'supervisor lease snapshot differs')
    require((hc.clock(lease['until'])-now()).total_seconds()>=CTX['issue']['minimum_start_seconds'],'insufficient signed start seconds before diagnostic')
    put(JOB/'worker-once.json',{'ticket':TAG,'owner':OWNER,'owner_thread':OWNER_THREAD,'pid':os.getpid(),
        'birth_ticks':Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
        'worker_sha256':sha(Path(__file__).resolve()),'issue_sha256':CTX['pins']['ISSUE'],
        'qualified_sha256':CTX['pins']['QUALIFIED'],'lease_sha256':verified_sha,'row_sha256':lease['row_sha256'],'utc':now().isoformat()})
    (JOB/'stages').mkdir()
    complete=False;error=None;summary=None;term=None
    try:
        term=physical('wave',lease,{})
        summary=hc.verify_journal(JOB/'wave',CTX['issue'],CTX['request_plan'])
        summary.update(ticket=TAG,container=term,issue_sha256=CTX['pins']['ISSUE'],lease_sha256=verified_sha,
                       row_sha256=lease['row_sha256'],utc=now().isoformat())
        complete=term['exit']==0 and not term['oom'] and summary['engineering_complete']
        put(JOB/'wave-receipt.json',summary)
        require(complete,'business interrupted, OOM, failed exit or incomplete engineering trace')
    except BaseException as exc:
        error=repr(exc)
        raise
    finally:
        put(JOB/'business-terminal.json',{'ticket':TAG,'engineering_complete':complete,
             'outcome':summary['outcome'] if summary else 'interrupted','failure':error,'utc':now().isoformat()})
        # Preserve first artifacts even on engineering failure; never rerun the physical wave.
        archive(complete)


if __name__=='__main__':main()
