"""Cedar-only once launcher. run waits for worker; readback is a separate post-exit observation."""
import datetime as dt
import hashlib
import types
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

BASE = Path(__file__).resolve().parent
EXPECTED_WORKER_SHA = None
DEPLOY_JOB = Path('site-data/project/native-kv-diagnostic-b-w02-r01/physical-01')
PREP = Path('site-data/project/native-kv-diagnostic-b-w02-r01-inputs/prepare-01')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def birth(pid):
    return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()[19]


def alive(pid, born):
    if type(pid) is not int or not isinstance(born, str):
        return False
    try:
        return birth(pid) == born
    except FileNotFoundError:
        return False


def put(path, value):
    with path.open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_worker():
    # Small stdlib bootstrap checks the external Root ISSUE before executing helper bytes.
    global EXPECTED_WORKER_SHA
    import re
    staged=PREP
    job=DEPLOY_JOB
    if BASE!=job or BASE.resolve(strict=True)!=BASE:
        raise RuntimeError('install the three signed host files in this ticket physical root')
    raw_issue=(staged/'operator/ISSUE.json').read_bytes()
    expected=os.environ.get('LADDER_ISSUE_SHA256')
    if not isinstance(expected,str) or re.fullmatch('[0-9a-f]{64}',expected) is None or hashlib.sha256(raw_issue).hexdigest()!=expected:
        raise RuntimeError('missing/mismatched external Root ISSUE SHA')
    issue=json.loads(raw_issue)
    if issue['ticket']!='native-kv-diagnostic-b-w02-r01':raise RuntimeError('old/different ticket')
    common_path=BASE/'host_common.py';common_raw=common_path.read_bytes()
    common_sha=issue['files']['host/host_common.py']['sha256']
    if common_path.is_symlink() or hashlib.sha256(common_raw).hexdigest()!=common_sha:
        raise RuntimeError('installed host_common differs from signed source')
    common=types.ModuleType('host_common');common.__file__=str(common_path)
    exec(compile(common_raw,str(common_path),'exec'),common.__dict__)
    sys.modules['host_common']=common
    EXPECTED_WORKER_SHA=issue['files']['host/worker.py']['sha256']
    path=BASE/'worker.py';raw=path.read_bytes()
    if path.is_symlink() or hashlib.sha256(raw).hexdigest()!=EXPECTED_WORKER_SHA:
        raise RuntimeError('worker differs from signed source')
    module=types.ModuleType('cedar_host_worker');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),module.__dict__)
    module._verified_bytes=raw;module._verified_common_bytes=common_raw
    return module


def run_once():
    m = load_worker()
    lease, verified_raw, verified_sha = m.guard(device=True, snapshot=True)
    for name in ('host-child.json', 'host-exit.json', 'stdout.log', 'stderr.log', 'worker-once.json',
                 'business-terminal.json', 'lease-pinned.json', *m.CONSUMED):
        if m.present(BASE/name):
            raise FileExistsError('previous consumption or unknown state: '+name)
    identity = {'ticket':m.TAG, 'owner':m.OWNER, 'owner_thread':m.OWNER_THREAD,
                'ledger_writer':m.LEDGER_WRITER, 'node':lease['node'], 'pid':os.getpid(),
                'birth_ticks':birth(os.getpid()), 'lease_sha256':verified_sha,
                'row_sha256':lease['row_sha256'], 'worker_sha256':EXPECTED_WORKER_SHA, 'qualified_sha256':os.environ['LADDER_QUALIFIED_SHA256'],
                'supervisor_sha256':sha(BASE/'supervisor.py'), 'issue_sha256':os.environ['LADDER_ISSUE_SHA256'],
                'package_sha256':os.environ['LADDER_PACKAGE_SHA256'], 'row_external_sha256':os.environ['LADDER_ROW_SHA256'], 'python_executable':sys.executable,
                'python_version':sys.version.split()[0], 'supervisor_argv':list(sys.argv), 'utc':m.now().isoformat()}
    # The exclusive first artifact is never removed, including on Popen failure.
    put(BASE/'supervisor-once.json', identity)
    child = None
    child_birth = None
    waited = None
    error = None
    old_handlers = {}
    stop_signals = []

    def stop_requested(signum, _frame):
        stop_signals.append(signum)
        stop_written = False
        for name, value in [('STOP', {'signal':signum, 'utc':m.now().isoformat()}),
                            ('supervisor-stop-request.json', {'signal':signum, 'utc':m.now().isoformat()})]:
            try:
                put(BASE/name, value)
                if name == 'STOP':
                    stop_written = True
            except FileExistsError:
                if name == 'STOP':
                    stop_written = m.present(BASE/'STOP')
            except OSError:
                pass
        if not stop_written and child is not None and child.poll() is None:
            # Popen identifies our own child; an unwritable STOP must not lose the signal.
            try:
                child.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    try:
        # Persist the validated launch bytes before any child can fail its own guard.
        with (BASE/'lease-pinned.json').open('xb') as pinned:
            pinned.write(verified_raw); pinned.flush(); os.fsync(pinned.fileno())
        (BASE/'lease-pinned.json').chmod(0o400)
        m.sync_directory(BASE)
        for sig in (signal.SIGTERM, signal.SIGINT):
            old_handlers[sig] = signal.signal(sig, stop_requested)
        with (BASE/'stdout.log').open('xb') as out, (BASE/'stderr.log').open('xb') as err:
            # Recheck the actual input files after the once claim and before spawning.
            observed, _, observed_sha = m.guard(device=True, snapshot=True)
            m.require(observed == lease and observed_sha == identity['lease_sha256'],
                      'lease changed after supervisor claim')
            env = dict(os.environ, CEDAR_SUPERVISOR_PID=str(identity['pid']),
                       CEDAR_SUPERVISOR_BIRTH=identity['birth_ticks'],
                       CEDAR_SUPERVISOR_CLAIM_SHA256=sha(BASE/'supervisor-once.json'),
                       CEDAR_CLAIMED_LEASE_SHA256=identity['lease_sha256'],
                       CEDAR_EXECUTED_WORKER_SHA256=EXPECTED_WORKER_SHA)
            fds=[]
            try:
                for label,data in [('worker',m._verified_bytes),('common',m._verified_common_bytes)]:
                    fd=os.memfd_create('cedar-verified-'+label,os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
                    fds.append(fd)
                    with os.fdopen(os.dup(fd),'wb') as source:source.write(data)
                    os.lseek(fd,0,os.SEEK_SET)
                    fcntl.fcntl(fd,fcntl.F_ADD_SEALS,fcntl.F_SEAL_WRITE|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SEAL)
                bootstrap=("import os,sys,types; "
                    "c=types.ModuleType('host_common'); c.__file__=sys.argv[4]; "
                    "exec(compile(os.fdopen(int(sys.argv[2]),'rb').read(),sys.argv[4],'exec'),c.__dict__); "
                    "sys.modules['host_common']=c; "
                    "exec(compile(os.fdopen(int(sys.argv[1]),'rb').read(),sys.argv[3],'exec'),"
                    "{'__name__':'__main__','__file__':sys.argv[3]})")
                worker_argv=[sys.executable,'-I','-B','-c',bootstrap,str(fds[0]),str(fds[1]),str(BASE/'worker.py'),str(BASE/'host_common.py')]
                m.require(not stop_signals,'stop requested before worker spawn')
                child=subprocess.Popen(worker_argv,env=env,pass_fds=tuple(fds),stdin=subprocess.DEVNULL,stdout=out,stderr=err)
            finally:
                for fd in fds:os.close(fd)
            child_birth = birth(child.pid)
            put(BASE/'host-child.json', {**identity, 'pid':child.pid, 'birth_ticks':child_birth,
                                       'supervisor_pid':identity['pid'], 'supervisor_birth_ticks':identity['birth_ticks'],
                                       'worker_argv':worker_argv, 'utc':m.now().isoformat()})
            if stop_signals:
                stop_requested(stop_signals[-1], None)
            waited = child.wait()
    except BaseException as exc:
        error = repr(exc)
        if child is not None:
            if child.poll() is None:
                stop_requested(signal.SIGTERM, None)
                try:
                    waited = child.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    try:
                        put(BASE/'supervisor-wait-unknown.json', {'pid':child.pid,'birth_ticks':child_birth,
                            'failure':'STOP requested; worker still running; supervisor continues waiting', 'utc':m.now().isoformat()})
                    except OSError:
                        pass
                    waited = child.wait()
            else:
                waited = child.wait()
    finally:
        for sig, previous in old_handlers.items():
            signal.signal(sig, previous)
        if waited is not None and (waited != 0 or error is not None):
            for stage in m.STAGES:
                try:
                    m.reconcile(stage)
                except Exception:
                    pass  # Never falsify worker wait when cleanup evidence cannot be written.
        receipt = {**identity, 'supervisor_pid':identity['pid'], 'supervisor_birth_ticks':identity['birth_ticks'],
                   'pid':child.pid if child else None, 'birth_ticks':child_birth, 'exit':waited,
                   'wait_completed':waited is not None, 'success':error is None and waited == 0, 'stop_signals':stop_signals,
                   'failure':error, 'utc':m.now().isoformat(),
                   'scope':'worker wait only; supervisor is still writing this receipt, physical clearance is separate'}
        put(BASE/'host-exit.json', receipt)
    return 0 if receipt['success'] else 1


def readback():
    """Cedar invokes only after run exits. Observe, never stop or restart anything."""
    m = load_worker()
    lease, _, launch_sha = m.guard(active=False, device=True, snapshot=True, archived=True)
    once = m.doc(BASE/'supervisor-once.json')
    terminal = m.doc(BASE/'host-exit.json')
    m.require(once['ticket'] == terminal['ticket'] == m.TAG and once['owner'] == terminal['owner'] == m.OWNER and
              once['owner_thread'] == terminal['owner_thread'] == m.OWNER_THREAD and
              once['lease_sha256'] == terminal['lease_sha256'] == launch_sha and
              once['row_sha256'] == terminal['row_sha256'] == lease['row_sha256'] and
              once['worker_sha256'] == EXPECTED_WORKER_SHA and once['supervisor_sha256'] == sha(BASE/'supervisor.py'),
              'different launch/lease/host tool in exit artifacts')
    m.require((terminal['wait_completed'] and terminal['exit'] is not None) or terminal['pid'] is None, 'worker exit remains UNKNOWN')
    supervisor_alive = alive(once['pid'], once['birth_ticks'])
    worker_alive = alive(terminal['pid'], terminal['birth_ticks']) if terminal['pid'] else False
    compute = m.run('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader')
    containers = m.run('docker', 'ps', '--no-trunc', '-q')
    stages = {}
    owned_ambiguous = False
    for stage in m.STAGES:
        d = BASE/'stages'/stage
        if not (d/'intent.json').is_file():
            continue
        try:
            info = m.inspect_owned(stage)
            state = info['State']
            terminal_state = not state['Running'] and state.get('Status') in ('exited','dead')
            waited=int(m.run('docker','wait',info['Id'],timeout=25)) if terminal_state else None
            m.require(waited is None or waited==state['ExitCode'],'container wait disagrees with actual state')
            owned_ambiguous |= not terminal_state
            stages[stage] = {'cid':info['Id'], 'running':state['Running'], 'exit':state['ExitCode'],
                'oom':state['OOMKilled'], 'started':state['StartedAt'], 'finished':state['FinishedAt'],
                'status':state.get('Status'), 'terminal_observed':terminal_state, 'container_wait_exit':waited, 'container_wait_completed':terminal_state}
        except Exception as exc:
            stages[stage] = {'status':'UNKNOWN', 'failure':repr(exc)}
            owned_ambiguous = True
    clear = not supervisor_alive and not worker_alive and not compute and not containers and not owned_ambiguous
    try:
        live_lease_sha = hashlib.sha256(m.regular(BASE/'lease.json').read_bytes()).hexdigest()
    except (OSError, RuntimeError):
        live_lease_sha = None
    receipt = {'ticket':m.TAG, 'owner':m.OWNER, 'owner_thread':m.OWNER_THREAD, 'ledger_writer':m.LEDGER_WRITER,
               'node':lease['node'], 'gpu_uuid':lease['gpu_uuid'], 'lease_sha256':launch_sha,
               'live_lease_sha256':live_lease_sha, 'live_lease_drift':live_lease_sha != launch_sha,
               'row_sha256':lease['row_sha256'], 'supervisor_alive_same_birth':supervisor_alive,
               'worker_alive_same_birth':worker_alive, 'worker_exit':terminal['exit'],
               'worker_success':terminal['success'], 'compute':compute.splitlines(),
               'running_containers':containers.splitlines(), 'owned_stages':stages,
               'physically_clear':clear, 'utc':m.now().isoformat(),
               'scope':'local observation only; does not write BOOKINGS or claim scientific acceptance'}
    put(BASE/'clearance.json', receipt)
    print(json.dumps(receipt, sort_keys=True))
    return 0 if clear else 1


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('run', 'readback'):
        raise SystemExit('usage: python3 -I -B supervisor.py run|readback')
    raise SystemExit(run_once() if sys.argv[1] == 'run' else readback())
