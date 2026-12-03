"""Linux-only finite experiment child, with cleanup independent of observation IO."""
import os,signal,subprocess,time
from pathlib import Path

def birth(pid):
    try:return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
    except FileNotFoundError:return None

def run_finite_child(args,*,cwd,env,stdout,seconds,observe,record,interval=5,cleanup_seconds=10):
    started=time.time();deadline=time.monotonic()+seconds
    child=subprocess.Popen(args,cwd=cwd,env=env,stdout=stdout,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    identity=None;failure=None;timed_out=False;cleanup_errors=[];observations=0
    class DeadlineExpired(Exception):pass
    def alarm(signum,frame):raise DeadlineExpired()
    prior_handler=signal.signal(signal.SIGALRM,alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL,seconds)
        identity=birth(child.pid)
        if identity is None and child.poll() is None:raise RuntimeError('child identity unavailable')
        record({'event':'child_started','pid':child.pid,'birth':identity,'started':started})
        while child.poll() is None:
            if time.monotonic()>=deadline:timed_out=True;break
            record(observe());observations+=1
            time.sleep(max(0,min(interval,deadline-time.monotonic())))
    except DeadlineExpired:timed_out=True
    except BaseException as error:failure=repr(error)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,prior_handler)
        # No observer, log callback or NVIDIA query is needed for physical cleanup.
        for sig in (signal.SIGTERM,signal.SIGKILL):
            if child.poll() is not None:break
            try:
                if identity is not None and birth(child.pid)==identity:os.killpg(child.pid,sig)
                else:cleanup_errors.append('original child identity not provable; no signal sent')
            except BaseException as error:cleanup_errors.append(repr(error))
            try:child.wait(timeout=cleanup_seconds)
            except subprocess.TimeoutExpired:pass
            except BaseException as error:cleanup_errors.append(repr(error))
    exit_code=child.poll()
    return {'pid':child.pid,'birth':identity,'started':started,'ended':time.time(),'exit_code':exit_code,'timed_out':timed_out,'observer_or_record_failure':failure,'cleanup_errors':cleanup_errors,'observations':observations,'settlement':'EXITED_AND_REAPED' if exit_code is not None else 'UNKNOWN','deadline_seconds':seconds,'cleanup_seconds_per_signal':cleanup_seconds}
