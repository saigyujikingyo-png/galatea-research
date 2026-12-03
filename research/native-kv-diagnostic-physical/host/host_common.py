"""Host-only contract checks. No torch, CUDA probe, model loading, or scientific guard."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import subprocess
import zipfile
from uuid import UUID as ParseUUID

TAG='native-kv-diagnostic-b-w02-r01'
OWNER='Cedar'
OWNER_THREAD='deployment-ebc25987700d'
LEDGER_WRITER='Claude'
NODE='compute-3188.example.invalid'
GPU_UUID='GPU-REPLACE-2515FB'
GPU_SHA='cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077'
IMAGE='sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2'
AI=Path('site-data/project')
JOB=AI/TAG/'physical-01'
STAGED=AI/(TAG+'-inputs')/'prepare-01'
MODEL=AI/'dual-gemma-native-pair-decomp-r02/model-view'
BODY="Native KV first-block diagnostic on public inputs. One cold and five warm ordinary forwards, one self-feed and one marker. Up to 8 single-token requests. Zero updates. Sole launcher Cedar. Ledger writer Claude."
PREVIOUS_RELEASE=2735
PREVIOUS_ROW="3e6ee2551cf26c30e65655e200c0a623e30c87a93048d0419a24b97283907085"
ARM_SEQUENCE=("trace_plain_cold",) + ("trace_plain_warm",) * 5 + ("trace_self", "trace_marker")
ARMS={arm:ARM_SEQUENCE.count(arm) for arm in ARM_SEQUENCE}
BUDGETS={"trace_plain_cold":1,"trace_plain_warm":6,"trace_self":7,"trace_marker":8}
UTC_PATTERN=r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)'
PIN_NAMES=('ISSUE','PACKAGE','ROW','LEASE','QUALIFIED','ADMISSION','ADMISSION_RECEIPT')
CONSUMED=('worker-once.json','host-child.json','host-exit.json','stdout.log','stderr.log',
          'business-terminal.json','wave-receipt.json','raw-files.json','raw-return.tar','raw-archive.json',
          'clearance.json','supervisor-stop-request.json','supervisor-wait-unknown.json','wave','stages')


def require(ok,reason):
    if not ok:raise RuntimeError(reason)


def now():return dt.datetime.now(dt.timezone.utc)


def digest(s):return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def doc(path):return json.loads(Path(path).read_bytes())


def present(path):return os.path.lexists(path)


def regular(path):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.resolve(strict=True)==path,'noncanonical input: '+str(path))
    return path


def sync_directory(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def put(path,data):
    with Path(path).open('x') as f:
        json.dump(data,f,indent=2,sort_keys=True);f.flush();os.fsync(f.fileno())
    sync_directory(Path(path).parent)


def put_bytes(path,raw):
    with Path(path).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    sync_directory(Path(path).parent)


def run(*args,timeout=25):return subprocess.check_output(args,text=True,timeout=timeout).strip()


def clock(value):
    require(isinstance(value,str) and re.fullmatch(UTC_PATTERN,value),'invalid Windows UTC timestamp')
    parsed=dt.datetime.fromisoformat(value)
    require(parsed.utcoffset()==dt.timedelta(0),'non-UTC timestamp')
    return parsed


def pins():
    result={name:os.environ.get('LADDER_'+name+'_SHA256') for name in PIN_NAMES}
    require(all(digest(v) for v in result.values()),'all Root/external SHA pins are required; never self-approve current bytes')
    return result


def verified(path,expected):
    raw=regular(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==expected,'external SHA mismatch: '+str(path))
    return json.loads(raw),raw


def node_identity():
    require(os.environ.get('CEDAR_OPERATOR')==OWNER and os.environ.get('CEDAR_OWNER_THREAD')==OWNER_THREAD,
            'Cedar and the named owner thread only')
    require(os.getuid()==1000 and socket.gethostname()==NODE,'wrong actual host/account')
    require(JOB.resolve(strict=True)==JOB and STAGED.resolve(strict=True)==STAGED,'wrong physical/staging root')


def issue_only():
    p=pins();issue,raw=verified(STAGED/'operator/ISSUE.json',p['ISSUE'])
    require(regular(STAGED/'ISSUE.json').read_bytes()==raw,'control ISSUE is not byte-identical')
    require(issue['ticket']==TAG and issue['node']==NODE and issue['image']==IMAGE and
            issue['gpu_uuid_sha256']==GPU_SHA and issue['launcher']==OWNER and
            issue['launcher_thread']==OWNER_THREAD and issue['ledger_writer']==LEDGER_WRITER,'wrong signed operator/device')
    require(issue['minimum_previous_release_number']==PREVIOUS_RELEASE and
            issue['minimum_previous_release_sha256']==PREVIOUS_ROW,'different signed predecessor floor')
    body=issue['reservation_text']
    require(isinstance(body,str) and body==BODY and all(c not in body for c in '|\r\n'),'invalid Root literal reservation text')
    require(type(issue['window_minutes']) is int and issue['window_minutes']==30 and
            issue['reserve_mib']==12288 and issue['max_requests']==len(ARM_SEQUENCE) and issue['weight_updates']==0 and
            issue['request_budgets']==BUDGETS,'wrong diagnostic ticket/window/budget/update bound')
    require(issue['return_reserve_seconds']==90 and
            type(issue['minimum_start_seconds']) is int and issue['minimum_start_seconds']==360 and
            issue['arm_min_remaining_seconds']=={'trace_self':120,'trace_marker':120},'different diagnostic time limits')
    if 'input_book_sha256' in issue:require(digest(issue['input_book_sha256']),'invalid diagnostic input identity')
    require(digest(issue['science_device_sha256']) and digest(issue['science_contract_sha256']),'missing scientific identity')
    require(issue['model']['path']==str(MODEL) and len(issue['model']['files'])==10,'wrong model binding')
    required={'host/supervisor.py','host/worker.py','host/host_common.py',
              'operator/diagnostic_entry.py','science/DEVICE.json'}
    require(required<=set(issue['files']),'missing required signed material')
    require({'science/diag_plan.py','science/trace_worker.py','science/trace_first_block.py','science/trace_plan.py','science/trace_wave.py',
             'science/native_attention.py','science/native_gate.py','science/event.png','science/wave-inputs.json'}<=set(issue['files']),'missing diagnostic clean files')
    require('operator/ISSUE.json' not in issue['files'],'ISSUE must not self-reference')
    for name,meta in issue['files'].items():
        part=PurePosixPath(name)
        require(not part.is_absolute() and '..' not in part.parts and str(part)==name and '\\' not in name and
                part.parts[0] in ('science','operator','host','kit','reference') and
                type(meta['bytes']) is int and meta['bytes']>=0 and digest(meta['sha256']),'unsafe signed material name/metadata')
    return issue,raw,p


def material(issue,p):
    package=regular(STAGED/(TAG+'.zip'))
    require(sha(package)==p['PACKAGE'],'wrong Root physical ZIP')
    release=doc(regular(STAGED/'release.json'))
    require(release.get('archive')==TAG+'.zip' and release.get('archive_sha256')==p['PACKAGE'] and
            release.get('issue_sha256')==p['ISSUE'] and release.get('bytes')==package.stat().st_size,'wrong external release binding')
    with zipfile.ZipFile(package) as z:
        names=[x.filename for x in z.infolist() if not x.is_dir()]
        require(len(names)==len(set(names)) and set(names)==set(issue['files'])|{'operator/ISSUE.json'},'ZIP members differ from signed inventory')
        require(z.read('operator/ISSUE.json')==regular(STAGED/'operator/ISSUE.json').read_bytes(),'ZIP ISSUE differs')
        for name,meta in issue['files'].items():
            path=regular(STAGED/name)
            require(path.stat().st_size==meta['bytes'] and sha(path)==meta['sha256'] and
                    hashlib.sha256(z.read(name)).hexdigest()==meta['sha256'],'signed material differs: '+name)
    actual=set()
    for directory in ('science','operator','host','kit','reference'):
        for path in (STAGED/directory).rglob('*'):
            require(not path.is_symlink(),'symlink in read-only materials')
            if path.is_file():actual.add(path.relative_to(STAGED).as_posix())
    require(actual==set(issue['files'])|{'operator/ISSUE.json'},'unsigned file in import/mount closure')
    device=doc(STAGED/'science/DEVICE.json')
    for name,meta in device['files'].items():
        actual=issue['files'].get('science/'+name)
        require(actual==meta,'Root inventory differs from frozen DEVICE: '+name)
    require(sha(STAGED/'science/DEVICE.json')==issue['science_device_sha256'],'different diagnostic DEVICE')
    if 'kit_manifest_sha256' in issue:
        require(issue['kit_manifest_sha256']=='25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538','different approved source lineage')
        if 'kit/source-manifest.json' in issue['files']:
            require(sha(regular(STAGED/'kit/source-manifest.json'))==issue['kit_manifest_sha256'],'different packaged source manifest')
    for name in ('supervisor.py','worker.py','host_common.py'):
        require(sha(regular(JOB/name))==issue['files']['host/'+name]['sha256'],'host installed file differs from signed source')
    return diagnostic_plan(issue,device)


def diagnostic_plan(issue,device):
    plan=device['order']
    require(device['ticket']=='native-kv-diagnostic-02' and device['rpc']=='native_trace' and
            device['worker']=='trace_worker.TraceWorker' and device['entry']=='trace_wave.evaluate' and
            device['maximum_requests']==issue['max_requests']==len(ARM_SEQUENCE),'different diagnostic scientific ABI/cap')
    require(device['inputs_sha256']==issue['input_book_sha256'] and
            sha(regular(STAGED/'science/wave-inputs.json'))==issue['input_book_sha256'],'different diagnostic inputs')
    require(isinstance(plan,list) and len(plan)==len(ARM_SEQUENCE) and [r['index'] for r in plan]==list(range(len(plan))) and
            [r['arm'] for r in plan]==list(ARM_SEQUENCE) and len({r['row_id'] for r in plan})==len(plan) and
            all(isinstance(r['row_id'],str) and re.fullmatch(r'[A-Za-z0-9_-]+',r['row_id']) and
                isinstance(r['source_id'],str) and r['source_id'] for r in plan),'diagnostic order/unique row IDs not frozen')
    return plan


def guard(*,active=True,archived=False,check_material=True):
    node_identity();issue,issue_raw,p=issue_only()
    require(not archived or not active,'archived lease only supports readback')
    lease_path=JOB/('lease-pinned.json' if archived else 'lease.json')
    lease,raw=verified(lease_path,p['LEASE'])
    witness=doc(regular(JOB/('supervisor-once.json' if archived else 'lease-witness.json')))
    require(witness.get('ticket')==TAG and witness.get('lease_sha256')==p['LEASE'] and
            witness.get('row_sha256')==p['ROW'],'lease external witness differs')
    require(lease['ticket']==TAG and lease['node']==NODE and lease['owner']==OWNER and
            lease['owner_thread']==OWNER_THREAD and lease['ledger_writer']==LEDGER_WRITER and
            lease['physical_directory']==str(JOB),'wrong actual lease owner/root')
    uuid=str(ParseUUID(lease['gpu_uuid'].lower().removeprefix('gpu-')))
    require(hashlib.sha256(uuid.encode('ascii')).hexdigest()==GPU_SHA and 'GPU-'+uuid==GPU_UUID,'wrong lease GPU')
    start,end=clock(lease['utc']),clock(lease['until'])
    require(end-start==dt.timedelta(minutes=issue['window_minutes']),'lease differs from signed <=30 minute window')
    row=f"{lease['utc']} RESERVED until {lease['until']} | {issue['reservation_text']} | Spark B | {TAG}"
    require(lease['row']==row and row.count('|')==3 and '\n' not in row and '\r' not in row and
            hashlib.sha256(row.encode()).hexdigest()==lease['row_sha256']==p['ROW'],'wrong literal Windows row or separate row SHA')
    require(type(lease['number']) is int and type(lease['previous_release_number']) is int and
            lease['number']>lease['previous_release_number']>=PREVIOUS_RELEASE and digest(lease['previous_release_sha256']) and
            (lease['previous_release_number']!=PREVIOUS_RELEASE or lease['previous_release_sha256']==PREVIOUS_ROW) and
            digest(lease['book_before_sha256']) and digest(lease['book_after_sha256']) and
            lease['book_before_sha256']!=lease['book_after_sha256'],'invalid predecessor/ledger readback')
    bindings={'package_sha256':p['PACKAGE'],'issue_sha256':p['ISSUE'],
              'science_device_sha256':issue['science_device_sha256'],'qualified_sha256':p['QUALIFIED'],
              'admission_sha256':p['ADMISSION'],'admission_receipt_sha256':p['ADMISSION_RECEIPT']}
    if 'input_book_sha256' in issue:bindings['input_book_sha256']=issue['input_book_sha256']
    require(all(lease.get(k)==v for k,v in bindings.items()),'lease binds different current materials')
    require(lease['validated_parameters']['MODEL']==issue['model'],'lease model differs from ISSUE')
    q,_=verified(STAGED/'qualified.json',p['QUALIFIED'])
    require(q['ticket']==TAG and q['node']==NODE and q['image']==IMAGE and q['gpu_uuid']==GPU_UUID and
            q['directory']==str(STAGED) and type(q['cpu_exit']) is int and q['cpu_exit']==0 and
            type(q['cpu_gpu_requests']) is int and q['cpu_gpu_requests']==0 and digest(q['cpu_cid']),'invalid CPU qualification')
    require(all(q.get(k)==bindings[k] for k in ('package_sha256','issue_sha256','science_device_sha256')+ (('input_book_sha256',) if 'input_book_sha256' in issue else ())) and
            q['parameters']['MODEL']==issue['model'],'qualified differs from current ISSUE/materials')
    a,_=verified(STAGED/'admission.json',p['ADMISSION'])
    ar,_=verified(STAGED/'admission-receipt.json',p['ADMISSION_RECEIPT'])
    require(a['ticket']==ar['ticket']==TAG and a['node']==ar['node']==NODE and a['gpu_uuid']==GPU_UUID and
            a['image']==IMAGE and start<=clock(a['utc'])<end,'admission not under this RESERVED')
    require(type(a['cuda_free_bytes']) is int and type(a['cuda_total_bytes']) is int and
            a['cuda_total_bytes']>=a['cuda_free_bytes']>=12288*1024**2 and
            set(a['host_kib'])=={'MemFree','MemAvailable','Cached'} and
            all(type(v) is int and v>=0 for v in a['host_kib'].values()),'invalid protected actual memory admission')
    require(digest(ar['cid']) and type(ar['exit']) is int and ar['exit']==0 and ar['oom'] is False and
            ar['admission_sha256']==p['ADMISSION'],'invalid external admission container receipt')
    plan=material(issue,p) if check_material else None
    if active:require(start<=now()<end and not present(JOB/'STOP'),'outside window or STOP')
    return {'issue':issue,'pins':p,'lease':lease,'lease_raw':raw,'lease_sha256':p['LEASE'],'request_plan':plan}


def verify_journal(out,issue,plan):
    """Diagnostic provenance/quantity check. No tensor score or numeric-gate computation."""
    limits=issue['request_budgets'];maximum=issue['max_requests']
    require(plan is not None and len(plan)==maximum,'verified DEVICE diagnostic order is required')
    expected=[(row['arm'],row['row_id']) for row in plan]
    counts={arm:0 for arm in ARMS};returned={arm:0 for arm in ARMS}
    pending={};seen_rows=set();uids=set();nonces=set();mapping=[];errors=[]
    path=out/'receipts.jsonl'
    if not path.is_file():return {'outcome':'interrupted','engineering_complete':False,'requests':0,'returned':0,
        'max_requests':maximum,'counts':counts,'returned_counts':returned,'outstanding':[],
        'errors':['no diagnostic receipts.jsonl'],'uid_mapping':[]}
    for line_number,line in enumerate(path.read_text().splitlines(),1):
        try:
            rec=json.loads(line)
            if 'request' not in rec and 'returned' not in rec:continue
            require(('request' in rec)!=('returned' in rec),'ambiguous receipt kind')
            arm,row_id=rec['arm'],rec['row_id'];key=(arm,row_id)
            require(arm in ARMS and isinstance(row_id,str) and re.fullmatch(r'[A-Za-z0-9_.-]+',row_id),'invalid diagnostic arm/row ID')
            if 'request' in rec:
                require(row_id not in seen_rows and not pending,'duplicate row or overlapping request')
                n=sum(counts.values())
                require(n<maximum and n<len(expected) and key==expected[n],'request differs from frozen diagnostic plan/cap')
                require(rec['index']==plan[n]['index'] and rec['source_id']==plan[n]['source_id'] and rec['event']==plan[n]['event'],'diagnostic source/index differs')
                require(isinstance(rec['nonce'],str) and re.fullmatch('[0-9a-f]{32}',rec['nonce']) and
                        rec['nonce'] not in nonces and rec['request']==arm+'-'+row_id and
                        rec['uid']=='native-trace-'+rec['request']+'-'+rec['nonce'] and rec['uid'] not in uids,'invalid/reused UID/nonce')
                pending[key]=rec;seen_rows.add(row_id);uids.add(rec['uid']);nonces.add(rec['nonce']);counts[arm]+=1
            else:
                require(key in pending,'return without current diagnostic intent')
                req=pending[key];client=req['uid'];backend=rec['worker_uid']
                require(req['index']==rec['index'] and req['source_id']==rec['source_id'],'returned source/index differs')
                require(req['nonce']==rec['nonce'] and rec['uid']==client and isinstance(backend,str) and
                        (backend==client or backend.startswith(client+'-')),'diagnostic UID/nonce relation differs')
                require(rec['returned']==req['request'] and rec.get('event')==req['event'],'diagnostic name/event differs')
                require(type(rec['argmax']) is int and 0<=rec['argmax']<262144 and digest(rec['sha256']),'invalid returned token/hash')
                name=plan[sum(returned.values())].get('file',arm+'-'+row_id+'.pt')
                require(isinstance(name,str) and re.fullmatch(r'[A-Za-z0-9_.-]+\.pt',name),'unsafe diagnostic artifact filename')
                require(sha(regular(out/name))==rec['sha256'],'diagnostic raw file SHA differs')
                mapping.append({'arm':arm,'row_id':row_id,'client_uid':client,'worker_uid':backend})
                returned[arm]+=1;del pending[key]
        except (RuntimeError,KeyError,ValueError,TypeError,OSError) as exc:
            errors.append({'line':line_number,'failure':str(exc)});break
    status=doc(out/'wave-status.json') if (out/'wave-status.json').is_file() else {'outcome':'interrupted'}
    outcome=status.get('outcome');n=sum(counts.values());nr=sum(returned.values())
    valid=not errors and not pending and n==nr
    if outcome!='interrupted':valid=valid and status.get('intents')==n and status.get('returned')==nr
    if outcome=='complete':valid=valid and n==maximum and counts==ARMS
    elif outcome=='boundary_stop':valid=valid and n in (limits['trace_plain_warm'],limits['trace_self'])
    elif outcome=='numerical_stop':valid=valid and 1<=n<=maximum
    elif outcome=='interrupted':valid=False
    else:errors.append('unknown diagnostic outcome');valid=False
    if valid:
        last=plan[n if outcome=='boundary_stop' else n-1]
        passed=nr-int(outcome=='numerical_stop')
        reports={'ordinary.json':passed>=6,'trace_self.json':passed>=7,'trace_marker.json':passed==8,
                 'downstream-failure.json':outcome=='numerical_stop'}
        valid=(status.get('arm'),status.get('row_id'))==(last['arm'],last['row_id']) and all(
            not (out/name).is_symlink() and (out/name).is_file()==wanted for name,wanted in reports.items())
        if valid and outcome=='numerical_stop':
            failure=doc(out/'downstream-failure.json')
            valid=failure.get('index')==n-1 and failure.get('arm')==last['arm']
    return {'outcome':outcome,'engineering_complete':bool(valid),'requests':n,'returned':nr,'max_requests':maximum,
        'counts':counts,'returned_counts':returned,'outstanding':[list(k) for k in pending],'errors':errors,
        'uid_mapping':mapping,'printed_status':status,
        'scope':'diagnostic metadata/raw SHA only; full first-block witnesses retained as original worker bytes'}
