"""Host-only contract checks. No torch, CUDA probe, model loading, or scientific guard."""
import datetime as dt
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import subprocess
import zipfile
from uuid import UUID as ParseUUID

TAG='native-kv-ladder-b-w01-r01'
OWNER='Cedar'
OWNER_THREAD='deployment-ebc25987700d'
LEDGER_WRITER='Claude'
NODE='compute-3188.example.invalid'
GPU_UUID='GPU-REPLACE-2515FB'
GPU_SHA='cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077'
IMAGE='sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2'
INPUT_SHA='d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995'
BODY=('Native KV ladder on public inputs. One frozen engine and one physical run. '
      'Up to 208 single-token requests. Zero updates. Sole launcher Cedar. Ledger writer Claude.')
AI=Path('site-data/project')
JOB=AI/TAG/'physical-01'
STAGED=AI/(TAG+'-inputs')/'prepare-01'
MODEL=AI/'dual-gemma-native-pair-decomp-r02/model-view'
ARMS={'capture':8,'stock':32,'repeat':32,'self_feed':8,'C0':32,'L0':32,'L1':32,'L2':32}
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
    require(issue['reservation_text']==BODY and type(issue['window_minutes']) is int and issue['window_minutes']==45 and
            issue['reserve_mib']==12288 and issue['max_requests']==208 and issue['input_book_sha256']==INPUT_SHA,
            'wrong signed ticket/window/budget')
    require(issue['return_reserve_seconds']==90 and issue['minimum_start_seconds']==600 and
            issue['arm_min_remaining_seconds']=={'L0':300,'L1':300,'L2':300},'different Root time limits')
    require(digest(issue['science_device_sha256']) and digest(issue['science_contract_sha256']),'missing scientific identity')
    require(issue['model']['path']==str(MODEL) and len(issue['model']['files'])==10,'wrong model binding')
    required={'host/supervisor.py','host/worker.py','host/host_common.py','operator/ladder_entry.py',
              'science/DEVICE.json','science/wave-inputs.json','science/first_wave.py','science/worker.py',
              'science/native_attention.py','science/native_gate.py','science/event.png','kit/channels/pilot_worker.py',
              'kit/channels/pilot_inputs.py','reference/content_native.py','reference/fixed_o300_records.py'}
    require(required<=set(issue['files']),'missing required signed material')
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
    require(sha(STAGED/'science/DEVICE.json')==issue['science_device_sha256'] and
            sha(STAGED/'science/wave-inputs.json')==issue['input_book_sha256'],'different DEVICE/book')
    if 'kit_manifest_sha256' in issue:
        require(issue['kit_manifest_sha256']=='25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538','different approved source lineage')
        if 'kit/source-manifest.json' in issue['files']:
            require(sha(regular(STAGED/'kit/source-manifest.json'))==issue['kit_manifest_sha256'],'different packaged source manifest')
    for name in ('supervisor.py','worker.py','host_common.py'):
        require(sha(regular(JOB/name))==issue['files']['host/'+name]['sha256'],'host installed file differs from signed source')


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
    require(end-start==dt.timedelta(minutes=45),'not a 45 minute lease')
    row=f"{lease['utc']} RESERVED until {lease['until']} | {BODY} | Spark B | {TAG}"
    require(lease['row']==row and row.count('|')==3 and '\n' not in row and '\r' not in row and
            hashlib.sha256(row.encode()).hexdigest()==lease['row_sha256']==p['ROW'],'wrong literal Windows row or separate row SHA')
    require(type(lease['number']) is int and type(lease['previous_release_number']) is int and
            lease['number']>lease['previous_release_number']>0 and digest(lease['previous_release_sha256']) and
            digest(lease['book_before_sha256']) and digest(lease['book_after_sha256']) and
            lease['book_before_sha256']!=lease['book_after_sha256'],'invalid predecessor/ledger readback')
    bindings={'package_sha256':p['PACKAGE'],'issue_sha256':p['ISSUE'],'input_book_sha256':issue['input_book_sha256'],
              'science_device_sha256':issue['science_device_sha256'],'qualified_sha256':p['QUALIFIED'],
              'admission_sha256':p['ADMISSION'],'admission_receipt_sha256':p['ADMISSION_RECEIPT']}
    require(all(lease.get(k)==v for k,v in bindings.items()),'lease binds different current materials')
    require(lease['validated_parameters']['MODEL']==issue['model'],'lease model differs from ISSUE')
    q,_=verified(STAGED/'qualified.json',p['QUALIFIED'])
    require(q['ticket']==TAG and q['node']==NODE and q['image']==IMAGE and q['gpu_uuid']==GPU_UUID and
            q['directory']==str(STAGED) and type(q['cpu_exit']) is int and q['cpu_exit']==0 and
            type(q['cpu_gpu_requests']) is int and q['cpu_gpu_requests']==0 and digest(q['cpu_cid']),'invalid CPU qualification')
    require(all(q.get(k)==bindings[k] for k in ('package_sha256','issue_sha256','input_book_sha256','science_device_sha256')) and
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
    if check_material:material(issue,p)
    if active:require(start<=now()<end and not present(JOB/'STOP'),'outside window or STOP')
    return {'issue':issue,'pins':p,'lease':lease,'lease_raw':raw,'lease_sha256':p['LEASE']}


def verify_journal(out,book,driver=None,device=None):
    """Unscored host provenance/count checks only; no tensor loader or numeric gate."""
    driver=Path(driver) if driver is not None else STAGED/'science/first_wave.py'
    device=doc(STAGED/'science/DEVICE.json') if device is None else device
    constants={}
    for statement in ast.parse(driver.read_text()).body:
        if isinstance(statement,ast.Assign):
            for target in statement.targets:
                if isinstance(target,ast.Name) and target.id=='SELF_FEED_IDS':constants['self_feed']=ast.literal_eval(statement.value)
    self_ids=constants['self_feed']
    require(len(self_ids)==8 and len(set(self_ids))==8 and
            hashlib.sha256(('\n'.join(self_ids)+'\n').encode()).hexdigest()==device['input']['self_feed_ids_sha256'],
            'self-feed panel differs from formal r02')
    expected_capture=book['capture'];questions={row['id']:row for row in book['questions']}
    plan=[('capture',row['event']) for row in expected_capture.values()]
    for row_id in questions:plan.extend([('stock',row_id),('repeat',row_id)])
    plan += [('self_feed',row_id) for row_id in self_ids]
    for arm in ('C0','L0','L1','L2'):plan.extend((arm,row_id) for row_id in questions)
    require(len(plan)==208,'formal driver request matrix differs')
    counts={arm:0 for arm in ARMS};returned={arm:0 for arm in ARMS}
    pending={};seen=set();uids=set();nonces=set();mapping=[];errors=[]
    path=out/'receipts.jsonl'
    if not path.is_file():return {'outcome':'interrupted','engineering_complete':False,'requests':0,'returned':0,'outstanding':[], 'errors':['no receipts.jsonl'],'counts':counts,'returned_counts':returned,'uid_mapping':[]}
    for line_number,line in enumerate(path.read_text().splitlines(),1):
        try:
            rec=json.loads(line)
            if 'request' not in rec and 'returned' not in rec:continue
            require(('request' in rec)!=('returned' in rec),'ambiguous receipt kind')
            arm,row_id,event=rec['arm'],rec['row_id'],rec['event'];key=(arm,row_id)
            require(arm in ARMS and isinstance(row_id,str) and re.fullmatch(r'[A-Za-z0-9_.-]+',row_id),'invalid arm/row id')
            source=expected_capture[row_id] if arm=='capture' else questions[row_id]
            require(source['event']==event,'event differs from signed input')
            if 'request' in rec:
                require(key not in seen and not pending,'duplicate or overlapping actual request intent')
                require(sum(counts.values())<len(plan) and key==plan[sum(counts.values())],'request order differs from frozen r02 driver')
                require(isinstance(rec['uid'],str) and rec['uid'] and rec['uid'] not in uids and
                        isinstance(rec['nonce'],str) and rec['nonce'] and rec['nonce'] not in nonces,'reused UID/nonce')
                require(counts[arm]<ARMS[arm] and sum(counts.values())<208,'request budget exceeded')
                if arm!='capture':require(returned['capture']==8,'business before eight events captured')
                if arm=='C0':require(returned['self_feed']==8,'C0 before all eight self feeds')
                if arm in ('L0','L1','L2'):require(returned['C0']==32,'ladder before full C0 readback')
                if arm in ('L1','L2'):require(returned['L0']==32,'higher ladder before full L0')
                if arm=='L2':require(returned['L1']==32,'L2 before full L1')
                pending[key]=rec;seen.add(key);uids.add(rec['uid']);nonces.add(rec['nonce']);counts[arm]+=1
            else:
                require(key in pending,'returned without matching intent')
                req=pending[key]
                require(req['event']==event and req['nonce']==rec['nonce'],'returned provenance differs')
                client=req['uid'];backend=rec['worker_uid']
                require(rec['uid']==client and isinstance(backend,str) and
                        (backend==client or backend.startswith(client+'-')),'backend/client UID relation differs')
                require(type(rec['argmax']) is int and 0<=rec['argmax']<262144 and digest(rec['sha256']),'invalid actual returned token/hash')
                filename=('c0' if arm=='C0' else arm)+'-'+row_id+'.pt'
                require(sha(regular(out/filename))==rec['sha256'],'actual tensor file SHA differs')
                mapping.append({'arm':arm,'row_id':row_id,'client_uid':client,'worker_uid':backend})
                returned[arm]+=1;del pending[key]
        except (RuntimeError,KeyError,ValueError,TypeError,OSError) as exc:
            errors.append({'line':line_number,'failure':str(exc)});break
    status=doc(out/'wave-status.json') if (out/'wave-status.json').is_file() else {'outcome':'interrupted'}
    outcome=status.get('outcome');n=sum(counts.values());nr=sum(returned.values())
    valid=not errors and not pending and n==nr
    if outcome!='interrupted':
        valid=valid and status.get('intents')==n and status.get('returned')==nr
    if outcome=='complete':valid=valid and n==208 and counts==ARMS
    elif outcome=='boundary_stop':valid=valid and n in (112,144,176)
    elif outcome=='numerical_stop':valid=valid and (n==112 or 113<=n<=144)
    elif outcome=='interrupted':valid=False
    else:errors.append('unknown wave outcome');valid=False
    if valid and outcome in ('complete','boundary_stop','numerical_stop'):
        c0=doc(out/'c0.json')
        valid=type(c0['pass']) is bool and c0['measured']==32 and c0['planned']==32 and len(c0['rows'])==32
        valid=valid and status.get('c0_pass')==c0['pass']
        if n==112 and outcome=='numerical_stop':valid=valid and c0['pass'] is False
        else:valid=valid and c0['pass'] is True
        if n>112:
            l0=doc(out/'l0.json')
            measured=min(32,n-112)
            valid=valid and l0['measured']==measured and l0['planned']==32 and len(l0['rows'])==measured
            valid=valid and type(l0['pass']) is bool and status.get('l0_pass')==l0['pass']
            if outcome=='numerical_stop':valid=valid and l0['pass'] is False and l0.get('failed_row')==plan[n-1][1]
            else:valid=valid and l0['pass'] is True
    if n>=112:
        valid=valid and all(returned[k]==ARMS[k] for k in ('capture','stock','repeat','self_feed','C0'))
    if outcome in ('boundary_stop','complete'):
        valid=valid and all(counts[k] in (0,ARMS[k]) for k in ('L0','L1','L2'))
    return {'outcome':outcome,'engineering_complete':bool(valid),'requests':n,'returned':nr,
            'counts':counts,'returned_counts':returned,'outstanding':[list(k) for k in pending],
            'errors':errors,'uid_mapping':mapping,'scope':'metadata and raw file SHA only; numeric gates/tensor fields belong to signed science/operator'}
