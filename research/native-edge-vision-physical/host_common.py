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

from vision_support import checked_issue, checked_book, checked_qualification, prepare_bytes, vision_terminal

SPEC = __VISION_TICKET__
TAG = SPEC['tag']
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
PREVIOUS_RELEASE=SPEC['previous']
PREVIOUS_ROW=SPEC['previous_sha']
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
    checked_issue(issue,SPEC)
    require(issue['model']['path']==str(MODEL) and len(issue['model']['files'])==10,'wrong model binding')
    required={'host/supervisor.py','host/worker.py','host/host_common.py','operator/vision_entry.py',
              'operator/vision_support.py','kit/channels/pilot_inputs.py','reference/wave-inputs.json','science/VISION-DEVICE.json'}
    require(required<=set(issue['files']),'missing signed vision materials')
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
    device=doc(STAGED/'science/VISION-DEVICE.json')
    for name,meta in device['files'].items():
        actual=issue['files'].get('science/'+name)
        require(actual==meta,'Root inventory differs from frozen DEVICE: '+name)
    require(sha(STAGED/'science/VISION-DEVICE.json')==issue['science_device_sha256'],'different diagnostic DEVICE')
    if 'kit_manifest_sha256' in issue:
        require(issue['kit_manifest_sha256']=='25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538','different approved source lineage')
        if 'kit/source-manifest.json' in issue['files']:
            require(sha(regular(STAGED/'kit/source-manifest.json'))==issue['kit_manifest_sha256'],'different packaged source manifest')
    for name in ('supervisor.py','worker.py','host_common.py'):
        require(sha(regular(JOB/name))==issue['files']['host/'+name]['sha256'],'host installed file differs from signed source')
    require(sha(STAGED/'science/vision-book.json')==SPEC['book'] and
            sha(STAGED/'reference/wave-inputs.json')==SPEC['source_book'],'wrong vision or base book')
    return checked_book(doc(STAGED/'science/vision-book.json'),device,SPEC)


def prepare_receipt(stage, qualified, *, export):
    """Read back the scientist's exact CLI-format bytes on the target staging disk."""
    report = qualified['raw_preflight']['prepare']
    raw = prepare_bytes(report['scientific_report'])
    checksum = hashlib.sha256(raw).hexdigest()
    require(checksum == report['scientific_sha256'], 'different complete preparation receipt')
    attempt = stage/'cpu-qualification-cedar-01'
    require(attempt.is_dir() and attempt.resolve(strict=True)==attempt, 'wrong CPU qualification directory')
    for name, data in (('prepared-inputs.json',raw),('prepared-inputs.sha256',(checksum+'  prepared-inputs.json\n').encode())):
        path = attempt/name
        if export and not present(path):
            try:
                put_bytes(path,data)
            except FileExistsError:
                pass
        require(regular(path).read_bytes()==data,'different target readback: '+name)
    return checksum


def export_prepare(issue_pin, qualified_pin):
    issue,_=verified(STAGED/'operator/ISSUE.json',issue_pin)
    checked_issue(issue,SPEC)
    qualified,_=verified(STAGED/'qualified.json',qualified_pin)
    require(qualified['ticket']==TAG and qualified['directory']==str(STAGED) and qualified['node']==NODE and
            qualified['image']==IMAGE and qualified['issue_sha256']==issue_pin and qualified['cpu_exit']==0 and
            qualified['cpu_gpu_requests']==0 and qualified['cpu_oom'] is False, 'wrong target qualification')
    checked_qualification(qualified, issue, STAGED/'science')
    return prepare_receipt(STAGED, qualified, export=True)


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
    checked_qualification(q, issue, STAGED/'science')
    prepare_receipt(STAGED, q, export=False)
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
    checked_issue(issue,SPEC)
    return vision_terminal(out,SPEC,plan)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Read back the full CPU scientific preparation on this target.")
    parser.add_argument('action', choices=('export-prepare',))
    parser.add_argument('issue_sha256')
    parser.add_argument('qualified_sha256')
    args = parser.parse_args()
    print(export_prepare(args.issue_sha256, args.qualified_sha256))
