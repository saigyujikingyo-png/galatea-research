"""Build one clean vision payload from the signed scientific release and checked-out Git source."""
import argparse
import json
from pathlib import Path
from pprint import pformat
import re
import sys

from tickets import MODEL_ISSUE, SCIENCE, SOURCE_BOOK, ticket
from vision_support import PREPARE_SOURCE, checked_book, prepare_content_sha

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'native-kv-diagnostic-physical'
sys.path.insert(0,str(BASE))
from pack_diagnostic import committed_file, read_members
from pack_physical import CEDAR, GPU, IMAGE, KIT_MANIFEST, REFERENCE_FILES, check, checked, encoded, git_bytes, record, sha, zipped

HOST_BASE='native-kv-diagnostic-b-w02-r01'


def substitute(raw, old, new, count):
    check(raw.count(old)==count, 'unexpected source template: '+old.decode())
    return raw.replace(old,new)


def build(args):
    spec=ticket(args.kind)
    commit=args.commit
    check(re.fullmatch('[a-f0-9]{40}',commit) and git_bytes(HERE,'rev-parse',commit+'^{tree}').decode().strip()==args.tree,
          'wrong physical Git identity')
    for root,names in ((HERE,('tickets.py','vision_support.py','vision_entry.py','host_common.py','pack_vision.py','vision_ledger.py','RUN.md')),
                       (BASE,('pack_diagnostic.py','ticket.py','host/supervisor.py','host/worker.py')),
                       (BASE.parent/'native-kv-physical',('pack_physical.py','ledger_readback.py'))):
        for name in names:
            committed_file(root,commit,name)
    manifest=json.loads(checked(args.science/'MANIFEST.json',SCIENCE))
    check(manifest['zero_updates'] is True and manifest[args.kind+'_max_requests']==spec['maximum'],
          'wrong scientific scope')
    catalog=read_members(args.science,manifest['files'])
    spec.update(manifest=SCIENCE, contract=sha(catalog['README.md']),
                device=sha(catalog[args.kind+'/VISION-DEVICE.json']))
    science_commit=manifest['git_commit']
    check(re.fullmatch('[0-9a-f]{40}',science_commit) and
          git_bytes(HERE,'rev-parse',science_commit+'^{tree}').decode().strip()==manifest['git_tree'] and
          git_bytes(HERE,'show',science_commit+':research/gemma4-edge-image-embeds/vision_wave.py')
          ==catalog[args.kind+'/vision_wave.py'], 'scientific source differs from registered Git identity')
    prepare_program=catalog['source/check_vision_prepare.py']
    check(prepare_program==git_bytes(HERE,'show',science_commit+':research/gemma4-edge-image-embeds/check_vision_prepare.py'),
          'different frozen preparation program')
    reference_report=catalog['cpu/'+args.kind+'-prepared.json']
    spec.update(prepare_source=sha(prepare_program), prepare_content=prepare_content_sha(json.loads(reference_report)))
    area=args.science/args.kind
    dbytes=checked(area/'VISION-DEVICE.json',spec['device'])
    device=json.loads(dbytes)
    common={'event.png','native_gate.py','projected_input.py','vision-book.json','vision_book.py','vision_verify.py','vision_wave.py','vision_worker.py'}
    approved=common|({'full-280.safetensors','crop-280.safetensors'} if args.kind=='parity' else set())
    check(set(device['files'])==approved and {p.name for p in area.iterdir()}==approved|{'VISION-DEVICE.json'},'uncatalogued device file')
    files={'science/'+name:data for name,data in read_members(area,device['files']).items()}
    files['science/VISION-DEVICE.json']=dbytes
    for name,data in files.items():
        check(data==catalog[args.kind+'/'+name.removeprefix('science/')],'device differs from complete manifest')
    raw_book=files['science/vision-book.json']
    check(sha(raw_book)==spec['book'],'different book')
    checked_book(json.loads(raw_book),device,spec)
    if args.kind=='parity':
        check(args.edge_return is not None and sha((args.edge_return/'result.json').read_bytes())==device['edge_receipt_sha256'],'missing original RTX receipt')
        for item in device['edge']:
            check((args.edge_return/item['file']).read_bytes()==files['science/'+item['file']],'different original RTX tensor')
    else:
        check(args.edge_return is None,'refresh bundle does not consume edge projections')
    prior=json.loads(checked(args.model_issue,MODEL_ISSUE))
    check(prior['image']==IMAGE and prior['model']['revision']=='a19cfe00be84568a6867111c9a68c9c44fdcffe6' and len(prior['model']['files'])==10,'wrong model')
    files['reference/wave-inputs.json']=checked(args.source_book,SOURCE_BOOK)
    files[PREPARE_SOURCE]=prepare_program
    kit=json.loads(checked(args.reference/'kit/source-manifest.json',KIT_MANIFEST))
    pilot='kit/channels/pilot_inputs.py'
    check(kit['files']['channels/pilot_inputs.py']['sha256']==REFERENCE_FILES[pilot],'wrong model inventory reader')
    files[pilot]=checked(args.reference/pilot,REFERENCE_FILES[pilot])
    support=committed_file(HERE,commit,'vision_support.py')
    files['operator/vision_support.py']=support
    config=pformat(spec,width=100,sort_dicts=True).encode()
    entry=substitute(committed_file(HERE,commit,'vision_entry.py'),b'__VISION_TICKET__',config,1)
    files['operator/vision_entry.py']=substitute(entry,b'__VISION_SUPPORT_SHA256__',sha(support).encode(),1)
    host=substitute(committed_file(HERE,commit,'host_common.py'),b'__VISION_TICKET__',config,1)
    # The already verified three-file host bootstrap imports no helper from the staging directory.
    files['host/host_common.py']=substitute(host,b'from vision_support import checked_issue, checked_book, checked_qualification, prepare_bytes, vision_terminal',support,1)
    files['host/supervisor.py']=substitute(committed_file(BASE,commit,'host/supervisor.py'),HOST_BASE.encode(),spec['tag'].encode(),3)
    worker=committed_file(BASE,commit,'host/worker.py')
    worker=substitute(worker,b"IMAGE,'-B','/operator/diagnostic_entry.py'",b"IMAGE,'-I','-B','/operator/vision_entry.py'",1)
    files['host/worker.py']=substitute(worker,b'/science/wave-inputs.json',b'/science/vision-book.json',1)
    run=committed_file(HERE,commit,'RUN.md').decode()
    protocol = ("单图与双图各有三次像素、两次本机投影回填、一次原 RTX 回填。冻结程序核原位置、每图各自掩码及挂入张量。回填禁塔、池化与投影，每行保存原生和采样两张完整词表。"
                if args.kind=="parity" else
                "70、140、280 三档分别配 251、308、443 位等长纯文本。六格各一行预热、十行测量。每行回原始阶段时钟、传输字节、实发首词和回复，词表计算段计时随本行交回。")
    for name,value in {'PROTOCOL':protocol,'TAG':spec['tag'],'BODY':spec['body'],'KIND':args.kind,'ROWS':str(spec['maximum']),
                       'BOOK':spec['book'],'DEVICE':spec['device'],'PREVIOUS':str(spec['previous']),'PREVIOUS_SHA':spec['previous_sha']}.items():
        run=run.replace('__'+name+'__',value)
    run=run.encode()
    issue=dict(ticket=spec['tag'],issuer='Galatea Ubuntu Root',launcher='Cedar',launcher_thread=CEDAR,ledger_writer='Claude',
               image=IMAGE,node='compute-3188.example.invalid',gpu_uuid_sha256=GPU,model=prior['model'],previous_model_issue_sha256=MODEL_ISSUE,
               reservation_text=spec['body'],window_minutes=30,minimum_start_seconds=360,return_reserve_seconds=90,
               group_min_remaining_seconds=120,group_size=6,max_requests=spec['maximum'],reserve_mib=12288,weight_updates=0,
               minimum_previous_release_number=spec['previous'],minimum_previous_release_sha256=spec['previous_sha'],
               science_kind=args.kind,input_book_sha256=spec['book'],source_book_sha256=SOURCE_BOOK,
               science_device_sha256=spec['device'],science_manifest_sha256=spec['manifest'],science_contract_sha256=spec['contract'],
               science_prepare_sha256=spec['prepare_source'],science_prepare_content_sha256=spec['prepare_content'],
               science_prepare_reference_sha256=sha(reference_report),science_source_commit=manifest['git_commit'],science_source_tree=manifest['git_tree'],
               edge_receipt_sha256=device['edge_receipt_sha256'],science_cpu_receipt_sha256=sha(catalog['CPU-RECEIPT.json']),
               git_commit=commit,git_tree=args.tree,kit_manifest_sha256=KIT_MANIFEST,
               files={name:record(data) for name,data in sorted(files.items())})
    issue_raw=encoded(issue)
    files['operator/ISSUE.json']=issue_raw
    archive=zipped(files)
    name=spec['tag']+'.zip'
    release={k:issue[k] for k in ('ticket','git_commit','git_tree','science_kind','input_book_sha256','source_book_sha256',
                                   'science_manifest_sha256','science_contract_sha256','science_device_sha256','edge_receipt_sha256')}
    release.update(archive=name,archive_sha256=sha(archive),issue_sha256=sha(issue_raw),run_sha256=sha(run),bytes=len(archive),members=len(files))
    args.out.mkdir(mode=0o700,exist_ok=False)
    for key,data in ((name,archive),('ISSUE.json',issue_raw),('vision-book.json',raw_book),('RUN.md',run),('release.json',encoded(release))):
        with (args.out/key).open('xb') as f:
            f.write(data)
        checked(args.out/key,sha(data))
    return release


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind',choices=['parity','refresh'],required=True)
    for key in ('reference','science','model-issue','source-book','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--edge-return',type=Path)
    for key in ('commit','tree'):
        ap.add_argument('--'+key,required=True)
    print(json.dumps(build(ap.parse_args()),sort_keys=True))
