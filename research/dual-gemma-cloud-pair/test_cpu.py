"""Run the ordinary two-node CLI with the released small Gemma CPU fixtures and two local stores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pair as pp
import campaign_recipe as recipe
import cloud_operator
from cloud_common import publish, read, safe_id
from cloud_stage import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('bundle','cpu-plan','cpu-sender','model','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--fixture-imports',type=Path)
    parser.add_argument('--run',default='two-node-fixture')
    a=parser.parse_args()
    run=safe_id(a.run);out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    tmp=out/'tmp';tmp.mkdir()
    for k in ('TEMP','TMP','TMPDIR'):
        os.environ[k]=str(tmp)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='-1',PYTHONIOENCODING='utf-8',
                      TORCHINDUCTOR_CACHE_DIR=str(tmp/'inductor'))
    pair=pp.HERE; op=pp.OP; b=out/'bundle';tiny=a.model.resolve();hf=a.fixture_imports
    for path in ('operator','channels','inputs','tools','plans','pair'):
        (b/path).mkdir(parents=True)
    for name in (*cloud_operator.OPERATOR_FILES,'campaign_recipe.py','requirements-packed.txt'):
        shutil.copyfile(a.bundle/'operator'/name,b/'operator'/name)
    for name in pp.FILES:
        shutil.copyfile(pair/name,b/'pair'/name)
    for src in (a.bundle/'channels').glob('*.py'):
        shutil.copyfile(src,b/'channels'/src.name)
    for name in (recipe.TRAIN,recipe.DEV,recipe.PILOT,recipe.FOLDS,recipe.DECODER):
        shutil.copyfile(a.bundle/name,b/name)
    device_template=read(a.bundle/'plans/device-smoke.json')
    # The CPU model exercises both hosts and scoring with the fixture's own receiver math.
    device_template.pop('receiver_math',None)
    publish(b/'plans/device-smoke.json',device_template)
    shutil.copyfile(a.cpu_plan,b/'plans/cpu.json')
    policy={'stack_id':'pair-e2e-fixture','budget':{'max_wall_seconds':3600,'return_reserve_seconds':60,
            'instance_hourly_price':10,'currency':'CNY','max_cost':12,'pip_total_seconds':600,
            'pip_command_seconds':300,'download_total_seconds':600},
            'task_timeout_seconds':{k:600 for k in ('cache','bind','train','eval','score','compare')}}
    spec=recipe.make(b,'device-smoke',policy)
    cpu=read(a.cpu_plan);old=sha(b/'plans/device-smoke.json');new=sha(a.cpu_plan)
    shutil.copyfile(a.cpu_sender,b/recipe.SENDER)
    spec['scope']='cpu_fixture';spec['external_inputs'][recipe.SENDER]=sha(b/recipe.SENDER)
    spec['files'].remove('plans/device-smoke.json');spec['files'].append('plans/cpu.json')
    for wave in spec['waves']:
        for t in wave:
            t['argv']=[x.replace(old,new).replace('plans/device-smoke.json','plans/cpu.json') for x in t['argv']]
            action=t['argv'][3]
            if action in ('cache','eval','train'): t['argv'].append('--cpu-fixture')
            if 'scope' in t['equals']:t['equals']['scope']='tiny-cpu' if action=='train' else cpu['scope']
    publish(out/'recipe.json',spec)
    cloud_operator.build_plan(SimpleNamespace(bundle=b,recipe=out/'recipe.json',out=out/'job.json'))
    nodes={'currency':'CNY','reviewers':['cpu-reader-one','cpu-reader-two'],'nodes':{r:{'identity':pp.fixture_node(r),'physical_host_ref':'cpu-'+r,'hourly_price':i+10,'max_cost':20,
        'max_seconds':3600,'return_reserve_seconds':60,'exchange_allowance_seconds':200} for i,r in enumerate(pp.ROLES)}}
    publish(out/'nodes.json',nodes)
    def call(name,args,expect=True,script="pair.py"):
        line=[sys.executable,'-B',str(b/'pair'/script),*map(str,args)];f=out/(name+'.log')
        with f.open('xb') as log:
            proc=subprocess.run(line,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        text=f.read_text(encoding='utf8')
        if expect!=(proc.returncode==0):
            print(name,proc.returncode,text[-1000:],flush=True)
            raise RuntimeError(name)
        return json.loads(text) if expect else text
    pair_id=call('issue',['issue','--job',out/'job.json','--job-sha',sha(out/'job.json'),'--nodes',out/'nodes.json','--run',run,'--out',out/'pair.json'])
    plan=out/'pair.json'; common=['--plan',plan,'--plan-sha',sha(plan),'--bundle',b]
    if hf:common+=['--fixture-imports',hf.resolve()]
    for r in pp.ROLES:(out/r).mkdir()
    def node(r):
        return call('run-'+r,['run',*common,'--role',r,'--persist',out/r,'--fixture-model',tiny,'--exchange',out/(r+'-mail'),'--elapsed-before','0'])
    def relay():
        return call('relay',['--plan',plan,'--plan-sha',sha(plan),'--source','local','--source-mail',out/'source-mail',
                '--receiver','local','--receiver-mail',out/'receiver-mail','--stage',out/'relay','--seconds','600'],script='pair_relay.py')
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(node,r) for r in pp.ROLES]+[pool.submit(relay)]
        for f in futures:f.result()
    mail=out/'returned';mail.mkdir()
    for r in pp.ROLES:
        for k in ('cache','return'):
            name=r+'-'+k+'.tar';os.link(out/(r+'-mail')/run/name,mail/name)
    assert len(read(out/'relay'/run/'relay.json')['delivered'])==4
    grades=[]
    for reader in ('cpu-reader-one','cpu-reader-two'):
        flags=[]
        for r in pp.ROLES:
            for kind in ('cache','return'):
                p=mail/(r+'-'+kind+'.tar')
                flags.extend(['--'+r+'-'+kind,p,sha(p)])
        dest=out/reader
        grades.append(call(reader,['grade',*common,'--out',dest,'--reader',reader,*flags]))
    cmd=['reconcile']
    for reader,g in zip(('cpu-reader-one','cpu-reader-two'),grades):cmd+=['--grade',out/reader/'grade.json',g['grade_sha256']]
    result=call('reconcile',cmd)
    fail=[]
    bad=json.loads(json.dumps(nodes));bad['nodes']['receiver']['identity']['host_sha256']=bad['nodes']['source']['identity']['host_sha256']
    publish(out/'wrong-host.json',bad)
    for name,args,match in (
            ('same-host',['issue','--job',out/'job.json','--job-sha',sha(out/'job.json'),'--nodes',out/'wrong-host.json','--run','bad','--out',out/'wrong.json'],'host or boot'),
            ('repeat',['run',*common,'--role','source','--persist',out/'source','--fixture-model',tiny,'--exchange',out/'source-mail','--elapsed-before','0'],'already consumed'),
            ('cross-role',['grade',*common,'--out',out/'bad-reader','--reader','cpu-reader-one',*['--source-cache',mail/'receiver-cache.tar',sha(mail/'receiver-cache.tar')],*flags[3:]],'wrong run, node, role'),
            ('wrong-plan',['node',*common,'--plan-sha','0'*64,'--role','source','--persist',out/'source','--phase','release'],'external digest'),
            ('same-reader',['reconcile','--grade',out/'cpu-reader-one/grade.json',grades[0]['grade_sha256'],'--grade',out/'cpu-reader-one/grade.json',grades[0]['grade_sha256']],'different readers')):
        msg=call(name,args,False)
        assert match in msg,(name,msg);fail.append(name)
    got=read(out/'cpu-reader-one/grade.json')
    assert got['costs']['source']['provider_final_bill'] is None and got['network_time_seconds'] is None
    accountant={'run':run,'pair_sha256':sha(plan),'currency':got['currency'],'provider':{},'cache_transfers':{}}
    for r in pp.ROLES:
        accountant['provider'][r]={'physical_host_ref':nodes['nodes'][r]['physical_host_ref'],
            'return_archive_sha256':got['artifacts'][r]['return']['archive_sha256'],'hourly_price':got['costs'][r]['hourly_price'],'amount':2}
    publish(out/'account.json',accountant)
    observed=call('account',cmd+['--accounting',out/'account.json',sha(out/'account.json')])
    assert observed['billing']['provider_final_total']==4 and all(x is None for x in observed['billing']['cache_transfer_seconds'].values())
    publish(out/'verdict.json',{'scope':'cpu_fixture','plan_sha256':sha(plan),'agreed':result,'negatives':fail,
              'readers':grades,'nodes':{r:read(out/r/'pair-runs'/run/r/'terminal.json') for r in pp.ROLES}})
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    main()
