"""Stdlib checks shared by the signed host reader and container. No inference or scoring."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def expect(test, message):
    if not test:
        raise ValueError(message)


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_issue(issue, spec):
    fields = dict(ticket=spec['tag'], science_kind=spec['kind'], input_book_sha256=spec['book'],
                  science_device_sha256=spec['device'], science_manifest_sha256=spec['manifest'],
                  science_contract_sha256=spec['contract'], source_book_sha256=spec['source_book'],
                  science_prepare_sha256=spec['prepare_source'], science_prepare_content_sha256=spec['prepare_content'],
                  max_requests=spec['maximum'], reservation_text=spec['body'], window_minutes=30,
                  minimum_start_seconds=360, return_reserve_seconds=90, group_min_remaining_seconds=120,
                  group_size=6, reserve_mib=12288, weight_updates=0,
                  minimum_previous_release_number=spec['previous'], minimum_previous_release_sha256=spec['previous_sha'])
    expect(all(type(issue.get(k)) is type(v) and issue[k] == v for k,v in fields.items()), 'wrong vision physical ticket or limits')


def spawn_sources(issue):
    return sorted(name for name in issue['files'] if name.endswith('.py') and not name.startswith('host/'))


def checked_spawn(proof, issue, root):
    expected = {name: {'path': str(root / name), 'sha256': issue['files'][name]['sha256']}
                for name in spawn_sources(issue)}
    parent, child = proof['parent'], proof['child']
    expect(proof['ticket'] == issue['ticket'] and proof['method'] == 'spawn' and
           type(proof['exit']) is int and proof['exit'] == 0, 'wrong spawn ticket, method or exit')
    expect(parent['main_name'] == '__main__' and child['main_name'] == '__mp_main__' and
           type(parent['pid']) is int and type(child['pid']) is int and
           parent['pid'] > 0 and child['pid'] > 0 and parent['pid'] != child['pid'] and
           child['ppid'] == parent['pid'], 'missing independent main re-entry')
    paths = [str(root/'science'), str(root/'kit/channels'), str(root/'operator')]
    search = parent['sys_path']
    expect(search[:3] == paths and parent['pythonpath'] == ':'.join(paths) and
           all(search.count(path) == 1 for path in paths) and '' not in search and str(root/'reference') not in search,
           'wrong parent runtime search path')
    expect(parent['support_lookup'] == expected['operator/vision_support.py'] == child['support_lookup'],
           'wrong ordinary search for signed vision support')
    expect(parent['sources'] == expected == child['sources'], 'wrong signed import inventory or SHA')
    expect(parent['no_bytecode'] is True and parent['isolated'] in (0, 1) and
           all(child[k] == parent[k] for k in ('cwd', 'sys_path', 'pythonpath', 'isolated', 'no_bytecode')),
           'different parent/child launch context')


# The reference directory stays outside normal imports and the nine-source spawn closure.
PREPARE_SOURCE = "reference/check_vision_prepare.py.source"
FRONTEND_ASSETS = ("config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
COMPONENTS = {
    "parse": ("vllm.renderers.inputs.preprocess", "parse_model_prompt"),
    "factory": ("vllm.renderers.registry", "renderer_from_config"),
    "renderer": ("vllm.renderers.hf", "HfRenderer"),
    "tokenizer": ("vllm.tokenizers.hf", None),
    "processor": ("vllm.model_executor.models.gemma4_mm", "Gemma4MultiModalProcessor"),
    "hf_processor": ("transformers.models.gemma4.processing_gemma4", "Gemma4Processor"),
    "image_processor": ("transformers.models.gemma4.image_processing_gemma4", "Gemma4ImageProcessor"),
}
FRONTEND_PINS = {
    "parse": "7890fa28f8594107fb2ff2c61e07ea045912e423d47111254bbccd381034b813",
    "renderer": "da50b54985ba82cb261db3e1eda304e2e0c8f8fd484baacc35cf94eb2a783043",
    "processor": "21f216a93c2386ee37b983d5da788c685e8465d9c18356c48c3bda912087bdd4",
}


def json_sha(values):
    raw = json.dumps(values, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def prepare_content_sha(report):
    return json_sha({k: v for k, v in report.items() if k != "version"})


def prepare_bytes(report):
    # Original check_vision_prepare.main output format, including its final LF.
    return (json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def layout_rows(rows):
    distinct = {}
    for row in rows:
        distinct.setdefault((row["variant"], row["arm"]), row)
    return list(distinct.values())


def checked_prepare(proof, issue, science, model):
    book_path, device_path = science / "vision-book.json", science / "VISION-DEVICE.json"
    expect(not book_path.is_symlink() and not device_path.is_symlink() and
           file_sha(book_path) == proof["input_book_sha256"] == issue["input_book_sha256"] and
           file_sha(device_path) == proof["device_sha256"] == issue["science_device_sha256"] and
           proof["driver_sha256"] == issue["files"]["science/vision_wave.py"]["sha256"], "different preparation sources")
    book, device = json.loads(book_path.read_bytes()), json.loads(device_path.read_bytes())
    expect(proof["ticket"] == issue["ticket"] and proof["model"] == str(model) and
           proof["model_assets"] == {k: issue["model"]["files"][k] for k in FRONTEND_ASSETS} and
           proof["cuda_initialized"] is False and proof["engine_created"] is False and
           type(proof["business_requests"]) is int and proof["business_requests"] == 0, "wrong frontend scope")
    components = proof["components"]
    expect(components.keys() == COMPONENTS.keys(), "incomplete installed frontend inventory")
    roots = {}
    for key, (module, name) in COMPONENTS.items():
        val = components[key]
        filename = module.replace(".", "/") + ".py"
        path = Path(val["path"])
        expect(val["module"] == module and (val["name"] == name if name else "GemmaTokenizer" in val["name"])
               and path.is_absolute() and ".." not in path.parts and path.as_posix().endswith("/" + filename) and
               re.fullmatch("[0-9a-f]{64}", val["sha256"]) and
               (key not in FRONTEND_PINS or val["sha256"] == FRONTEND_PINS[key]), "wrong frontend component: " + key)
        library = module.split(".")[0]
        root = path.parents[len(module.split(".")) - 1]
        expect(roots.setdefault(library, root) == root, "mixed frontend installations")
    report = proof["scientific_report"]
    expect(proof["checker_sha256"] == issue["science_prepare_sha256"] == issue["files"][PREPARE_SOURCE]["sha256"] and
           hashlib.sha256(prepare_bytes(report)).hexdigest() == proof["scientific_sha256"] and
           prepare_content_sha(report) == issue["science_prepare_content_sha256"], "signed preparation report differs")
    rows = book["order"]
    expect(rows == device["order"] and len(report["rows"]) == report["prepared"] == len(rows) == issue["max_requests"]
           and [r["row_id"] for r in report["rows"]] == [r["row_id"] for r in rows] and
           report["book_sha256"] == proof["input_book_sha256"] and report["device_sha256"] == proof["device_sha256"] and
           report["kind"] == book["kind"], "incomplete or cross-ticket preparation")
    rows = layout_rows(rows)
    expect(len(proof["rows"]) == len(rows), "missing business configuration layouts")
    local_refs = {}
    for row, rec in zip(rows, proof["rows"], strict=True):
        arm, variant = row["arm"], row["variant"]
        view = book["variants"][variant]
        ids = view["text" if arm == "text" else "ids"]
        expect(rec["row"] == row and rec["ids_sha256"] == json_sha(ids) and rec["ids_count"] == len(ids) and
               rec["prompt_type"] == ("token" if arm == "text" else "multimodal"), "wrong prepared row or token IDs")
        crops = [] if arm == "text" else view["crops"]
        expect(len(rec["images"]) == len(crops) and len({f["identifier"] for f in rec["images"]}) == len(crops),
               "different crop count or duplicate registration")
        for i, (registered, crop) in enumerate(zip(crops, rec["images"], strict=True)):
            n = registered["rows"]
            expect(crop["source"] == registered["source"] and crop["size"] == [registered["width"], registered["height"]] and
                   crop["offset"] == view["offsets"][i] and crop["count"] == n and crop["length"] == n + 2 and
                   crop["mask_sha256"] == json_sha([False] + [True] * n + [False]) and crop["identifier"] and
                   crop["modality"] == ("image" if arm == "pixel" else "prompt_embeds"), "changed per-image placement")
            if arm == "pixel":
                capacity = registered["patch_capacity"]
                expect(crop["origin"] == "signed_pixels" and crop["pixel_shape"] == [capacity, 768] and
                       crop["position_shape"] == [capacity, 2] and crop["valid_patches"] == registered["valid_patches"] and
                       crop["pixel_dtype"] in {"torch.float32", "torch.bfloat16"} and
                       crop["position_dtype"] in {"torch.int32", "torch.int64"} and re.fullmatch("[0-9a-f]{64}", crop["pixel_sha256"]) and
                       crop["pixels_bf16_sha256"] == registered["pixels_bf16_sha256"] and
                       crop["positions_sha256"] == registered["positions_sha256"], "different processed pixel tensor or positions")
            else:
                expect(crop["dtype"] == "torch.bfloat16" and crop["shape"] == [n, 2816], "different projected tensor layout")
                if arm == "edge":
                    src = device["edge"][i]
                    expect(crop["origin"] == "signed_rtx_projection" and src["source"] == crop["source"] and
                           src["payload_sha256"] == crop["payload_sha256"], "different original RTX input")
                else:
                    expect(arm == "local" and variant in local_refs and crop["origin"] == "local_cpu_fixture" and
                           crop["payload_sha256"] == local_refs[variant][i], "different CPU local assembly witness")
        if arm == "pixel" and row["role"] == "reference":
            # Raw little-endian BF16 -1 and -2, in the two independent crop slots.
            local_refs[variant] = [hashlib.sha256(word * (c["rows"] * 2816)).hexdigest()
                                   for word, c in zip((b"\x80\xbf", b"\x00\xc0"), crops)]


def checked_qualification(qualified, issue, science):
    raw = qualified['raw_preflight']
    proof = raw['spawn_reentry']
    checked_spawn(proof, issue, Path('/'))
    checked_prepare(raw['prepare'], issue, science, Path('/models/gemma'))
    versions = raw['prepare']['scientific_report']['version']
    expect(raw['versions'] == {k: versions[k] for k in ('vllm','torch','transformers')} and
           versions['vllm'].split('+')[0] == '0.32.0' and versions['torch'] == '2.13.0+cu130' and
           versions['transformers'] == '5.19.0' and bool(versions['tokenizers']), 'incorrect qualification runtime')
    expect(raw['verified_model_files'] == issue['model']['files'] and raw['revision'] == issue['model']['revision'],
           'CPU preflight checked a different model')
    expect(raw['ticket'] == issue['ticket'] and raw['pid'] == proof['parent']['pid'] and
           proof['parent']['isolated'] == 1 and raw['business_requests'] == 0 and
           raw['cuda_initialized'] is False and raw['engine_created'] is False,
           'missing isolated CPU qualification for this ticket')


def checked_book(book, device, spec):
    kind, maximum = spec['kind'], spec['maximum']
    expect(device['kind'] == book['kind'] == kind and device['book_sha256'] == spec['book'] and
           device['worker'] == 'vision_worker.VisionWorker' and device['rpc'] == 'gemma_vision' and
           device['entry'] == 'vision_wave.evaluate' and device['maximum_requests'] == maximum and
           book['source_book_sha256'] == spec['source_book'], 'wrong signed vision ABI')
    rows = book['order']
    expect(rows == device['order'] and len(rows) == len({r['row_id'] for r in rows}) == maximum and
           [r['index'] for r in rows] == list(range(maximum)), 'signed vision order differs')
    lengths = {'1x280':443, '2x280':712} if kind == 'parity' else {'1x70':251, '1x140':308, '1x280':443}
    expect(set(book['variants']) == lengths.keys(), 'different layouts')
    for name, view in book['variants'].items():
        expect(len(view['ids']) == len(view['text']) == lengths[name] and len(view['crops']) == len(view['offsets']) and
               len(view['crops']) == int(name.split('x')[0]), 'wrong registered prefill geometry')
        for pos,crop in zip(view['offsets'],view['crops'],strict=True):
            n = crop['rows']
            expect(view['ids'][pos:pos+n+2] == [255999] + [258880]*n + [258882], 'wrong sentinel or crop placement')
    if kind == 'parity':
        for i, name in enumerate(lengths):
            group = rows[i*6:(i+1)*6]
            expect([r['arm'] for r in group] == ['pixel']*3+['local']*2+['edge'] and
                   all(r['variant']==name for r in group), 'wrong parity order')
        expect(len(device['edge'])==2 and device['edge_receipt_sha256']=='44f513f4ff0beb6d63fbe24ff7057e847b14c5575d849f61ddad236d0c8a1e49','wrong RTX provenance')
    else:
        expect(not device['edge'] and not device['edge_receipt_sha256'], 'timing payload contains edge data')
        for i in range(0,maximum,6):
            expect({(r['variant'],r['arm']) for r in rows[i:i+6]} == {(v,a) for v in lengths for a in ('pixel','text')} and
                   all(r['role']==('warmup' if not i else 'measure') for r in rows[i:i+6]), 'unbalanced timing group')
    return rows


def read_vision_journal(out, rows, *, sent=None):
    """Keep each durable commit point. An intent with no matched return stays outstanding."""
    out = Path(out)
    names = ('intent','submit','reply','raw','returned')
    counts = dict.fromkeys(names,0)
    active = None
    next_step = 0
    header = None
    seen_nonce, seen_worker = set(),set()
    mapped, flaws = [],[]
    path = out/'receipts.jsonl'
    filename = ''
    line_number = 0
    try:
        expect(path.is_file() and not path.is_symlink(),'missing receipts.jsonl')
        with path.open('rb') as stream:
            for line_number,line in enumerate(stream,1):
                expect(line.endswith(b'\n'),'incomplete final journal line')
                rec = json.loads(line)
                if 'worker' in rec:
                    expect(line_number==1 and header is None and set(rec)=={'worker'},'late worker header')
                    header = rec['worker']
                    continue
                expect(header is not None and counts['returned']<len(rows), 'row outside registered stream')
                row = rows[counts['returned']]
                rid = row['row_id']
                step = names[next_step]
                expect([k for k in names if k in rec]==[step], 'out-of-order '+step)
                if step=='intent':
                    item=rec['intent']
                    expect(all(item[k]==v for k,v in row.items()) and isinstance(item['nonce'],str) and
                           re.fullmatch('[0-9a-f]{32}',item['nonce']) and item['nonce'] not in seen_nonce and
                           item['uid']==f"edge-vision-{rid}-{item['nonce']}", 'wrong intent/UID/nonce')
                    seen_nonce.add(item['nonce'])
                    active={'row_id':rid,'uid':item['uid'],'nonce':item['nonce']}
                else:
                    expect(rec[step]==rid,'different row in '+step)
                    if step=='submit':
                        expect(rec['uid']==active['uid'] and rec['nonce']==active['nonce'],'changed submission')
                    elif step=='reply':
                        tokens=rec['tokens']
                        expect(rec['external_request_id']==active['uid'] and rec['finished'] is True and len(tokens)==1 and
                               len(tokens[0])==1 and type(tokens[0][0]) is int and 0<=tokens[0][0]<262144,'wrong first-token reply')
                        active.update(token=tokens[0][0],ack_ns=rec['ack_ns'])
                    elif step=='raw':
                        filename=rid+'.pt'
                        path=out/filename
                        expect(path.is_file() and not path.is_symlink() and
                               path.stat().st_size==rec['bytes'] and file_sha(path)==rec['sha256'], 'raw blob mismatch')
                        active['raw_sha256']=rec['sha256']
                    else:
                        uid, backend = active['uid'], rec['worker_uid']
                        expect(isinstance(backend,str) and (backend==uid or (backend.startswith(uid+'-') and len(backend)>len(uid)+1))
                               and backend not in seen_worker and rec['nonce']==active['nonce'] and rec['raw_sha256']==active['raw_sha256']
                               and rec['emitted']==active['token'], 'unbound worker return')
                        expect(0 < rec['source_ns'] <= rec['rendered_ns'] <= rec['generate_ns'] <= rec['reply_ns']==active['ack_ns'],
                               'wrong client timing')
                        expect(isinstance(rec['failures'],list),'missing evidence verdict')
                        if sent is not None:
                            s=sent[row['index']]
                            expect((s['uid'],s['nonce'],s['token_id'],s['worker_payload_sha256'])==
                                   (uid,rec['nonce'],active['token'],rec['raw_sha256']), 'dispatch/take disagrees with first raw')
                        seen_worker.add(backend)
                        mapped.append(dict(active,worker_uid=backend,failures=rec['failures']))
                        active=None
                counts[step]+=1
                next_step=(next_step+1)%len(names)
    except (ValueError,TypeError,KeyError,IndexError,OSError) as error:
        flaws.append({'line':line_number,'failure':str(error)})
    return {'intents':counts['intent'],'submitted':counts['submit'],'engine_replies':counts['reply'],
            'received_blobs':counts['raw'],'returned':counts['returned'],'open_request':active,
            'worker':header,'uid_mapping':mapped,'errors':flaws}


def vision_terminal(out, spec, rows, *, sent=None, scientific_return=None, gates=None):
    read=read_vision_journal(out,rows,sent=sent)
    path=out/'wave-status.json'
    status=json.loads(path.read_bytes()) if path.is_file() and not path.is_symlink() else {'outcome':'interrupted'}
    outcome=status['outcome']
    n=read['returned']
    complete=False
    if outcome != 'interrupted':
        try:
            expect(read['worker'] and read['worker']['book_sha256']==spec['book'] and
                   read['worker']['model']=='Gemma4ForConditionalGeneration','wrong worker header')
            expect(not read['errors'] and read['open_request'] is None and status['kind']==spec['kind'] and
                   all(read[k]==status[k]==n for k in ('intents','submitted','engine_replies','received_blobs','returned')),
                   'unclosed journal/status')
            if sent is not None:
                expect(len(sent)==n and type(scientific_return) is bool and
                       scientific_return==(outcome in ('complete','boundary_stop')), 'physical dispatcher or return mismatch')
            expect(n>0 and {p.name for p in out.glob('*.pt')}=={r['row_id']+'.pt' for r in rows[:n]}, 'orphan/missing first blobs')
            failed=[x for x in read['uid_mapping'] if x['failures']]
            failure=out/'observed-failure.json'
            expect(not failure.is_symlink() and failure.is_file()==(outcome=='evidence_stop'),'wrong first failure artifact')
            if outcome=='evidence_stop':
                expect(failed==[read['uid_mapping'][-1]] and json.loads(failure.read_bytes())==
                       {'row_id':rows[n-1]['row_id'],'failures':failed[0]['failures']},'unbound evidence stop')
            else:
                expect(not failed,'failed evidence passed')
                if outcome=='boundary_stop':
                    expect(n<len(rows) and n%6==0 and (gates is None or gates.get(rows[n]['row_id']) is False),
                           'unwitnessed group boundary')
                else:
                    expect(outcome=='complete' and n==len(rows),'unexpected terminal')
            expect(status['row_id']==rows[n if outcome=='boundary_stop' else n-1]['row_id'],'terminal row mismatch')
            measures=out/'measures.json'
            expect(measures.is_file() and not measures.is_symlink(),'missing scientific measures')
            json.loads(measures.read_bytes())
            complete=True
        except (KeyError,ValueError,IndexError,TypeError,OSError) as error:
            read['errors'].append({'terminal':str(error)})
    return {**read,'requests':read['intents'],'outcome':outcome,'engineering_complete':complete,
            'max_requests':len(rows),'printed_status':status}
