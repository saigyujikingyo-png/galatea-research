"""Execute the real rental/relay/issue CLIs against only a loopback Drive/Vast double."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit

from common import atomic, canonical, digest, file_sha, read

HERE = Path(__file__).resolve().parent
LEASE = 101
FIXTURE_DRIVE = "test-drive-grant"
FIXTURE_INSTANCE = "test-self-grant"
FIXTURE_OBSERVER = "test-read-grant"


class Store:
    def __init__(self):
        self.blobs, self.sessions = {}, {}
        self.last = 0
        self.stops = 0
        self.bad_auth = []
        self.actual = "running"
        self.mode = ""
        self.media_gets = []
        self.seal_at_stop = None
        self.partial_ack = False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data=b"", headers=None):
        if not isinstance(data, bytes):
            data = canonical(data)
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_api(self):
        db = self.server.db
        u = urlsplit(self.path)
        p, q = u.path, parse_qs(u.query)
        n = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(n) if n else b""
        key = FIXTURE_DRIVE
        if p.startswith("/api/v0/instances/"):
            key = FIXTURE_INSTANCE if self.command == "PUT" else FIXTURE_OBSERVER
        if self.headers.get("Authorization") != "Bearer " + key:
            db.bad_auth.append([self.command, p])
            return self.reply(403)
        if p == "/api/v0/instances/101":
            if self.command == "PUT":
                assert json.loads(data) == {"state": "stopped"}
                db.stops += 1
                db.seal_at_stop = len(db.media_gets)
                if db.mode == "refused":
                    return self.reply(403)
                if db.mode == "exited_running":
                    db.actual="exited"
                elif db.mode != "ack_only":
                    db.actual = "stopped"
                return self.reply(200, {"success": True})
            return self.reply(200, {"instances": {"id": LEASE, "actual_status": db.actual, "intended_status": "running" if db.mode in ("exited_running","refused") or not db.stops else "stopped"}})
        if p == "/drive/v3/about":
            return self.reply(200, {"user":{"permissionId":"myself"}})
        if p.endswith("/permissions"):
            perms=[{"id":"myself","type":"user","role":"owner"}]
            if db.mode=="shared":
                perms.append({"id":"unwanted","type":"anyone","role":"reader"})
            return self.reply(200, {"permissions":perms})
        if p == "/drive/v3/files/private-folder":
            return self.reply(200, {"id":"private-folder","ownedByMe":True,"trashed":False})
        if p == "/drive/v3/files/generateIds":
            num = int(q["count"][0])
            ids = [f"id{i}" for i in range(db.last, db.last + num)]
            db.last += num
            return self.reply(200, {"ids": ids})
        if p == "/drive/v3/files" and self.command == "POST":
            meta = json.loads(data)
            assert meta["id"] not in db.blobs
            db.blobs[meta["id"]] = (meta, b"")
            return self.reply(200, {"id": meta["id"]})
        if p == "/upload/drive/v3/files":
            meta = json.loads(data)
            assert meta["id"] not in db.blobs
            db.sessions[meta["id"]] = (meta, bytearray())
            return self.reply(200, headers={"Location": self.server.base + "/resumable/" + meta["id"]})
        if p.startswith("/resumable/"):
            fid = p.rsplit("/", 1)[1]
            meta, buf = db.sessions[fid]
            total = int(self.headers["Content-Range"].split("/")[-1]) if self.headers.get("Content-Range") else 0
            if self.headers.get("Content-Range"):
                assert self.headers["Content-Range"].startswith(f"bytes {len(buf)}-")
            if db.mode=="partial_ack" and not db.partial_ack and len(data)>1024:
                data = data[:len(data)//2]
                db.partial_ack = True
            buf.extend(data)
            if len(buf) < total:
                return self.reply(308, headers={"Range": f"bytes=0-{len(buf)-1}"})
            assert total == len(buf)
            db.blobs[fid] = (meta, bytes(buf))
            return self.reply(200, {"id": fid})
        if p.startswith("/drive/v3/files/"):
            fid = p.rsplit("/", 1)[1]
            if fid not in db.blobs:
                return self.reply(404)
            meta, body = db.blobs[fid]
            if q.get("alt") == ["media"]:
                db.media_gets.append(fid)
                if db.mode == "truncated" and len(body) > 1024:
                    return self.reply(200, body[:len(body)//2])
                if db.mode == "corrupt" and body:
                    body = bytes([body[0] ^ 1]) + body[1:]
                return self.reply(200, body)
            return self.reply(200, {**meta, "ownedByMe": True, "trashed": False, "size": str(len(body))})
        self.reply(404)
    do_GET = do_POST = do_PUT = handle_api


BUSINESS = """import os,sys,json,hashlib
from pathlib import Path
p=Path(sys.argv[1]); unit=sys.argv[2]; code=int(sys.argv[3]); mode=sys.argv[4]
assert not os.environ.get('CONTAINER_API_KEY') and not os.environ.get('GALATEA_DRIVE_BEARER')
(p/(unit+'.json')).write_text(json.dumps({'unit':unit,'exit':code}))
if unit=='fit':
 if mode!='missing': (p/'model.safetensors').write_bytes(b'' if mode=='empty_weight' else b'A'*((8*1024*1024+11) if mode=='partial_ack' else 5351))
 (p/'unregistered.wav').write_bytes(b'private unused')
 (p/'work.log').write_text('' if mode=='empty' else 'fixture iteration finished')
 if mode in ('weight_proof','wrong_weight'):
  real=hashlib.sha256((p/'model.safetensors').read_bytes()).hexdigest()
  (p/'fit.json').write_text(json.dumps({'checkpoint_sha256':real if mode=='weight_proof' else '0'*64}))
 if mode in ('keep_local','private_empty'): (p/'retained.npy').write_bytes(b'' if mode=='private_empty' else b'local-only data')
 if mode=='audio':
  d=p/'generated'; (d/'wav').mkdir(parents=True)
  wave=b'RIFF'+b'WAVE synthetic fixture'; (d/'wav'/'test.wav').write_bytes(wave)
  doc={'schema':'galatea.ja-trial-render.v1','scope':'cpu_fixture','plan_sha256':'a'*64,
       'rows':[{'file':'wav/test.wav','wav_sha256':hashlib.sha256(wave).hexdigest(),'samples':17,'codec_sha256':'b'*64}]}
  (d/'render.json').write_text(json.dumps(doc))
sys.exit(code)
"""


def scenario(folder, mode):
    global_store = Store()
    global_store.mode = mode
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.base = f"http://127.0.0.1:{server.server_port}"
    server.db = global_store
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        return run_case(folder, mode, server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run_case(folder, mode, server):
    folder.mkdir()
    root = folder / "work"
    root.mkdir()
    entry = folder / "business.py"
    entry.write_text(BUSINESS, encoding="utf-8")
    plan = folder / "plan.json"
    state = folder / "relay"
    env = dict(os.environ, CONTAINER_ID=str(LEASE), CONTAINER_API_KEY=FIXTURE_INSTANCE,
               GALATEA_VAST_OBSERVER=FIXTURE_OBSERVER, GALATEA_DRIVE_BEARER=FIXTURE_DRIVE,
               GALATEA_LOOPBACK=server.base, PYTHONDONTWRITEBYTECODE="1")
    def cli(script, args, expected, env_override=None):
        result = subprocess.run([sys.executable,"-B",str(HERE / script),*map(str,args)], capture_output=True,
                                env=env_override or env, timeout=120, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        assert result.returncode == expected, (script,expected,result.returncode,result.stderr[-400:])
        for secret in (FIXTURE_DRIVE, FIXTURE_INSTANCE, FIXTURE_OBSERVER):
            assert secret.encode() not in result.stdout + result.stderr
        return result.stdout.decode().strip()
    business = []
    codes = {"fit": 3 if mode in ("failure","skipped") else 0, "eval": 0}
    for unit, rc in codes.items():
        argv = [sys.executable, str(entry), str(root), unit, str(rc), mode]
        business.append({"unit": unit, "entry_index": 1, "cwd": str(root), "source_copy": str(entry),
                         "entry_sha256": file_sha(entry), "argv": argv})
    if mode == "skipped":
        business[1]["after"] = ["fit"]
    def member(path, kind, unit="fit", when="on_success"):
        return {"path": path,"kind":kind,"unit":unit,"when":when,"source":{
                "receipt":"approved-numeric-receipt","log":"approved-workload-log",
                "weight":"training-output","synthetic_audio":"native-tts-render"}[kind]}
    members = [member("model.safetensors","weight"),member("work.log","log"),
               member("fit.json","receipt"),member("eval.json","receipt","eval")]
    if mode in ("weight_proof","wrong_weight"):
        members[0]["sha_from"] = {"receipt":"fit.json", "keys":["checkpoint_sha256"]}
    if mode in ("audio","unproven_audio"):
        path = "generated/wav/test.wav" if mode=="audio" else "unregistered.wav"
        members.append(dict(member(path,"synthetic_audio"),render_receipt="generated/render.json",render_plan_sha256="a"*64))
    spec = dict(schema="galatea.cloud-return.v1",scope="loopback",run="test-" + mode,profile="fixture",
                instance_id=LEASE,drive_parent="private-folder",ssh_alias="unused",root=str(root),
                node_state=str(folder/"rental"),node_script=str(HERE/"rental.py"),node_plan=str(plan),
                host_usd_per_hour=2.0,egress_usd_per_gb=.025,forecast_mib_per_second=15,forecast_stop_seconds=30,
                units=list(codes),business=business,members=members)
    if mode in ("keep_local","private_empty"):
        spec["private_copies"]=[{"path":"retained.npy","unit":"fit","when":"always","trusted_relative":"retained.npy"}]
    recipe = folder/"recipe.json"
    atomic(recipe,spec)
    fingerprint=cli("issue.py",["--recipe",recipe,"--out",plan],0)
    assert fingerprint==file_sha(plan)
    node = ["--plan",plan,"--sha256",fingerprint]
    relay = ["settle",*node,"--state",state,"--wait-seconds",0]
    estimate=json.loads(cli("relay.py",["budget",*node,"--bytes",1_000_000_000],0))
    assert estimate["host_egress_usd_estimate"]==.025
    for index, s in enumerate(business):
        args = ["work",*node,"--unit",s["unit"],"--",*s["argv"]]
        if mode == "skipped" and index == 1:
            cli("rental.py",args,4)
            continue
        cli("rental.py",args,codes[s["unit"]])
        if index==0 and mode!="skipped":
            cli("rental.py",args,4)
            cli("relay.py",relay,4)
            assert not server.db.blobs and not server.db.stops
    rc={"failure":3,"skipped":3,"empty_weight":4,"wrong_weight":4,"truncated":4,"corrupt":4,"ack_only":4,"missing":4,"unproven_audio":4,"shared":4,"exited_running":4,"refused":4,"keep_local":4,"private_empty":4}.get(mode,0)
    cli("relay.py",relay,rc)
    s=read(state/"return.json")
    original_status=s["status"]
    if mode == "skipped":
        assert s["manifest"]["units"] == {"fit":3, "eval":None}
        assert s["manifest"]["skipped_after_failure"] == {"eval":["fit"]}
    if mode in ("corrupt","truncated","missing","empty_weight","wrong_weight","unproven_audio","shared","keep_local","private_empty"):
        assert server.db.stops==0
    else:
        assert server.db.stops==1 and server.db.seal_at_stop==len(s["manifest"]["files"])+1+(1 if mode=="weight_proof" else 0)
    if mode=="refused":
        assert s["status"]=="STOP_REFUSED_INSTANCE_RETAINED" and s["stop_ack"] is False
        cli("relay.py",relay,4)
    if mode in ("corrupt","truncated"):
        assert not s.get("remote_verification")
        server.db.mode=""
        cli("relay.py",relay,0)
    if mode=="missing":
        assert s["status"]=="PARTIAL_ARCHIVED_REQUIRED_OUTPUT_MISSING" and s["remote_verification"]["files"]
    if mode in ("empty_weight","wrong_weight"):
        assert s["status"]=="PARTIAL_ARCHIVED_INVALID_OUTPUT" and s["invalid_outputs"]==["model.safetensors"]
    if mode=="shared":
        assert not server.db.blobs
    if mode=="partial_ack":
        assert server.db.partial_ack
    if mode=="keep_local":
        assert s["status"]=="APPROVED_EXPORT_VERIFIED_INTERNAL_RETURN_PENDING"
        assert all(b"retained.npy" not in raw and b"local-only data" not in raw for _, raw in server.db.blobs.values())
        restore=folder/"restore"
        restore.mkdir()
        (restore/"retained.npy").write_bytes((root/"retained.npy").read_bytes())
        relay += ["--preserved-root",restore]
        cli("relay.py",relay,0)
    if mode=="private_empty":
        assert s["internal_copies_unconfirmed"]==["retained.npy"]
        cli("relay.py",[*relay,"--preserved-root",root],4)
        assert server.db.stops==0
    if mode in ("ack_only","exited_running"):
        assert s["status"]=="STOP_REQUESTED_STATUS_PENDING"
        server.db.mode=""
        server.db.actual="stopped"
        cli("relay.py",relay,0)
    if server.db.stops and mode!="refused":
        cli("relay.py",relay,3 if mode in ("failure","skipped") else 0)
        assert server.db.stops==1
    if mode=="refused":
        assert server.db.stops==1
    assert not server.db.bad_auth
    for _,payload in server.db.blobs.values():
        assert payload!=b'private unused'
    for f in state.glob("*.json"):
        assert all(x.encode() not in f.read_bytes() for x in (FIXTURE_DRIVE,FIXTURE_INSTANCE,FIXTURE_OBSERVER))
    return {"mode":mode,"initial_rc":rc,"initial_status":original_status,"stops":server.db.stops,
            "remote_media_reads":len(server.db.media_gets),"network":"127.0.0.1","gpu":0}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evidence",type=Path,required=True)
    args=parser.parse_args()
    args.evidence.mkdir(exist_ok=False,parents=True)
    result=[]
    for m in ("success","failure","corrupt","ack_only","missing","audio","unproven_audio","shared",
              "empty","partial_ack","exited_running","keep_local","refused","truncated","skipped","empty_weight","weight_proof","wrong_weight","private_empty"):
        result.append(scenario(args.evidence/m,m))
        print(m, "ok", flush=True)
    atomic(args.evidence/"result.json",result)
