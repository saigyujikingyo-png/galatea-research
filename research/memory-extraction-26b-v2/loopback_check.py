"""Exercise both formal entry points against a scripted loopback service, entirely on CPU."""
import argparse
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext

sys.path.insert(0,str(Path(__file__).resolve().parent))
from bind_service import witnessed_markers
from reference import Reference, quiet_children, read, sha, write
from run import execute, registration, run_candidate
from scoring import check_native, score_return


class Scripted(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def send(self, data):
        body=json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.server.markers.append('GET '+self.path+' HTTP/1.1" 200')
        self.send({"data":[{"id":"gemma","max_model_len":12288}]})
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path=="/tokenize":
            self.send({"tokens":[5,9],"count":2})
        elif self.path=="/v1/chat/completions":
            payload=json.loads(body["messages"][-1]["content"])
            answer={"version":1,"dialogueId":payload["dialogue"]["dialogueId"],"items":[]}
            completion={"index":0,"finish_reason":"stop","stop_reason":1,
                        "message":{"role":"assistant","content":json.dumps(answer)}}
            self.send({"model":"gemma","choices":[completion],"usage":{
                "prompt_tokens":2,"completion_tokens":10,"total_tokens":12}})
        else:
            self.send_error(404)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--fault",action="store_true",help="inject one host exception after prior business returns")
    a=p.parse_args()
    quiet_children()
    ref=Reference(a.reference)
    a.out.mkdir()
    reg=registration(ref,"synthetic-cpu-loopback-no-device","UTC")
    registration_file=a.out/"registration.json"
    write(registration_file,reg)
    reg_sha=sha(registration_file)
    server=ThreadingHTTPServer(("127.0.0.1",0),Scripted)
    server.markers=[]
    t=Thread(target=server.serve_forever,daemon=True)
    t.start()
    now=datetime.now(timezone.utc)
    end=now+timedelta(minutes=5)
    service={"ticket":reg["runId"],"registration":reg_sha,"cid":"c"*64,"image_id":"sha256:"+"f"*64,
             "port":server.server_port,"node":"cpu-fixture","gpu_uuid":"synthetic","weight_readonly":True,
             "max_model_len":12288,"leaseSha256":"1"*64,"lease_row_sha256":"2"*64,
             "until":end.isoformat(),**reg["gemma"]}
    ticket=a.out/"synthetic-service.json"
    write(ticket,service)
    args=SimpleNamespace(registration=registration_file,registration_sha256=reg_sha,service=ticket,
                         service_sha256=sha(ticket),endpoint="http://127.0.0.1:"+str(server.server_port),
                         window_start=(now-timedelta(seconds=1)).isoformat(),window_end=end.isoformat())
    count=[]
    def intermittent(*args,**kwargs):
        count.append(1)
        if len(count)==7:
            raise ConnectionError("synthetic host transport failure")
        return run_candidate(*args,**kwargs)
    run_error=None
    try:
        with patch("run.run_candidate",intermittent) if a.fault else nullcontext():
            try:
                execute(args,ref)
            except RuntimeError as e:
                if not a.fault: raise
                run_error=type(e).__name__
    finally:
        server.shutdown()
        server.server_close()
        t.join(5)
    physical=a.out/"physical"
    terminal=read(physical/"return.json")
    marks=read(physical/"route.json")["markers"]
    if a.fault:
        assert run_error and 0<terminal["rows"]<240 and terminal["fatal"] and not terminal["completeRoster"],terminal
    else:
        assert terminal["rows"]==240 and terminal["completeRoster"] and not terminal["fatal"],terminal
    assert witnessed_markers(server.markers,marks) and not witnessed_markers(reversed(server.markers),marks)
    # Deliberately give no owner device certificate. A scripted local API
    # exercises custody but cannot certify an actual Gemma service.
    args.return_sha256=sha(physical/"return.json")
    args.out=a.out/"scored-cpu"
    args.route_proof=None
    score_return(ref,args)
    score=read(args.out/"score.json")
    assert not score["eligibleForFullPairedInterpretation"] and score["scheduledRows"]==240
    if a.fault:
        assert score["native"]["boundHttpFiles"]>0 and score["native"]["hostUnknown"]==1
    else:
        assert score["native"]["boundHttpFiles"]==240
        assert all(v["observations"]["complete"]==120 for v in score["arms"].values()),score["arms"]
    raw_rows=[json.loads(l) for l in (physical/"records.jsonl").read_text(encoding="utf-8").splitlines()]
    try:
        check_native(a.out/"deliberately-missing-attachments",raw_rows)
    except (ValueError,FileNotFoundError):
        missing_refused=True
    else:
        raise AssertionError("missing native attachment accepted")
    write(a.out/"proof.json",{"scope":"loopback scripted HTTP and original F2q client/counter; no device or model",
           "scheduled":240,"received":score["observedRows"],"boundBodiesAndReplies":score["native"]["boundHttpFiles"],
           "routeMarkers":len(marks),"missingRawRejected":missing_refused,"hostFault":a.fault,
           "actualPerArmPlanned":[v["observations"]["scheduled"] for v in score["arms"].values()],
           "productionAccepted":score["productionAccepted"],
           "realEndpointCertified":score["ownerRouteVerified"],"returnSha256":args.return_sha256})


if __name__=="__main__":
    main()
