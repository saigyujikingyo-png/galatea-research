"""One control-local owner process, bound to the original public book and both registrations."""
import asyncio
import contextlib
import os
from pathlib import Path
import signal

from duplex_contract import (LIVE_SHA, MAX_LINE, TAG, certificate, digest, fields, file_sha,
                             live_book, need, parse, proc_birth, put, raw, read_pin, stamp)


class EdgeOwner:
    def __init__(self, config, root, issue, binding, iq, scope, issue_path=None, bindings_path=None):
        self.config = config
        self.root = root / "edge-control"
        self.root.mkdir(mode=0o700)
        self.run = self.root/"producer"
        self.seal_root = self.root/"return"
        self.central, self.issue, self.binding, self.iq = root, issue, binding, iq
        self.scope = scope
        self.issue_path, self.bindings_path = issue_path, bindings_path
        self.program, self.python, self.node, self.weights, self.book_path, manifest = (
            Path(config[k]) for k in ("program","python","node","weights","book","manifest"))
        need(all(p.is_absolute() for p in (self.program,self.python,self.node,self.weights,self.book_path,manifest))
             and self.program.name == "public_edge.py","absolute public owner paths required")
        self.book = live_book(read_pin(self.book_path, LIVE_SHA))
        source = parse(read_pin(manifest, issue["edge_source_sha256"]))
        fields(source, kind="public-live-edge-source/1")
        self.artifacts = self.program.with_name("edge_artifacts.py")
        for path in (self.program, self.artifacts):
            read_pin(path, source["files"][path.name])
        need(config["device"] in (("cpu",) if scope == "local-cpu" else ("cuda","cuda:0")), "edge device scope")
        imports = config["pythonpath"]
        need(all(Path(p).is_absolute() and Path(p).is_dir() for p in imports), "edge import roots")
        self.env = {**os.environ, "PYTHONPATH":os.pathsep.join(imports), "PYTHONDONTWRITEBYTECODE":"1",
                    "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1"}
        if scope == "local-cpu":
            self.env.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void")
        self.proc = None
        self.birth = None
        self.register = self.bound = self.observed = self.source = None
        self.core = None
        self.counter = 0
        self.unknown = False
        self.withdraw_attempted = False
        self.lock = asyncio.Lock()

    async def tool(self, label, *args):
        with (self.root/(label+".stderr")).open("xb") as err, (self.root/(label+".stdout")).open("xb") as out:
            proc = await asyncio.create_subprocess_exec(str(self.python), "-B", str(self.artifacts), *map(str,args),
                        stdin=asyncio.subprocess.DEVNULL, stdout=out, stderr=err, env=self.env, start_new_session=True)
        try:
            code = await asyncio.wait_for(proc.wait(), 30)
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid,signal.SIGKILL)
                await proc.wait()
        need(code == 0, label + " exited " + str(code))

    async def start(self, session, register):
        self.register = certificate(register, self.binding, session, self.iq, "register")
        for role, ack in register.items():
            fields(ack, scope=self.scope)
            need(read_pin(self.central/("register-"+role+".json"),digest(raw(ack))) == raw(ack),
                 "edge startup differs from saved register ACK")
        await self.tool("source", "source","--out",self.root/"source.json")
        read_pin(self.root/"source.json", self.issue["edge_source_sha256"])
        put(self.root/"launch-intent.json", {"ticket":TAG, "session":session, "scope":self.scope,
              "register_sha256":self.register,"edge_source_sha256":self.issue["edge_source_sha256"], **stamp()})
        argv = [self.python,"-B",self.program,"--book",self.book_path,"--book-sha256",LIVE_SHA,
                "--weights",self.weights,"--node",self.node,"--out",self.run,"--device",self.config["device"]]
        if self.scope == "physical":
            need(self.issue_path and self.bindings_path, "physical edge needs both signed documents")
            argv.extend(("--issue", self.issue_path,"--issue-sha256",self.iq,"--bindings",self.bindings_path,
                         "--bindings-sha256",self.configured_bindings_pin(),"--central",self.central))
        with (self.root/"producer.stderr").open("xb") as log:
            self.proc = await asyncio.create_subprocess_exec(*map(str,argv), stdin=asyncio.subprocess.PIPE,
                     stdout=asyncio.subprocess.PIPE, stderr=log, env=self.env, limit=MAX_LINE, start_new_session=True)
        self.birth = proc_birth(self.proc.pid)
        put(self.root/"launched.json", {"pid":self.proc.pid,"birth_ticks":self.birth, **stamp()})
        ready = await self.read()
        put(self.root/"ready-received.json", ready)
        need(ready == parse((self.run/"edge-ready.json").read_bytes()), "different durable edge ready")
        fields(ready, ticket=TAG,book_sha256=LIVE_SHA,kind="ready",journal_after_warmup=ready["journal_before_warmup"])
        self.bound = parse((self.run/"edge-binding.json").read_bytes())
        fields(self.bound, ticket=TAG,public_live_book_sha256=LIVE_SHA,edge_source_sha256=self.issue["edge_source_sha256"])
        if self.scope == "physical":
            fields(self.bound, scope="physical",issue_sha256=self.iq,session=session,register_sha256=self.register,
                   package_sha256=self.binding["package_sha256"])
        else:
            fields(self.bound, scope="cpu",issue_sha256=None,package_sha256=None)
        link = parse(read_pin(self.run/"edge-link-ready.json", ready["edge_link_sha256"]))
        warm = parse(read_pin(self.run/"vision/warmup.json", ready["warmup_sha256"]))
        fields(link,ticket=TAG,book_sha256=LIVE_SHA,journal_sequence=ready["journal_before_warmup"])
        fields(warm,kind="silent-pixel-warmup",attempted=2,returned=2,status="complete",pid=self.proc.pid,
               birth_ticks=str(self.birth),budgets=self.book["live_look"]["budgets"],profile=self.book["live_look"]["profile"])
        need(0 < link["ready_ns"] <= warm["start_ns"] < warm["end_ns"],"warmup precedes Core ready")
        self.core = {"pid":link["core_pid"], "birth_ticks":proc_birth(link["core_pid"])}
        need(self.core["birth_ticks"] and os.getpgid(self.core["pid"]) == self.proc.pid, "edge Core identity")
        put(self.root/"ready.json", {"session":session,"edge_binding":self.bound,"scope":self.scope,
               "register_sha256":self.register,"producer_binding_sha256":file_sha(self.run/"edge-binding.json"),
               "edge_ready_sha256":file_sha(self.run/"edge-ready.json"), "core":self.core, **stamp()})

    def configured_bindings_pin(self):
        pin = self.config["bindings_sha256"]
        fields(parse(read_pin(self.bindings_path,pin)), **self.binding)
        return pin

    async def read(self):
        line = await self.proc.stdout.readline()
        need(line and line.endswith(b"\n") and len(line)<=MAX_LINE, "edge owner EOF or incomplete reply")
        return parse(line)

    async def send(self, value):
        self.proc.stdin.write(raw(value))
        await self.proc.stdin.drain()

    async def call(self, op, **args):
        async with self.lock:
            need(self.proc and self.proc.returncode is None and not self.unknown,"edge session unavailable")
            if op == "withdraw":
                need(not self.withdraw_attempted, "withdraw already consumed")
                self.withdraw_attempted = True
            self.counter += 1
            req = {"id":self.counter,"op":op,**args}
            put(self.root/f"call-{self.counter}-intent.json", {**req, **stamp()})
            try:
                await self.send(req)
                msg = await self.read()
                put(self.root/f"call-{self.counter}-return.json", {**msg, **stamp()})
                fields(msg, id=self.counter)
                need("value" in msg and "error" not in msg, "edge owner " + str(msg.get("error","incomplete reply")))
                return msg["value"]
            except BaseException:
                self.unknown = True
                raise

    async def observe(self):
        put(self.root/"observe-intent.json", {"register_sha256":self.register, **stamp()})
        self.observed = await self.call("observe")
        need(self.observed == parse((self.run/"observed.json").read_bytes()), "different observed response")
        fields(self.observed, ref=self.book["ref"],book_sha256=LIVE_SHA)
        first = parse(read_pin(self.run/"vision/first-business.json",self.observed["first_business_sha256"]))
        warm = parse((self.run/"vision/warmup.json").read_bytes())
        fields(first, **{k:warm[k] for k in ("resident","pid","birth_ticks","thread_id","boot_id","profile","budgets")},
               attempted=2,returned=2,status="complete",equivalent_different_frame=True)
        need(first["start_ns"] >= warm["end_ns"], "first business precedes same-tower warmup")
        self.source = parse(read_pin(self.run/"source.json", self.observed["source_sha256"]))
        fields(self.source,ref=self.book["ref"])
        await self.current()

    async def lookup(self):
        value = await self.call("lookup", ref=self.source["ref"], look=self.source["expected_look"])
        need(value is None or value == self.source["committed"], "edge returned another source")
        return value

    async def current(self):
        origin = await self.lookup()
        need(origin is not None, "public source no longer current")
        return origin

    def inputs(self, role):
        o = self.observed
        read_pin(self.run/"source.json",o["source_sha256"])
        src = {k:self.source[k] for k in ("scope","expected_look","committed","ref")}
        files = {"source.json":raw(src)}
        if role == "B":
            pin = read_pin(self.run/"edge-receipt.json",o["edge_receipt_sha256"])
            blob = read_pin(self.run/"projections.safetensors",o["projection_sha256"])
            fields(parse(pin), sha256=digest(blob),bytes=len(blob),look=src["expected_look"])
            files.update({"edge-receipt.json":pin,"projections.safetensors":blob})
        else:
            heard = read_pin(self.run/"heard.json",o["heard_sha256"])
            fields(parse(heard)["record"], **self.book["hearing"])
            files.update({"heard.json":heard, "edge-pin.json":raw({"ref":src["ref"],
                          "journal_root":self.book["journal_root"],"edge_receipt_sha256":o["edge_receipt_sha256"]})})
        return files

    async def close(self):
        if self.proc is None:
            return {"spawned":False}
        error = None
        graceful = False
        try:
            if self.proc.returncode is None and not self.unknown:
                if self.source is not None and not self.withdraw_attempted:
                    withdrawal = await asyncio.wait_for(self.call("withdraw"), 4)
                    fields(withdrawal,available=False)
                if self.source is not None:
                    need(await asyncio.wait_for(self.lookup(),4) is None, "source still live after withdrawal")
                self.counter += 1
                req = {"id":self.counter,"op":"close"}
                put(self.root/"close-intent.json",{**req, **stamp()})
                await self.send(req)
                graceful = True
        except Exception as exc:
            error = repr(exc)
        # link_echo can be durable before the producer emits its ready response.
        if self.core is None and (self.run/"edge-link-ready.json").is_file():
            candidate = parse((self.run/"edge-link-ready.json").read_bytes()).get("core_pid")
            if type(candidate) is int:
                with contextlib.suppress(ProcessLookupError):
                    if os.getpgid(candidate) == self.proc.pid:
                        self.core = {"pid":candidate,"birth_ticks":proc_birth(candidate)}
        if self.proc.stdin:
            self.proc.stdin.close()
        forced = False
        try:
            code = await asyncio.wait_for(self.proc.wait(), 12 if graceful else 3)
        except TimeoutError:
            forced = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGKILL)
            code = await self.proc.wait()
        # A hard-killed producer can leave its Core in the process group it created.
        def core_state():
            if not self.core:
                return "unobserved"
            try:
                stat = (Path("/proc")/str(self.core["pid"])/"stat").read_text().rsplit(")",1)[1].split()
            except FileNotFoundError:
                return "gone"
            if stat[19] != self.core["birth_ticks"]:
                return "different_birth"
            return "zombie" if stat[0] == "Z" else "alive"
        if core_state() == "alive":
            with contextlib.suppress(ProcessLookupError):
                if os.getpgid(self.core["pid"]) == self.proc.pid:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    forced = True
            for _ in range(100):
                if core_state() != "alive":
                    break
                await asyncio.sleep(.02)
        state = core_state()
        clear = state in ("gone","different_birth","zombie")
        result = {"spawned":True,"pid":self.proc.pid,"birth_ticks":self.birth,"exit":code,"waited":True,
                  "core":self.core,"known_core_exited":clear if self.core else None,"core_state_after":state,"forced":forced,"error":error, **stamp()}
        put(self.root/"exit.json",result)
        if (self.run/"edge-binding.json").is_file():
            await self.tool("seal", "seal","--run",self.run,"--out",self.seal_root)
            result["edge_return_sha256"] = file_sha(self.seal_root/"EDGE-RETURN.json")
        return result

    async def distribute(self, clients, register, identities, simultaneous):
        from edge_channel import deliver, description, validate_manifest
        from uuid import uuid4
        audit = self.root/"delivery"
        audit.mkdir()
        async def one(role):
            ident = identities[role]
            f = self.inputs(role)
            m = {"ticket":TAG,"session":ident["session"],"issue_sha256":self.iq,"role":role,
                 "ref":self.book["ref"],"book_sha256":LIVE_SHA,"edge_source_sha256":self.issue["edge_source_sha256"],
                 "register_sha256":self.register,"delivery_nonce":uuid4().hex,"files":description(f),
                 "observed_sha256":digest(raw(self.observed)),"original_source_sha256":self.observed["source_sha256"],
                 "edge_receipt_sha256":self.observed["edge_receipt_sha256"]}
            validate_manifest(m,role,self.issue)
            put(audit/(role+"-manifest.json"), m)
            return await deliver(clients[role],ident,self.scope,m,f,register,self.current,audit)
        return dict(zip(("A","B"), await simultaneous(one(r) for r in ("A","B"))))

    async def answer(self, client, message, ident, stage, stage_nonce, pointer):
        from edge_channel import check_query
        q = message["query"]
        pin = digest(raw(q))
        fields(message, **ident, scope=self.scope,action="edge_rpc",stage_nonce=stage_nonce,request_sha256=pin)
        check_query(q,ident,stage,stage_nonce,pointer)
        fields(q,ref=self.source["ref"],look=self.source["expected_look"])
        base = self.root/("station-"+ident["role"]+"-"+q["id"])
        put(base.with_suffix(".intent"), {**message, **stamp()})
        if q["op"] == "lookup":
            value = await self.lookup()
        else:
            value = await self.call("withdraw")
            fields(value,available=False)
            need(await self.lookup() is None, "withdrawal did not reach the original Core")
        answer = {"id":q["id"],"request_sha256":pin,"ok":True,"value":value}
        put(base.with_suffix(".return"), {**answer, **stamp()})
        await client.send({**ident,"action":"edge_rpc_reply","stage_nonce":stage_nonce,"answer":answer})
