"""Check the signed local descriptor channel in the original CPU image, without GPU or network devices."""
import hashlib
import multiprocessing
import os

from duplex_contract import TAG, fields, need

BODY = b"galatea-w02-sealed-stage-cpu-probe"
PIN = hashlib.sha256(BODY).hexdigest()


def worker(pipe):
    from model.stage_ipc import WorkerChannel
    try:
        request=pipe.recv()
        channel=WorkerChannel(request["channel"],request["station_pid"],lambda _:None)
        try:
            pipe.send({"channel":channel.id,"worker_pid":os.getpid()})
            meta=pipe.recv()
            with channel.mapping(meta) as mapping:
                pipe.send(dict(bytes=mapping.nbytes,inode=mapping.inode,sha256=hashlib.sha256(mapping.buffer).hexdigest(),
                               worker_pid=os.getpid(),effective_uid=os.geteuid()))
        finally:
            channel.close()
    finally:
        pipe.close()


def probe():
    from model.stage_ipc import Publisher, sealed_copy
    ctx=multiprocessing.get_context("fork")
    parent,child=ctx.Pipe()
    process=ctx.Process(target=worker,args=(child,))
    process.start()
    child.close()
    def reply():
        need(parent.poll(8),"descriptor qualification timed out")
        return parent.recv()
    def connect(action,req):
        need(action=="stage_channel_open","wrong probe action")
        parent.send(req)
        return reply()
    try:
        publisher=Publisher(connect)
        try:
            meta={"ticket":TAG,"payload_bytes":len(BODY),"sha256":PIN}
            with sealed_copy(memoryview(BODY)) as fd, publisher.offer(meta,fd):
                parent.send(meta)
                observed=reply()
                fields(observed,bytes=len(BODY),sha256=PIN,inode=os.fstat(fd).st_ino,
                       worker_pid=process.pid,effective_uid=os.geteuid())
        finally:
            publisher.close()
        process.join(8)
        need(process.exitcode==0,"descriptor worker did not exit cleanly")
        result={**observed,"station_pid":os.getpid(),"wait_exit":process.exitcode}
        return validate(result)
    finally:
        parent.close()
        if process.is_alive():
            process.kill()
            process.join(5)


def validate(result):
    fields(result,sha256=PIN,bytes=len(BODY),wait_exit=0)
    need(all(type(result[key]) is int and result[key]>0 for key in ("station_pid","worker_pid","inode")) and
         result["station_pid"]!=result["worker_pid"] and type(result["effective_uid"]) is int and result["effective_uid"]>=0,
         "missing cross-process sealed descriptor")
    return result
