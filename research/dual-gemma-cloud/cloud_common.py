"""Files and value checks shared by the cloud operator and offline return reader."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sync_dir(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(path, value):
    """One immutable receipt. Do not hand out partly written JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    publish_bytes(path,(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode("utf-8"))


def publish_bytes(path,data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", prefix=".receipt-", dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    sync_dir(path.parent)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def safe_id(name):
    check(isinstance(name,str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}",name),"invalid identifier")
    return name


def within(base, name):
    root = Path(base).resolve()
    path = Path(name)
    check(not path.is_absolute() and ".." not in path.parts and bool(path.parts),"expected relative path")
    dest = (root/path).resolve()
    check(dest.is_relative_to(root) and dest!=root, "path leaves job directory")
    return dest


def positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0


def field(value, dotted):
    for part in dotted.split("."):
        value = value[part]
    return value


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    f=path.open("a+b")
    try:
        if os.name=="posix":
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif os.name=="nt":
            import msvcrt
            f.seek(0,os.SEEK_END)
            if not f.tell(): f.write(b"0"); f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            raise RuntimeError("unsupported store locking")
        yield f
    finally:
        f.close()
