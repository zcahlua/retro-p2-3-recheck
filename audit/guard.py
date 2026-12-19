"""Execution boundary. Device allocation belongs entirely to the caller."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

BASE = Path("/home/data/lulei/graph2edit-theory1")
WORK = BASE / "records/P3_Audit"
HERE = Path(__file__).resolve().parents[1]
P1 = BASE / "p1log.506GXZ/lg_compat"
P2 = BASE / "records/P2/valid_20261219T124108Z"
P3 = BASE / "records/P3/runs/p3_f1c21d9783336359a4c21aaa"
MODES = ("check","pilot","run","resume","verify")
_JOB = ContextVar("audit_context", default=None)


class Stop(RuntimeError):
    """Invalid authority, inconsistent evidence or resource exhaustion."""


def need(ok, message):
    if not ok:
        raise Stop(message)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False)


def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def digest(obj):
    return sha(encode(obj))


def name(rel):
    p = Path(rel)
    need(p.parts and str(p)==rel and not p.is_absolute() and ".." not in p.parts and
         not any(re.search(r"(^|[^a-z])test([^a-z]|$)",s,re.I) for s in p.parts), "unsafe input name")
    return p


def physical(path):
    need(path.resolve() == path.absolute() and path.is_file(), "missing or linked artifact: "+str(path))
    return path


def checksum(path):
    h = hashlib.sha256()
    with physical(path).open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(physical(path).read_bytes())


def manifest(text, required):
    table = {}
    for entry in text.splitlines():
        key,sep,path=entry.partition("  ")
        need(sep and re.fullmatch("[a-f0-9]{64}",key) and path in required and path not in table,
             "invalid receipt entry")
        table[path]=key
    need(set(table)==set(required) and table, "missing receipt entries")
    return table


def validate(facts):
    f=facts
    need(f["system"]=="linux" and f["host"]=="lhu-supgpu02","authorized server only")
    need(f["root"]==f["cwd"]==WORK and f["prefix"]=="/home/chenrq/miniforge3/envs/gnn270",
         "wrong audit work directory or Python prefix")
    need(f["isolated"] and f["no_write"] and f["threads"]==1,"isolated interpreter and single host thread required")
    need(f["mode"] in MODES and f["checked"]=="yes" and f["authorized"]=="P2_P3_AUDIT_READONLY",
         "audit scope or prior job checks missing")
    need(f["until"]>f["now"],"audit budget has expired")


def require_server():
    c=_JOB.get()
    need(c and os.getpid()==c["pid"] and time.time()<c["until"],"verified audit job required")
    return c


def require_device():
    c=require_server()
    need(c["mask"]==os.environ.get("CUDA_VISIBLE_DEVICES"),"external allocation changed")
    return c["device"]


def probe(torch):
    backend=torch.cuda
    need(backend.is_available() and backend.device_count()==1,"expected exactly one externally visible CUDA device")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    trial=torch.arange(3,dtype=torch.float64,device=device)
    need(trial.is_cuda and trial.device.index==backend.current_device() and trial.sum().item()==3,"device check failed")
    backend.synchronize()
    return trial.device


def claim(before,after,pid):
    current={u for p,u in after if p==pid}
    need(len(current)==1,"unable to resolve unique CUDA process")
    uuid=next(iter(current))
    need(not any(u==uuid for _,u in before) and not any(u==uuid and p!=pid for p,u in after),
         "another process occupies the assigned device")
    return uuid


def _query(field):
    text=subprocess.run(["nvidia-smi",field,"--format=csv,noheader,nounits"],stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,check=True,text=True,timeout=15).stdout
    result=set()
    for line in text.strip().splitlines():
        part=line.split(",")
        need(len(part)==2 and part[0].strip().isdecimal() and part[1].strip().startswith("GPU-"),
             "unresolved device inventory")
        result.add((int(part[0]),part[1].strip()))
    return result


def _deadline(*args):
    raise TimeoutError("budget exhausted")


@contextmanager
def session(mode):
    need(sys.platform=="linux" and socket.gethostname()=="lhu-supgpu02", "authorized server only")
    until=os.environ.get("AUDIT_DEADLINE_EPOCH","")
    need(until.isdecimal() and len(until)<=11, "absolute UTC deadline required")
    data=dict(system=sys.platform,host=socket.gethostname(),cwd=Path.cwd(),root=HERE,prefix=sys.prefix,
              isolated=sys.flags.isolated,no_write=sys.dont_write_bytecode,mode=mode,
              authorized=os.getenv("AUDIT_SCOPE"),checked=os.getenv("AUDIT_JOBS_CHECKED"),
              now=time.time(),until=int(until),threads=len(os.sched_getaffinity(0)))
    validate(data)
    need(all(os.getenv(t+"_NUM_THREADS")=="1" for t in ("OMP","MKL","NUMEXPR","OPENBLAS")),
         "thread limits missing")
    os.umask(0o077)
    fd=os.open(WORK/".audit.lock",os.O_CREAT|os.O_NOFOLLOW|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM,_deadline)
        signal.setitimer(signal.ITIMER_REAL,max(.001,int(until)-time.time()))
        visible=os.environ.get("CUDA_VISIBLE_DEVICES")
        inventory=_query("--query-gpu=index,uuid")
        eligible={u for i,u in inventory if visible is None or visible in (u,str(i))}
        need(len(eligible)==1, "caller allocation is missing or ambiguous")
        before=_query("--query-compute-apps=pid,gpu_uuid")
        need(not any(u in eligible for _,u in before), "assigned resource busy")
        import torch
        device=probe(torch)
        pid=os.getpid()
        uuid=claim(before,_query("--query-compute-apps=pid,gpu_uuid"),pid)
        need(uuid in eligible,"CUDA mapping does not match the supplied resource")
        info=dict(mode=mode,host=data["host"],pid=pid,deadline=int(until),started=utc(),
                  device_name=torch.cuda.get_device_name(),device_uuid=uuid,device=str(device),
                  python=sys.version.split()[0],torch=str(torch.__version__),cuda=torch.version.cuda,
                  affinity=sorted(os.sched_getaffinity(0)))
        token=_JOB.set(dict(device=device,pid=pid,until=int(until),mask=visible,info=info))
        try:
            yield info
        finally:
            _JOB.reset(token)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        os.close(fd)
