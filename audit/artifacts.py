"""Read-only sources and independently committed P3_Audit artifacts."""
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
from tempfile import mkdtemp, NamedTemporaryFile

from .guard import checksum, encode, manifest, name, need, physical, read, utc


def _sync(d):
    fd=os.open(d,os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path,obj):
    need(path.parent.is_dir() and path.resolve()==path.absolute() and not path.exists(),"existing output or path alias")
    with NamedTemporaryFile(dir=path.parent,prefix=".pending-",delete=False) as f:
        f.write((encode(obj)+"\n").encode())
        f.flush()
        os.fsync(f.fileno())
    os.link(f.name,path)
    os.unlink(f.name)
    _sync(path.parent)


@contextmanager
def publish(path):
    need(path.resolve()==path.absolute() and not path.exists(),"refuse to replace published directory")
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(mkdtemp(dir=path.parent,prefix=".unpublished-"+path.name+"-"))
    yield tmp
    for file in tmp.iterdir():
        need(file.is_file() and not file.is_symlink(),"invalid publish member")
        with file.open("rb") as f:
            os.fsync(f.fileno())
    _sync(tmp)
    need(not path.exists() and not path.is_symlink(),"another publisher exists")
    tmp.rename(path)
    _sync(path.parent)


def state(root):
    need(root.resolve()==root.absolute(),"linked audit destination")
    if not root.exists():
        return "fresh"
    physical(root/"identity.json")
    if (root/"results").exists():
        physical(root/"results/COMPLETE")
        return "complete"
    if (root/"pilot.json").exists() and not (root/"full.json").exists():
        return "pilot"
    return "interrupted"


def begin(root,binding,action):
    current=state(root)
    permitted={"fresh":{"pilot","run"},"pilot":{"run","resume"},"interrupted":{"resume"},"complete":{"verify"}}
    need(action in permitted[current],"invalid action for "+current+" job; inspect progress before continuing")
    if current=="fresh":
        with publish(root) as tmp:
            write(tmp/"identity.json",binding)
    need(read(root/"identity.json")==binding,"cannot resume across a code, rules, source or software change")
    if action in ("run","resume") and not (root/"full.json").exists():
        write(root/"full.json",dict(mode=action,utc=utc()))


def store(folder,key,rows):
    with publish(folder) as tmp:
        path=tmp/"audit.jsonl.gz"
        count=0
        with gzip.GzipFile(filename=str(path),mode="wb",compresslevel=3,mtime=0) as stream:
            for row in rows:
                stream.write(encode(row).encode()+b"\n")
                count+=1
        need(count,"empty audit slice")
        write(tmp/"index.json",dict(identity=key,count=count,sha256=checksum(path)))


def load(folder,key):
    meta=read(folder/"index.json")
    path=folder/"audit.jsonl.gz"
    need(meta["identity"]==key and meta["sha256"]==checksum(path),"slice digest or identity mismatch")
    count=0
    with gzip.open(path,"rt",encoding="utf8") as stream:
        for row in stream:
            count+=1
            yield json.loads(row)
    need(count==meta["count"] and count>0,"audit slice count changed")


def _inventory(prior,final):
    paths=list(prior)+["results/"+f for f in final]
    need(len(set(paths))==len(paths) and final,"invalid result inventory")
    for rel in paths:
        name(rel)
    return set(paths)


def seal(tmp,root,prior,final):
    need({p.name for p in tmp.iterdir()}==set(final),"unaccounted audit output or missing table")
    index=tmp/"SHA256SUMS"
    with index.open("x",encoding="utf8") as stream:
        for key in sorted(_inventory(prior,final)):
            path=tmp/key[8:] if key.startswith("results/") else root/key
            stream.write(checksum(path)+"  "+key+"\n")
    (tmp/"COMPLETE").write_text(checksum(index)+"  results/SHA256SUMS\n",encoding="utf8")


def verify(root,prior,final):
    folder=root/"results"
    marker=physical(folder/"COMPLETE").read_text(encoding="utf8")
    index=folder/"SHA256SUMS"
    value=checksum(index)
    need(marker==value+"  results/SHA256SUMS\n","invalid result marker")
    table=manifest(index.read_text(encoding="utf8"),_inventory(prior,final))
    for path,expected in table.items():
        need(checksum(root/path)==expected,"changed audit artifact "+path)
    return dict(files=len(table),sha256=value)
