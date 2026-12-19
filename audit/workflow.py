"""Blind reconstruction, sealed fragments and independent reconciliation. Server entry only."""
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import hashlib
from itertools import islice, zip_longest
import resource
import shutil
import sys
from time import monotonic

from . import artifacts, chemistry, compare, first_error, numerical, p2summary, sources, structure, summary
from .guard import (HERE, WORK, P2, checksum, digest, encode, need,
                    physical, read, require_device, require_server, utc)
from .sources import BLOCK, SIZES, VAL, P3_RESULTS

FINAL=("manifest.json","AUDIT_REPORT.md","differences.jsonl.gz","comparisons.json",
       "p2_counts.json","p2_first.csv","p2_steps.csv","p2_coverage.csv","p2_metrics.csv",
       "train_strata.csv","valid_strata.csv","candidate_review.csv.gz","uncertainty.csv.gz",
       "coverage.json","sensitivity.json","joint.json","gate_comparison.json","opportunity.json",
       "numerical.json","numerical_diagnostics.csv")
REFERENCES=("train.jsonl","valid.jsonl","labels.json")
STREAMS=("reference","outcomes","beam")


def verdict(core,evidence,numeric):
    return "REVIEW" if core or numeric else "EVIDENCE_DIFF" if evidence else "MATCH"


def inventory():
    items=["identity.json","full.json","references/index.json"]
    items.extend("references/"+file for file in REFERENCES)
    for split,n in SIZES.items():
        for i in range((n+BLOCK-1)//BLOCK):
            for name in ("index.json","audit.jsonl.gz"):
                items.append(f"segments/{split}/{i:06d}/"+name)
    return items


def batches(iterable):
    stream=iter(iterable)
    while True:
        next_block=list(islice(stream,BLOCK))
        if next_block:
            yield next_block
        else:
            break


def traces(payload,rid,run):
    """Normalize only the fields introduced by the P1 JSONL writer."""
    def tag(row,beam=False):
        need(("reaction_id" in row or beam) and row.get("reaction_id",rid)==rid and
             row.get("run_id",run)==run,"source trace identity mismatch")
        return {**row,"run_id":run,"reaction_id":rid}
    need(payload["reference"] and payload["beam"],"empty reference or candidate trace")
    return ([tag(row) for row in payload["reference"]],tag(payload["outcome"]),
            [tag(row,True) for row in payload["beam"]])


def trace_signature(rows):
    h=hashlib.sha256()
    for r in rows:
        h.update((encode(r)+"\n").encode("utf8"))
    return {"sha256":h.hexdigest(),"n":len(rows)}


def match_stream(stream,meta):
    h=hashlib.sha256()
    for _ in range(meta["n"]):
        line=stream.readline()
        need(line.endswith(b"\n"),"truncated P1 trace")
        h.update(line)
    need(h.hexdigest()==meta["sha256"],"P1 shard and merged trace disagree")


def make_item(entry,vocab,ordinal):
    """No P2/P3 candidate, group, gate or prediction tables enter either calculation."""
    require_server()
    ref=entry["reference"]
    rid=ref["reaction_id"]
    phase="structure"
    try:
        item=structure.derive(ref,vocab,entry["product_key"],chemistry.replay(ref),chemistry.compare)
        if ref["split"]=="valid":
            phase="P1 shard"
            rows,outcome,beam=traces(sources.p1_case(ref,ordinal),rid,VAL.name)
            item["streams"]={k:trace_signature(v) for k,v in zip(STREAMS,(rows,[outcome],beam))}
            phase="first error"
            first,steps=first_error.recompute(ref,vocab,rows,outcome,beam)
            phase="valid join"
            item["reference"]=[{k:r[k] for k in ("atom_maps","bond_maps","state_key","gold_site","gold_head","gold_label")}
                               for r in rows]
            item.update(p2=first,diagnostics=steps)
            item["row"]=structure.join(item,first,rows)
            for s,r in zip(item["steps"],rows):
                if s["head"]!="bond" or s["label"] is None or s["state_key"] is None:
                    continue
                # If a native state differs, never compare numeric scores at an unverified index.
                if not structure.aligned(s,r):
                    continue
                labels=len(vocab["bond"])
                scores=first_error._scores(r,r["width"])[s["label"]:len(s["bond_maps"])*labels:labels]
                s["fp32"]=compare.ties(s,scores)
                for c in s["candidates"]:
                    if c["same_t2"]:
                        c["saved_gap"]=abs(scores[c["site"]]-scores[s["gold_site"]])
        return item
    except Exception as exc:
        print(encode(dict(stage=phase,reaction_id=rid,error=type(exc).__name__)),flush=True)
        raise


def _key(identity,split,i,batch):
    need(split in SIZES and batch and all(r["reference"]["split"]==split for r in batch),"mixed input splits")
    return dict(job=identity,split=split,index=i,source_sha256=digest(batch),rows=len(batch))


def _read_slice(path,key,batch):
    for item,source in zip_longest(artifacts.load(path,key),batch):
        need(item and source,"slice length changed")
        ref=source["reference"]
        need(all(item["row"][k]==ref[k] for k in sources.IDENTITY)
             and item["row"]["product_key"]==source["product_key"] and
             len(item["steps"])==ref["n_edits"] and
             all(s["step"]==j for j,s in enumerate(item["steps"],1)),
             "broken audit ID, step order or product linkage")
        if ref["split"]=="valid":
            need(item["p2"]["reaction_id"]==ref["reaction_id"] and len(item["diagnostics"])==ref["n_edits"],
                 "incomplete P2 reconstruction")
        else:
            need(not ({"top1","first_error","pred_map","pred_site"} & item["row"].keys()) and
                 "p2" not in item,"training predictions forbidden")
        yield item


def produce(path,identity,split,i,batch,vocab,make=make_item):
    key=_key(identity,split,i,batch)
    reusable=path.exists()
    if reusable:
        for _ in _read_slice(path,key,batch):
            pass
    else:
        def items():
            for j,entry in enumerate(batch,i*BLOCK):
                yield make(entry,vocab,j)
        artifacts.store(path,key,items())
    return reusable


def _prepare(root,identity):
    require_server()
    dest=root/"references"
    if not dest.exists():
        with artifacts.publish(dest) as tmp:
            population=sources.reextract(tmp)
            hashes={s:checksum(tmp/s) for s in REFERENCES}
            artifacts.write(tmp/"index.json",dict(identity=identity,files=hashes,population=population))
    header=read(dest/"index.json")
    need(header["identity"]==identity and header["files"]=={s:checksum(dest/s) for s in REFERENCES},
         "audit reference cache changed")
    return header["population"],read(dest/"labels.json")


def split_batches(root,split,pilot):
    need(split in SIZES, "unknown panel")
    stream=sources.jsonl(root/"references"/(split+".jsonl"))
    n=0
    for idx,batch in enumerate(batches(stream)):
        need(len(batch)==min(BLOCK,SIZES[split]-n), "reference partition size drift")
        path=root/"segments"/split/f"{idx:06d}"
        yield idx,path,batch
        n+=len(batch)
        if pilot:
            break
    need(n==(BLOCK if pilot else SIZES[split]),"wrong source panel length")


def reconstruct(root,identity,vocab,pilot):
    result={}
    for split in SIZES:
        start=monotonic()
        fresh=restored=size=0
        for idx,path,batch in split_batches(root,split,pilot):
            require_device()
            if produce(path,identity,split,idx,batch,vocab):
                restored+=len(batch)
            else:
                fresh+=len(batch)
            size+=(path/"audit.jsonl.gz").stat().st_size
            if idx%8==0 or fresh+restored==SIZES[split]:
                print(encode(dict(phase="rebuild",time=utc(),split=split,new=fresh,restored=restored,
                                  seconds=round(monotonic()-start,2),bytes=size)),flush=True)
        result[split]=dict(computed=fresh,reused=restored,bytes=size,seconds=monotonic()-start)
    return result


def _inspect(root,identity,pilot,log,tables,panels,streams,export=None):
    firsts,diagnostics=[],[]
    allrows={s:[] for s in SIZES}
    beam_count=0
    for split in SIZES:
        for idx,path,batch in split_batches(root,split,pilot):
            require_device()
            new=_read_slice(path,_key(identity,split,idx,batch),batch)
            old=sources.comparison_rows(split,idx,[e["reference"] for e in batch])
            for item,prior in zip_longest(new,old):
                need(item is not None and prior is not None, "unpaired case")
                row=item["row"]
                compare.old_item(item,prior,log)
                tables.consume(log,item)
                panels[split].consume(item)
                allrows[split].append(row)
                if split=="valid":
                    for k in STREAMS:
                        match_stream(streams[k],item["streams"][k])
                    beam_count+=item["streams"]["beam"]["n"]
                    if row["reference_set_match"] is True:
                        panels["valid_matched"].consume(item)
                    firsts.append(item["p2"])
                    diagnostics.extend(item["diagnostics"])
                if export:
                    export.add(item)
            if idx%32==0:
                print(encode(dict(phase="contrast",split=split,processed=len(allrows[split]),utc=utc())),flush=True)
    if not pilot:
        need(all(not stream.read(1) for stream in streams.values()), "extra merged P1 rows")
    tables.finish(log,pilot)
    return allrows,firsts,diagnostics,beam_count


def _streams(stack):
    return {s:stack.enter_context(physical(VAL/"trace"/(s+".jsonl")).open("rb")) for s in STREAMS}


def _panelset():
    return {s:summary.Panel(s) for s in (*SIZES,"valid_matched")}


def _resource():
    require_device()
    import torch
    torch.cuda.synchronize()
    return dict(rss_max_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cuda_peak_bytes=torch.cuda.max_memory_allocated(),free_disk=shutil.disk_usage(WORK).free)


def _pilot(root,identity,rule,counts):
    import io
    changes=io.StringIO()
    log=compare.Differences(changes)
    panels=_panelset()
    with ExitStack() as stack:
        _inspect(root,identity,True,log,compare.Tables(rule),panels,_streams(stack))
    result=dict(state="PILOT_ONLY",run=root.name,scope="first complete slice in each original split",
                counts=counts,changes=log.summary(),gate=None,resources=_resource(),utc=utc())
    artifacts.write(root/"pilot.json",dict(result,examples=changes.getvalue().splitlines()[:20]))
    return result


def _summary(rows):
    valid=rows["valid"]
    selected=[r for r in valid if r["reference_set_match"] is True]
    mismatched=[r for r in valid if r["reference_set_match"] is False]
    a,b=(Counter(row["cluster_id"] for row in rows[v]) for v in SIZES)
    shared=a.keys() & b.keys()
    small=dict(eligible=len(mismatched),hits=sum(r["top1"] for r in mismatched),
               first_error=dict(Counter(r["first_error"] for r in mismatched)),
               groups={g:dict(Counter(r[g] for r in mismatched)) for g in structure.GROUPS})
    return dict(cross_split=dict(shared_clusters=len(shared),shared_train_rows=sum(a[k] for k in shared),
                                 shared_valid_rows=sum(b[k] for k in shared)),
                valid_mismatch=small,valid=dict(joint=summary.joint(valid)),
                valid_matched=dict(joint=summary.joint(selected)),gate=summary.gate(valid))


def _aggregates(tmp,panels,rows,firsts,diags,events,log,population):
    from . import output
    for panel in panels.values():
        panel.check(log)
    complete={k:v.as_dict() for k,v in panels.items()}
    controls={k:v.pop("exploratory") for k,v in complete.items()}
    artifacts.write(tmp/"coverage.json",complete)
    artifacts.write(tmp/"sensitivity.json",dict(exploratory_only=True,affects_decision=False,panels=controls))
    meta=population["valid"]
    coverage,metrics=p2summary.tables(firsts,diags,events,
        source_counts=(meta["rows"],meta["exclusions"].get("add_bond",0)))
    for records,label,keys in ((coverage,"coverage",["scope","item"]),(metrics,"metrics",["scope","head","metric"])):
        output.csv_rows(tmp/f"p2_{label}.csv",records)
        log.by_key("P2."+label,records,compare.table(P2/(label+".csv"),keys),keys)
    cross=p2summary.cross(firsts)
    output.cross_check(cross,physical(P2/"failure_atlas.md").read_text(encoding="utf8"),log)
    counts=dict(topk={str(k):sum(int(r["top"+str(k)]) for r in firsts) for k in (1,3,5,10)},
                eligible=len(firsts),reference_steps=len(diags),beam_events=events,cross=cross)
    compare.p1_totals(firsts,counts,log)
    artifacts.write(tmp/"p2_counts.json",counts)
    new=_summary(rows)
    fresh_gate=new["gate"]
    old_gate=read(P3_RESULTS/"gate.json")
    summary.walk(log,"P3.summary",[],new,read(P3_RESULTS/"analysis.json")["summary"])
    summary.walk(log,"P3.gate",[],fresh_gate,old_gate)
    op=summary.opportunities(rows["valid"])
    summary.walk(log,"P3.opportunity",[],op,read(P3_RESULTS/"opportunity.json"))
    artifacts.write(tmp/"gate_comparison.json",dict(audit=fresh_gate,prior=old_gate,changed=fresh_gate["decision"]!=old_gate["decision"]))
    artifacts.write(tmp/"joint.json",{k:v for k,v in new.items() if k!="gate"})
    artifacts.write(tmp/"opportunity.json",op)
    return counts,new


def _report(root,identity,rule,counts,population,info,started):
    require_device()
    from . import output
    with artifacts.publish(root/"results") as tmp:
        panels=_panelset()
        with ExitStack() as stack:
            stream=stack.enter_context(gzip.open(tmp/"differences.jsonl.gz","xt",encoding="utf8"))
            log=compare.Differences(stream)
            tables=compare.Tables(rule)
            exporter=output.Exports(tmp,stack)
            rows,firsts,steps,events=_inspect(root,identity,False,log,tables,panels,_streams(stack),exporter)
            need(all(len(rows[s])==n for s,n in SIZES.items()),"incomplete audit populations")
            p2stats,core=_aggregates(tmp,panels,rows,firsts,steps,events,log,population)
        # Old numerical values enter only inside the final comparator after recomputation.
        print("Reconciled both split ledgers. Starting independent numerical audit.",flush=True)
        if any(r["reference_set_match"] is None for r in rows["valid"]):
            note="one or more valid terminal states could not be independently reconstructed"
            numeric=dict(differences=1,incomplete=True,reason=note)
            artifacts.write(tmp/"numerical.json",dict(summary=numeric,differences=[dict(key="valid_replay",reason=note)]))
            (tmp/"numerical_diagnostics.csv").write_text(",".join(numerical.HEADER)+"\n",encoding="utf8")
        else:
            numeric=numerical.check(rows["train"],rows["valid"],P3_RESULTS,tmp)
        result=verdict(log.core,log.details,numeric["differences"])
        checks=log.summary()
        checks["numerical"]=numeric
        artifacts.write(tmp/"comparisons.json",checks)
        manifest=dict(status=result,identity=identity,job=root.name,stage="P3_Audit",source_rule=rule,
                      reextracted=population,partitions=counts,totals=dict(beam_events=events,p2_steps=len(steps),
                          candidates={k:panels[k].units["candidates"]["examined"] for k in SIZES}),
                      execution=info,gate=core["gate"]["decision"],next_stage_started=False,
                      model_forward=False,trained=False,test_access=False,
                      elapsed_this_command_seconds=monotonic()-started,resources=_resource(),ended=utc())
        output.render(tmp,manifest,core,p2stats,checks,panels)
        artifacts.write(tmp/"manifest.json",manifest)
        binding=read(root/"identity.json")
        from .policy import verify_package
        need(binding["inputs"]==sources.authenticate() and binding["code"]==verify_package(),
             "inputs changed during audit")
        need(not {"models","p3","retroexp","p2_analyze","prepare_data"} & sys.modules.keys(),
             "prohibited source or model import")
        artifacts.seal(tmp,root,inventory(),FINAL)


def verified(root,identity):
    require_server()
    receipt=artifacts.verify(root,inventory(),FINAL)
    out=root/"results"
    m=read(out/"manifest.json")
    stats=read(out/"comparisons.json")
    outcome=verdict(stats["core"],stats["evidence"],stats["numerical"]["differences"])
    need(m["identity"]==identity and m["job"]==root.name and m["status"]==outcome and
         not any(m[k] for k in ("test_access","model_forward","trained","next_stage_started")) and
         read(out/"numerical.json")["summary"]==stats["numerical"],"audit manifest contradiction")
    # Rebuild the confirmed and inclusive decisions from the independent sealed rows.
    train,valid=[],[]
    for split,bucket in (("train",train),("valid",valid)):
        for i,path,batch in split_batches(root,split,False):
            bucket.extend(item["row"] for item in _read_slice(path,_key(identity,split,i,batch),batch))
        need(len(bucket)==SIZES[split] and len({x["reaction_id"] for x in bucket})==len(bucket),
             "incomplete per-reaction audit")
        with physical(out/f"{split}_strata.csv").open(encoding="utf8",newline="") as f:
            reader=csv.DictReader(f)
            for row,stored in zip_longest(bucket,reader):
                need(row and stored and all(compare.cell(row.get(k),v) for k,v in stored.items()) and
                     set(stored)==set(output_fields(split)),"exported audit strata do not match the sealed slices")
    gate=summary.gate(valid)
    need(gate==read(out/"gate_comparison.json")["audit"] and m["gate"]==gate["decision"] and
         read(out/"joint.json")["valid"]["joint"]==summary.joint(valid) and
         read(out/"opportunity.json")==summary.opportunities(valid),"sealed audit gate or intersection drift")
    return dict(state="VERIFIED",audit=outcome,run=root.name,receipt=receipt,
                differences={"core":stats["core"],"evidence":stats["evidence"],"numerical":stats["numerical"]["differences"]},
                original_gate=read(out/"gate_comparison.json")["prior"]["decision"],independent_gate=gate["decision"])


def output_fields(split):
    return compare.ROW_KEYS+compare.EXTRA+(compare.OUTCOME if split=="valid" else [])


def execute(mode):
    context=require_server()
    require_device()
    started=monotonic()
    need(mode==context["info"]["mode"],"unapproved action")
    from .policy import verify_package
    package=verify_package()
    inputs=sources.authenticate()
    anchors=read(HERE/"anchors.json")
    rule=anchors["p3_rule"]
    import numpy as np
    version=sources.bind_helpers()
    env=dict(numpy=np.__version__,rdkit=version,**{k:context["info"][k] for k in ("torch","python","cuda","host")})
    binding=dict(schema=1,code=package,inputs=inputs,environment=env,scope="sealed train/valid only")
    identity=digest(binding)
    root=WORK/"jobs"/("audit_"+identity[:24])
    state=artifacts.state(root)
    print(encode(dict(mode=mode,run=root.name,state=state,inputs=inputs,allocation=context["info"],
                      setup_seconds=monotonic()-started)),flush=True)
    if mode=="verify":
        artifacts.begin(root,binding,mode)
        return verified(root,identity)
    chem_checks=chemistry.sanity()
    need(chem_checks.get("passed") is True,"native chemistry smoke failed")
    numeric_checks=numerical.sanity()
    if mode=="check":
        return dict(state="CHECKED",previous=state,run=root.name,inputs=inputs,chemistry=chem_checks,
                    numerical=numeric_checks,resources=_resource(),gate=None)
    need(not any(p!=root for p in (WORK/"jobs").glob("audit_*")),"another identity exists; reconcile before launching")
    artifacts.begin(root,binding,mode)
    print("Reconstructing or verifying raw reference cache.",flush=True)
    population,vocab=_prepare(root,identity)
    pilot=mode=="pilot"
    counts=reconstruct(root,identity,vocab,pilot)
    if pilot:
        return _pilot(root,identity,rule,counts)
    _report(root,identity,rule,counts,population,context["info"],started)
    need(verify_package()==package,"audit source changed")
    return verified(root,identity)
