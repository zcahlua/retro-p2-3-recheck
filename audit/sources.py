"""Immutable input contracts. The only shared executable dependency is the pinned P1 upstream chemistry."""
import csv
import gzip
import importlib.util
import json
from itertools import zip_longest
import os
from pathlib import Path
import sys

from .guard import (BASE, HERE, P1, P2, P3, checksum, digest, encode, manifest, name, need,
                    physical, read, require_server, sha)

SIZES={"train":39985,"valid":4998}
RAW={"train":40008,"valid":5001}
BLOCK=64
NATIVE=P1/"records/P0/snapshot/Graph2Edits-b12e973"
PRE=P1/"runs/prepare-0709e83f15fda2a2-001"
PAR=P1/"runs/parity-e83d79b9af819939-001"
VAL=P1/"runs/valid-8563b3c323ad456b-001"
P3_RESULTS=P3/"results"
P2_FILES=set(("inputs.sha256 shards.sha256 first_error.csv step_diagnostics.csv mismatches.jsonl integrity.json "
              "coverage.csv metrics.csv failure_atlas.md examples.md HANDOFF.md").split())
P1_FILES={
    PRE:"eligibility.jsonl valid.jsonl vocab.json data_manifest.json data_flow.csv",
    PAR:"parity.json hand_checks.json failure_index.csv",
    VAL:"trace/reference.jsonl trace/outcomes.jsonl trace/beam.jsonl valid_summary.json failure_index.csv baseline_valid.md",
}
IDENTITY=("split","reaction_id","source_row","cluster_id","n_edits","overlong","oov")


def fragment_name(split,i):
    need(split in SIZES and type(i) is int and 0<=i*BLOCK<SIZES[split],"invalid reference partition")
    return f"chunks/{split}/{i:06d}"


def p3_files():
    paths={"binding.json","group_rules.lock.json","CODE.sha256","full_started/meta.json",
           "prepare/receipt.json","prepare/train_reference.jsonl"}
    paths.update("results/"+s for s in ("HANDOFF.md P3_REPORT.md analysis.json association.json "
                 "diagnostics.csv gate.json manifest.json opportunity.csv opportunity.json").split())
    for split in (*SIZES,"valid_matched"):
        for member in ("coverage.csv","coverage.json"):
            paths.add(f"results/{split}/{member}")
    for split,size in SIZES.items():
        paths.update(f"results/{split}/{f}.csv" for f in ("strata","steps"))
        for index in range((size+BLOCK-1)//BLOCK):
            paths.update(fragment_name(split,index)+"/"+f for f in ("receipt.json","cases.jsonl.gz"))
    return paths


def csv_root():
    require_server()
    explicit=os.getenv("AUDIT_INPUTS_DIR")
    d=Path(explicit if explicit else read(P1/"configs/p1.server.json")["inputs_dir"])
    need(d.is_absolute() and BASE in d.parents and d.resolve()==d and d.is_dir(),"untrusted input path")
    name(str(d.relative_to(BASE)))
    return d


def _expected_list(path,keys):
    return manifest(physical(path).read_text(encoding="utf8"),keys)


def _index(root,expected,keys):
    need(checksum(root/"SHA256SUMS")==expected,"wrong archive: "+str(root))
    need(_expected_list(root/"COMPLETE",{"SHA256SUMS"})["SHA256SUMS"]==expected,"incomplete archive")
    table=_expected_list(root/"SHA256SUMS",keys)
    for rel,value in table.items():
        need(checksum(root/name(rel))==value,"changed input: "+rel)
    return table


def authenticate():
    require_server()
    pin=read(HERE/"anchors.json")
    need(P2.name=="valid_"+pin["p2_run"] and P3.name==pin["p3_run"],"wrong study")
    _index(P2,pin["p2_result_index"],P2_FILES)
    complete=_expected_list(P3_RESULTS/"COMPLETE",{"results/SHA256SUMS"})
    need(complete["results/SHA256SUMS"]==pin["p3_index"]==checksum(P3_RESULTS/"SHA256SUMS"),
         "P3 result index changed")
    table=_expected_list(P3_RESULTS/"SHA256SUMS",p3_files())
    need(table["CODE.sha256"]==pin["p3_code"] and table["group_rules.lock.json"]==pin["p3_rule"],
         "P3 rules not pinned")
    for rel,h in table.items():
        need(checksum(P3/name(rel))==h,"P3 changed "+rel)
    binding=read(P3/"binding.json")
    original=read(P3_RESULTS/"manifest.json")
    need(digest(binding)==original["identity"] and P3.name=="p3_"+digest(binding)[:24]
         and original["run_id"]==P3.name and original["complete"] is True
         and original["rule_sha256"]==pin["p3_rule"] and original["p3_coverage_targets"]==SIZES
         and original["inputs"]["p1"]==VAL.name and original["inputs"]["p2"]==P2.name
         and not original["test_access"] and not original["model_forward"] and not original["trained"],
         "invalid P3 lineage")
    earlier=read(P2/"integrity.json")
    need(earlier["verified"] is True and earlier["script"]==pin["p2_analysis"] and earlier["run"]==VAL.name,
         "invalid P2 lineage")
    first={str(d/f) for d,outputs in P1_FILES.items() for f in ("COMPLETE","manifest.json",*outputs.split())}
    first.update(str(P1/"logs"/f) for f in ("valid.audit","valid.audit.rc","valid.time"))
    parts={str(VAL/"parts"/f"{i:06d}.json") for i in range(SIZES["valid"])}
    for file,required in (("inputs.sha256",first),("shards.sha256",parts)):
        for f,h in _expected_list(P2/file,required).items():
            need(checksum(Path(f))==h,"P1 input drift: "+f)
    for d in P1_FILES:
        meta=read(d/"manifest.json")
        action=meta["action"]
        identity=meta["identity"]
        need(meta["stage"]=="P1" and meta["backbone"]=="Graph2Edits" and meta["state"]=="COMPLETE"
             and d.name==meta["run_id"]==pin["p1_runs"][action] and digest(identity)[:16]==d.name.split("-")[1]
             and identity["protocol_sha256"]==pin["protocol_sha256"] and identity["upstream_commit"]==pin["commit"]
             and identity["settings"]["class_known"] is False and identity["settings"]["split"]=="valid" and
             read(d/"COMPLETE")["manifest_sha256"]==checksum(d/"manifest.json"),"wrong P1 manifest")
    need(checksum(VAL/"manifest.json")==pin["p1_valid_manifest"] and
         checksum(VAL/"valid_summary.json")==pin["p1_valid_summary"] and
         read(PAR/"parity.json")["gate"]["passed"] is True, "P1 validation receipt mismatch")
    inputs=csv_root()
    need(set(pin["source_csv"])=={f"{f}_{s}.csv" for s in SIZES for f in ("raw","canonicalized")},
         "source whitelist mismatch")
    for filename,h in pin["source_csv"].items():
        need(checksum(inputs/name(filename))==h,"wrong CSV: "+filename)
    for rel,h in pin["required_sources"].items():
        need(rel.startswith("utils/") and rel.endswith(".py") and checksum(NATIVE/name(rel))==h,
             "P1 chemistry helper changed: "+rel)
    return dict(p1=VAL.name,p2=P2.name,p3=P3.name,p1_entries=len(first),shards=len(parts),
                p3_entries=len(table),anchors=checksum(HERE/"anchors.json"),csv_root=str(inputs))


def bind_helpers():
    require_server()
    pin=read(HERE/"anchors.json")
    from rdkit import rdBase
    need(rdBase.rdkitVersion==pin["rdkit"], "P1 RDKit version required")
    need(not any(m.split(".")[0] in ("utils","models","retroexp","p3","p2_analyze") for m in sys.modules),
         "expected a clean interpreter")
    # Use the audited module files only. Do not add a prior project or its CLI to sys.path.
    import types
    package=types.ModuleType("utils")
    package.__path__=[str(NATIVE/"utils")]
    sys.modules["utils"]=package
    for short in ("mol_features","chem","reaction_actions","generate_edits","rxn_graphs"):
        rel=f"utils/{short}.py"
        path=NATIVE/rel
        need(checksum(path)==pin["required_sources"][rel],"shared helper mismatch")
        spec=importlib.util.spec_from_file_location("utils."+short,path)
        m=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=m
        setattr(package,short,m)
        spec.loader.exec_module(m)
    need(not any(m.split(".")[0] in ("models","prepare_data","p3","retroexp") for m in sys.modules),
         "unexpected model or prior experiment import")
    return rdBase.rdkitVersion


def case_payload(receipt,run,rid,i):
    item=receipt["case"]
    need((item["run_id"],item["reaction_id"],item["index"])==(run,rid,i) and
         receipt["sha256"]==digest(item), "invalid P1 shard: "+rid)
    return item["payload"]


def p1_case(record,index):
    require_server()
    p=VAL/"parts"/f"{index:06d}.json"
    return case_payload(read(p),VAL.name,record["reaction_id"],index)


def dictionary(actions):
    grouped={"Change Atom":{},"Attaching LG":{},"Delete Bond":{},"Change Bond":{}}
    bonds={}
    for a in actions:
        need(a[0] in grouped, "unexpected action in training vocabulary")
        target=bonds if a[0] in ("Change Bond","Delete Bond") else grouped[a[0]]
        target[encode(a)]=a
    return dict(atom=[*grouped["Change Atom"].values(), *grouped["Attaching LG"].values()],bond=list(bonds.values()))


def verify_reference(record,source):
    need(all(source[k]==record[k] for k in IDENTITY) and record["split"] in SIZES and
         len(record["edits"])==record["n_edits"]==len(record["edits_atom"])+1 and
         record["edits"][-1]=="Terminate" and "Terminate" not in record["edits"][:-1],
         "reference action or identity drift: "+record["reaction_id"])
    if record["split"]=="valid":
        need(digest(record)==source["reference_sha256"],"invalid P1 valid reference")


def jsonl(path):
    require_server()
    with physical(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def _source(path):
    require_server()
    with physical(path).open(newline="",encoding="utf-8-sig") as f:
        r=csv.DictReader(f,strict=True)
        fields=("id","class","reactants>reagents>production")
        need(len(r.fieldnames)==3 and set(r.fieldnames)==set(fields),"CSV header mismatch")
        for row in r:
            need(len(row)==3 and all(row[k] for k in fields),"incomplete CSV record")
            yield [row[k] for k in fields]


def _extract(smiles,rid,cls,chem,extract):
    lhs,rhs=smiles.split(">>")
    product=chem.MolFromSmiles(rhs)
    if product is None:
        return None,"product_invalid"
    if product.GetNumAtoms()<2:
        return None,"product_atoms"
    if product.GetNumBonds()<2:
        return None,"product_bonds"
    left=chem.MolFromSmiles(lhs)
    if left is None:
        return None,"reactants_invalid"
    if left.GetNumAtoms()<2:
        return None,"reactants_atoms"
    # No extract_failed rows in the anchored source. Unexpected exceptions must abort.
    item=extract(smiles,rxn_class=int(cls)-1,rxn_id=rid,kekulize=True)
    need(item.rxn_id==rid and item.rxn_class==int(cls)-1, "upstream identity mismatch")
    if any(e[0]=="Add Bond" for e in item.edits):
        return None,"add_bond"
    for mol in (product,left):
        for a in mol.GetAtoms():
            a.SetAtomMapNum(0)
    key=chem.MolToSmiles(product,canonical=True,isomericSmiles=True)
    fragments=sorted(set(chem.MolToSmiles(left,canonical=True,isomericSmiles=True).split(".")))
    return (item,key,digest([key,fragments])),None


def reextract(target):
    """Re-extract both lists from pinned CSVs. Publish only after all metadata and trajectories agree."""
    require_server()
    from rdkit import Chem
    from utils.generate_edits import generate_reaction_edits
    root=csv_root()
    eligibility=iter(jsonl(PRE/"eligibility.jsonl"))
    commit=read(HERE/"anchors.json")["commit"]
    vocab={}
    population={}
    keys=set()
    training={}
    for split in SIZES:
        path=PRE/"valid.jsonl" if split=="valid" else P3/"prepare/train_reference.jsonl"
        archived=iter(jsonl(path))
        counts=dict(rows=0,included=0,oov=0,overlong=0,shared_product=0,shared_reaction=0,exclusions={})
        population[split]=counts
        with (target/(split+".jsonl")).open("x",encoding="utf8") as out:
            streams=(_source(root/f"{variant}_{split}.csv") for variant in ("raw","canonicalized"))
            for n,(raw,canon) in enumerate(zip_longest(*streams),1):
                old=next(eligibility,None)
                rid=f"uspto_50k@{commit}:{split}:{n}"
                need(raw and canon and old and raw[:2]==canon[:2] and old["reaction_id"]==rid and
                     old["split"]==split and old["source_row"]==n and old["source_id"]==raw[0] and
                     old["raw_row_sha256"]==digest(raw) and old["canonicalized_row_sha256"]==digest(canon),
                     "input alignment mismatch "+rid)
                counts["rows"]+=1
                result,reason=_extract(canon[2],canon[0],canon[1],Chem,generate_reaction_edits)
                need(reason==old["reason"] and old["include_official"] is (result is not None),
                     "eligibility discrepancy "+rid)
                if result is None:
                    counts["exclusions"][reason]=counts["exclusions"].get(reason,0)+1
                    continue
                obj,product,rxkey=result
                need(rid not in keys and product==old["product_key"] and sha(product)==old["cluster_id"]
                     and rxkey==old["reaction_key"],"duplicate ID or cluster drift "+rid)
                keys.add(rid)
                edits=json.loads(encode(obj.edits))
                if split=="train":
                    for e in edits[:-1]:
                        vocab.setdefault(encode(e),e)
                    training.setdefault("products",set()).add(product)
                    training.setdefault("reactions",set()).add(rxkey)
                else:
                    counts["shared_product"]+=int(product in training["products"])
                    counts["shared_reaction"]+=int(rxkey in training["reactions"])
                reagents,smiles=obj.rxn_smi.split(">>")
                r=dict(split=split,reaction_id=rid,source_row=n,cluster_id=sha(product),reactants=reagents,
                       product=smiles,n_edits=len(edits),edits=edits,edits_atom=json.loads(encode(obj.edits_atom)),
                       overlong=len(edits)>9,oov=any(encode(e) not in vocab for e in edits[:-1]))
                verify_reference(r,old)
                saved=next(archived,None)
                need(saved==r,"independent re-extraction differs from archived reference "+rid)
                counts["included"]+=1
                for k in ("overlong","oov"):
                    counts[k]+=int(r[k])
                out.write(encode(dict(reference=r,product_key=product))+"\n")
                if n%5000==0:
                    require_server()
                    print("Reference audit",split,n,flush=True)
        need(next(archived,None) is None and counts["rows"]==RAW[split] and
             counts["included"]==SIZES[split],"source denominator mismatch "+split)
    need(next(eligibility,None) is None and population["train"]["overlong"]==2 and
         population["valid"]["oov"]==2 and population["valid"]["shared_product"]==63 and
         population["valid"]["shared_reaction"]==45,"population integrity")
    rebuilt=dictionary(vocab.values())
    need(rebuilt==read(PRE/"vocab.json") and len(rebuilt["bond"])==6 and len(rebuilt["atom"])==152,
         "independent label dictionary differs")
    (target/"labels.json").write_text(encode(rebuilt)+"\n",encoding="utf8")
    return population


def comparison_rows(split,i,records):
    require_server()
    d=P3/fragment_name(split,i)
    receipt=read(d/"receipt.json")
    key=receipt["key"]
    need(key["split"]==split and key["index"]==i and key["length"]==receipt["rows"]==len(records)
         and key["records"]==digest(records) and key["run"]==read(P3_RESULTS/"manifest.json")["identity"]
         and checksum(d/"cases.jsonl.gz")==receipt["sha256"],"P3 partition reference binding")
    with gzip.open(physical(d/"cases.jsonl.gz"),"rt",encoding="utf8") as f:
        for item,record in zip_longest(f,records):
            need(item and record,"incomplete result fragment")
            prior=json.loads(item)
            need(prior["row"]["reaction_id"]==record["reaction_id"] and prior["row"]["split"]==split,
                 "P3 fragment keys out of order")
            yield prior
