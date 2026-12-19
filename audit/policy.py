"""Exact deliverable allowlist and review protocol. No imports from the original analyses."""
from .guard import HERE, need, checksum, read, physical, manifest
from .sources import SIZES, BLOCK
from .numerical import MODEL,BOOT

MODULES=("__init__ artifacts chemistry compare first_error guard numerical output p2summary policy "
         "sources structure summary symbols workflow").split()
TESTS=("artifacts_audit chemistry compare first_error guard integration numerical output "
       "p2summary policy sources structure summary_audit symbols workflow").split()
FILES=(["audit/"+m+".py" for m in MODULES]+["tests/test_"+n+".py" for n in TESTS]+
       ["audit_entry.py","run_audit.sh","anchors.json","README.md","P2_AUDIT.md",
        "SYMBOLS.md","CHEMISTRY.md","NUMERICAL.md","AUDIT_PLAN.md"])


def rules():
    return dict(audit_version=1,stage="P3_Audit",dataset="USPTO-50K",reference="Graph2Edits Bpub",targets=SIZES,
                gate_split="valid",gate_priority=["strict","proxy"],gate_min_reactions=100,gate_min_misses=30,
                gate_min_pp=1,diagnostic_checkpoint_index=0,train_prediction=False,train_model=False,
                next_stage=False,test_access=False,comparison_after_reconstruction=True,rows_per_block=BLOCK,
                nominal_statistics=dict(association=MODEL,bootstrap=BOOT),
                comparisons=dict(P2_csv_absolute=1e-9,P2_csv_relative=1e-10,association_absolute=1e-8,
                                 similarity_absolute=1e-12,rate_absolute=1e-12,
                                 fp32_tie_atol=1e-5,fp32_tie_rtol=1e-5),
                unknown="1 if any confirmed, else ? if any ambiguous, else 0",
                exploratory_only=["topology","atom_only","bond_only","endpoint_excluded",
                                  "same_initial_and_unchanged_margins","parse_source_decomposition"],
                statuses=["MATCH","EVIDENCE_DIFF","REVIEW"])


def verify_package():
    doc=read(HERE/"audit.lock.json")
    need(doc["rules"]==rules() and set(doc["members"])==set(FILES),"audit contract changed")
    table=manifest(physical(HERE/"CODE.sha256").read_text(encoding="utf8"),set(FILES+["audit.lock.json"]))
    for path,value in table.items():
        need(checksum(HERE/path)==value and (path=="audit.lock.json" or doc["members"][path]==value),
             "package digest mismatch "+path)
    for folder in ("tests","audit"):
        expected={k for k in FILES if k.startswith(folder+"/")}
        need({p.relative_to(HERE).as_posix() for p in (HERE/folder).iterdir()}==expected,
             "unexpected module or cache in "+folder)
    return checksum(HERE/"CODE.sha256")
