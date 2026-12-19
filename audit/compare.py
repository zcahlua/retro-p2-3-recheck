"""Comparison layer. Neither replay algorithm imports this module."""
import csv
import math
from collections import Counter

from .guard import encode, need, physical, require_server, read
from .structure import GROUPS, WITNESSES
from .sources import P2, P3_RESULTS, VAL, IDENTITY

SYMBOLS=("same_t2 same_t2_swapped same_bond same_onehop directed_diff initial_diff common_count_diff "
         "count_exact_diff count_diff marginal_same_ordered marginal_same_swapped marginal_same "
         "joint_exact_diff joint_diff joint_nonendpoint_diff layer1_diff layer2_diff "
         "layer2_marginal_same layer2_message_diff").split()
ROW_KEYS=list(IDENTITY)+["replayable","replay_issue","reference_set_match","heavy_atoms","rings","first_bond_step",
                        "bond_steps","observed_steps","observed_bond_steps","assessable_bond_steps"]
ROW_KEYS += [g+t for g in GROUPS for t in ("","_steps","_unknown_steps")]
EXTRA=[a+"_"+k for a in "AB" for k in WITNESSES]+["n_channels","multi_channels","both_vary_channels"]
OUTCOME=("top1 top3 top5 top10 group first_error first_step loss_reason pred_site pred_map pred_label "
         "predicted_label_matches strict_first strict_direct proxy_first proxy_direct dynamic_first").split()
STEPS=("step kind head label after_delete state_key atom_maps bond_maps gold_site "
       "channel_stats delta same_t2_size strict proxy dynamic").split()
STEP_TABLE=("step state_key head kind gold_site label after_delete strict proxy dynamic "
            "alternatives same_t2_size channel_stats delta stages").split()


def cell(value,raw,bond_map=False):
    if value is None:
        return raw==""
    if type(value) is float:
        try:
            return math.isfinite(value) and math.isclose(float(raw),value,rel_tol=1e-10,abs_tol=1e-9)
        except (ValueError,TypeError):
            return False
    if bond_map and isinstance(value,(tuple,list)):
        return str(tuple(value))==raw
    if isinstance(value,(dict,list)):
        return encode(value)==raw
    return str(value)==raw


def index(rows,fields):
    keyed={}
    for row in rows:
        key=tuple(str(row[k]) for k in fields)
        need(key not in keyed and all(k.strip() for k in key),"duplicate or empty identity")
        keyed[key]=row
    return keyed


def table(path,fields):
    require_server()
    with physical(path).open("r",encoding="utf8",newline="") as f:
        reader=csv.DictReader(f,strict=True)
        need(reader.fieldnames and len(set(reader.fieldnames))==len(reader.fieldnames),"duplicate column")
        result=index(reader,fields)
        need(all(None not in row and None not in row.values() for row in result.values()),"non-rectangular table")
        return result


def old_reason(text):
    if not text:
        return None
    reasons={"distinct_under_p3_checks":"different","commuting_reference_actions":"exchange",
             "same_canonical":"same_outcome","symmetry_and_canonical":"automorphism",
             "molecule_parse":"parse","possible_future_alias":"exchange",
             "order_unresolved":"exchange","future_identity":"exchange","future_site_missing":"exchange",
             "mapping_or_prefix":"mapping","no_bonds_native_score_unsupported":"feature",
             "symmetry_canonical_disagreement":"conflict"}
    if text in reasons:
        return reasons[text]
    if "stereo" in text or "direction" in text:
        return "stereo"
    if "automorphism" in text:
        return "limit"
    return text


class Differences:
    """Fieldwise errors are never averaged or signed away."""
    def __init__(self,stream):
        self.stream=stream
        self.core=self.details=0
        self.counts=Counter()
        self.comparisons=Counter()

    def fail(self,origin,key,field,new,old,*,detail=False):
        self.core+=int(not detail)
        self.details+=int(detail)
        self.counts[origin+"/"+field]+=1
        self.stream.write(encode(dict(scope=origin,key=key,field=field,audit=new,prior=old,
                                      severity="evidence" if detail else "core"))+"\n")

    def compare(self,origin,key,field,new,old,*,detail=False):
        self.comparisons[origin]+=1
        if type(new)!=type(old) or new!=old:
            self.fail(origin,key,field,new,old,detail=detail)

    def csv(self,origin,new,old,key,p2=False):
        if new is None or old is None:
            self.fail(origin,key,"row_exists",new is not None,old is not None)
            return
        if new.keys()!=old.keys():
            self.fail(origin,key,"column_set",sorted(new),sorted(old))
        for field in sorted(new.keys() & old.keys()):
            self.comparisons[origin]+=1
            if not cell(new[field],old[field],p2 and field in ("gold_map","pred_map")):
                self.fail(origin,key,field,new[field],old[field])

    def by_key(self,domain,new,old,fields):
        fresh=index(new,fields)
        for k in sorted(fresh.keys()|old.keys()):
            self.csv(domain,fresh.get(k),old.get(k),k)

    def summary(self):
        return dict(core=self.core,evidence=self.details,counts=dict(self.counts),fields=dict(self.comparisons))


def palette(values,history=False):
    codes={0:0} if history else {}
    return [codes.setdefault(c,len(codes)) for c in values]


def old_item(item,old,log):
    """Compare complete state-local equivalence relations, ignoring arbitrary color IDs."""
    rid=item["row"]["reaction_id"]
    for k in ROW_KEYS+["product_key"]:
        if k=="replay_issue":
            a=item["row"][k]
            log.compare("P3.row",[rid],k,a.split("_",1)[0] if a else None,
                        old_reason(old["row"][k]),detail=True)
        else:
            log.compare("P3.row",[rid],k,item["row"][k],old["row"][k])
    xs=index(item["steps"],["step"])
    ys=index(old["steps"],["step"])
    for key in sorted(xs.keys()|ys.keys()):
        loc=(rid,int(key[0]))
        if key not in xs or key not in ys:
            log.fail("P3.step",loc,"present",key in xs,key in ys)
            continue
        s,t=xs[key],ys[key]
        for field in STEPS:
            log.compare("P3.step",loc,field,s.get(field),t.get(field))
        for field in ("history","atom_colors"):
            log.compare("P3.step",loc,field,palette(s.get(field,[]),field=="history"),
                        palette(t.get(field,[]),field=="history"))
        new=index(s["candidates"],["site"])
        prior=index(t["candidates"],["site"])
        for site in new.keys() | prior.keys():
            x,y=new.get(site),prior.get(site)
            here=loc+(int(site[0]),)
            if not x or not y:
                log.fail("P3.candidate",here,"present",bool(x),bool(y))
                continue
            for field in (*SYMBOLS,"map_pair","before","executable","equivalent","strict","proxy"):
                log.compare("P3.candidate",here,field,x[field],y[field])
            log.compare("P3.chemistry",here,"reason_family",x["kind"],old_reason(y["reason"]),detail=True)
            log.compare("P3.chemistry",here,"successor_digest",x["after"],y["after"],detail=True)
            for fresh,archived in (("candidate_outcome","candidate_canonical"),("gold_outcome","gold_canonical")):
                if fresh in x and archived in y:
                    log.compare("P3.chemistry",here,fresh,x[fresh],y[archived],detail=True)


def ties(s,scores):
    need(len(scores)==len(s["bond_maps"]),"same-label width")
    gold=scores[s["gold_site"]]
    gap=[abs(scores[p["site"]]-gold) for p in s["candidates"] if p["same_t2"]]
    return {"pairs":len(gap),"equal":gap.count(0.),"max_abs":max(gap,default=None),
            "within_tolerance":sum(v <= 1e-5*(1+abs(gold)) for v in gap)}


def compare_p1(item,log):
    row=item["row"]
    rid=row["reaction_id"]
    p2=item["p2"]
    log.compare("P1.terminal",[rid],"matched",row["reference_set_match"],p2["reference_set_match"])
    log.compare("P1.terminal",[rid],"replayable",row["replayable"],p2["replayable"])
    need(len(item["steps"])==len(item["reference"]),"P1 step count drift")
    for s,ref in zip(item["steps"],item["reference"]):
        loc=(rid,s["step"])
        for key in ("atom_maps","bond_maps","state_key","gold_site"):
            log.compare("P1.state",loc,key,s.get(key),ref[key])
        for k in ("head","label"):
            log.compare("P1.state",loc,k,s.get(k),ref["gold_"+k])


def failures(rows):
    expected=Counter()
    for r in rows:
        flags={k for k in ("oov","overlong","truncated","invalid","duplicates") if r[k]}
        if r["failure_reason"]:
            flags.add(r["failure_reason"])
        if not r["top1"]:
            flags.add("top1_miss")
        if r["reference_set_match"] is False:
            flags.add("reference_set_mismatch")
        expected.update((r["reaction_id"],reason) for reason in flags)
    return expected


def p1_totals(rows,counts,log):
    require_server()
    p1=read(VAL/"valid_summary.json")
    log.compare("P1.summary",[],"manifest_summary",p1,read(VAL/"manifest.json")["summary"])
    log.compare("P1.summary",[],"count",len(rows),p1["count"])
    for k,n in counts["topk"].items():
        log.compare("P1.hits",[],"top"+k,n,p1["hits"]["top"+k])
    for k in ("replayable","truncated","invalid","duplicates","oov","overlong","failure_reason"):
        log.compare("P1.reactions_with",[],k,sum(bool(r[k]) for r in rows),p1["reactions_with"][k])
    with physical(VAL/"failure_index.csv").open(encoding="utf8",newline="") as src:
        old=Counter((r["reaction_id"],r["reason"]) for r in csv.DictReader(src))
    new=failures(rows)
    for key in sorted(new.keys()|old.keys()):
        log.compare("P1.failure_index",key,"occurrences",new[key],old[key])
    prior=read(P2/"integrity.json")
    for k,field in (("rows","eligible"),("steps","reference_steps"),("events","beam_events")):
        log.compare("P2.integrity",[],k,counts[field],prior[k])


class Tables:
    """Join source CSVs by unique IDs and step IDs. Missing or extra rows cannot disappear."""
    def __init__(self,rule):
        require_server()
        self.rule=rule
        self.data={}
        self.data["P2.first"]=table(P2/"first_error.csv",["reaction_id"])
        self.data["P2.step"]=table(P2/"step_diagnostics.csv",["reaction_id","step"])
        for panel in ("train","valid"):
            self.data[panel+".row"]=table(P3_RESULTS/panel/"strata.csv",["reaction_id"])
            self.data[panel+".step"]=table(P3_RESULTS/panel/"steps.csv",["reaction_id","step"])
        self.data["opportunity"]=table(P3_RESULTS/"opportunity.csv",["reaction_id","seed"])

    def consume(self,log,item):
        row=item["row"]
        rid=row["reaction_id"]
        key=(rid,)
        valid=row["split"]=="valid"
        panel=row["split"]
        def match(label,fields,loc,p2=False):
            old=self.data[label].pop(loc,None)
            if label.endswith(".row") and old is not None:
                old=dict(old)
                reason=fields.pop("replay_issue")
                log.compare("P3.row_table",loc,"replay_issue",reason.split("_",1)[0] if reason else None,
                            old_reason(old.pop("replay_issue")),detail=True)
            if label.endswith(".step") and not p2 and old is not None:
                old=dict(old)
                raw=old.pop("unknown")
                # Original chemistry may choose a different first failure among several.
                import json
                prev=sorted(set(old_reason(v) for v in json.loads(raw)))
                current=sorted(set(s.split("_",1)[0] for s in fields.pop("unknown")))
                log.compare("P3.chemistry",loc,"step_unknown",current,prev,detail=True)
            log.csv(label,fields,old,loc,p2)
        if valid:
            compare_p1(item,log)
            match("P2.first",item["p2"],key,True)
            for d in item["diagnostics"]:
                match("P2.step",d,(rid,str(d["step"])),True)
            match("opportunity",dict(reaction_id=rid,seed=0,baseline_hit=row["top1"],
                                     **{g:row[g] for g in GROUPS}),(rid,"0"))
        identity=dict(split=panel,reaction_id=rid,cluster_id=row["cluster_id"],rule_sha256=self.rule)
        match(panel+".row",dict({k:row.get(k) for k in ROW_KEYS+EXTRA+(OUTCOME if valid else [])},**identity),key)
        for s in item["steps"]:
            record=dict({k:s.get(k) for k in STEP_TABLE},**identity)
            record.update(alternatives=len(s["candidates"]),unknown=s["unknown"])
            if valid:
                for k in ("pairs","equal","within_tolerance","max_abs"):
                    record["fp32_"+k]=s.get("fp32",{}).get(k)
            match(panel+".step",record,(rid,str(s["step"])))

    def finish(self,log,partial):
        if not partial:
            for label,rows in self.data.items():
                for loc in rows:
                    log.fail(label,loc,"extra_prior_row",False,True)
        self.data.clear()
