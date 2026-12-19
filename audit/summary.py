"""Independently reconstruct coverage, intersections and the original valid-only decision."""
from collections import Counter, defaultdict
import math

from .compare import old_reason,table
from .guard import need, read
from .sources import P3_RESULTS,SIZES
from .structure import any_member, stages, strata, GROUPS, LABELS


def walk(log,origin,key,expected,observed):
    """Compare the pinned subset of a foreign schema recursively, without rounding counts."""
    for field,fresh in expected.items():
        if field not in observed:
            log.fail(origin,key,field,fresh,"<missing>")
        elif isinstance(fresh,dict) and isinstance(observed[field],dict):
            walk(log,origin,key+[field],fresh,observed[field])
        elif isinstance(fresh,float) and type(observed[field]) in (float,int):
            log.comparisons[origin]+=1
            if not math.isclose(fresh,observed[field],rel_tol=1e-12,abs_tol=1e-12):
                log.fail(origin,key,field,fresh,observed[field])
        else:
            log.compare(origin,key,field,fresh,observed[field])


def scenario(n,count,miss):
    need(0<=miss<=count<=n and n>0,"impossible gate counts")
    return dict(reactions=count,misses=miss,ceiling_pp=100*miss/n,
                passed=count>=100 and miss>=max(30,(n+99)//100))


def decision(checks):
    for code in ("A","B"):
        if checks[code]["lower"]["passed"]:
            return code
    return "HOLD" if any(checks[a]["upper"]["passed"] for a in "AB") else "STOP"


def opportunities(rows):
    ids={r["reaction_id"] for r in rows}
    n=len(rows)
    need(n and len(ids)==n and all(r["split"]=="valid" and type(r["top1"]) is int and
         r["top1"] in (0,1) and all(r[g] in LABELS for g in GROUPS) for r in rows),
         "invalid or duplicate validation records")
    failed={r["reaction_id"] for r in rows if not r["top1"]}
    result=dict(seeds=[0],reactions_per_seed=n,baseline_miss_pct=100*len(failed)/n,groups={})
    for group in GROUPS:
        data={}
        for status,category in (("1","confirmed"),("?","unknown"),("0","excluded")):
            chosen={r["reaction_id"] for r in rows if r[group]==status}
            m=len(chosen & failed)
            data[category]=dict(reactions=len(chosen),frequency_pct=100*len(chosen)/n,misses_across_seeds=m,
                                conditional_miss_pct=100*m/len(chosen) if chosen else None)
        data.update(lower_ceiling_pp=100*data["confirmed"]["misses_across_seeds"]/n,
                    upper_ceiling_pp=100*(len(failed)-data["excluded"]["misses_across_seeds"])/n)
        result["groups"][group]=data
    return result


def gate(rows):
    need(len(rows)==SIZES["valid"],"gate requires the entire validation population")
    opportunity=opportunities(rows)
    checks,breakdown={},{}
    for code,g in (("A","strict"),("B","proxy")):
        bucket=opportunity["groups"][g]
        yes,maybe=bucket["confirmed"],bucket["unknown"]
        n=opportunity["reactions_per_seed"]
        missed=[r for r in rows if r[g]=="1" and r["top1"]==0]
        checked=Counter(r[g+"_direct"] for r in missed if r["first_error"]=="bond_site")
        remaining=Counter(r["first_error"] for r in missed if r["first_error"]!="bond_site")
        largest=max(remaining.values(),default=0)
        breakdown[code]=dict(confirmed_misses=len(missed),bond_site_direct={v:checked[v] for v in LABELS},
                             other_first_error=dict(remaining),most_common_other=sorted(
                                 k for k,count in remaining.items() if count==largest))
        checks[code]=dict(lower=scenario(n,yes["reactions"],len(missed)),
                          upper=scenario(n,yes["reactions"]+maybe["reactions"],len(missed)+maybe["misses_across_seeds"]))
    outcome=decision(checks)
    return dict(decision=outcome,checks=checks,miss_breakdown=breakdown,p4_target=outcome if outcome in ("A","B") else None,
                next_stage={"STOP":"P7","HOLD":"P3","A":"P4","B":"P4"}[outcome],
                next_stage_started=False,dynamic_eligible=False,thresholds=dict(priority=["strict","proxy"],
                min_confirmed=100,min_misses=30,min_pp=1,split="valid",n=SIZES["valid"]))


def joint(rows):
    cases=[r for r in rows if not r["top1"] and r["first_error"]=="bond_site"]
    counts={"total":len(cases)}
    for g in GROUPS:
        for prefix,field in (("any",g),("first",g+"_first"),("direct",g+"_direct")):
            if prefix=="direct" and g=="dynamic":
                continue
            c=Counter(r[field] for r in cases)
            for s in LABELS:
                counts[f"{g}/{prefix}/{s}"]=c[s]
    return counts


def _explore(c):
    out=set()
    confirmed=c["executable"] is True and c["equivalent"] is False
    if c["executable"] is None or c["equivalent"] is None:
        out.add("unknown/"+str(c.get("source"))+"/"+c["kind"])
        if c["same_t2"] or "?" in (c["strict"],c["proxy"]):
            out.add("unknown_relevant/"+str(c.get("source"))+"/"+c["kind"])
    for field in ("topology_tied","atom_only_tied","bond_only_tied","same_t2","layer1_diff",
                  "layer2_diff","initial_diff","joint_diff","joint_no_endpoints_diff"):
        if c[field]:
            out.add(field)
            if confirmed:
                out.add("distinct/"+field)
    if c["topology_tied"] and not c["same_t2"]:
        out.add("topology_tie_broken")
        if not c["atom_only_tied"]:
            out.add("broken_by_atom_features")
        if not c["bond_only_tied"]:
            out.add("broken_by_bond_features")
    if c["same_t2"]:
        status="unknown" if c["equivalent"] is None else "equivalent" if c["equivalent"] else "distinct"
        out.add("tied/"+status)
        if c["joint_diff"]:
            out.add("tied_joint_diff/"+status)
    if c["margin_no_endpoints_same"] and c["joint_no_endpoints_diff"] and confirmed:
        out.add("same_margins_changed_joint_without_endpoints")
        if not c["initial_diff"]:
            out.add("also_same_initial")
    if confirmed and c["joint_diff"] and not c["joint_no_endpoints_diff"]:
        out.add("endpoint_only")
    for g in ("strict","proxy"):
        if c[g]=="1":
            for field in ("initial_diff","count_diff","common_count_diff","joint_no_endpoints_diff",
                          "margin_no_endpoints_same","marginal_same","layer2_message_diff"):
                if c[field]:
                    out.add(g+"/"+field)
    return out


class Panel:
    def __init__(self,split):
        self.split=split
        self.units=defaultdict(Counter)
        self.extras=defaultdict(Counter)
        self.max_diff=None
        self.ids=set()

    def consume(self,item):
        row=item["row"]
        rid=row["reaction_id"]
        valid=self.split!="train"
        need(row["split"]==("valid" if valid else "train") and rid not in self.ids and
             (self.split!="valid_matched" or row["reference_set_match"] is True),"wrong panel or repeated ID")
        self.ids.add(rid)
        c=self.units
        cr=c["reactions"]
        cr["total"]+=1
        cr.update(g+"/"+row[g] for g in GROUPS)
        cr.update(k for k in ("replayable","overlong","oov") if row[k])
        cr["has_bond"]+=int(bool(row["bond_steps"]))
        cr["assessable_bond"]+=int(bool(row["assessable_bond_steps"]))
        cr["reference_mismatch"]+=int(row["reference_set_match"] is False)
        key_errors=valid and row["first_error"]=="bond_site" and not row["top1"]
        if key_errors:
            label={True:"same",False:"different",None:"unknown"}[row["predicted_label_matches"]]+"_predicted_label"
            c["bond_site_misses"][label]+=1
            for g in ("strict","proxy"):
                c["bond_site_misses"][g+"/"+label+"/"+row[g+"_direct"]]+=1
        if row["replay_issue"]:
            c["replay_reason"][row["replay_issue"].split("_",1)[0]]+=1
        triggered,variants=set(),set()
        no_endpoints=[[],[]]
        for s in item["steps"]:
            c["reference_steps"]["total"]+=1
            c["reference_steps"]["observed"]+=int(s["state_key"] is not None)
            c["step_reason"].update(set(x.split("_",1)[0] for x in s["unknown"]))
            if s["head"]!="bond":
                continue
            seen=s["state_key"] is not None
            ready=seen and s["label"] is not None
            c["bond_steps"]["observed"]+=int(seen)
            for unit in (["bond_steps","assessable_bond_steps"] if ready else ["bond_steps"]):
                c[unit]["total"]+=1
                c[unit]["after_delete"]+=int(s["after_delete"])
                c[unit]["after_delete_confirmed_D"]+=int(s["dynamic"]=="1")
                c[unit].update(g+"/"+s[g] for g in GROUPS)
            if ready:
                c["tie_group_size"][str(s["same_t2_size"])]+=1
            else:
                for v in no_endpoints:
                    v.append("?")
            if seen:
                metrics=s["channel_stats"]
                c["channels"].update(nonempty=metrics["channels"],multi=metrics["multi"],both_vary=metrics["both_vary"])
            if s.get("fp32"):
                info=s["fp32"]
                for k in ("pairs","equal","within_tolerance"):
                    c["fp32"][k]+=info[k]
                if info["max_abs"] is not None:
                    self.max_diff=max(self.max_diff or 0.,info["max_abs"])
            local=set()
            change=set()
            for candidate in s["candidates"]:
                st=stages(candidate)
                c["candidates"].update(st)
                local.update(st)
                c["candidate_reason"][candidate["kind"]]+=1
                if "unresolved" in st:
                    c["unresolved_reason"][candidate["kind"]]+=1
                ex=_explore(candidate)
                change.update(ex)
                self.extras["pairs"].update(ex)
                self.extras["pairs"]["examined"]+=1
                if (key_errors and row["predicted_label_matches"] is not None and
                        row["first_step"]==s["step"] and row["pred_site"]==candidate["site"]):
                    self.extras["actual_wrong_site"].update(ex)
                    self.extras["actual_wrong_site"]["examined"]+=1
                altered=dict(candidate,joint_diff=candidate["joint_no_endpoints_diff"])
                for k,flag in enumerate(strata(altered,candidate["executable"],candidate["equivalent"])):
                    no_endpoints[k].append(flag)
            c["steps"].update(local)
            triggered.update(local)
            self.extras["steps"].update(change)
            variants.update(change)
        cr.update(triggered)
        self.extras["reactions"].update(variants)
        for label,seq in zip(("strict","proxy"), no_endpoints):
            self.extras["exclude_endpoints_reactions"][label+"/"+any_member(seq)]+=1

    def as_dict(self):
        return dict(panel=self.split,counts={u:dict(c) for u,c in self.units.items()},
                    fp32_max_abs=self.max_diff,exploratory={k:dict(v) for k,v in self.extras.items()})


    def check(self,log):
        """Reconstruct coverage totals, including the denominator of every exported percentage."""
        require=self.split
        folder=P3_RESULTS/require
        prior=read(folder/"coverage.json")
        rows=table(folder/"coverage.csv",["unit","metric"])
        now=self.units
        expected=dict(split=self.split,eligible=now["reactions"]["total"],
                      reference_steps=now["reference_steps"]["total"],bond_steps=now["bond_steps"]["total"],
                      assessable_bond_steps=now["assessable_bond_steps"]["total"],fp32_max_abs=self.max_diff)
        walk(log,"P3.coverage",[self.split],expected,prior)
        den=dict(reference_steps=expected["reference_steps"],bond_steps=expected["bond_steps"],
                 assessable_bond_steps=expected["assessable_bond_steps"],reactions=expected["eligible"],
                 candidates=now["candidates"]["examined"],steps=expected["assessable_bond_steps"],
                 channels=now["channels"]["nonempty"],fp32=now["fp32"]["pairs"],
                 tie_group_size=expected["assessable_bond_steps"],
                 candidate_reason=now["candidates"]["examined"],unresolved_reason=now["candidates"]["unresolved"],
                 replay_reason=expected["eligible"]-now["reactions"]["replayable"],
                 step_reason=expected["reference_steps"],bond_site_misses=sum(now["bond_site_misses"][k] for k in
                    ("same_predicted_label","different_predicted_label","unknown_predicted_label")))
        for unit in set(prior["counts"])|set(now):
            hist=prior["counts"].get(unit,{})
            detail=unit.endswith("_reason")
            updated=Counter()
            for k,count in hist.items():
                group=old_reason(k) if detail else k
                updated[group]+=count
                fields=dict(split=self.split,unit=unit,metric=k,count=count,
                            denominator=den[unit],percent=100*count/den[unit] if den[unit] else None)
                log.csv("P3.coverage_csv",fields,rows.pop((unit,k),None),(self.split,unit,k))
            # Each step can have multiple raw diagnostics mapping to the same
            # family. Their sets are already compared per step in Tables.consume.
            if unit=="step_reason":
                continue
            for k in set(updated)|set(now[unit]):
                log.compare("P3.coverage",[self.split,unit],k,now[unit][k],updated[k],detail=detail)
        for key in rows:
            log.fail("P3.coverage_csv",[self.split,*key],"extra_entry",False,True)
