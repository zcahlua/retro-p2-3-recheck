"""Independent structural pass. Arguments deliberately contain no predictions or old memberships."""
from . import chemistry
from .symbols import State, delta
from .sources import IDENTITY
from .guard import need

GROUPS=("strict","proxy","dynamic")
LABELS=("1","?","0")
HEADS={"Delete Bond":"bond","Change Bond":"bond","Change Atom":"atom","Attaching LG":"atom","Terminate":"stop"}
WITNESSES=("count_sufficient","common_count_sufficient","same_margins","initial_diff",
           "nonendpoint_diff","endpoint_only","changed_margins_same_counts")


def any_member(seq):
    available=set(seq)
    need(available.issubset(LABELS),"invalid ternary membership")
    return next((s for s in LABELS if s in available),"0")


def strata(sym, executable, equivalent):
    # A and B cannot both be satisfied by the same comparison.
    if not sym["joint_diff"] or equivalent is True or executable is False:
        return "0","0"
    mark="1" if executable is True and equivalent is False else "?"
    if sym["same_t2"]:
        return mark,"0"
    return ("0",mark) if sym["same_onehop"] and sym["same_bond"] else ("0","0")


def stages(pair):
    """Named checks for the independent candidate/step/reaction funnels."""
    s={"examined"}
    if pair["executable"] is True:
        s.add("executable")
    if pair["equivalent"] is True:
        s.add("equivalent")
    if pair["executable"] is None or (pair["executable"] and pair["equivalent"] is None):
        s.add("unresolved")
    for group,abbr in (("strict","A"),("proxy","B")):
        if pair[group]=="?":
            s.add(abbr+"_pending")
        if pair[group]!="1":
            continue
        s.add(abbr)
        for suffix,key in (("count_sufficient","count_diff"),("common_count_sufficient","common_count_diff"),
                           ("same_margins","marginal_same"),("initial_diff","initial_diff")):
            if pair[key]:
                s.add(abbr+"_"+suffix)
        s.add(abbr+("_nonendpoint_diff" if pair["joint_nonendpoint_diff"] else "_endpoint_only"))
        if not (pair["marginal_same"] or pair["count_diff"]):
            s.add(abbr+"_changed_margins_same_counts")
    if pair["equivalent"] is not False or pair["executable"] is not True:
        return s
    s.add("distinct")
    if pair["same_t2"]:
        s.add("distinct_same_t2")
    elif pair["same_bond"] and pair["same_onehop"]:
        s.add("distinct_near")
    if pair["same_t2_swapped"] and not pair["same_t2"]:
        s.add("swapped_only")
    for field in ("joint","layer1","layer2"):
        if pair[field+"_diff"]:
            s.add(field)
    if "layer2" in s and "layer1" not in s:
        s.add("layer2_only")
        if "distinct_same_t2" in s:
            s.add("tied_layer2_only")
        if "distinct_near" in s:
            s.add("near_layer2_only")
    if pair["joint_exact_diff"] and "joint" not in s:
        s.add("removed_by_merge")
    if pair["layer2_message_diff"] and pair["layer2_marginal_same"]:
        s.add("layer2_same_margins")
    return s


def _frame_record(edit,pos,prev,vocab):
    kind="Terminate" if edit=="Terminate" else edit[0]
    head=HEADS[kind]
    labels=vocab.get(head,[])
    return dict(step=pos,kind=kind,head=head,label=labels.index(edit) if edit in labels else None,
                after_delete=prev=="Delete Bond",state_key=None,gold_site=None,
                candidates=[],strict="0",proxy="0",dynamic="0",stages=[],unknown=[])


def _history(state,n):
    if state is None:
        return [0]*n
    need(len(state.atoms)<=n,"atom order shrank")
    return state.atoms+[0]*(n-len(state.atoms))


def _partition(values):
    # Equality classes only; no comparison of arbitrary color numbers.
    ids={}
    return [ids.setdefault(x,len(ids)) for x in values]


def _bond(s, frame, record, judge, before, old_maps, history, states):
    base,topo,atom_only,bond_only=states
    g=frame.gold
    need(type(g) is int and 0<=g<len(frame.edges) and
         sorted(s["bond_maps"][g])==sorted(record["edits_atom"][s["step"]-1]),"misaligned reference bond")
    s["channel_stats"]=base.channel_stats(g)
    if s["after_delete"]:
        diff=delta(before,old_maps,base,frame.maps,g)
        if diff is None:
            s.update(dynamic="?")
            s["unknown"].append("missing_persistent_target")
        else:
            s.update(dynamic=str(int(bool(diff["removed"] or diff["added"]))),delta=diff)
    if s["label"] is None:
        s.update(strict="?",proxy="?")
        s["unknown"].append("unrepresentable_bond_label")
        return
    flags=set()
    for site,bond in enumerate(s["bond_maps"]):
        if site==g:
            continue
        symbols=base.compare(g,site)
        alt=judge(frame,site,record,history)
        need(alt.get("before")==s["state_key"] and "executable" in alt and "equivalent" in alt,
             "chemistry comparison not bound to scoring state")
        a,b=strata(symbols,alt["executable"],alt["equivalent"])
        candidate=dict(symbols,site=site,map_pair=sorted(bond),strict=a,proxy=b,
                       topology_tied=topo.t2(g)==topo.t2(site),
                       atom_only_tied=atom_only.t2(g)==atom_only.t2(site),
                       bond_only_tied=bond_only.t2(g)==bond_only.t2(site))
        # Features are ablated along each full trajectory, with independent histories.
        for key in ("before","after","executable","equivalent","kind","reason","source",
                    "image","candidate_outcome","gold_outcome","exchange_step","alias_step",
                    "possible_steps","exchange_method","meeting","terminal"):
            if key in alt:
                candidate[key]=alt[key]
        if "?" in (a,b):
            s["unknown"].append(alt["reason"])
        flags.update(stages(candidate))
        s["candidates"].append(candidate)
    s["stages"]=sorted(flags)
    s["same_t2_size"]=1+sum(c["same_t2"] for c in s["candidates"])
    for g in GROUPS[:2]:
        s[g]=any_member(c[g] for c in s["candidates"])
    s["unknown"]=sorted(set(s["unknown"]))


def derive(record,vocab,product_key,frames,judge):
    row={k:record[k] for k in IDENTITY}
    row.update(product_key=product_key,heavy_atoms=None,rings=None,replay_issue=None,
               reference_set_match=None,replayable=False)
    steps=[]
    for pos,edit in enumerate(record["edits"],1):
        steps.append(_frame_record(edit,pos,steps[-1]["kind"] if steps else None,vocab))
    need(row["split"] in ("train","valid") and len(steps)==row["n_edits"] and steps[-1]["head"]=="stop",
         "invalid reference trajectory")
    prior=[None]*4
    old_maps=[]
    frames=iter(frames)
    for idx,s in enumerate(steps):
        try:
            frame=next(frames,None)
        except chemistry.Unknown as error:
            row["replay_issue"]=error.reason
            for remaining in steps[idx:]:
                remaining["unknown"]=[error.reason]
                if remaining["head"]=="bond":
                    remaining.update(strict="?",proxy="?",dynamic="?" if remaining["after_delete"] else "0")
            break
        need(frame and frame.step==idx+1,"unexpected replay length")
        n=len(frame.maps)
        need(frame.maps[:len(old_maps)]==old_maps and len(set(frame.maps))==len(frame.maps)==len(frame.x)
             and (frame.gold is not None)==(s["head"]=="bond"),"replay identity drift")
        if not idx:
            row.update(heavy_atoms=frame.heavy_atoms,rings=frame.rings)
        h=[_history(st,n) for st in prior]
        plain_edges=[(i,j,(1,)) for i,j,_ in frame.edges]
        now=[State(frame.x,frame.edges,h[0]),State.topology(n,frame.edges,h[1]),
             State(frame.x,plain_edges,h[2]),State([(1,)]*n,frame.edges,h[3])]
        pairs=[[frame.maps[i],frame.maps[j]] for i,j,_ in frame.edges]
        s.update(state_key=frame.state_key,atom_maps=frame.maps,bond_maps=pairs,
                 atom_colors=_partition(now[0].atoms),history=h[0],gold_site=frame.gold)
        if s["head"]=="bond":
            _bond(s,frame,record,judge,prior[0],old_maps,h[0],now)
        elif s["head"]=="atom":
            s["gold_site"]=frame.maps.index(record["edits_atom"][idx])
        else:
            need(type(frame.final_match) is bool and next(frames,None) is None,"missing end state")
            row.update(reference_set_match=frame.final_match,replayable=True)
        prior,old_maps=now,frame.maps
    bonds=[s for s in steps if s["head"]=="bond"]
    row.update(bond_steps=len(bonds),first_bond_step=bonds[0]["step"] if bonds else None,
               observed_steps=sum(s["state_key"] is not None for s in steps),
               observed_bond_steps=sum(s["state_key"] is not None for s in bonds),
               assessable_bond_steps=sum(s["state_key"] is not None and s["label"] is not None for s in bonds))
    for g in GROUPS:
        row[g]=any_member(s[g] for s in bonds)
        for suffix,val in (("_steps","1"),("_unknown_steps","?")):
            row[g+suffix]=[s["step"] for s in bonds if s[g]==val]
    for key,src in (("n_channels","channels"),("multi_channels","multi"),("both_vary_channels","both_vary")):
        row[key]=sum(s.get("channel_stats",{}).get(src,0) for s in bonds)
    flags={f for s in bonds for f in s["stages"]}
    for letter in "AB":
        for suffix in WITNESSES:
            field=letter+"_"+suffix
            row[field]=field in flags
    return dict(row=row,steps=steps)


def aligned(step,fact):
    return (step["state_key"] is not None
            and all(step[k]==fact[k] for k in ("state_key","atom_maps","bond_maps","gold_site"))
            and step["label"]==fact["gold_label"] and step["head"]==fact["gold_head"])


def join(item,first,reference=None):
    """Join after both passes. For a direct match, all four identity levels must agree."""
    row=item["row"]
    need(row["split"]=="valid" and all(first[k]==row[k] for k in ("reaction_id","cluster_id")),
         "invalid cross-split or cluster join")
    out=dict(row)
    for key in ("top1","top3","top5","top10","first_correct_rank","first_error","first_step",
                "loss_reason","loss_step","group","pred_site","pred_map","pred_label"):
        if key in first and (not key.startswith("pred_") or first["first_error"]=="bond_site"):
            out[key]=first[key]
    i=first["first_step"]
    need(i is None or 0<i<=len(item["steps"]),"first error outside reference")
    st=None if i is None else item["steps"][i-1]
    out.update({g+"_first":st[g] if st else "0" for g in GROUPS})
    out.update(strict_direct="0",proxy_direct="0",predicted_label_matches=None)
    if first["first_error"]=="bond_site":
        need(st and st["head"]=="bond","missing bond step")
        if not st["state_key"] or (reference is not None and not aligned(st,reference[i-1])):
            out.update(strict_direct="?",proxy_direct="?")
            return out
        matching=[pair for pair in st["candidates"] if pair["site"]==first["pred_site"]]
        need(len(matching)==1 and matching[0]["map_pair"]==first["pred_map"],"P2 target/identity mismatch")
        out.update(strict_direct=matching[0]["strict"],proxy_direct=matching[0]["proxy"],
                   predicted_label_matches=st["label"]==first["pred_label"])
    return out
