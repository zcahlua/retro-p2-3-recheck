"""Per-reaction reconstruction from P1. No model or prior analysis dependency."""
import base64
import hashlib
import json
import math
import struct
import zlib


STOP = "Terminate"
LG = "Attaching LG"
ALIASES = frozenset((37, 42, 51, 56, 70, 75, 99, 116, 127))
HEADS = {"Change Atom": "atom", LG: "atom", "Change Bond": "bond",
         "Delete Bond": "bond", "STOP": "stop"}
LIMIT = 9


def _check(ok, description):
    if not ok:
        raise ValueError("P1 inconsistent " + description)


def _compare(row, expected):
    for key, value in expected.items():
        _check(key in row and type(row[key]) is type(value) and row[key] == value, key)


def _prefix(product, edits, sites):
    text = json.dumps([product, edits, sites], allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _scores(row, count):
    _compare(row, {"width": count})
    stream = zlib.decompressobj()
    packed = base64.b64decode(row["logits_f32le_zlib_b64"], validate=True)
    try:
        raw = stream.decompress(packed, count * 4 + 1)
    except zlib.error as error:
        raise ValueError("P1 damaged logit stream") from error
    _check(stream.eof and not stream.unused_data and len(raw) == count*4, "logit span")
    vector = struct.unpack(f"<{count}f", raw)
    _check(all(map(math.isfinite, vector)), "nonfinite logits")
    return vector


def _rank(vector, i):
    score = vector[i]
    better = sum(x > score for x in vector)
    tied = vector.count(score)
    return better+1, better+tied, 0.0 if better else 1.0/tied


def _nll(vector, i):
    peak = max(vector)
    return (peak-vector[i]) + math.log(math.fsum(math.exp(x-peak) for x in vector))


def _site(site):
    if isinstance(site, list):
        return sorted(site) or None
    return site


def _action(side, edit, site, label, location):
    fields = {}
    if edit is not None:
        family = "STOP" if edit == STOP else edit[0]
        fields = dict(family=family, head=HEADS[family], site=site, label=label,
                      map=location, edit=json.dumps(edit, ensure_ascii=False, separators=(",", ":")))
    return {side+"_"+key: fields.get(key) for key in ("head", "site", "label", "map", "edit", "family")}


def _error(d):
    gold, pred = d["gold_head"], d["pred_head"]
    if d["gold_flat_idx"] is None:
        return "oov"
    if gold != pred:
        if pred == "stop":
            return "early_stop"
        if gold == "stop":
            return "missing_stop"
        return f"{gold}_to_{pred}"
    if d["gold_map"] != d["pred_map"]:
        return gold+"_site"
    if d["gold_label"] == d["pred_label"]:
        return "correct"
    return {LG: "lg_label", "Change Atom": "atom_property_label"}.get(d["gold_family"], "bond_label")


def _step(row, vocab, edit, location):
    # Build two contiguous site-major tables. Never mask candidates based on legality.
    atoms = row["atom_maps"]
    bonds = [_site(pair) for pair in row["bond_maps"]]
    atom_set = set(atoms)
    _check(len(atom_set) == len(atoms) and all(type(x) is int and x > 0 for x in atoms),
           "atom map order")
    _check(all(pair and len(pair) == len(set(pair)) == 2 and set(pair) <= atom_set
               for pair in bonds) and len(set(map(tuple, bonds))) == len(bonds), "bond maps")
    positions = {"atom": atoms, "bond": bonds}
    nb, na = len(vocab["bond"]), len(vocab["atom"])
    offsets = {"bond": 0, "atom": len(bonds)*nb, "stop": len(bonds)*nb+len(atoms)*na}
    head = HEADS["STOP" if edit == STOP else edit[0]]
    site = label = None
    index = offsets["stop"]
    if head != "stop":
        site = positions[head].index(location)
        labels = vocab[head]
        label = labels.index(edit) if edit in labels else None
        index = None if label is None else offsets[head]+site*len(labels)+label
    _compare(row, dict(gold_head=head, gold_site=site, gold_label=label, gold_flat_idx=index,
                       representable=index is not None))
    d = {k: row[k] for k in ("reaction_id", "run_id", "step", "state_key", "prefix_hash",
                            "scored", "reason")}
    d.update(_action("gold", edit, site, label, location))
    d.update(_action("pred", None, None, None, None))
    d.update(gold_flat_idx=index, alias=edit != STOP and edit[0] == LG and label in ALIASES,
             error="unscored" if index is not None else "oov", joint_argmax=None, joint_ties=None,
             joint_nll=None, label_ok=None, site_nll=None, rank_min=None, rank_max=None,
             site_credit=None, fixed_rank_min=None, fixed_rank_max=None, fixed_credit=None)
    if not row["scored"]:
        _check(row["scored"] is False and row["reason"], "unscored reference")
        return d
    scores = _scores(row, offsets["stop"]+1)
    best = max(scores)
    picked = scores.index(best)
    _compare(row, dict(joint_argmax=picked, scored=True))
    d.update(joint_argmax=picked, joint_ties=scores.count(best))
    if picked == offsets["stop"]:
        d.update(_action("pred", STOP, None, None, None))
    else:
        h = "bond" if picked < offsets["atom"] else "atom"
        i, j = divmod(picked-offsets[h], len(vocab[h]))
        d.update(_action("pred", vocab[h][j], i, j, positions[h][i]))
    d["error"] = _error(d)
    if index is None:
        _check(row["reason"] == "oov", "missing OOV reason")
        return d
    d["joint_nll"] = _nll(scores, index)
    if head != "stop":
        local = scores[index-label:index-label+len(vocab[head])]
        d["label_ok"] = int(local.index(max(local)) == label)
    if head == "bond":
        columns = [scores[k:k+nb] for k in range(0, offsets["atom"], nb)]
        fixed = [x[label] for x in columns]
        d["site_nll"] = _nll(fixed, site)
        d["fixed_rank_min"], d["fixed_rank_max"], d["fixed_credit"] = _rank(fixed, site)
        d["rank_min"], d["rank_max"], d["site_credit"] = _rank(list(map(max, columns)), site)
    return d


def _steps(record, vocab, reference, run_id):
    edits, sites = record["edits"], record["edits_atom"]
    _check(edits and edits[-1] == STOP and STOP not in edits[:-1]
           and len(edits) == len(sites)+1 == len(reference), "reference coverage")
    _compare(record, dict(split="valid", n_edits=len(edits), overlong=len(edits) > LIMIT))
    output = []
    previous = []
    for i, row in enumerate(reference):
        _compare(row, dict(step=i+1, reaction_id=record["reaction_id"], run_id=run_id,
                           gold_edit=edits[i], edit_atom=sites[i] if i < len(sites) else None,
                           prefix_hash=_prefix(record["product"], edits[:i], sites[:i])))
        current = row["atom_maps"]
        n = len(previous)
        _check(current[:n] == previous, "reference atom prefix")
        _compare(row, dict(history_indices=list(range(n))+[None]*(len(current)-n)))
        previous = current
        d = _step(row, vocab, edits[i], _site(row["edit_atom"]))
        d["cluster_id"] = record["cluster_id"]
        output.append(d)
    _compare(record, dict(oov=any(d["gold_flat_idx"] is None for d in output)))
    return output


def _first(steps, replayable):
    result = dict(first_step=None, first_error="all_correct" if replayable else "not_replayable")
    for side in ("gold", "pred"):
        result.update(_action(side, None, None, None, None))
    for d in steps:
        d["first_error"] = replayable and result["first_step"] is None and d["error"] != "correct"
        if d["first_error"]:
            result.update(first_error=d["error"], first_step=d["step"])
            for k in result.keys() - {"first_step", "first_error"}:
                result[k] = d[k]
    return result


def _gold_set(smiles):
    from .guard import require_server
    require_server()
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles)
    _check(molecule is not None, "reference reactants")
    for atom in molecule.GetAtoms():
        atom.ClearProp("molAtomMapNumber")
    canonical = Chem.MolToSmiles(molecule, isomericSmiles=True)
    rebuilt = Chem.MolFromSmiles(canonical)
    _check(rebuilt is not None, "reference round trip")
    return set(Chem.MolToSmiles(rebuilt, isomericSmiles=True).split("."))


def _equivalent(a, b):
    from .guard import require_server
    require_server()
    from rdkit import Chem
    pair = [Chem.MolFromSmiles(s) for s in (a, b)]
    if any(m is None for m in pair):
        return None
    return len({Chem.MolToSmiles(m, isomericSmiles=True) for m in pair}) == 1


def _set_key(path):
    value = path["final_smi"]
    _check(isinstance(value, str), "final path SMILES")
    if value in ("", "final_smi_unmapped"):
        return None
    return ".".join(sorted(set(value.split("."))))


def _score_paths(paths, gold):
    _check(gold and len(paths) <= 10, "outcome dimensions")
    keys = [_set_key(p) for p in paths]
    truth = ".".join(sorted(gold))
    hit = keys.index(truth)+1 if truth in keys else None
    valid = [k for k in keys if k is not None]
    duplicates = len(valid)-len(set(valid))
    reason = None if valid else ("all_invalid" if paths else "no_finished_path")
    result = dict(first_correct_rank=hit, returned=len(paths), invalid=keys.count(None),
                  duplicates=duplicates, duplicate_rate=duplicates/len(paths) if paths else 0.0,
                  failure_reason=reason)
    for k in (1, 3, 5, 10):
        result[f"top{k}"] = int(hit is not None and hit <= k)
    return result


def _selection(pool, step, width):
    """Validate cutoff by score. Carried STOPs have no new retained_rank in P1."""
    live = [e for e in pool if e["pruned_at_step"] != step]
    expected = sorted((e["score"] for e in pool), reverse=True)[:width]
    _check(sorted((e["score"] for e in live), reverse=True) == expected, "beam cutoff")
    occupied = set()
    for e in live:
        if e["step"] != step:
            continue
        r = e["retained_rank"]
        _check(type(r) is int and 1 <= r <= len(expected) and r not in occupied
               and expected[r-1] == e["score"], "beam retention rank")
        occupied.add(r)
    return live


def _status(event, step):
    stop = event["action"] == STOP
    prune = event["pruned_at_step"]
    _check(prune is None or type(prune) is int and step <= prune <= LIMIT
           and (stop or prune == step), "pruning time")
    retained = event["legal"] and prune != step
    _compare(event, dict(finished=stop, retained=retained))
    _check(type(event["legal"]) is bool and (not stop or event["edit_atom"] == [])
           and (event["retained_rank"] is not None) == retained, "event flags")
    if not event["legal"]:
        _check(not stop and prune is None and event["failure_reason"] in ("copy", "edit", "graph")
               and event["exception_type"], "rejected candidate")
    elif prune is not None:
        _compare(event, dict(failure_reason="pruned"))
    elif not stop:
        _compare(event, dict(failure_reason="max_steps" if step == LIMIT else None))
    if not (stop and retained and prune is None):
        _compare(event, dict(final_rank=None, final_set_key=None))


def _tied_actions(chunk):
    # Upstream resolves equal raw probabilities to the last equal index within that head.
    decoded = {}
    for event in chunk:
        action = event["action"]
        if action == STOP:
            _check("stop" not in decoded, "multiple STOP proposals from one parent")
            decoded["stop"] = True
            continue
        key = (HEADS[action[0]], event["raw_prob"])
        result = (action, event["edit_atom"])
        _check(decoded.setdefault(key, result) == result, "inconsistent head-local tie")


def _beam(record, run_id, events, paths, width=10):
    """Walk rounds forward by parent. Preserve distinct identities even for tied siblings."""
    tree = {}
    histories = {0: ([], [], [], 1.0)}
    active = [0]
    stops = []
    cursor = 0
    for step in range(1, LIMIT+1):
        if not active:
            break
        pool = list(stops)
        for parent in active:
            edits, sites, probs, mass = histories[parent]
            digest = _prefix(record["product"], edits, sites)
            chunk = events[cursor:cursor+width]
            _check(len(chunk) == width and len({e["flat_idx"] for e in chunk}) == width,
                   "proposal coverage")
            _tied_actions(chunk)
            tree[parent] = chunk
            ceiling = 1.0
            for rank, e in enumerate(chunk, 1):
                cursor += 1
                _compare(e, dict(reaction_id=record["reaction_id"], run_id=run_id, step=step,
                                 path_id=cursor, parent_id=parent, parent_order=len(tree),
                                 topk_rank=rank, history_key=digest, selected_before_validation=True))
                raw = e["raw_prob"]
                _check(0 <= raw <= ceiling and type(e["flat_idx"]) is int
                       and e["flat_idx"] >= 0, "raw candidate order")
                ceiling = raw
                prob = round(raw, 4)
                _compare(e, dict(step_prob=prob, score=mass*prob))
                _status(e, step)
                if e["legal"]:
                    pool.append(e)
                if e["retained"]:
                    next_sites = sites if e["finished"] else sites + [e["edit_atom"]]
                    histories[cursor] = (edits+[e["action"]], next_sites, probs+[prob], mass*prob)
        live = _selection(pool, step, width)
        stops = [e for e in live if e["finished"]]
        pending = sorted((e for e in live if not e["finished"]), key=lambda e: e["retained_rank"])
        active = [e["path_id"] for e in pending]
    _check(cursor == len(events) and len(stops) == len(paths), "unconsumed events or paths")
    _check(all(type(e["final_rank"]) is int for e in stops), "missing STOP rank")
    ceiling = 1.0
    for rank, e in enumerate(sorted(stops, key=lambda x: x["final_rank"]), 1):
        path = paths[rank-1]
        edits, sites, probs, mass = histories[e["path_id"]]
        _check(mass <= ceiling, "returned order")
        ceiling = mass
        _compare(path, dict(edits=edits, edits_atom=sites, edits_prob=probs, steps=len(edits), prob=mass))
        key = _set_key(path)
        failure = None if key is not None else path["final_smi"] or "empty_final_smi"
        _compare(e, dict(final_rank=rank, final_set_key=key, failure_reason=failure, pruned_at_step=None))
    stats = dict(expanded=len(tree), candidates=cursor, rejected=sum(not e["legal"] for e in events),
                 pruned=sum(e["pruned_at_step"] is not None for e in events),
                 attachment_fallbacks=sum(e["attachment_fallback"] for e in events),
                 replay_attachment_fallbacks=sum(e["replay_attachment_fallbacks"] for e in events),
                 returned=len(paths), unfinished=len(active))
    return tree, stats


def _loss(steps, tree, compatible, equivalent=_equivalent):
    # The flat index is evidence about proposal, never proof of the action executed.
    frontier = {0}
    changed_order = False
    live_fallback = False
    for d in steps:
        # A failed parse or pruned sibling only affects this step. An admitted
        # fallback can still account for a lost prefix in a later round.
        uncertain = live_fallback
        step = d["step"]
        if step > LIMIT:
            return step, "step_limit"
        if not d["scored"]:
            return step, "unknown_unscored"
        if d["gold_flat_idx"] is None:
            return step, "oov"
        gold = json.loads(d["gold_edit"])
        matches = []
        redirected = spelling = False
        for parent in frontier:
            for e in tree[parent]:
                action = e["action"]
                redirected |= e["flat_idx"] == d["gold_flat_idx"]
                if _site(e["edit_atom"]) != d["gold_map"]:
                    continue
                if action != gold:
                    if not d["alias"] or action == STOP or action[0] != LG:
                        continue
                    same = equivalent(action[1], gold[1])
                    if same is None and compatible:
                        uncertain = True
                    if not same:
                        continue
                    spelling = True
                    if not compatible:
                        continue
                if e["attachment_fallback"] or e["replay_attachment_fallbacks"]:
                    uncertain = True
                    live_fallback |= bool(e["retained"])
                else:
                    matches.append(e)
        if not matches:
            if uncertain:
                return step, "unknown_fallback_or_alias"
            if spelling:
                return step, "spelling_difference"
            if redirected:
                return step, "unknown_index_order" if changed_order else "tie_redirect"
            return step, "not_proposed"
        kept = [e for e in matches if e["retained"]]
        if not kept:
            if uncertain:
                return step, "unknown_fallback_or_alias"
            return step, "global_prune" if any(e["legal"] for e in matches) else "execution_failed"
        if gold == STOP:
            if any(e["final_rank"] is not None for e in kept):
                return None, "survived"
            if live_fallback:
                return step, "unknown_fallback_or_alias"
            return max(e["pruned_at_step"] for e in kept), "stop_evicted"
        frontier = {e["path_id"] for e in kept}
        changed_order |= any(e["action"] != gold for e in kept)
        if step == LIMIT:
            return step, "step_limit"
    return None, "unknown_reference"


def _report(record, outcome, steps, tree, stats, gold):
    replayable = outcome["replay_failure"] is None
    if replayable:
        _check(all(s["scored"] and s["reason"] == ("oov" if s["error"] == "oov" else None)
                   for s in steps) and type(outcome["reference_set_match"]) is bool,
               "incomplete replay")
    _compare(outcome["search_stats"], stats)
    hits = _score_paths(outcome["paths"], gold)
    hits.update(truncated=bool(stats["unfinished"]), replayable=replayable,
                overlong=record["overlong"], oov=record["oov"])
    _compare(outcome, hits)
    hits.pop("duplicate_rate")
    first = _first(steps, replayable)
    first.update(hits)
    first.update(reaction_id=record["reaction_id"], cluster_id=record["cluster_id"], run_id=outcome["run_id"],
                 source_row=record["source_row"], reference_set_match=outcome["reference_set_match"],
                 group="top1" if hits["top1"] else ("2-10" if hits["top10"] else "miss"),
                 alias=any(s["alias"] for s in steps), has_bond=any(s["gold_head"] == "bond" for s in steps),
                 attachment_fallbacks=stats["attachment_fallbacks"],
                 replay_fallbacks=stats["replay_attachment_fallbacks"])
    first["loss_step"], first["loss_reason"] = _loss(steps, tree, True)
    first["exact_step"], first["exact_reason"] = _loss(steps, tree, False)
    return first


def recompute(record, vocab, reference, outcome, beam):
    """Return typed first_error and step_diagnostics rows from one complete P1 trace."""
    from .guard import require_server
    require_server()
    _check(len(vocab["atom"]) == 152 and len(vocab["bond"]) == 6, "vocabulary dimensions")
    _compare(outcome, dict(reaction_id=record["reaction_id"], cluster_id=record["cluster_id"],
                           done=True, model="Bpub", seed=None))
    run_id = outcome["run_id"]
    steps = _steps(record, vocab, reference, run_id)
    tree, stats = _beam(record, run_id, beam, outcome["paths"])
    return _report(record, outcome, steps, tree, stats, _gold_set(record["reactants"])), steps
