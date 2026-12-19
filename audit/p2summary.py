"""Reconstruct report cells from independent typed P2 records."""
from collections import Counter, defaultdict
import math


SCOPES = ("全部", "排除参考集合不一致")
FLAGS = ("oov", "alias", "invalid", "duplicates", "truncated", "failure_reason",
         "replayable", "has_bond", "top1", "top3", "top5", "top10")
LEVELS = ("first_error", "first_step", "loss_step", "loss_reason", "exact_reason",
          "reference_set_match")
HEADS = ("all", "bond", "atom", "stop", "Attaching LG", "Change Atom")
METRICS = ("joint_nll", "site_nll", "site_credit", "fixed_credit", "label_ok")
SUBSETS = ("all", "replayable", "miss", "bond", "alias")
RANKS = ("top1", "2-10", "miss")
DIMENSIONS = ("first_error", "loss_reason", "exact_reason", "family_pair", "by_family", "loss_change")


def _check(ok, reason):
    if not ok:
        raise ValueError("P2 summary: " + reason)


def _cohorts(rows):
    seen = set()
    included, sensitivity = [], []
    for row in rows:
        rid = row["reaction_id"]
        _check(rid and rid not in seen, "missing or repeated reaction key")
        seen.add(rid)
        included.append(row)
        _check(type(row["reference_set_match"]) is bool, "missing replay comparison")
        if row["reference_set_match"]:
            sensitivity.append(row)
    _check(included, "no eligible records")
    return included, sensitivity


def _cross(rows):
    result = {}
    for title, cohort in zip(SCOPES, _cohorts(rows)):
        axes = {name: {} for name in DIMENSIONS}
        for row in cohort:
            rank = "top1" if row["top1"] else "2-10" if row["top10"] else "miss"
            _check(row["group"] == rank, "inconsistent outcome group")
            categories = {key: row[key] for key in ("first_error", "loss_reason", "exact_reason")}
            categories["family_pair"] = (row["first_error"] if row["first_step"] is None
                                         else f"{row['gold_family']} → {row['pred_family']}")
            categories["by_family"] = f"{row['first_error']} / {row['gold_family']}"
            categories["loss_change"] = f"{row['exact_reason']} → {row['loss_reason']}"
            for axis, category in categories.items():
                bins = axes[axis].setdefault(category, dict.fromkeys(RANKS, 0))
                bins[rank] += 1
        result[title] = axes
    return result


def _cell(scope, item, count, base):
    _check(0 <= count <= base, "invalid numerator or denominator")
    return dict(scope=scope, item=item, count=count, denominator=base,
                ratio=count/base if base else None)


def _reactions(title, rows):
    size = len(rows)
    totals = Counter()
    categories = Counter()
    groups = {name: [] for name in SUBSETS}
    for row in rows:
        totals.update(k for k in FLAGS if row[k])
        categories.update(f"{k}={row[k]}" for k in LEVELS)
        if row["exact_step"] != row["loss_step"] or row["exact_reason"] != row["loss_reason"]:
            totals["changed_prefix_diagnosis"] += 1
        groups["all"].append(row)
        if not row["top1"]:
            groups["miss"].append(row)
            totals["bond_site_and_miss"] += int(row["first_error"] == "bond_site")
        for group, field in (("replayable", "replayable"), ("bond", "has_bond"), ("alias", "alias")):
            if row[field]:
                groups[group].append(row)
    keys = FLAGS + ("changed_prefix_diagnosis", "bond_site_and_miss")
    cells = [_cell(title, k, totals[k], size) for k in keys]
    cells += [_cell(title, k, n, size) for k, n in sorted(categories.items())]
    cells.append(_cell(title, "bond_site_among_misses", totals["bond_site_and_miss"], len(groups["miss"])))
    return cells, groups


def _steps(scope, members, by_id, size):
    heads = Counter()
    errors = Counter()
    reasons = Counter()
    values = defaultdict(list)
    scored = 0
    for row in members:
        errors[row["first_error"]] += 1
        for step in by_id[row["reaction_id"]].values():
            scored += int(step["scored"])
            if step["reason"]:
                reasons[step["reason"]] += 1
            keys = ["all", step["gold_head"]]
            if step["gold_head"] == "atom":
                keys.append(step["gold_family"])
            heads.update(keys)
            for metric in METRICS:
                number = step[metric]
                if number is not None:
                    _check(math.isfinite(number), "nonfinite metric")
                    for head in keys:
                        values[head, metric].append(number)
    cells = [_cell(scope, "reactions", len(members), size),
             _cell(scope, "scored", scored, heads["all"])]
    cells += [_cell(scope, "first="+k, n, len(members)) for k, n in sorted(errors.items())]
    cells += [_cell(scope, "reason="+k, n, heads["all"]) for k, n in sorted(reasons.items())]
    metrics = []
    for metric in METRICS:
        for head in HEADS:
            cohort = values[head, metric]
            mean = math.fsum(cohort)/len(cohort) if cohort else None
            metrics.append(dict(scope=scope, metric=metric, head=head, steps=heads[head],
                                denominator=len(cohort), mean=mean))
    return cells, metrics


def _tables(first_rows, step_rows, beam_count, source_counts):
    cohorts = _cohorts(first_rows)
    by_id = {r["reaction_id"]: {} for r in cohorts[0]}
    for step in step_rows:
        rid, index = step["reaction_id"], step["step"]
        _check(rid in by_id and type(index) is int and index not in by_id[rid],
               "orphan or duplicate step")
        by_id[rid][index] = step
    for frames in by_id.values():
        _check(frames and set(frames) == set(range(1, len(frames)+1)), "incomplete step sequence")
    _check(type(beam_count) is int and beam_count >= len(by_id), "incomplete beam count")
    coverage = []
    if source_counts is not None:
        total, excluded = source_counts
        _check(type(total) is int and type(excluded) is int and total-excluded == len(by_id),
               "valid source count does not reconcile")
        coverage.extend(_cell("source", key, n, total) for key, n in
                        (("valid", total), ("add_bond", excluded), ("eligible", len(by_id))))
    traces = dict(beam_rows=beam_count, reference_rows=sum(map(len, by_id.values())), outcomes=len(by_id))
    coverage.extend(_cell("trace", key, n, n) for key, n in traces.items())
    metrics = []
    for title, rows in zip(SCOPES, cohorts):
        counts, groups = _reactions(title, rows)
        coverage.extend(counts)
        for name, members in groups.items():
            counts, means = _steps(f"{title}/{name}", members, by_id, len(rows))
            coverage.extend(counts)
            metrics.extend(means)
    return coverage, metrics


def tables(first_rows, step_rows, beam_count, source_counts=None):
    """Use (valid source rows, excluded Add Bond rows) from independent eligibility, if provided."""
    from .guard import require_server
    require_server()
    return _tables(first_rows, step_rows, beam_count, source_counts)


def cross(first_rows):
    """Map each scope and row category to counts by first successful rank bin."""
    from .guard import require_server
    require_server()
    return _cross(first_rows)
