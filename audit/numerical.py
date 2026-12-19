"""Independent P3 numerical checks. Only check() and sanity() start computations."""

import csv
import hashlib
import itertools
import math
from pathlib import Path

from .guard import encode, need, physical, read, require_device


GROUPS = ("strict", "proxy", "dynamic")
STATES = ("1", "0", "?")
ERRORS = ("all_correct", "atom_property_label", "atom_site", "atom_to_bond", "bond_label",
          "bond_site", "bond_to_atom", "early_stop", "lg_label", "missing_stop",
          "not_replayable", "oov", "unscored")
CONTROLS = ["heavy_atoms", "rings", "n_edits", "first_bond_step", "train_similarity"]
FINGERPRINT = {"radius": 2, "fpSize": 2048, "includeChirality": True}
MODEL = dict(controls=CONTROLS, fingerprint=FINGERPRINT, fingerprint_batch=256,
             population="replayable valid with bond edits, known membership per group",
             response="first_error == bond_site", folds=5, fold_prefix="P3:product:v1:",
             ridge_lambda=1.0, max_iterations=100, newton_tolerance=1e-8, sparse_below=10)
BOOT = dict(unit="product_cluster", replicates=10000, seed=0, batch=32,
            percentiles=[2.5, 97.5], rare_clusters_below=10, frequent_empty_fraction=0.01,
            oof_fits="fixed")
HEADER = ["reaction_id", "cluster_id", "train_similarity", "fold"]


class _Runtime:
    def __init__(self):
        device = require_device()
        need(device.type == "cuda", "numerical audit requires CUDA")
        import torch
        import numpy
        import rdkit
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator
        self.device, self.torch, self.np = device, torch, numpy
        self.chem, self.bits = Chem, DataStructs
        self.generator = rdFingerprintGenerator.GetMorganGenerator(**FINGERPRINT)
        self.versions = dict(torch=str(torch.__version__), numpy=numpy.__version__,
                             rdkit=rdkit.__version__)


def fold(cluster_id):
    content = (MODEL["fold_prefix"] + cluster_id).encode("utf8")
    return int.from_bytes(hashlib.sha256(content).digest(), "big") % MODEL["folds"]


def _pool(rows, field):
    pool = [i for i, r in enumerate(rows) if r["replayable"] and r["first_bond_step"] is not None]
    return pool, [i for i in pool if rows[i][field] != "?"]


def _joint(row):
    return row["first_error"] == "bond_site" and row["top1"] == 0


def _table(groups, outcomes):
    cells = [[0, 0], [0, 0]]
    for a, y in zip(groups, outcomes):
        cells[int(a)][int(y)] += 1
    flags = []
    if min(map(sum, cells)) == 0:
        flags.append("empty_group")
    if min(map(sum, zip(*cells))) == 0:
        flags.append("constant_outcome")
    if not flags and min(map(min, cells)) == 0:
        empty = sum(line.count(0) for line in cells)
        flags.append("complete_separation" if empty == 2 else "quasi_separation")
    if min(map(min, cells)) < MODEL["sparse_below"]:
        flags.append("sparse_cells")
    return dict(n=len(groups), table=cells, flags=flags)


def _binary_indicator(key, continuous):
    # A reaction's count of steps or channels can exceed one. Match the frozen
    # binary-only sparse-event warning without treating those counts as Bernoulli.
    return not continuous and not key.startswith(("bond_steps/", "channels/"))


class _Comparison:
    """Compare complete objects, including absent keys, nulls and list lengths."""
    def __init__(self):
        self.changes = []
        self.compared = 0
        self.max_error = {}

    def mismatch(self, key, audit, prior):
        def finite(x):
            return repr(x) if type(x) is float and not math.isfinite(x) else x
        self.changes.append(dict(key=key, audit=finite(audit), prior=finite(prior)))

    def compare(self, key, audit, prior, atol=1e-8):
        if isinstance(audit, dict) and isinstance(prior, dict):
            for child in sorted(audit.keys() | prior.keys()):
                part = f"{key}/{child}"
                if child not in audit or child not in prior:
                    self.mismatch(part, audit.get(child, "<absent>"), prior.get(child, "<absent>"))
                else:
                    self.compare(part, audit[child], prior[child], atol)
            return
        if isinstance(audit, list) and isinstance(prior, list):
            if key.endswith("/flags"):
                audit, prior = sorted(audit), sorted(prior)
            if len(audit) != len(prior):
                self.mismatch(key + "/length", len(audit), len(prior))
            for i, (a, p) in enumerate(zip(audit, prior)):
                self.compare(f"{key}/{i}", a, p, atol)
            return
        self.compared += 1
        if key.startswith("intervals/") and "/association/" not in key:
            atol = min(atol, 1e-12)
        if key.startswith("association/environment/"):
            atol = min(atol, 1e-12)
        if type(audit) is int:
            atol = 0
        if type(audit) in (float, int) and type(prior) in (float, int):
            err = abs(audit - prior)
            if math.isfinite(err):
                section = key.split("/", 1)[0]
                self.max_error[section] = max(self.max_error.get(section, 0), err)
                if err <= atol:
                    return
        elif type(audit) is type(prior) and audit == prior:
            return
        self.mismatch(key, audit, prior)


def _diagnostics(audit, rows, archived):
    original = {}
    for line in archived:
        rid = line["reaction_id"]
        if rid in original:
            audit.mismatch("diagnostics/" + rid, "unique", "duplicate")
        original[rid] = dict(reaction_id=rid, cluster_id=line["cluster_id"],
                             fold=int(line["fold"]), train_similarity=float(line["train_similarity"]))
    audit.compare("diagnostics", {r["reaction_id"]: r for r in rows}, original, atol=1e-12)


def _similarities(rt, train_keys, valid_keys):
    """Binary dot products are integer-valued. Divide only after promotion to FP64."""
    torch, np, device = rt.torch, rt.np, rt.device
    train_keys, valid_keys = sorted(set(train_keys)), sorted(set(valid_keys))
    need(train_keys and valid_keys, "empty fingerprint population")

    def fingerprint(key):
        molecule = rt.chem.MolFromSmiles(key)
        need(molecule is not None, "invalid canonical product")
        fp = rt.generator.GetFingerprint(molecule)
        need(fp.GetNumOnBits() > 0, "empty Morgan fingerprint")
        return fp

    def matrix(fps):
        data = np.zeros((len(fps), FINGERPRINT["fpSize"]), dtype=np.uint8)
        for i, fp in enumerate(fps):
            rt.bits.ConvertToNumpyArray(fp, data[i])
        return torch.as_tensor(data, device=device, dtype=torch.float32)

    reference = [fingerprint(key) for key in train_keys]
    bits = matrix(reference)
    mass = bits.sum(1)
    nearest = {}
    probes = {0, len(valid_keys) // 2, len(valid_keys) - 1}
    batch = MODEL["fingerprint_batch"]
    for start in range(0, len(valid_keys), batch):
        require_device()
        keys = valid_keys[start:start + batch]
        fps = [fingerprint(key) for key in keys]
        query = matrix(fps)
        intersection = query @ bits.T
        union = query.sum(1, keepdim=True) + mass - intersection
        scores = (intersection.double() / union).amax(1)
        need(scores.is_cuda, "nearest-neighbor operation left CUDA")
        for offset, (key, score) in enumerate(zip(keys, scores.tolist())):
            need(0 <= score <= 1, "invalid Tanimoto score")
            nearest[key] = score
            if start + offset in probes:
                direct = max(rt.bits.BulkTanimotoSimilarity(fps[offset], reference))
                need(abs(score - direct) <= 1e-12, "CUDA and RDKit nearest-score mismatch")
    need(all(nearest[k] == 1 for k in set(train_keys) & set(valid_keys)),
         "shared training product is not an exact fingerprint neighbor")
    meta = dict(rt.versions, train_products=len(reference), valid_products=len(nearest),
                rdkit_probes=len(probes))
    return nearest, meta


def _logistic(np, scores):
    return np.exp(-np.logaddexp(0.0, -scores))


def _ridge(np, x, y):
    """Newton solve for summed logistic loss, with an unpenalized intercept."""
    coef = np.zeros(x.shape[1])
    penalty = np.eye(len(coef)) * MODEL["ridge_lambda"]
    penalty[0, 0] = 0

    def objective(b):
        z = x @ b
        return np.logaddexp(0.0, z).sum() - y @ z + 0.5 * b @ penalty @ b

    for _ in range(MODEL["max_iterations"]):
        prob = _logistic(np, x @ coef)
        grad = x.T @ (prob - y) + penalty @ coef
        hessian = (x.T * (prob * (1 - prob))) @ x + penalty
        step = np.linalg.solve(hessian, grad)
        need(np.isfinite(step).all(), "nonfinite ridge direction")
        if np.max(np.abs(step)) <= MODEL["newton_tolerance"]:
            return coef
        base = objective(coef)
        for backtrack in range(25):
            candidate = coef - (2.0 ** -backtrack) * step
            if objective(candidate) <= base + 1e-12 * max(1, abs(base)):
                coef = candidate
                break
        else:
            raise ArithmeticError("ridge step rejected after 25 halvings")
    raise ArithmeticError("ridge did not converge in 100 updates")


def _all_folds(reports):
    return len(reports)==MODEL["folds"] and all(f["status"]=="fit" for f in reports)


def _fit(np, controls, group, outcome, training, held, number):
    report = _table(group[training], outcome[training])
    if number is not None:
        report.update(fold=number, held_out=_table(group[held], outcome[held]))
    if number is not None and not held.any():
        report["status"]="empty_holdout"
        return report, None
    if not held.any() or {"empty_group", "constant_outcome"}.intersection(report["flags"]):
        report["status"] = "not_estimable"
        return report, None
    means, sds = controls[training].mean(0), controls[training].std(0)
    keep = sds > 1e-12
    report["constant_controls"] = [k for k, ok in zip(CONTROLS, keep) if not ok]
    scaled = (controls[:, keep] - means[keep]) / sds[keep]
    X = np.column_stack((np.ones(len(outcome)), scaled))
    Xg = np.column_stack((X, group))
    b0 = _ridge(np, X[training], outcome[training])
    b1 = _ridge(np, Xg[training], outcome[training])
    z = Xg[training] @ b1
    positive = outcome[training] == 1
    if z[positive].min() > 0 and z[~positive].max() < 0:
        report["flags"].append("fitted_complete_separation")
    fixed = X[held] @ b1[:-1]
    rd = _logistic(np, fixed + b1[-1]) - _logistic(np, fixed)
    report.update(status="fit", penalized_log_odds_coefficient=float(b1[-1]),
                  standardized_rd_pp=float(rd.mean() * 100))
    if number is None:
        return report, None
    sign = 1 - 2 * outcome[held]
    loss0 = np.logaddexp(0.0, sign * (X[held] @ b0))
    loss1 = np.logaddexp(0.0, sign * (Xg[held] @ b1))
    report.update(control_loss=float(loss0.mean()), augmented_loss=float(loss1.mean()))
    return report, (rd, loss0 - loss1)


def _association(rows, name, book):
    np = book.rt.np
    pool, known = _pool(rows, name)
    selected = [rows[i] for i in known]
    data = dict(pool=len(pool), unknown=len(pool) - len(known), known=len(known),
                known_clusters=len({r["cluster_id"] for r in selected}), folds=[])
    group = np.asarray([int(r[name]) for r in selected], dtype=float)
    outcome = np.asarray([r["first_error"] == "bond_site" for r in selected], dtype=float)
    controls = np.asarray([[r[k] for k in CONTROLS] for r in selected], dtype=float)
    need(np.isfinite(controls).all(), "missing or nonfinite control")
    prefix = f"association/{name}/"
    mask = np.zeros(len(rows), dtype=bool)
    mask[known] = True
    event = np.asarray([r["first_error"] == "bond_site" for r in rows])
    for value in ("0", "1"):
        member = np.asarray([r[name] == value for r in rows])
        book.rate(prefix + value + "/risk", event, mask & member)
    book.difference(prefix + "crude_rd", prefix + "1/risk", prefix + "0/risk")
    all_rows = np.ones(len(known), dtype=bool)
    data["full"], _ = _fit(np, controls, group, outcome, all_rows, all_rows, None)
    if data["full"]["status"] != "fit":
        data.update(cv_status="not_estimable")
        return data
    folds = np.asarray([r["fold"] for r in selected])
    oof = np.full((2, len(known)), np.nan)
    for f in range(MODEL["folds"]):
        held = folds == f
        info, predictions = _fit(np, controls, group, outcome, ~held, held, f)
        data["folds"].append(info)
        if predictions is not None:
            oof[:, held] = np.stack(predictions)
    if not _all_folds(data["folds"]) or not np.isfinite(oof).all():
        data.update(cv_status="incomplete_no_pooled_estimate", oof_n=int(np.isfinite(oof).all(0).sum()))
        return data
    data.update(cv_status="complete", oof_n=len(known),
                standardized_oof_rd_pp=float(oof[0].mean() * 100),
                oof_control_minus_augmented_loss_nats=float(oof[1].mean()))
    for (suffix, unit), values in zip((("adjusted_rd", "pp"), ("loss_reduction", "nats")), oof):
        expanded = np.zeros(len(rows))
        expanded[known] = values
        book.ratio(prefix + suffix, expanded, mask, unit=unit, continuous=True)
    return data


class _Book:
    """Build a panel of signed ratios with shared cluster totals and shared draws."""
    def __init__(self, rt, rows):
        self.rt = rt
        labels = sorted({r["cluster_id"] for r in rows})
        positions = {label: i for i, label in enumerate(labels)}
        self.assignment = rt.np.asarray([positions[r["cluster_id"]] for r in rows])
        self.population = rt.np.ones(len(rows), dtype=bool)
        self.columns, self.lookup, self.metrics = [], {}, {}

    def _column(self, x):
        totals = self.rt.np.bincount(self.assignment, weights=x)
        code = totals.tobytes()
        if code not in self.lookup:
            self.lookup[code] = len(self.columns)
            self.columns.append(totals)
        return self.lookup[code]

    def ratio(self, key, num, den, unit="pct", continuous=False):
        need(key not in self.metrics, "duplicate statistic")
        a, b = self._column(num), self._column(den)
        if not continuous:
            need(((self.columns[a] >= 0) & (self.columns[a] <= self.columns[b])).all(),
                 "invalid event counts")
        self.metrics[key] = (unit, [(a, b, 1, continuous)])

    def rate(self, key, event, base=None, unit="pct"):
        if base is None:
            base = self.population
        self.ratio(key, event & base, base, unit=unit)

    def difference(self, key, positive, negative):
        need(key not in self.metrics, "duplicate contrast")
        pos = self.metrics[positive][1][0]
        a, b, _, continuous = self.metrics[negative][1][0]
        self.metrics[key] = ("pp", [pos, (a, b, -1, continuous)])

    def evaluate(self):
        np = self.rt.np
        matrix = np.column_stack(self.columns)
        draws = _draw(self.rt, matrix, BOOT["replicates"])
        point = matrix.sum(axis=0)
        results = {}
        for key, (unit, formula) in self.metrics.items():
            flags, terms = set(), []
            valid = np.ones(len(draws), dtype=bool)
            values = np.zeros(len(draws))
            estimate = 0.0
            for a, b, sign, continuous in formula:
                num, den = point[a], point[b]
                clusters = int(np.count_nonzero(matrix[:, b]))
                terms.append(dict(numerator=float(num) if continuous else int(num),
                                  denominator=int(den), clusters=clusters, sign=sign))
                if clusters < BOOT["rare_clusters_below"]:
                    flags.add("few_clusters")
                if _binary_indicator(key,continuous) and min(np.count_nonzero(matrix[:, a]),
                                          np.count_nonzero(matrix[:, b] - matrix[:, a])) < 10:
                    flags.add("sparse_or_constant_event")
                if den == 0:
                    flags.add("empty_denominator")
                else:
                    estimate += sign * float(num / den)
                ok = draws[:, b] > 0
                valid &= ok
                values[ok] += sign * draws[ok, a] / draws[ok, b]
            empty = int((~valid).sum())
            if empty >= len(draws) * BOOT["frequent_empty_fraction"]:
                flags.add("frequent_empty_draws")
            scale = 1 if unit == "nats" else 100
            interval = None
            if valid.any():
                interval = np.percentile(values[valid] * scale, BOOT["percentiles"]).tolist()
                if interval[0] == interval[1]:
                    flags.add("degenerate_interval")
            results[key] = dict(terms=terms, unit=unit, ci95=interval, empty_draws=empty,
                                estimate=None if "empty_denominator" in flags else estimate * scale,
                                flags=sorted(flags))
        return results


def _draw(rt, matrix, rounds):
    """Each panel has its own seed-0 stream. No refitting inside a draw."""
    torch, np, device = rt.torch, rt.np, rt.device
    table = torch.as_tensor(matrix, dtype=torch.float64, device=device)
    stream = torch.Generator(device=device).manual_seed(BOOT["seed"])
    out = np.empty((rounds, matrix.shape[1]))
    n = len(matrix)
    for start in range(0, rounds, BOOT["batch"]):
        require_device()
        batch = min(BOOT["batch"], rounds - start)
        picked = torch.randint(n, (batch, n), device=device, generator=stream)
        counts = torch.zeros_like(picked)
        counts.scatter_add_(1, picked, torch.ones_like(picked))
        totals = counts.double() @ table
        need(totals.is_cuda, "bootstrap computation left CUDA")
        out[start:start + batch] = totals.cpu().numpy()
        if start == 0:
            direct = matrix[picked[0].cpu().numpy()].sum(axis=0)
            need(np.allclose(out[0], direct, atol=1e-9, rtol=1e-12), "bootstrap host check failed")
    need(np.isfinite(out).all(), "nonfinite resampled totals")
    return out


def _panel(rt, rows, is_train):
    from .structure import WITNESSES
    book, np = _Book(rt, rows), rt.np

    def field(key):
        return np.asarray([r[key] for r in rows])

    groups = {g: field(g) for g in GROUPS}
    any_bond = field("bond_steps") > 0
    overlong = field("n_edits") > 9
    summary = dict(eligible=len(rows), clusters=len(set(field("cluster_id"))),
                   replayable=int(field("replayable").sum()), groups={},
                   has_bond=int(any_bond.sum()), overlong=int(overlong.sum()))
    book.rate("has_bond", any_bond)
    book.rate("overlong", overlong)
    book.rate("replayable", field("replayable"))
    for g, vector in groups.items():
        summary["groups"][g] = {}
        for value in STATES:
            inside = vector == value
            summary["groups"][g][value] = int(inside.sum())
            book.rate(f"{g}/{value}", inside)
        for suffix in ("_steps", "_unknown_steps"):
            key = g + suffix
            book.ratio("bond_steps/" + key, [len(r[key]) for r in rows], field("bond_steps"))
    for letter, group in zip("AB", GROUPS):
        for suffix in WITNESSES:
            name = f"{letter}_{suffix}"
            seen = field(name)
            book.rate("witness/" + name, seen)
            book.rate("within_confirmed/" + name, seen, groups[group] == "1")
    for key in ("both_vary", "multi"):
        book.ratio("channels/" + key, field(key + "_channels"), field("n_channels"))
    for g1, g2 in itertools.combinations(GROUPS, 2):
        book.rate(f"confirmed_both/{g1}/{g2}", (groups[g1] == "1") & (groups[g2] == "1"))
    for combo in itertools.product(STATES, repeat=3):
        book.rate("overlap/" + "".join(combo),
                  np.logical_and.reduce([groups[g] == v for g, v in zip(GROUPS, combo)]))
    if is_train:
        summary["model_metrics"] = "not_computed"
        return summary, book.evaluate(), {}

    book.rate("oov", field("oov"))
    book.rate("reference_mismatch", np.logical_not(field("reference_set_match")))
    hit, error = field("top1") == 1, field("first_error")
    joint = np.asarray([_joint(r) for r in rows])
    summary["joint"] = {"total": int(joint.sum())}
    subsets = {"eligible": book.population}
    for g, vector in groups.items():
        for value in STATES:
            subsets[f"{g}/{value}"] = vector == value
    for subset, mask in subsets.items():
        book.rate(subset + "/hit", hit, mask)
        book.rate(subset + "/miss", ~hit, mask)
        book.rate(subset + "/bond_site_and_miss", joint, mask)
        for category in ERRORS:
            book.rate(subset + "/first/" + category, error == category, mask)
            book.rate(subset + "/first_among_misses/" + category, error == category, mask & ~hit)
    for g, vector in groups.items():
        for what in ("hit", "first/bond_site", "bond_site_and_miss"):
            book.difference(f"{g}/difference/{what}", f"{g}/1/{what}", f"{g}/0/{what}")
        book.rate(g + "/lower_ceiling", ~hit & (vector == "1"), unit="pp")
        book.rate(g + "/upper_ceiling", ~hit & (vector != "0"), unit="pp")
        scopes = dict(any=vector, first=field(g + "_first"))
        if g != "dynamic":
            scopes["direct"] = field(g + "_direct")
        for scope, values in scopes.items():
            for value in STATES:
                key = f"{g}/{scope}/{value}"
                summary["joint"][key] = int((joint & (values == value)).sum())
                book.rate("joint/" + key, values == value, joint)
    fits = {g: _association(rows, g, book) for g in GROUPS}
    intervals = book.evaluate()
    for g, fit in fits.items():
        prefix = "association/" + g + "/"
        fit["estimates"] = {k[len(prefix):]: v for k, v in intervals.items() if k.startswith(prefix)}
    return summary, intervals, fits


def _validate(rows, train):
    split, count = ("train", 39985) if train else ("valid", 4998)
    need(len(rows) == count and len({r["reaction_id"] for r in rows}) == count,
         "incomplete or nonunique numerical panel: " + split)
    for r in rows:
        need(r["split"] == split and r["cluster_id"] and r["product_key"],
             "invalid panel identity")
        need(type(r["replayable"]) is bool and
             (r["first_bond_step"] is None) == (r["bond_steps"] == 0),
             "inconsistent replay or bond controls")
        need(all(r[g] in STATES for g in GROUPS), "invalid group membership")
        if not train:
            need(r["top1"] in (0, 1) and type(r["reference_set_match"]) is bool and
                 r["first_error"] in ERRORS, "missing hit or first-error evidence")
            need(all(r[g + "_first"] in STATES for g in GROUPS) and
                 all(r[g + "_direct"] in STATES for g in GROUPS[:2]), "invalid joint membership")


def sanity():
    """Guarded smoke checks on a balanced, finite toy population."""
    rt = _Runtime()
    scores, _ = _similarities(rt, ["C", "CC"], ["C", "CCC", "CC"])
    need(scores["C"] == scores["CC"] == 1 and scores["CCC"] < 1, "fingerprint smoke failed")
    toy = [dict(cluster_id=str(f), fold=f, replayable=True, first_bond_step=1,
                heavy_atoms=3, rings=0, n_edits=2, train_similarity=0.5,
                first_error="bond_site" if y else "all_correct", proxy=str(g))
           for f, g, y in itertools.product(range(5), range(2), range(2))]
    book = _Book(rt, toy)
    fit = _association(toy, "proxy", book)
    need(fit["cv_status"] == "complete" and fit["oof_n"] == len(toy)
         and abs(fit["standardized_oof_rd_pp"]) < 1e-12
         and abs(fit["oof_control_minus_augmented_loss_nats"]) < 1e-12,
         "balanced logistic smoke failed")
    a = _draw(rt, rt.np.asarray([[1, 1], [0, 2]], dtype=float), 64)
    need(rt.np.all(a.sum(1) == 4) and rt.np.ptp(a[:, 0]) > 0, "cluster smoke failed")
    return dict(similarity=True, five_folds=True, cluster_bootstrap=True)


def check(train, valid, prior: Path, out: Path) -> dict:
    """Use old outputs only for final verification, never as analysis inputs."""
    rt = _Runtime()
    _validate(train, True)
    _validate(valid, False)
    need(out.resolve() == out.absolute() and out.is_dir() and out.resolve() != prior.resolve(),
         "expected a separate audit staging directory")
    scores, env = _similarities(rt, (r["product_key"] for r in train),
                               (r["product_key"] for r in valid))
    valid = [dict(r, train_similarity=scores[r["product_key"]], fold=fold(r["cluster_id"]))
             for r in valid]
    env["mean_valid_max_similarity"] = math.fsum(r["train_similarity"] for r in valid) / len(valid)
    unique_mean = math.fsum(scores.values()) / len(scores)
    diagnostics = [{k: r[k] for k in HEADER} for r in valid]
    matched = [r for r in valid if r["reference_set_match"]]
    need(matched, "empty matched panel")
    panels = {"train": train, "valid": valid, "valid_matched": matched}
    analysis = dict(intervals={}, summary={})
    association = dict(environment=env, model=MODEL)
    incomplete, unavailable = [], []
    for label, rows in panels.items():
        require_device()
        summary, intervals, fits = _panel(rt, rows, label == "train")
        analysis["intervals"][label] = intervals
        analysis["summary"][label] = summary
        if fits:
            association[label] = fits
            for group, fit in fits.items():
                if fit["cv_status"] == "incomplete_no_pooled_estimate":
                    incomplete.append(label + "/" + group)
                elif fit["cv_status"] == "not_estimable":
                    unavailable.append(label + "/" + group)

    # All statistics, controls and folds are now fixed. Read the evidence last.
    require_device()
    audit = _Comparison()
    archived = read(prior / "analysis.json")
    old_fit = read(prior / "association.json")
    old_device = old_fit["environment"].pop("device")
    need(str(old_device).startswith("cuda") and rt.device.type == "cuda", "prior device is not CUDA")
    audit.compare("association", association, old_fit)
    audit.compare("settings/association", MODEL, archived["settings"]["association"], atol=0)
    audit.compare("settings/bootstrap", BOOT, archived["settings"]["bootstrap"], atol=0)
    audit.compare("intervals", analysis["intervals"], archived["intervals"])
    for key in panels:
        audit.compare("summary/" + key, analysis["summary"][key], archived["summary"].get(key))
    for key in incomplete:
        audit.mismatch("incomplete_folds/" + key, "incomplete", "requires every fold")
    with physical(prior / "diagnostics.csv").open(newline="", encoding="utf8") as source:
        reader = csv.DictReader(source)
        need(reader.fieldnames == HEADER, "unrecognized diagnostics header")
        _diagnostics(audit, diagnostics, reader)
    result = dict(differences=len(audit.changes), comparisons=audit.compared,
                  intervals={p: len(items) for p, items in analysis["intervals"].items()},
                  incomplete_folds=incomplete, not_estimable=unavailable,
                  diagnostics=len(diagnostics), max_abs_error=audit.max_error)
    record = dict(summary=result, differences=audit.changes, analysis=analysis,
                  association=association, bootstrap=BOOT, device_type=rt.device.type,
                  unique_product_mean_similarity=unique_mean,
                  tolerances=dict(association=1e-8, ordinary_intervals=1e-12,
                                  similarity=1e-12, integer=0))
    with (out / "numerical_diagnostics.csv").open("x", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(diagnostics)
    with (out / "numerical.json").open("x", encoding="utf8") as handle:
        handle.write(encode(record) + "\n")
    return result
