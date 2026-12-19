"""Independent Graph2Edits reference replay and bond-equivalence audit.

All molecule processing starts in a guarded entry point. No model imports.
Indices in the search and in the action script are zero-based internally.
"""
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field


class Unknown(Exception):
    """The observed chemistry does not support a definite decision."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _native(reason, fn, *args, **kwargs):
    """Translate recognized molecule failures only at individual native calls."""
    try:
        return fn(*args, **kwargs)
    except (ValueError, RuntimeError, KeyError, IndexError, AttributeError) as exc:
        message = str(exc).lstrip()
        if any(x in message.lower() for x in ("bad_alloc", "out of memory", "cannot allocate",
                                              "timeout", "timed out", "resource exhausted")):
            raise
        known = (
            type(exc) is RuntimeError and message.startswith((
                "Pre-condition Violation", "Post-condition Violation",
                "Invariant Violation", "Range Error"))
            or isinstance(exc, ValueError) and type(exc).__module__.startswith("rdkit.")
            or type(exc) is ValueError and message.startswith((
                "No atom with map number:", "Explicit valence", "non-ring atom",
                "Can't kekulize", "Bad conformer id"))
            or reason.startswith("transition_") and (
                type(exc) is IndexError
                or type(exc) is KeyError and len(exc.args) == 1 and type(exc.args[0]) is int
                or type(exc) is AttributeError and "NoneType" in message))
        if not known:
            raise
        raise Unknown(reason) from exc


def _digest(data):
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _state_key(record, step, smiles, maps, pairs):
    n = step - 1
    prefix = _digest([record["product"], record["edits"][:n], record["edits_atom"][:n]])
    return _digest([smiles, maps, pairs, prefix])


def _check_prefix(old, current):
    if (any(type(v) is not int or v <= 0 for v in current)
            or len(set(current)) != len(current) or list(current[:len(old)]) != list(old)):
        raise Unknown("mapping_prefix")


def _history_colors(maps, born, history, sites, step):
    # born=0 for the product, k for atoms introduced by action k (one-based).
    if (not isinstance(history, (list, tuple)) or len(history) != len(maps)
            or len(born) != len(maps) or len(sites) != step - 1):
        raise Unknown("history_alignment")
    events = {key: [] for key in maps}
    for number, site in enumerate(sites, 1):
        for key in ([site] if type(site) is int else site):
            if key not in events:
                raise Unknown("mapping_past_site")
            events[key].append(number)
    colors = []
    for key, birth, old in zip(maps, born, history):
        if (type(old) is not int or old < 0 or (birth == step - 1) != (old == 0)
                or not 0 <= birth < step or any(k <= birth for k in events[key])):
            raise Unknown("history_color")
        colors.append((old, birth, tuple(events[key])))
    return colors


def _classes(values):
    table = {}
    return [table.setdefault(item, len(table)) for item in values]


class _Graph:
    """Color refinement followed by a complete iterative search with fixed endpoints."""

    def __init__(self, vertices, edges, tetra=None, anchors=None):
        if len(vertices) > 256:
            raise Unknown("limit_atoms")
        self.adj = [dict() for _ in vertices]
        for i, j, label in edges:
            if i == j or j in self.adj[i]:
                raise Unknown("mapping_simple_graph")
            self.adj[i][j] = self.adj[j][i] = label
        self.tetra = tetra or {}
        self.anchors = dict(anchors or {})
        for (i, j), (a, b) in (anchors or {}).items():
            self.anchors[j, i] = (b, a)

        colors = _classes(vertices)
        while True:
            refined = _classes((colors[i], tuple(sorted((e, colors[j]) for j, e in row.items())))
                               for i, row in enumerate(self.adj))
            if refined == colors:
                break
            colors = refined
        groups = defaultdict(list)
        for i, color in enumerate(colors):
            groups[color].append(i)
        self.domain = [groups[color] for color in colors]
        self.plans = {}

    def _plan(self, source):
        if source not in self.plans:
            order = list(source)
            remaining = set(range(len(self.adj))).difference(order)
            # Prefer vertices constrained by the most already-mapped neighbors.
            while remaining:
                i = min(remaining, key=lambda u: (
                    -sum(v not in remaining for v in self.adj[u]), len(self.domain[u]), u))
                order.append(i)
                remaining.remove(i)
            self.plans[source] = order
        return self.plans[source]

    def _preserves_stereo(self, image):
        for i, neighbors in self.tetra.items():
            target = self.tetra[image[i]]
            perm = [target.index(image[j]) for j in neighbors]
            if sum(x > y for k, x in enumerate(perm) for y in perm[k + 1:]) % 2:
                return False
        for (i, j), (left, right) in self.anchors.items():
            if self.anchors.get((image[i], image[j])) != (image[left], image[right]):
                return False
        return True

    def image(self, source, target, limit=10000):
        """Return one complete witness or None after exhaustion. A cap raises Unknown."""
        a, b = source
        u, v = target
        if self.adj[a][b] != self.adj[u][v]:
            return None
        if not ((u in self.domain[a] and v in self.domain[b])
                or (v in self.domain[a] and u in self.domain[b])):
            return None
        order = self._plan(source)
        domains = [tuple(x for x in target if x in self.domain[i]) if k < 2
                   else self.domain[i] for k, i in enumerate(order)]
        image = [-1] * len(order)
        used = set()
        stack = [iter(domains[0])]
        count = 0
        while stack:
            depth = len(stack) - 1
            i = order[depth]
            if image[i] != -1:
                used.remove(image[i])
                image[i] = -1
            j = next(stack[-1], None)
            if j is None:
                stack.pop()
                continue
            if j in used:
                continue
            count += 1
            if count > limit:
                raise Unknown("limit_search")
            if any(image[k] >= 0 and self.adj[j].get(image[k]) != edge
                   for k, edge in self.adj[i].items()):
                continue
            image[i] = j
            used.add(j)
            if depth + 1 < len(order):
                stack.append(iter(domains[depth + 1]))
            elif self._preserves_stereo(image):
                return tuple(image)
        return None


def _later(edits, start):
    return [i for i in range(start + 1, len(edits) - 1) if edits[i] == edits[start]]


def _orders(start, end):
    middle = tuple(range(start + 1, end))
    yield "swap", (end, *middle, start)
    if middle:
        yield "move", (end, start, *middle)


def _single_step(image, candidate, gold):
    if image is not None:
        if candidate != gold:
            raise Unknown("conflict_automorphism")
        return "automorphism"
    return "same_outcome" if candidate == gold else None


@dataclass
class Frame:
    x: list
    edges: list
    maps: list
    gold: object
    step: int
    state_key: str
    heavy_atoms: int
    rings: int
    final_match: object
    mol: object = field(repr=False)
    _born: tuple = field(repr=False)
    _script: tuple = field(repr=False)
    _cache: dict = field(default_factory=dict, repr=False)


def _script(record):
    edits, sites = record["edits"], record["edits_atom"]
    if (not edits or edits[-1] != "Terminate" or len(edits) != len(sites) + 1
            or "Terminate" in edits[:-1]):
        raise ValueError("invalid reference sequence")
    labels = tuple((kind, value if kind == "Attaching LG" else tuple(value))
                   for kind, value in edits[:-1])
    locations = tuple(tuple(s) if isinstance(s, (tuple, list)) else s for s in sites)
    return record["product"], labels + ("Terminate",), locations, record["reactants"]


def _ids(mol):
    return [atom.GetAtomMapNum() for atom in mol.GetAtoms()]


def _endpoints(bond):
    return bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()


def _atom(atom):
    return (atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(),
            atom.GetNumRadicalElectrons(), atom.GetNumExplicitHs(), atom.GetNoImplicit(),
            int(atom.GetHybridization()), int(atom.GetChiralTag()), atom.GetIsAromatic())


def _bond(bond):
    return (int(bond.GetBondType()), bond.GetIsAromatic(), bond.GetIsConjugated(),
            int(bond.GetStereo()))


def _bits(values, width):
    if len(values) != width or any(v not in (0, 1) for v in values):
        raise RuntimeError("pinned native feature contract changed")
    return tuple(map(int, values))


def _mapped_pair(frame, site):
    i, j, _ = frame.edges[site]
    return tuple(sorted((frame.maps[i], frame.maps[j])))


@dataclass
class _Chemistry:
    C: object
    chem: object
    features: object
    actions: object

    def parse(self, text, reason):
        mol = _native(reason, self.C.MolFromSmiles, text)
        if mol is None:
            raise Unknown(reason)
        return mol

    def read(self, mol):
        copy = self.C.Mol(mol)
        if not copy.GetNumBonds():
            raise Unknown("feature_no_bonds")
        x = [_bits(_native("feature_atom", self.features.get_atom_features, a), 85)
             for a in copy.GetAtoms()]
        edges = []
        for b in copy.GetBonds():
            i, j = sorted(_endpoints(b))
            row = _bits(_native("feature_bond", self.features.get_bond_features, b), 12)
            edges.append((i, j, row))
        return x, edges

    def apply(self, mol, edit, site):
        copy = self.C.Mol(mol)
        kind, params = edit
        if kind in ("Delete Bond", "Change Bond"):
            action = self.actions.BondEditAction(*site, *params, action_vocab=kind)
            result = _native("transition_bond", action.apply, copy)
        elif kind == "Change Atom":
            action = self.actions.AtomEditAction(site, *params, action_vocab=kind)
            result = _native("transition_atom", action.apply, copy)
        elif kind == "Attaching LG":
            # Reproduce the successful native branch, without AddGroupAction's catch-all.
            group = self.parse(params, "parse_lg")
            _native("parse_lg_kekulize", self.C.Kekulize, group)
            attached = _native("transition_attach", self.chem.attach_lg, copy, group, site)
            if attached is None or attached.GetNumAtoms() <= mol.GetNumAtoms():
                raise Unknown("transition_no_growth")
            result = _native("transition_fix", self.chem.fix_Hs_Charge, attached)
        else:
            raise ValueError("unsupported reference action")
        if result is None:
            raise Unknown("transition_empty")
        return result

    def stereo(self, mol):
        if mol.GetStereoGroups():
            raise Unknown("stereo_enhanced")
        tetra, anchors, directions = {}, {}, []
        for atom in mol.GetAtoms():
            tag = int(atom.GetChiralTag())
            if tag:
                if tag not in (1, 2) or atom.GetDegree() not in (3, 4):
                    raise Unknown("stereo_tetra")
                tetra[atom.GetIdx()] = tuple(a.GetIdx() for a in atom.GetNeighbors())
        for bond in mol.GetBonds():
            i, j = _endpoints(bond)
            tag = int(bond.GetStereo())
            refs = tuple(bond.GetStereoAtoms())
            if tag or refs:
                if (tag not in (2, 3, 4, 5) or int(bond.GetBondType()) != 2 or len(refs) != 2 or refs[0] == refs[1]
                        or any(k < 0 or k >= mol.GetNumAtoms() or k in (i, j) for k in refs)
                        or mol.GetBondBetweenAtoms(i, refs[0]) is None
                        or mol.GetBondBetweenAtoms(j, refs[1]) is None):
                    raise Unknown("stereo_anchor")
                anchors[i, j] = refs
            direction = bond.GetBondDir()
            if int(direction):
                if direction not in (self.C.BondDir.ENDUPRIGHT, self.C.BondDir.ENDDOWNRIGHT):
                    raise Unknown("stereo_direction")
                directions.append((i, j))
        centers = {k for endpoints in anchors for k in endpoints}
        if any(i not in centers and j not in centers for i, j in directions):
            raise Unknown("stereo_orphan")
        return tetra, anchors

    def components(self, mol, *, strict=False, plain=False):
        """Keep multiplicities for single-step outcomes. STOP compares sets separately."""
        copy = self.C.Mol(mol)
        if strict and not plain:
            initial = tuple(map(len, _native("stereo_read", self.stereo, copy)))
        for atom in copy.GetAtoms():
            atom.ClearProp("molAtomMapNumber")
        text = _native("parse_write", self.C.MolToSmiles, copy, isomericSmiles=True)
        rebuilt = self.parse(text, "parse_roundtrip")
        if strict:
            if (mol.GetNumAtoms() != rebuilt.GetNumAtoms()
                    or mol.GetNumBonds() != rebuilt.GetNumBonds()):
                raise Unknown("mapping_roundtrip")
            if not plain and tuple(map(len, _native("stereo_read", self.stereo, rebuilt))) != initial:
                raise Unknown("stereo_roundtrip")
        final = _native("parse_canonical", self.C.MolToSmiles, rebuilt, isomericSmiles=True)
        if strict and plain and any(c in text or c in final for c in "@/\\"):
            raise Unknown("stereo_unexpected")
        if not final:
            raise Unknown("parse_empty")
        return tuple(sorted(final.split(".")))

    def finish(self, mol):
        terminal = self.actions.Termination(action_vocab="Terminate")
        result = _native("transition_stop", terminal.apply, self.C.Mol(mol))
        if result is None:
            raise Unknown("transition_stop")
        return frozenset(self.components(result))

    def frames(self, record):
        script = _script(record)
        product, edits, sites, reactants = script
        mol = self.parse(product, "parse_product")
        _native("parse_kekulize", self.C.Kekulize, mol)
        previous, born = [], ()
        for index, edit in enumerate(edits):
            ids = _ids(mol)
            _check_prefix(previous, ids)
            born += (index,) * (len(ids) - len(previous))
            mapped = _native("parse_mapped", self.C.MolToSmiles, mol)
            x, edges = self.read(mol)
            pairs = [(ids[i], ids[j]) for i, j, _ in edges]
            key = _state_key(record, index + 1, mapped, ids, pairs)
            gold = final_match = None
            if edit == "Terminate":
                reference = self.parse(reactants, "parse_reference")
                final_match = self.finish(mol) == frozenset(self.components(reference))
            elif edit[0] in ("Change Bond", "Delete Bond"):
                target = sorted(sites[index])
                hits = [j for j, pair in enumerate(pairs) if sorted(pair) == target]
                if len(hits) != 1:
                    raise Unknown("mapping_gold_bond")
                gold = hits[0]
            elif sites[index] not in ids:
                raise Unknown("mapping_gold_atom")
            rings = _native("feature_rings", self.C.GetSymmSSSR, self.C.Mol(mol))
            yield Frame(x, edges, ids, gold, index + 1, key, mol.GetNumHeavyAtoms(),
                        len(rings), final_match, mol, born, script)
            if edit != "Terminate":
                previous = ids
                mol = self.apply(mol, edit, sites[index])

    def graph(self, frame, history):
        cache = frame._cache
        if (not isinstance(history, (tuple, list))
                or any(type(v) is not int for v in history)):
            raise Unknown("history_alignment")
        if cache.get("history") != tuple(history):
            labels = _history_colors(frame.maps, frame._born, history,
                                     frame._script[2][:frame.step - 1], frame.step)
            tetra, anchors = _native("stereo_read", self.stereo, frame.mol)
            vertices = [(bits, _atom(atom), label) for bits, atom, label in
                        zip(frame.x, frame.mol.GetAtoms(), labels)]
            edges = [(i, j, (bits, _bond(bond))) for (i, j, bits), bond in
                     zip(frame.edges, frame.mol.GetBonds())]
            graph = _Graph(vertices, edges, tetra, anchors)
            cache.clear()
            cache.update(history=tuple(history), graph=graph, outcomes={})
        return cache["graph"]

    def readable(self, mol, maps):
        # Probe only the potentially failing native feature reads. Never repair caches.
        copy = self.C.Mol(mol)
        if not copy.GetNumBonds():
            raise Unknown("feature_no_bonds")
        if copy.GetNumAtoms() != len(maps):
            raise Unknown("mapping_size")
        for i, atom in enumerate(copy.GetAtoms()):
            if atom.GetAtomMapNum() != maps[i]:
                raise Unknown("mapping_changed")
            atom.GetTotalValence()
            atom.GetTotalNumHs()
        for bond in copy.GetBonds():
            bond.IsInRing()

    def transition(self, frame, site, report=None):
        edit = frame._script[1][frame.step - 1]
        child = self.apply(frame.mol, edit, _mapped_pair(frame, site))
        if report is not None:
            report["after"] = hashlib.sha256(child.ToBinary()).hexdigest()
        _native("feature_successor", self.readable, child, frame.maps)
        if report is not None:
            report["executable"] = True
        return child

    def outcome(self, frame, site, graph, child=None):
        table = frame._cache["outcomes"]
        if site in table:
            return table[site]
        edit = frame._script[1][frame.step - 1]
        if child is None:
            child = self.transition(frame, site)
        plain = not (graph.tetra or graph.anchors or edit[1][1])
        parts = self.components(child, strict=True, plain=plain)
        table[site] = parts
        return parts

    def advance(self, mol, script, order):
        _, edits, sites, _ = script
        for k in order:
            ids = _ids(mol)
            edit, site = edits[k], sites[k]
            if edit[0] in ("Change Bond", "Delete Bond"):
                a, b = site
                if (a not in ids or b not in ids
                        or mol.GetBondBetweenAtoms(ids.index(a), ids.index(b)) is None):
                    raise Unknown("exchange_missing_bond")
            elif site not in ids:
                raise Unknown("exchange_missing_atom")
            mol = self.apply(mol, edit, site)
            _check_prefix(ids, _ids(mol))
            self.read(mol)
            _native("stereo_read",self.stereo,mol)
        return mol

    def meeting(self, mol):
        _native("stereo_read", self.stereo, mol)
        smiles = _native("parse_meeting", self.C.MolToSmiles, self.C.Mol(mol))
        atoms = [(a.GetAtomMapNum(), _atom(a), a.GetTotalValence(), a.GetTotalNumHs(),
                  [n.GetIdx() for n in a.GetNeighbors()]) for a in mol.GetAtoms()]
        bonds = [(_endpoints(b), _bond(b), int(b.GetBondDir()), tuple(b.GetStereoAtoms()))
                 for b in mol.GetBonds()]
        return smiles, atoms, bonds, self.read(mol)

    def exchange(self, frame, site, graph, parts, report):
        _, edits, sites, _ = frame._script
        start = frame.step - 1
        later = _later(edits, start)
        if not later:
            return False
        pair = _mapped_pair(frame, site)
        matches = [k for k in later if tuple(sorted(sites[k])) == pair]
        report["possible_steps"] = [k + 1 for k in matches]
        if not matches:
            lookup = {_mapped_pair(frame, i): i for i in range(len(frame.edges))}
            for k in later:
                alternative = lookup.get(tuple(sorted(sites[k])))
                if alternative is None:
                    raise Unknown("exchange_missing_bond")
                if self.outcome(frame, alternative, graph) == parts:
                    report["alias_step"] = k + 1
                    raise Unknown("exchange_alias")
            return False

        failure = "exchange_unresolved"
        for k in matches:
            suffix = range(k + 1, len(edits) - 1)
            original = self.advance(frame.mol, frame._script, range(start, k + 1))
            meeting = self.meeting(original)
            final = self.finish(self.advance(original, frame._script, suffix))
            for method, order in _orders(start, k):
                try:
                    other = self.advance(frame.mol, frame._script, order)
                    if self.meeting(other) != meeting:
                        continue
                    if self.finish(self.advance(other, frame._script, suffix)) != final:
                        continue
                except Unknown as exc:
                    failure = exc.reason
                    continue
                report.update(exchange_step=k + 1, exchange_method=method,
                              meeting=_digest(meeting), terminal=_digest(sorted(final)))
                return True
        raise Unknown(failure)

    def assess(self, frame, site, record, history):
        if (frame.gold is None or type(site) is not int or not 0 <= site < len(frame.edges)
                or site == frame.gold or _script(record) != frame._script):
            raise ValueError("expected a different native bond in the same replay")
        report = dict(before=frame.state_key, after=None, executable=None, equivalent=None)
        source = "candidate"
        try:
            child = self.transition(frame, site, report)
            source = "input"
            graph = self.graph(frame, history)
            source = "candidate"
            parts = self.outcome(frame, site, graph, child)
            report["candidate_outcome"] = _digest(parts)
            source = "gold"
            gold = self.outcome(frame, frame.gold, graph)
            report["gold_outcome"] = _digest(gold)
            source = "automorphism"
            image = graph.image(frame.edges[frame.gold][:2], frame.edges[site][:2])
            if image is not None:
                report["image"] = list(image)
            reason = _single_step(image, parts, gold)
            if reason is None:
                source = "exchange"
                reason = "exchange" if self.exchange(frame, site, graph, parts, report) else "different"
            report.update(equivalent=reason != "different", reason=reason, kind=reason, source=None)
        except Unknown as exc:
            report.update(source=source, reason=exc.reason, kind=exc.reason.split("_", 1)[0])
        return report


def _backend():
    from .guard import require_server
    require_server()
    from rdkit import Chem
    from utils import chem, mol_features, reaction_actions
    return _Chemistry(Chem, chem, mol_features, reaction_actions)


def replay(record):
    """Yield read-only frames at the entrance to each reference action."""
    from .guard import require_server
    frames = _backend().frames(record)
    while True:
        # The caller can suspend this generator between two reference actions.
        require_server()
        frame = next(frames, None)
        if frame is None:
            return
        yield frame


def compare(frame, site, record, history):
    """Apply the gold label to another native bond index and classify the outcome."""
    return _backend().assess(frame, site, record, history)


def sanity():
    """Run small native checks on the authorized server before real replay."""
    engine = _backend()
    return _sanity(engine)


def _sanity(engine):
    passed = []

    def check(name, result):
        if not result:
            raise RuntimeError("audit native chemistry check failed: " + name)
        passed.append(name)

    def sample(product, reactants, actions, sites):
        return dict(product=product, reactants=reactants, edits=actions + ["Terminate"],
                    edits_atom=sites)

    deletion = ["Delete Bond", [None, None]]
    r = sample("[CH3:8][CH2:6][CH2:2][CH3:4]", "[CH3].[CH2]CC", [deletion], [[6, 8]])
    start, stop = replay(r)
    check("maps", start.maps == [8, 6, 2, 4] and start.gold == 0 and stop.gold is None)
    check("features", len(start.x[0]) == 85 and len(start.edges[0][2]) == 12)
    check("stop", start.final_match is None and stop.final_match is True)
    equivalent = compare(start, 2, r, [0] * 4)
    check("reflection", equivalent["equivalent"] is True and
          equivalent.get("image") == [3, 2, 1, 0])
    check("center", compare(start, 1, r, [0] * 4)["equivalent"] is False)
    missing = compare(start, 2, r, [])
    check("missing_history", missing["equivalent"] is None and missing["executable"] is True
          and missing["kind"] == "history")
    check("unchanged", start.mol.GetNumBonds() == 3)
    for name, product, reactants, edit, site in [
            ("bond", "[CH2:1]=[CH2:2]", "CC", ["Change Bond", [1, 0]], [1, 2]),
            ("atom", "[CH3:1][CH3:2]", "C[CH2]", ["Change Atom", [2, 0]], 2),
            ("attach", "[CH3:1][CH3:2]", "CCCl", ["Attaching LG", "*Cl"], 2)]:
        before, after = replay(sample(product, reactants, [edit], [site]))
        check(name, after.final_match is True and after.step == 2
              and before.maps == after.maps[:2] and len(after.maps) == 2 + int(name == "attach"))
    r = sample("[CH3:1][CH2:2][CH2:3][CH2:4][CH3:5]", "[CH3].[CH2].[CH2][CH2]",
               [deletion] * 3, [[1, 2], [4, 5], [2, 3]])
    first = next(replay(r))
    swap = compare(first, 1, r, [0] * 5)
    check("nonadjacent_exchange", swap["equivalent"] is True and swap.get("exchange_step") == 3)
    check("later_alias", compare(first, 2, r, [0] * 5)["reason"] == "exchange_alias")
    r = sample("[F:1][C@H:2]([Cl:3])[CH2:4][CH3:5]", "C", [deletion], [[4, 5]])
    first = next(replay(r))
    check("tetra", 1 in engine.stereo(first.mol)[0])
    r = sample("[F:1]/[CH:2]=[CH:3]/[Cl:4]", "C", [deletion], [[1, 2]])
    alkene = engine.C.Mol(next(replay(r)).mol)
    check("double_bond", engine.stereo(alkene)[1] == {(1, 2): (0, 3)})
    alkene.GetBondWithIdx(1).SetStereo(engine.C.BondStereo.STEREOANY)
    try:
        engine.stereo(alkene)
    except Unknown as exc:
        check("uncertain_stereo", exc.reason == "stereo_anchor")
    else:
        raise RuntimeError("ambiguous stereo was accepted")
    return {"passed": True, "checks": passed}
