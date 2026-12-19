"""State-local equality partitions for an independent P3 audit.

The caller verifies the inputs, history alignment and action semantics. No
model, molecular toolkit, saved partitions or prediction tables are needed.
"""

from dataclasses import dataclass


def _codes(keys):
    """Positive, collision-checked IDs scoped to this one partition."""
    table = {}
    return [table.setdefault(key, len(table) + 1) for key in keys]


def _pair(a, b):
    return (a, b) if a <= b else (b, a)


def _readout(x, bonds, incoming, history):
    # Arc 2p goes from the smaller endpoint to the larger, 2p+1 returns.
    # Each row of routes is the non-backtracking predecessor list of one arc.
    seeds, routes = [], []
    for i, j, attr in bonds:
        for src, dst in ((i, j), (j, i)):
            seeds.append((x[src], attr))
            routes.append(tuple(arc for v, arc in incoming[src].items() if v != dst))
    static = _codes(seeds)
    messages = static
    for _ in range(9):
        get = messages.__getitem__
        messages = _codes((seed, tuple(sorted(map(get, route))))
                          for seed, route in zip(static, routes))
    get = messages.__getitem__
    atoms = _codes((feature, tuple(sorted(map(get, row.values()))), old)
                   for feature, row, old in zip(x, incoming, history))
    return atoms, [_pair(a, b) for a, b in zip(messages[::2], messages[1::2])]


def _ball(i, incoming):
    distances = {i: 0}
    distances.update((v, 1) for v in incoming[i])
    for via in incoming[i]:
        for v in incoming[via]:
            distances.setdefault(v, 2)
    return distances


_CLASS = {(k, r, s): tuple(sorted((k, r, s)))
          for k in range(3) for r in range(3) for s in range(3)}


def _rows(i, j, balls, colors):
    """One oriented record per common witness, including i and j."""
    other = balls[j]
    left, right = colors[i], colors[j]
    return [(r, other[u], left[u], right[u]) for u, r in balls[i].items() if u in other]


def _merged(k, rows):
    return tuple(sorted((_CLASS[k, r, s], _pair(a, b)) for r, s, a, b in rows))


def _margins(rows):
    # The reversed view must reverse *all* channels and exchange the two bags.
    regular = (sorted((r, s, a) for r, s, a, b in rows),
               sorted((r, s, b) for r, s, a, b in rows))
    reversed_view = (sorted((s, r, b) for r, s, a, b in rows),
                     sorted((s, r, a) for r, s, a, b in rows))
    return regular, reversed_view


@dataclass
class _Profile:
    onehop: tuple
    count_exact: list
    count: list
    margins: tuple
    margins_inner: tuple
    joint_exact: list
    joint: tuple
    joint_inner: tuple
    initial: int
    layer1: int
    margins2: tuple
    messages2: tuple


class State:
    """One verified input in native bond order. Compare colors only within it."""

    def __init__(self, x, edges, history):
        n = len(x)
        if len(history) != n or any(type(c) is not int or c < 0 for c in history):
            raise ValueError("history must contain one nonnegative color per current atom")
        self._x = _codes(x)
        self._bonds = list(edges)
        self._incoming = [{} for _ in range(n)]
        for p, (i, j, _) in enumerate(self._bonds):
            if not 0 <= i < j < n or j in self._incoming[i]:
                raise ValueError("expected unique bonds with 0 <= i < j < atom count")
            self._incoming[i][j] = 2 * p + 1
            self._incoming[j][i] = 2 * p
        self.atoms, self._directed = _readout(self._x, self._bonds, self._incoming, history)
        # Non-bond steps and the topology control often need only the readout.
        self._balls = None
        self._initial = None
        self._profiles = {}

    @classmethod
    def topology(cls, n, edges, history):
        """Use the preceding topology state's colors, never attributed history."""
        return cls([(1,)] * n, [(i, j, (1,)) for i, j, _ in edges], history)

    def _bond(self, index):
        if not 0 <= index < len(self._bonds):
            raise IndexError("bond index outside native order")
        return self._bonds[index]

    def t2(self, index):
        i, j, _ = self._bond(index)
        return self.atoms[i], self.atoms[j]

    def _distances(self):
        if self._balls is None:
            self._balls = [_ball(i, self._incoming) for i in range(len(self.atoms))]
        return self._balls

    def channels(self, index):
        i, j, _ = self._bond(index)
        balls, groups = self._distances(), {}
        for u in sorted(balls[i].keys() & balls[j].keys()):
            groups.setdefault((balls[i][u], balls[j][u], 1), []).append(u)
        return {key: tuple(group) for key, group in groups.items()}

    def _prepare(self):
        if self._initial is not None:
            return
        balls = self._distances()
        initial, layer1 = ([{} for _ in balls], [{} for _ in balls])
        pairs = [(i, j, k) for i, row in enumerate(balls) for j, k in row.items() if i <= j]
        palette = {}
        for i, j, k in pairs:
            if k == 0:
                key = (0, self.atoms[i], self._x[i])
            elif k == 1:
                p = self._incoming[i][j] // 2
                key = (1, _pair(*self.t2(p)), self._directed[p], self._bonds[p][2])
            else:
                key = (2, _pair(self.atoms[i], self.atoms[j]), ())
            initial[i][j] = initial[j][i] = palette.setdefault(key, len(palette) + 1)

        # Finish the whole z0 support before reading it for z1. z1 includes
        # the residual, while the separately retained messages do not.
        palette = {}
        self._joint = {}
        for i, j, k in pairs:
            joint = _merged(k, _rows(i, j, balls, initial))
            key = (k, initial[i][j], joint)
            layer1[i][j] = layer1[j][i] = palette.setdefault(key, len(palette) + 1)
            if k == 1:
                self._joint[i, j] = joint
        self._initial, self._layer1 = initial, layer1

    def channel_stats(self, index):
        i, j, _ = self._bond(index)
        self._prepare()
        groups = self.channels(index)
        multi = [group for group in groups.values() if len(group) >= 2]
        both = sum(all(len({self._initial[v][u] for u in group}) > 1 for v in (i, j))
                   for group in multi)
        return {"channels": len(groups), "multi": len(multi), "both_vary": both}

    def _side(self, i, exclude):
        return self._x[i], tuple(sorted((self._x[u], self._bonds[arc // 2][2])
                                        for u, arc in self._incoming[i].items() if u != exclude))

    def _profile(self, index):
        if index in self._profiles:
            return self._profiles[index]
        i, j, _ = self._bond(index)
        self._prepare()
        rows = _rows(i, j, self._balls, self._initial)
        inner = [row for row in rows if row[0] and row[1]]
        second = _rows(i, j, self._balls, self._layer1)
        profile = _Profile(
            onehop=_pair(self._side(i, j), self._side(j, i)),
            count_exact=sorted((r, s) for r, s, _, _ in rows),
            count=sorted(_CLASS[1, r, s] for r, s, _, _ in rows),
            margins=_margins(rows), margins_inner=_margins(inner),
            joint_exact=sorted((r, s, _pair(a, b)) for r, s, a, b in rows),
            joint=self._joint[i, j], joint_inner=_merged(1, inner),
            initial=self._initial[i][j], layer1=self._layer1[i][j],
            margins2=_margins(second), messages2=_merged(1, second),
        )
        self._profiles[index] = profile
        return profile

    def compare(self, gold, site):
        """Symbolic comparisons only. No assumptions about chemical eligibility."""
        a, b = self._profile(gold), self._profile(site)
        first, second = self.t2(gold), self.t2(site)
        same_ordered = a.margins[0] == b.margins[0]
        same_swapped = a.margins[0] == b.margins[1]
        return {
            "same_t2": first == second, "same_t2_swapped": first == second[::-1],
            "same_bond": self._bonds[gold][2] == self._bonds[site][2],
            "same_onehop": a.onehop == b.onehop,
            "directed_diff": self._directed[gold] != self._directed[site],
            "initial_diff": a.initial != b.initial,
            "common_count_diff": a.count_exact.count((1, 1)) != b.count_exact.count((1, 1)),
            "count_exact_diff": a.count_exact != b.count_exact,
            "count_diff": a.count != b.count,
            "marginal_same_ordered": same_ordered,
            "marginal_same_swapped": same_swapped,
            "marginal_same": same_ordered or same_swapped,
            "joint_exact_diff": a.joint_exact != b.joint_exact,
            "joint_diff": a.joint != b.joint,
            "joint_nonendpoint_diff": a.joint_inner != b.joint_inner,
            "margin_no_endpoints_same": a.margins_inner[0] in b.margins_inner,
            "joint_no_endpoints_diff": a.joint_inner != b.joint_inner,
            "layer1_diff": a.layer1 != b.layer1,
            "layer2_diff": a.layer1 != b.layer1 or a.messages2 != b.messages2,
            "layer2_marginal_same": a.margins2[0] in b.margins2,
            "layer2_message_diff": a.messages2 != b.messages2,
        }


def _mapped(state, maps, index, reverse):
    return {(s, r, k, maps[u]) if reverse else (r, s, k, maps[u])
            for (r, s, k), witnesses in state.channels(index).items() for u in witnesses}


def delta(old_state, old_maps, new_state, new_maps, gold):
    """Compare persistent witnesses after a caller-verified deletion."""
    for state, maps in ((old_state, old_maps), (new_state, new_maps)):
        if (state is None or maps is None or len(maps) != len(state.atoms)
                or any(type(v) is not int or v <= 0 for v in maps)
                or len(set(maps)) != len(maps)):
            return None
    if gold is None or not 0 <= gold < len(new_state._bonds):
        return None
    i, j, _ = new_state._bond(gold)
    target = [new_maps[i], new_maps[j]]
    old_indices = {identity: row for row, identity in enumerate(old_maps)}
    if not all(v in old_indices for v in target):
        return None
    a, b = (old_indices[v] for v in target)
    arc = old_state._incoming[a].get(b)
    if arc is None:
        return None
    prior, reverse = arc // 2, a > b
    before = _mapped(old_state, old_maps, prior, reverse)
    after = _mapped(new_state, new_maps, gold, False)
    return {
        "target": target, "prior_site": prior, "prior_reversed": reverse,
        "removed": [list(t) for t in sorted(before - after)],
        "added": [list(t) for t in sorted(after - before)],
        "before_count": len(before), "after_count": len(after),
    }
