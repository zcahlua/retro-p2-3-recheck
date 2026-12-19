"""Tiny combinatorial fixtures. The native chemistry checks live behind sanity()."""
import hashlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class ChemistryTests(unittest.TestCase):
    def setUp(self):
        from audit import chemistry
        self.c = chemistry

    def test_guard_precedes_imports_and_input_handling(self):
        def denied():
            raise PermissionError("no test server")

        with patch.dict(sys.modules, {"audit.guard": SimpleNamespace(require_server=denied)}):
            with self.assertRaises(PermissionError):
                list(self.c.replay({}))
            with self.assertRaises(PermissionError):
                self.c.compare(None, 0, {}, ())
            with self.assertRaises(PermissionError):
                self.c.sanity()

    def test_suspended_replay_cannot_outlive_authorization(self):
        active = True

        def lease():
            if not active:
                raise PermissionError("expired")

        toy = SimpleNamespace(frames=lambda record: iter(("first", "second")))
        with patch.dict(sys.modules, {"audit.guard": SimpleNamespace(require_server=lease)}), \
                patch.object(self.c, "_backend", return_value=toy):
            cursor = self.c.replay({})
            self.assertEqual(next(cursor), "first")
            active = False
            with self.assertRaises(PermissionError):
                next(cursor)

    def test_p1_digest_keeps_index_order_and_prior_actions_only(self):
        prior = hashlib.sha256(b'["p",[["Change Atom",[0,0]]],[9]]').hexdigest()
        state = f'["m",[9,3,5],[[3,5],[9,3]],"{prior}"]'
        r = dict(product="p", edits=[["Change Atom", [0, 0]], ["Delete Bond", [None, None]],
                                     "Terminate"], edits_atom=[9, [3, 9]])
        digest = self.c._state_key(r, 2, "m", [9, 3, 5], [(3, 5), (9, 3)])
        self.assertEqual(digest, hashlib.sha256(state.encode()).hexdigest())

    def test_history_marks_events_and_birth_but_not_map_numbers(self):
        colors = self.c._history_colors([9, 2, 3, 4, 7], [0, 0, 0, 0, 2], [5, 5, 5, 5, 0],
                                        [[9, 2], 3], 3)
        self.assertEqual(colors[0], colors[1])
        self.assertEqual(len(set(colors)), 4)

    def test_duplicate_lost_or_reordered_maps_are_unknown(self):
        for ids in ([2, 9], [9], [9, 2, 2], [9, 2, 0], [9, 2, True]):
            with self.subTest(ids=ids), self.assertRaises(self.c.Unknown):
                self.c._check_prefix([9, 2], ids)
        self.c._check_prefix([9, 2], [9, 2, 5])

    def test_birth_positions_are_exact_and_old_history_required(self):
        for history in (None, [4, 5], [1, 1, 1], [0, 5, 0], [1, True, 0], [-1, 1, 0]):
            with self.subTest(history=history), self.assertRaises(self.c.Unknown):
                self.c._history_colors([7, 8, 9], [0, 0, 1], history, [7], 2)
        with self.assertRaises(self.c.Unknown):
            self.c._history_colors([7, 8], [0, 0], [1, 0], [], 1)
        with self.assertRaises(self.c.Unknown):
            self.c._history_colors([7, 8], [0, 0], [1, 1], [9], 2)

    def test_image_reverses_endpoints_and_covers_isolated_atoms(self):
        g = self.c._Graph("aaaaX", [(0, 1, 4), (2, 3, 4), (1, 2, 3)])
        self.assertEqual(g.image((0, 1), (2, 3)), (3, 2, 1, 0, 4))
        self.assertIsNone(g.image((0, 1), (1, 2)))

    def test_vertex_and_bond_attributes_break_symmetry(self):
        for colors, last in (("aaab", 1), ("aaaa", 2)):
            g = self.c._Graph(colors, [(0, 1, 1), (1, 2, 3), (2, 3, last)])
            self.assertIsNone(g.image((0, 1), (2, 3)))

    def test_equal_local_colors_do_not_decide_global_mapping(self):
        # Disjoint 3- and 4-cycles. Every vertex has two identical neighbors.
        g = self.c._Graph("a" * 7, [(0, 1, 1), (1, 2, 1), (2, 0, 1),
                                    (3, 4, 1), (4, 5, 1), (5, 6, 1), (6, 3, 1)])
        self.assertIsNone(g.image((0, 1), (3, 4)))
        self.assertIsNotNone(g.image((3, 4), (5, 6)))

    def test_tetra_odd_neighbor_permutation_rejected_even_accepted(self):
        edges = [(0, i, 1) for i in range(1, 5)]
        tetra = {0: (1, 2, 3, 4)}
        odd = self.c._Graph("Xaabc", edges, tetra=tetra)
        self.assertIsNone(odd.image((0, 1), (0, 2)))
        even = self.c._Graph("Xaabb", edges, tetra=tetra)
        self.assertEqual(even.image((0, 1), (0, 2)), (0, 2, 1, 4, 3))

    def test_anchor_reversal_requires_both_anchors_to_match(self):
        g = self.c._Graph("XXaaaa", [(0, 1, 2), (0, 2, 1), (0, 3, 1), (1, 4, 1), (1, 5, 1)],
                          anchors={(0, 1): (2, 4)})
        self.assertIsNotNone(g.image((0, 2), (1, 4)))
        self.assertIsNone(g.image((0, 2), (1, 5)))

    def test_search_limits_are_unresolved(self):
        edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1)]
        with self.assertRaisesRegex(self.c.Unknown, "limit"):
            self.c._Graph("aaaa", edges).image((0, 1), (2, 3), limit=1)
        with self.assertRaisesRegex(self.c.Unknown, "limit"):
            self.c._Graph("a" * 257, edges).image((0, 1), (2, 3))

    def test_only_complete_same_labels_are_exchangeable(self):
        script = [("Change Bond", (1, 0)), ("Change Bond", (1, 1)), ("Change Atom", (1, 0)),
                  ("Change Bond", (1, 0)), ("Change Bond", (1, 0)), "Terminate"]
        self.assertEqual(self.c._later(script, 0), [3, 4])
        self.assertEqual(self.c._later(script, 3), [4])

    def test_nonadjacent_swap_and_move_keep_intervening_order(self):
        self.assertEqual(list(self.c._orders(2, 5)),
                         [("swap", (5, 3, 4, 2)), ("move", (5, 2, 3, 4))])
        self.assertEqual(list(self.c._orders(2, 3)), [("swap", (3, 2))])

    def test_duplicate_components_must_not_collapse_at_one_step(self):
        # Different multiplicities require the order check even when the sets agree.
        self.assertIsNone(self.c._single_step(None, ("a", "a", "b"), ("a", "b", "b")))
        self.assertEqual(self.c._single_step(None, ("x", "x"), ("x", "x")), "same_outcome")
        self.assertEqual(self.c._single_step((1, 0), ("x",), ("x",)), "automorphism")

    def test_symmetry_and_outcome_conflict_is_unknown(self):
        with self.assertRaisesRegex(self.c.Unknown, "conflict"):
            self.c._single_step((1, 0), ("x",), ("y",))

    def test_invalid_stop_or_site_count_blocks_record(self):
        for edits, sites in [([], []), (["Terminate"], [1]), (["Terminate", "Terminate"], [1]),
                             ([["Change Atom", [0, 0]], "Terminate"], [])]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                self.c._script(dict(product="p", reactants="r", edits=edits, edits_atom=sites))

    def test_native_error_filter_does_not_swallow_technical_failures(self):
        def raise_error(exc):
            raise exc

        for exc in (MemoryError(), OSError(), ImportError(), RuntimeError("out of memory"),
                    RuntimeError("Invariant Violation\nstd::bad_alloc"),
                    PermissionError(), TimeoutError(), TypeError("unexpected arg"),
                    RuntimeError("generic failure"), KeyError("wrong_key")):
            with self.subTest(exc=exc), self.assertRaises(type(exc)):
                self.c._native("parse_smiles", raise_error, exc)
        with self.assertRaises(self.c.Unknown) as caught:
            self.c._native("transition_bond", raise_error, RuntimeError("Pre-condition Violation\n"))
        self.assertEqual(caught.exception.reason, "transition_bond")
