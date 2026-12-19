"""Handmade graphs only. No files, external packages, or model calls."""

import unittest

from audit.symbols import State, delta


def graph(n, pairs, features=None, history=None):
    edges = [(i, j, (1,)) for i, j in pairs]
    return State(features or [(1,)] * n, edges, history if history is not None else [0] * n)


def cycle(first, n):
    return [(i, i + 1) for i in range(first, first + n - 1)] + [(first, first + n - 1)]


class DirectedReadoutTests(unittest.TestCase):
    def test_native_order_and_opposite_endpoints(self):
        state = graph(4, [(2, 3), (0, 1), (1, 2)])
        self.assertEqual(state.t2(0), (state.atoms[2], state.atoms[3]))
        self.assertEqual(state.t2(0), state.t2(1)[::-1])
        self.assertEqual(state.compare(0, 1), {
            "same_t2": False, "same_t2_swapped": True,
            "same_bond": True, "same_onehop": True,
            "directed_diff": False, "initial_diff": False,
            "common_count_diff": False, "count_exact_diff": True, "count_diff": False,
            "marginal_same_ordered": False, "marginal_same_swapped": True,
            "marginal_same": True, "joint_exact_diff": True, "joint_diff": False,
            "joint_nonendpoint_diff": False, "margin_no_endpoints_same": True,
            "joint_no_endpoints_diff": False, "layer1_diff": False, "layer2_diff": False,
            "layer2_marginal_same": True, "layer2_message_diff": False,
        })

    def test_ninth_round_before_atom_readout(self):
        # The feature change is 10 hops from vertex 1, 11 from vertex 0.
        pairs = [(base + i, base + i + 1) for base in (0, 12) for i in range(11)]
        state = graph(24, pairs, [(0,)] * 23 + [(1,)])
        self.assertEqual(state.atoms[0], state.atoms[12])
        self.assertNotEqual(state.atoms[1], state.atoms[13])
        self.assertFalse(state.compare(0, 11)["directed_diff"])
        self.assertTrue(state.compare(1, 12)["directed_diff"])

    def test_local_equality_and_topology_have_distinct_histories(self):
        pairs = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)]
        state = graph(8, pairs, [(1,)] * 7 + [(2,)])
        result = state.compare(0, 3)
        self.assertTrue(result["same_onehop"] and result["same_bond"])
        self.assertFalse(result["same_t2"])
        self.assertTrue(result["joint_no_endpoints_diff"])
        self.assertFalse(result["margin_no_endpoints_same"])
        edges = [(i, j, (p,)) for p, (i, j) in enumerate(pairs)]
        topology = State.topology(8, edges, [0] * 8)
        self.assertEqual(topology.t2(0), topology.t2(3))
        next_attributed = graph(8, pairs, history=state.atoms)
        self.assertNotEqual(next_attributed.t2(0), next_attributed.t2(3))
        next_topology = State.topology(8, edges, topology.atoms)
        self.assertEqual(next_topology.t2(0), next_topology.t2(3))

    def test_new_rows_and_endpoint_only_differences(self):
        old = graph(2, [(0, 1)])
        self.assertTrue(all(c > 0 for c in old.atoms))
        state = graph(4, [(0, 1), (2, 3)], history=old.atoms + [0, 0])
        result = state.compare(0, 1)
        self.assertFalse(result["same_t2"] or result["directed_diff"])
        self.assertTrue(result["initial_diff"] and result["joint_diff"])
        self.assertFalse(result["marginal_same"] or result["joint_nonendpoint_diff"])
        self.assertTrue(result["margin_no_endpoints_same"])
        self.assertEqual(result["joint_no_endpoints_diff"], result["joint_nonendpoint_diff"])

    def test_onehop_omits_target_but_keeps_side_edge_features_and_repetitions(self):
        state = State([(1,)] * 6, [(0, 1, (0,)), (1, 2, (1,)),
                                   (3, 4, (1,)), (4, 5, (1,))], [0] * 6)
        self.assertTrue(state.compare(0, 2)["same_onehop"])
        self.assertFalse(state.compare(0, 2)["same_bond"])
        self.assertFalse(state.compare(1, 3)["same_onehop"])
        leaves = graph(7, [(0, 1), (0, 2), (3, 4), (3, 5), (3, 6)])
        self.assertFalse(leaves.compare(0, 2)["same_onehop"])
        self.assertNotEqual(leaves.atoms[0], leaves.atoms[3])

    def test_empty_graph_isolates_and_invalid_inputs(self):
        self.assertEqual(graph(0, []).atoms, [])
        isolated = graph(3, [], history=[0, 8, 8])
        self.assertEqual(isolated.atoms[1], isolated.atoms[2])
        self.assertNotEqual(isolated.atoms[0], isolated.atoms[1])
        state = graph(2, [(0, 1)])
        for index in (-1, 1):
            with self.assertRaises(IndexError):
                state.channels(index)
            with self.assertRaises(IndexError):
                state.compare(index, 0)
        for pairs in ([(1, 0)], [(1, 1)], [(0, 2)], [(0, 1)] * 2):
            with self.assertRaises(ValueError):
                graph(2, pairs)
        for history in ([], [0, -1]):
            with self.assertRaises(ValueError):
                graph(2, [(0, 1)], history=history)


class PairTests(unittest.TestCase):
    def test_relabeling_changes_readout_direction_without_changing_merged_signatures(self):
        # The second component uses a different row permutation and bond order.
        first = [(0, 1, (2,)), (0, 2, (3,)), (1, 3, (4,))]
        perm = [7, 4, 6, 5]
        other = [(*sorted((perm[i], perm[j])), attr) for i, j, attr in reversed(first)]
        history = [8, 5, 3, 6, 5, 6, 3, 8]
        state = State([(1,)] * 8, first + other, history)
        result = state.compare(0, 5)
        self.assertFalse(result["same_t2"] or result["marginal_same_ordered"])
        self.assertTrue(result["same_t2_swapped"] and result["marginal_same_swapped"])
        self.assertTrue(result["layer2_marginal_same"])
        for key in ("joint_diff", "joint_no_endpoints_diff", "initial_diff",
                    "layer1_diff", "layer2_diff", "layer2_message_diff"):
            self.assertFalse(result[key], key)

    def test_one_varying_side_is_insufficient(self):
        edges = [(0, 1, (1,)), (1, 4, (1,)), (1, 2, (1,)), (1, 3, (1,)),
                 (0, 2, (2,)), (0, 3, (1,)), (2, 4, (1,)), (3, 4, (2,))]
        state = State([(1,)] * 5, edges, [0] * 5)
        self.assertEqual(state.channels(0)[1, 1, 1], (2, 3))
        self.assertEqual(state.channel_stats(0), {"channels": 4, "multi": 1, "both_vary": 0})

    def test_prism_tied_atoms_but_counts_differ(self):
        prism = graph(6, cycle(0, 3) + cycle(3, 3) + [(0, 3), (1, 4), (2, 5)])
        self.assertEqual(len(set(prism.atoms)), 1)
        self.assertEqual(prism.channels(6), {
            (0, 1, 1): (0,), (1, 0, 1): (3,), (1, 2, 1): (1, 2), (2, 1, 1): (4, 5)
        })
        self.assertEqual(prism.channel_stats(6), {"channels": 4, "multi": 2, "both_vary": 0})
        result = prism.compare(0, 6)
        for key in ("same_t2", "common_count_diff", "count_diff", "joint_diff",
                    "joint_nonendpoint_diff", "layer1_diff", "layer2_diff"):
            self.assertTrue(result[key], key)
        self.assertFalse(result["initial_diff"] or result["marginal_same"])

    def test_octahedra_same_side_bags_different_coupling(self):
        red = [
            {(0, 2), (2, 4), (0, 4), (1, 3), (3, 5), (1, 5)},
            {(0, 2), (2, 4), (1, 4), (1, 3), (3, 5), (0, 5)},
        ]
        pairs = [(i, j) for i in range(6) for j in range(i + 1, 6) if i // 2 != j // 2]
        edges = [(base + i, base + j, (int((i, j) in colors),))
                 for base, colors in zip((0, 6), red) for i, j in pairs]
        state = State([(1,)] * 12, edges, [0] * 12)
        result = state.compare(0, len(pairs))
        self.assertEqual(state.channel_stats(0), {"channels": 5, "multi": 1, "both_vary": 1})
        self.assertFalse(result["initial_diff"] or result["count_exact_diff"])
        for key in ("same_t2", "marginal_same_ordered", "margin_no_endpoints_same",
                    "joint_exact_diff", "joint_diff", "joint_no_endpoints_diff"):
            self.assertTrue(result[key], key)

    def test_six_and_seven_cycle_first_split_at_second_layer(self):
        state = graph(13, cycle(0, 6) + cycle(6, 7))
        result = state.compare(0, 6)
        self.assertTrue(result["same_t2"] and result["marginal_same"])
        self.assertFalse(result["joint_diff"] or result["layer1_diff"])
        self.assertTrue(result["layer2_message_diff"] and result["layer2_diff"])
        self.assertFalse(result["layer2_marginal_same"])


class PersistentWitnessTests(unittest.TestCase):
    def test_deletion_moves_witness_out_of_radius(self):
        before = graph(4, [(0, 1), (1, 2), (2, 3), (1, 3)])
        after = graph(4, [(0, 1), (1, 2), (2, 3)])
        ids = [2, 7, 6, 9]
        result = delta(before, ids, after, ids, 0)
        self.assertEqual(result["removed"], [[2, 1, 1, 9]])
        self.assertEqual(result["added"], [])
        self.assertEqual((result["before_count"], result["after_count"]), (4, 3))

    def test_reverse_alignment_and_distance_change_without_count_change(self):
        before = graph(3, [(0, 2), (0, 1), (1, 2)])
        after = graph(3, [(0, 1), (0, 2)])
        self.assertEqual(delta(before, [10, 20, 30], after, [20, 30, 10], 1), {
            "target": [20, 10], "prior_site": 1, "prior_reversed": True,
            "removed": [[1, 1, 1, 30]], "added": [[1, 2, 1, 30]],
            "before_count": 3, "after_count": 3,
        })

    def test_mapping_identity_takes_priority_over_row_or_count(self):
        state = graph(4, [(0, 1), (0, 2), (1, 3)])
        result = delta(state, [7, 8, 9, 10], state, [7, 8, 10, 9], 0)
        self.assertEqual(result["removed"], [[1, 2, 1, 9], [2, 1, 1, 10]])
        self.assertEqual(result["added"], [[1, 2, 1, 10], [2, 1, 1, 9]])

    def test_unaffected_deletion_and_unresolved_targets(self):
        before = graph(5, [(0, 1), (1, 2), (3, 4)])
        after = graph(5, [(0, 1), (1, 2)])
        ids = [1, 2, 3, 4, 5]
        result = delta(before, ids, after, ids, 0)
        self.assertFalse(result["removed"] or result["added"] or result["prior_reversed"])
        self.assertIsNone(delta(after, ids, before, ids, 2))
        for bad in ([1, 2], [1, 1, 3, 4, 5], [1, 2, 3, 4, 0]):
            self.assertIsNone(delta(before, bad, after, ids, 0))
            self.assertIsNone(delta(before, ids, after, bad, 0))
