"""Schema and eligibility tests using hand-constructed rows only."""

import hashlib
import unittest

from audit import numerical as n
from audit.guard import Stop


class NumericalTests(unittest.TestCase):
    def test_published_table_conventions(self):
        self.assertIn("quasi_separation",n._table([0,0,1],[0,1,1])["flags"])
        self.assertIn("complete_separation",n._table([0,1],[0,1])["flags"])
        self.assertFalse(n._binary_indicator("bond_steps/strict_unknown_steps",False))
        self.assertFalse(n._binary_indicator("channels/multi",False))
        self.assertFalse(n._binary_indicator("association/proxy/loss_reduction",True))
        self.assertTrue(n._binary_indicator("strict/0/hit",False))
    def test_server_guard_precedes_scientific_imports(self):
        with self.assertRaises(Stop):
            n.sanity()
        with self.assertRaises(Stop):
            n.check([], [], None, None)

    def test_product_fold_depends_on_utf8_cluster_id(self):
        for key in ("demo-1", "DUMMY", "示例"):
            digest = hashlib.sha256(("P3:product:v1:" + key).encode("utf8")).hexdigest()
            self.assertEqual(n.fold(key), int(digest, 16) % 5)

    def test_three_states_and_different_denominators(self):
        rows = [dict(replayable=True, first_bond_step=1, proxy=x,
                     first_error="bond_site", top1=int(x == "0")) for x in ("1", "?", "0")]
        rows += [dict(rows[0], replayable=False), dict(rows[0], first_bond_step=None)]
        self.assertEqual(n._pool(rows, "proxy"), ([0, 1, 2], [0, 2]))
        self.assertTrue(n._joint(rows[0]))
        self.assertFalse(n._joint(rows[2]))
        self.assertFalse(n._joint(dict(rows[0], first_error="all_correct")))

    def test_contingency_table_and_unestimable_subsets(self):
        table = n._table([0, 0, 0, 1], [0, 1, 1, 0])
        self.assertEqual(table["table"], [[1, 2], [1, 0]])
        self.assertIn("sparse_cells", table["flags"])
        self.assertIn("empty_group", n._table([0, 0], [0, 1])["flags"])
        self.assertIn("constant_outcome", n._table([0, 1], [1, 1])["flags"])

    def test_missing_or_nonfinite_is_never_a_match(self):
        audit = n._Comparison()
        audit.compare("toy", {"x": [1.0, 2.0], "y": None}, {"x": [1.0, 2.0 + 1e-13], "y": None})
        self.assertFalse(audit.changes)
        audit.compare("toy", {"x": None}, {})
        audit.compare("toy", float("nan"), 0.0)
        audit.compare("toy", 1, True)
        audit.compare("toy", [1.0], [1.0, 2.0])
        audit.compare("toy", 3.5, 3.51)
        self.assertEqual(len(audit.changes), 5)

    def test_comparison_uses_distinct_tolerances(self):
        audit = n._Comparison()
        audit.compare("estimate", 1.0, 1.0 + 5e-10)
        audit.compare("similarity", 1.0, 1.0 + 5e-10, atol=1e-12)
        audit.compare("intervals/valid/proxy/1/estimate", 1.0, 1.0 + 5e-10)
        audit.compare("intervals/valid/association/proxy/adjusted_rd/estimate", 1.0, 1.0 + 5e-10)
        audit.compare("intervals/train/strict/1/terms/0/denominator", 1, 1.0 + 1e-13)
        self.assertEqual(len(audit.changes), 3)

    def test_diagnostics_match_by_identity_without_row_order_assumptions(self):
        rows = [dict(reaction_id=key, cluster_id="c", train_similarity=0.25, fold=3)
                for key in ("fake-A", "fake-B")]
        audit = n._Comparison()
        n._diagnostics(audit, rows, [{k: str(v) for k, v in row.items()} for row in rows[::-1]])
        self.assertFalse(audit.changes)
        n._diagnostics(audit, rows, [rows[0], rows[0]])
        self.assertTrue(audit.changes)
        audit = n._Comparison()
        n._diagnostics(audit, rows, [rows[0], dict(rows[1], fold=1, train_similarity=0.2)])
        self.assertEqual(len(audit.changes), 2)
