"""Small artificial records exercising independent P2 summary aggregation."""
import json
import unittest

from audit import p2summary


def inputs():
    base = dict(oov=False, alias=False, invalid=0, duplicates=0, truncated=False,
                replayable=True, failure_reason=None, has_bond=True, reference_set_match=True,
                loss_reason="survived", loss_step=None, exact_reason="survived", exact_step=None,
                first_step=1, first_error="bond_site", gold_family="Change Bond",
                pred_family="Delete Bond", group="2-10", top1=0, top3=1, top5=1, top10=1)
    first = [dict(base, reaction_id="x", invalid=3),
             dict(base, reaction_id="y", reference_set_match=False, alias=True, oov=True,
                  exact_reason="spelling_difference", exact_step=2, loss_step=3,
                  loss_reason="oov", top3=0, top5=0, top10=0, group="miss"),
             dict(base, reaction_id="z", first_error="all_correct", first_step=None,
                  has_bond=False, gold_family=None, pred_family=None, top1=1, group="top1")]
    template = dict(step=1, gold_head="bond", gold_family="Change Bond", label_ok=1,
                    joint_nll=1., site_nll=.75, site_credit=.5, fixed_credit=1.,
                    scored=True, reason=None)
    atom = dict(template, gold_head="atom", gold_family="Attaching LG", site_nll=None,
                fixed_credit=None, site_credit=None, label_ok=0)
    steps = [dict(template, reaction_id="x"), dict(template, reaction_id="y", joint_nll=2.),
             dict(atom, reaction_id="y", step=2, joint_nll=3.),
             dict(atom, reaction_id="y", step=3, gold_family="Change Atom", label_ok=None,
                  reason="oov", joint_nll=None),
             dict(atom, reaction_id="z", gold_head="stop", gold_family="STOP",
                  label_ok=None, joint_nll=2.)]
    return first, steps


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.rows, self.steps = inputs()

    def test_denominators_and_conditional_metrics(self):
        coverage, metrics = p2summary._tables(self.rows, list(reversed(self.steps)), 17, (5, 2))
        counts = {(r["scope"], r["item"]): (r["count"], r["denominator"]) for r in coverage}
        values = {(r["scope"], r["head"], r["metric"]):
                  (r["steps"], r["denominator"], r["mean"]) for r in metrics}
        self.assertEqual(len(counts), len(coverage))
        self.assertEqual(len(values), len(metrics))
        self.assertEqual(len(values), 2*5*6*5)
        self.assertEqual(counts["source", "add_bond"], (2, 5))
        self.assertEqual(counts["trace", "beam_rows"], (17, 17))
        self.assertEqual(counts["trace", "reference_rows"], (5, 5))
        self.assertEqual(counts["全部", "bond_site_among_misses"], (2, 2))
        self.assertEqual(counts["全部", "invalid"], (1, 3))
        self.assertEqual(counts["全部", "changed_prefix_diagnosis"], (1, 3))
        self.assertEqual(counts["全部", "first_step=None"], (1, 3))
        self.assertEqual(counts["全部", "reference_set_match=False"], (1, 3))
        self.assertEqual(counts["排除参考集合不一致", "bond_site_and_miss"], (1, 2))
        self.assertEqual(counts["全部/all", "reason=oov"], (1, 5))
        self.assertEqual(counts["全部/alias", "scored"], (3, 3))
        self.assertEqual(counts["排除参考集合不一致/alias", "scored"], (0, 0))
        self.assertEqual(values["全部/all", "all", "joint_nll"], (5, 4, 2.))
        self.assertEqual(values["全部/bond", "all", "site_credit"], (4, 2, .5))
        self.assertEqual(values["全部/miss", "Attaching LG", "label_ok"], (1, 1, 0.))
        self.assertEqual(values["全部/all", "Change Atom", "label_ok"], (1, 0, None))
        self.assertEqual(values["排除参考集合不一致/alias", "stop", "label_ok"], (0, 0, None))

    def test_incomplete_or_duplicate_frames_stop(self):
        for rows, steps in [(self.rows*2, self.steps), (self.rows, self.steps+[self.steps[0]]),
                            (self.rows, self.steps[1:]), (self.rows[:-1], self.steps),
                            (self.rows, [self.steps[0], *self.steps[2:]])]:
            with self.assertRaises(ValueError):
                p2summary._tables(rows, steps, 12, (4, 1))
        with self.assertRaises(ValueError):
            p2summary._tables(self.rows, self.steps, 12, (4, 2))

    def test_cross_counts_reactions_not_steps(self):
        tables = p2summary._cross(self.rows)
        self.assertEqual(json.loads(json.dumps(tables)), tables)
        self.assertEqual(tables["全部"]["first_error"]["bond_site"], {"top1": 0, "2-10": 1, "miss": 1})
        self.assertEqual(tables["全部"]["family_pair"]["all_correct"]["top1"], 1)
        self.assertEqual(tables["全部"]["family_pair"]["Change Bond → Delete Bond"]["miss"], 1)
        self.assertEqual(tables["全部"]["loss_change"]["spelling_difference → oov"]["miss"], 1)
        self.assertEqual(tables["排除参考集合不一致"]["first_error"]["bond_site"]["miss"], 0)


if __name__ == "__main__":
    unittest.main()
