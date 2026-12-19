"""Artificial P1-shaped records only. No chemistry, model, archive or device I/O."""
import base64
import hashlib
import json
import math
import struct
import unittest
import zlib

from audit import first_error as audit


STOP = "Terminate"
BOND = ["Change Bond", [1, 0]]
OTHER = ["Delete Bond", [None, None]]
ATOM = ["Change Atom", [1, 0]]
LG = ["Attaching LG", "toy"]
VOCAB = {"bond": [BOND, OTHER], "atom": [ATOM, LG]}
IDENTITY = {"reaction_id": "record", "run_id": "run"}


def history(edits, sites):
    encoded = json.dumps(["toy", edits, sites], separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def payload(scores):
    raw = struct.pack("<%df" % len(scores), *scores)
    return base64.b64encode(zlib.compress(raw)).decode()


def example():
    # The two bonds tie by max. The second wins in the correct label column.
    record = dict(reaction_id="record", product="toy", split="valid", cluster_id="c",
                  source_row=8, n_edits=2, overlong=False, oov=False,
                  edits=[BOND, STOP], edits_atom=[[7, 3]])
    common = dict(**IDENTITY, atom_maps=[9, 7, 3], bond_maps=[[9, 7], [7, 3]],
                  width=11, scored=True, reason=None, representable=True)
    first = dict(**common, step=1, state_key="a", history_indices=[None]*3,
                 prefix_hash=history([], []), gold_edit=BOND, edit_atom=[7, 3],
                 gold_flat_idx=2, gold_site=1, gold_label=0, gold_head="bond",
                 joint_argmax=1, logits_f32le_zlib_b64=payload([0, 2, 2, 2]+[0]*7))
    last = dict(**common, step=2, state_key="b", history_indices=[0, 1, 2],
                prefix_hash=history([BOND], [[7, 3]]), gold_edit=STOP, edit_atom=None,
                gold_flat_idx=10, gold_site=None, gold_label=None, gold_head="stop",
                joint_argmax=10, logits_f32le_zlib_b64=payload([0]*10+[1]))
    return record, [first, last]


def candidate(action=STOP, site=None, **kwargs):
    row = dict(action=action, edit_atom=[] if site is None else site, path_id=1,
               flat_idx=10, legal=True, retained=True, final_rank=None,
               attachment_fallback=False, replay_attachment_fallbacks=0)
    row.update(kwargs)
    return row


class ReferenceTests(unittest.TestCase):
    def test_separate_tied_argmax_from_fractional_credit(self):
        record, rows = example()
        a, b = audit._steps(record, VOCAB, rows, "run")
        self.assertEqual([a["joint_argmax"], a["joint_ties"], a["label_ok"]], [1, 3, 1])
        self.assertEqual([a["gold_map"], a["pred_map"]], [[3, 7], [7, 9]])
        self.assertEqual([a["rank_min"], a["rank_max"], a["site_credit"]], [1, 2, .5])
        self.assertEqual([a["fixed_rank_min"], a["fixed_rank_max"], a["fixed_credit"]],
                         [1, 1, 1.])
        self.assertAlmostEqual(a["site_nll"], math.log1p(math.exp(-2)))
        self.assertAlmostEqual(a["joint_nll"], math.log(3 + 8*math.exp(-2)))
        self.assertEqual(a["error"], "bond_site")
        self.assertEqual(b["error"], "correct")
        self.assertIsNone(b["label_ok"])
        self.assertIsNone(b["site_nll"])

    def test_atom_offset_and_missing_stop(self):
        record, rows = example()
        record.update(edits=[LG, STOP], edits_atom=[3])
        rows[0].update(gold_edit=LG, edit_atom=3, gold_flat_idx=9, gold_head="atom",
                       gold_site=2, gold_label=1, joint_argmax=8,
                       logits_f32le_zlib_b64=payload([0]*8+[5, 0, 0]))
        rows[1].update(prefix_hash=history([LG], [3]), joint_argmax=8,
                       logits_f32le_zlib_b64=payload([0]*8+[5, 0, 0]))
        a, b = audit._steps(record, VOCAB, rows, "run")
        self.assertEqual([a["error"], a["pred_family"], a["pred_map"], a["label_ok"]],
                         ["lg_label", "Change Atom", 3, 0])
        self.assertEqual(b["error"], "missing_stop")
        self.assertEqual(b["gold_edit"], '"Terminate"')

    def test_oov_does_not_replace_earlier_error(self):
        record, rows = example()
        oov = ["Change Atom", [4, 1]]
        record.update(oov=True, n_edits=3, edits=[BOND, oov, STOP], edits_atom=[[7, 3], 7])
        rows.insert(1, dict(rows[1], gold_edit=oov, edit_atom=7, gold_flat_idx=None,
                            gold_head="atom", gold_site=1, reason="oov", representable=False))
        rows[2].update(step=3, prefix_hash=history(record["edits"][:-1], record["edits_atom"]))
        steps = audit._steps(record, VOCAB, rows, "run")
        self.assertEqual(steps[1]["error"], "oov")
        self.assertIsNone(steps[1]["joint_nll"])
        self.assertEqual(audit._first(steps, True)["first_error"], "bond_site")
        self.assertEqual([s["first_error"] for s in steps], [True, False, False])

    def test_late_tie_rank_and_large_stable_scores(self):
        self.assertEqual(audit._rank([10., 0., 0., 9.], 2), (3, 4, 0.))
        self.assertAlmostEqual(audit._nll([1e20, 1e20], 0), math.log(2.))

    def test_priority_head_then_site_then_label(self):
        record, rows = example()
        for index, reason in [(10, "early_stop"), (7, "bond_to_atom"), (1, "bond_site"),
                              (3, "bond_label"), (2, "correct")]:
            with self.subTest(reason=reason):
                values = [0.]*11
                values[index] = 1.
                rows[0].update(joint_argmax=index, logits_f32le_zlib_b64=payload(values))
                steps = audit._steps(record, VOCAB, rows, "run")
                self.assertEqual(steps[0]["error"], reason)

    def test_reordered_history_and_unscored_row(self):
        record, rows = example()
        rows[-1].update(atom_maps=[7, 3, 9])
        with self.assertRaises(ValueError):
            audit._steps(record, VOCAB, rows, "run")
        rows[-1].update(atom_maps=[9, 7, 3], scored=False, reason="toy")
        steps = audit._steps(record, VOCAB, rows, "run")
        self.assertEqual(steps[-1]["error"], "unscored")
        self.assertIsNone(steps[-1]["joint_nll"])
        self.assertIsNone(steps[-1]["pred_edit"])

    def test_damaged_trace_rejected(self):
        cases = [dict(joint_argmax=2), dict(width=12), dict(prefix_hash="wrong"),
                 dict(gold_site=0), dict(step=2), dict(history_indices=[0, 1, 2]),
                 dict(logits_f32le_zlib_b64=payload([0]*10)),
                 dict(logits_f32le_zlib_b64=payload([math.nan]*11)),
                 dict(logits_f32le_zlib_b64=payload([0]*11)+"AAAA")]
        for changes in cases:
            with self.subTest(keys=list(changes)):
                record, rows = example()
                rows[0].update(changes)
                with self.assertRaises(ValueError):
                    audit._steps(record, VOCAB, rows, "run")

    def test_no_error_and_unreplayable(self):
        steps = [dict(step=1, error="correct")]
        self.assertEqual(audit._first(steps, True)["first_error"], "all_correct")
        self.assertIsNone(audit._first(steps, False)["first_step"])
        self.assertEqual(audit._first(steps, False)["first_error"], "not_replayable")
        self.assertFalse(steps[0]["first_error"])


class PathTests(unittest.TestCase):
    def test_preserve_invalid_and_duplicate_slots(self):
        paths = [dict(final_smi=s) for s in ["a.a", "final_smi_unmapped", "a", "b.c.b"]]
        score = audit._score_paths(paths, {"c", "b"})
        self.assertEqual([score[k] for k in ("invalid", "duplicates", "first_correct_rank")],
                         [1, 1, 4])
        self.assertEqual([score["top%d" % k] for k in [1, 3, 5, 10]], [0, 0, 1, 1])
        self.assertEqual(audit._score_paths([], {"b"})["failure_reason"], "no_finished_path")
        self.assertEqual(audit._score_paths([paths[1]], {"b"})["failure_reason"], "all_invalid")

    def setUp(self):
        record, rows = example()
        self.steps = audit._steps(record, VOCAB, rows, "run")
        self.target = candidate(BOND, [3, 7], flat_idx=2)

    def test_surviving_twin_and_late_stop_eviction(self):
        twin = dict(self.target, path_id=2, flat_idx=1)
        tree = {0: [self.target, twin], 1: [candidate(retained=False)],
                2: [candidate(pruned_at_step=5)]}
        self.assertEqual(audit._loss(self.steps, tree, True), (5, "stop_evicted"))
        tree[2] = [candidate(final_rank=3)]
        self.assertEqual(audit._loss(self.steps, tree, True), (None, "survived"))

    def test_execution_and_proposal_are_different(self):
        choices = [(dict(self.target, legal=False, retained=False), "execution_failed"),
                   (dict(self.target, retained=False), "global_prune"),
                   (dict(self.target, edit_atom=[9, 7]), "tie_redirect"),
                   (dict(self.target, flat_idx=3, edit_atom=[9, 7]), "not_proposed"),
                   (dict(self.target, attachment_fallback=True), "unknown_fallback_or_alias")]
        for event, reason in choices:
            with self.subTest(reason=reason):
                self.assertEqual(audit._loss(self.steps, {0: [event]}, True), (1, reason))

    def test_raw_probability_ties_are_head_local(self):
        a = dict(self.target, raw_prob=.2)
        b = dict(a, flat_idx=1)
        c = candidate(ATOM, 3, flat_idx=8, raw_prob=.2)
        audit._tied_actions([a, b, c])
        with self.assertRaises(ValueError):
            audit._tied_actions([a, dict(b, edit_atom=[9, 7]), c])
        # Identical four-place rounded values alone never imply a tie.
        audit._tied_actions([a, dict(b, raw_prob=.19999, edit_atom=[9, 7])])

    def test_alias_needs_authorized_index_and_same_location(self):
        self.steps[0].update(gold_edit=json.dumps(LG), gold_map=3, gold_head="atom",
                             gold_label=37, alias=True)
        other = candidate(["Attaching LG", "alt"], 3, flat_idx=99)
        tree = {0: [other], 1: [candidate(final_rank=1)]}
        # Synthetic equivalence function. Never import chemistry in this suite.
        def check(compatible):
            return audit._loss(self.steps, tree, compatible, equivalent=lambda a, b: True)
        self.assertEqual(check(False), (1, "spelling_difference"))
        self.assertEqual(check(True), (None, "survived"))
        tree[1] = [candidate(ATOM, 3)]
        self.assertEqual(check(True), (2, "unknown_index_order"))
        other["edit_atom"] = 7
        self.assertEqual(check(True), (1, "not_proposed"))
        other["edit_atom"] = 3
        self.steps[0].update(gold_label=3, alias=False)
        self.assertEqual(check(True), (1, "not_proposed"))

    def test_parent_corruption_and_carried_stop(self):
        record, _ = example()
        root = dict(**IDENTITY, step=1, parent_id=0, parent_order=1,
                    selected_before_validation=True, history_key=history([], []),
                    pruned_at_step=None, final_set_key=None, failure_reason=None,
                    exception_type=None)
        a = dict(self.target, **root, topk_rank=1, retained_rank=1, finished=False,
                 step_prob=.6, raw_prob=.6, score=.6)
        b = dict(candidate(), **root, path_id=2, topk_rank=2, retained_rank=2, finished=True,
                 step_prob=.4, raw_prob=.4, score=.4, final_rank=1)
        b["final_set_key"] = "x"
        c = dict(b, step=2, path_id=3, parent_id=1, parent_order=2, topk_rank=1,
                 history_key=history([BOND], [[3, 7]]), score=.3, step_prob=.5,
                 raw_prob=.5, final_rank=2, final_set_key="p.q")
        d = dict(c, path_id=4, topk_rank=2, flat_idx=1, action=OTHER, edit_atom=[3, 7],
                 final_rank=None, final_set_key=None, finished=False, retained=False,
                 retained_rank=None, pruned_at_step=2, failure_reason="pruned")
        paths = [dict(steps=1, edits=[STOP], edits_atom=[], edits_prob=[.4], prob=.4,
                      final_smi="x"),
                 dict(steps=2, edits=[BOND, STOP], edits_atom=[[3, 7]], edits_prob=[.6, .5],
                      prob=.3, final_smi="q.p")]
        def check():
            return audit._beam(record, "run", [a, b, c, d], paths, width=2)
        tree, stats = check()
        self.assertEqual((len(tree), stats["expanded"], stats["pruned"]), (2, 2, 1))
        result = dict(**IDENTITY, cluster_id="c", paths=paths, search_stats=stats, replayable=True,
                      replay_failure=None, reference_set_match=True, overlong=False, oov=False,
                      truncated=False, first_correct_rank=2, top1=0, top3=1, top5=1, top10=1,
                      duplicate_rate=0., duplicates=0, failure_reason=None, returned=2, invalid=0)
        first = audit._report(record, result, self.steps, tree, stats, {"p", "q"})
        self.assertEqual((first["first_error"], first["loss_reason"], first["group"]),
                         ("bond_site", "survived", "2-10"))
        self.assertEqual(first["pred_map"], [7, 9])
        with self.assertRaises(ValueError):
            audit._report(record, dict(result, top1=1), self.steps, tree, stats, {"p", "q"})
        for field, wrong in [("parent_id", 2), ("retained_rank", 1), ("flat_idx", 1),
                             ("score", .2), ("history_key", "wrong"), ("final_rank", 1)]:
            with self.subTest(field=field):
                previous, c[field] = c[field], wrong
                with self.assertRaises(ValueError):
                    check()
                c[field] = previous


if __name__ == "__main__":
    unittest.main()
