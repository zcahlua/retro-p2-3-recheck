"""Policy and CLI tests use static strings and toy receipts only."""
import unittest
import sys
from audit import policy


class Policy(unittest.TestCase):
    def test_bundle_excludes_experiment_material(self):
        paths=set(policy.FILES)
        self.assertIn("audit/chemistry.py",paths)
        self.assertIn("audit/first_error.py",paths)
        self.assertIn("run_audit.sh",paths)
        self.assertIn("anchors.json",paths)
        self.assertFalse(any(x.endswith((".gz",".pt",".csv",".pkl",".jsonl",".log")) for x in paths))
        self.assertTrue(all(".." not in x and not x.startswith("/") for x in paths))

    def test_audit_has_no_training_endpoint(self):
        rules=policy.rules()
        self.assertEqual(rules["gate_split"],"valid")
        self.assertEqual(rules["gate_priority"],["strict","proxy"])
        self.assertEqual(rules["targets"],{"train":39985,"valid":4998})
        self.assertFalse(any(rules[k] for k in ("train_prediction","train_model","next_stage","test_access")))
        self.assertFalse(any(m in sys.modules for m in ("torch","numpy","rdkit","p3","p2_analyze","models","retroexp")))
