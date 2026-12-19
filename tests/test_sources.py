"""Synthetic archive shapes, never use the real filesystem inputs."""
import unittest
from audit import sources as s
from audit.guard import digest, Stop


class SourceTests(unittest.TestCase):
    def test_complete_allowlist(self):
        a=s.p3_files()
        self.assertEqual(len(a),1433)
        self.assertIn('chunks/train/000624/receipt.json',a)
        self.assertIn('chunks/valid/000078/cases.jsonl.gz',a)
        self.assertNotIn('chunks/valid/000079/cases.jsonl.gz',a)
        self.assertIn('results/valid_matched/coverage.json',a)
        for name in ('test','both','../train'):
            with self.assertRaises(Stop):
                s.fragment_name(name,0)

    def test_slot_order_and_seed(self):
        actions=[["Attaching LG","x"],["Change Atom",[2,0]],["Delete Bond",[None,None]]]
        vocab=s.dictionary(actions+[actions[2]])
        self.assertEqual(vocab,{"atom":[actions[1],actions[0]],"bond":[actions[2]]})
        with self.assertRaises(Stop):
            s.dictionary([["Add Bond",[1,0]]])

    def test_shard_binding(self):
        case=dict(run_id="foo",reaction_id="toy",index=0,payload={"outcome":{},"reference":[],"beam":[]})
        receipt=dict(case=case,sha256=digest(case))
        self.assertEqual(s.case_payload(receipt,"foo","toy",0),case["payload"])
        for change in (dict(run_id="z"), dict(reaction_id="t"), dict(index=1)):
            changed=dict(case,**change)
            with self.assertRaises(Stop):
                s.case_payload(dict(case=changed,sha256=digest(changed)),"foo","toy",0)
        with self.assertRaises(Stop):
            s.case_payload(dict(receipt,sha256="0"*64),"foo","toy",0)

    def test_offline_entry_refused(self):
        with self.assertRaises(Stop):
            s.authenticate()
        with self.assertRaises(Stop):
            s.bind_helpers()

    def test_reference_coverage(self):
        row=dict(split="train",reaction_id="t",source_row=1,n_edits=1,cluster_id="k",
                 oov=False,overlong=False)
        ref=dict(row,edits=["Terminate"],edits_atom=[],reactants="a",product="p")
        s.verify_reference(ref,dict(row,reference_sha256=None))
        for bad in (dict(edits=[]),dict(edits_atom=[0]),dict(n_edits=2),dict(split="other")):
            with self.assertRaises(Stop):
                s.verify_reference(dict(ref,**bad),row)
        vs=dict(ref,split="valid")
        s.verify_reference(vs,dict(row,split="valid",reference_sha256=digest(vs)))
        with self.assertRaises(Stop):
            s.verify_reference(vs,dict(row,split="valid",reference_sha256="x"))
