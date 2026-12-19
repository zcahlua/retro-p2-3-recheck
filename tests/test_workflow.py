import io
from pathlib import Path
import tempfile
import unittest
from audit import workflow as w
from audit.guard import Stop
from test_structure import prism,ref


class WorkTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name).resolve()

    def test_shard_identity_propagated(self):
        p={"outcome":{"reaction_id":"a"},"reference":[{"reaction_id":"a","step":1}],
           "beam":[{"step":1}]}
        refs,out,beam=w.traces(p,"a","job")
        self.assertEqual((refs[0]["run_id"],out["run_id"],beam[0]["reaction_id"]),("job","job","a"))
        self.assertNotIn("run_id",p["outcome"])
        with self.assertRaises(Stop):
            w.traces(p,"x","job")
        with self.assertRaises(Stop):
            w.traces(dict(p,beam=[dict(p["beam"][0],run_id="wrong")]),"a","job")

    def test_trace_byte_cover(self):
        rows=[{"a":1},{"a":2}]
        fingerprint=w.trace_signature(rows)
        f=io.BytesIO(b'{"a":1}\n{"a":2}\n')
        w.match_stream(f,fingerprint)
        self.assertFalse(f.read())
        with self.assertRaises(Stop):
            w.match_stream(io.BytesIO(b'{"a":1}\n'),fingerprint)

    def test_restart_reuses_only_exact_records(self):
        batch=[dict(reference=ref(),product_key="product")]
        hits=[]
        def make(*args):
            hits.append(1)
            return prism()
        route=self.root/"batch"
        a=w.produce(route,"toy","train",0,batch,{},make)
        b=w.produce(route,"toy","train",0,batch,{},make)
        self.assertEqual((a,b,len(hits)),(False,True,1))
        with self.assertRaises(Stop):
            w.produce(route,"changed","train",0,batch,{},make)
        with self.assertRaises(Stop):
            w.produce(route,"toy","valid",0,batch,{},make)

    def test_batches_and_inventory(self):
        rows=list(range(129))
        self.assertEqual([len(b) for b in w.batches(rows)],[64,64,1])
        self.assertEqual(len(w.inventory()),len(set(w.inventory())))
        self.assertIn("segments/train/000624/index.json",w.inventory())
        self.assertIn("segments/valid/000078/audit.jsonl.gz",w.inventory())
        self.assertNotIn("segments/valid/000079/index.json",w.inventory())
        self.assertNotIn("results/gate_comparison.json",w.inventory())

    def test_real_paths_are_inert(self):
        for mode in ("check","pilot","run","resume","verify","invalid"):
            with self.assertRaises(Stop):
                w.execute(mode)
        with self.assertRaises(Stop):
            w.make_item({"reference":ref()}, {}, 0)

    def test_match_requires_all_sections_and_no_differences(self):
        self.assertEqual(w.verdict(0,0,0),"MATCH")
        self.assertEqual(w.verdict(1,0,0),"REVIEW")
        self.assertEqual(w.verdict(0,0,2),"REVIEW")
        self.assertEqual(w.verdict(0,1,0),"EVIDENCE_DIFF")
