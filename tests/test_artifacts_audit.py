import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from audit import artifacts as a
from audit.guard import Stop


class ArtifactsTests(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name).resolve()

    def test_gzip_bound_to_inputs(self):
        out=self.root/"pack"
        a.store(out,{"id":"A"},[{"row":1},{"row":2}])
        self.assertEqual(list(a.load(out,{"id":"A"})),[{"row":1},{"row":2}])
        with self.assertRaises(Stop):
            list(a.load(out,{"id":"B"}))
        with self.assertRaises(Stop):
            a.store(out,{},[{"row":3}])
        with (out/"audit.jsonl.gz").open("ab") as f:
            f.write(b"mismatch")
        with self.assertRaises(Stop):
            list(a.load(out,{"id":"A"}))

    def test_failure_is_not_committed(self):
        def broken():
            yield {"partial":1}
            raise TimeoutError
        out=self.root/"chunk"
        with self.assertRaises(TimeoutError):
            a.store(out,{},broken())
        self.assertFalse(out.exists())
        a.store(out,{},[{"ok":True}])
        self.assertEqual(len(list(a.load(out,{}))),1)

    def test_authorized_lifecycle(self):
        path=self.root/"job"
        self.assertEqual(a.state(path),"fresh")
        with self.assertRaises(Stop):
            a.begin(path,{"a":1},"resume")
        a.begin(path,{"a":1},"pilot")
        with self.assertRaises(Stop):
            a.begin(path,{"a":1},"run")
        a.write(path/"pilot.json",{"ok":True})
        self.assertEqual(a.state(path),"pilot")
        a.begin(path,{"a":1},"run")
        self.assertEqual(a.state(path),"interrupted")
        with self.assertRaises(Stop):
            a.begin(path,{"a":2},"resume")
        a.begin(path,{"a":1},"resume")
        with a.publish(path/"results") as tmp:
            a.write(tmp/"summary.json",{"status":"REVIEW"})
            a.seal(tmp,path,["identity.json"],["summary.json"])
        self.assertEqual(a.state(path),"complete")
        a.begin(path,{"a":1},"verify")
        for invalid in ("pilot","run","resume"):
            with self.assertRaises(Stop):
                a.begin(path,{"a":1},invalid)
        a.verify(path,["identity.json"],["summary.json"])
        with self.assertRaises(Stop):
            a.verify(path,["identity.json"],["other.json"])
        (path/"results/summary.json").write_text("changed")
        with self.assertRaises(Stop):
            a.verify(path,["identity.json"],["summary.json"])

    def test_reject_linked_paths_and_unbound_evidence(self):
        link=self.root/"linked"
        link.symlink_to(self.root,target_is_directory=True)
        with self.assertRaises(Stop):
            a.store(link/"example",{},[1])
        out=self.root/"incomplete"
        out.mkdir()
        with self.assertRaises(Stop):
            a.state(out)
