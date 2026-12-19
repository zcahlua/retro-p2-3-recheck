"""Only invented allocation facts, never import a compute backend."""
import sys
import unittest
from types import SimpleNamespace
from audit import guard as g


def valid():
    return dict(system="linux",host="lhu-supgpu02",prefix="/home/chenrq/miniforge3/envs/gnn270",
                root=g.WORK,cwd=g.WORK,checked="yes",authorized="P2_P3_AUDIT_READONLY",
                mode="pilot",until=101,now=100,isolated=True,no_write=True,threads=1)


class TestGuard(unittest.TestCase):
    def test_auth(self):
        g.validate(valid())
        for field, bad in (("system","darwin"),("host","foo"),("authorized","yes"),
                            ("checked",""),("prefix","x"),("cwd","."),("root","other"),
                            ("threads",2),("now",102),("until",0),("mode","test"),
                            ("mode","p4"),("isolated",False),("no_write",False)):
            with self.subTest(field=field),self.assertRaises(g.Stop):
                g.validate(dict(valid(),**{field:bad}))

    def test_hardware_untouched_before_authorization(self):
        with self.assertRaises(g.Stop):
            g.require_server()
        with self.assertRaises(g.Stop):
            g.require_device()
        self.assertFalse({"rdkit","torch","models","numpy","retroexp","p3","p2_analyze"} & sys.modules.keys())

    def test_cuda_absence_and_extra_occupancy(self):
        for n in [0,2]:
            cuda=SimpleNamespace(is_available=lambda:n>0,device_count=lambda:n)
            with self.assertRaises(g.Stop):
                g.probe(SimpleNamespace(cuda=cuda))
        self.assertEqual(g.claim(set(),{(5,'allocated'),(9,'other')},5),'allocated')
        self.assertEqual(g.claim({(9,'other')},{(5,'free'),(9,'other')},5),'free')
        for before,after in (({(6,'x')},{(5,'x')}),(set(),{(5,'x'),(6,'x')}),
                             (set(),set()), (set(),{(5,'x'),(5,'z')})):
            with self.assertRaises(g.Stop):
                g.claim(before,after,5)

    def test_paths_are_closed(self):
        self.assertEqual(str(g.name("train/out.json")), "train/out.json")
        for path in ("","../xx","/xx","a/../x","a//x","raw_test.csv","test/z","trace/test.jsonl"):
            with self.assertRaises(g.Stop):
                g.name(path)

    def test_sha_lines_reject_ambiguous_inventory(self):
        line="f"*64+"  a"
        self.assertEqual(g.manifest(line,{"a"}),{"a":"f"*64})
        for bad in ("",line+"x",line+"\n"+line, "0  a"):
            with self.assertRaises(g.Stop):
                g.manifest(bad,{"a"})
