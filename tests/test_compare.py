import copy
import io
import json
import unittest
from audit import compare as c
from audit.guard import Stop
from test_structure import prism


class CompareTests(unittest.TestCase):
    def test_csv_types(self):
        self.assertTrue(c.cell((1,2),"(1, 2)",True))
        self.assertTrue(c.cell([1,2],"(1, 2)",True))
        self.assertFalse(c.cell([1,2],"(2, 1)",True))
        self.assertTrue(c.cell([1,2],"[1,2]"))
        self.assertTrue(c.cell(None,""))
        self.assertFalse(c.cell(0,""))
        self.assertFalse(c.cell(False,"0"))
        self.assertFalse(c.cell(12.,"NaN"))
        self.assertTrue(c.cell(1.2,"1.20000000009"))
        self.assertFalse(c.cell(1.2,"1.25"))

    def test_typed_event_index_is_bijective(self):
        with self.assertRaises(Stop):
            c.index([{"i":1},{"i":1}],("i",))
        with self.assertRaises(Stop):
            c.index([{"i":""}],("i",))
        self.assertEqual(list(c.index([{"i":1,"j":"x"}],("i","j"))),[("1","x")])

    def test_mismatch_location_is_preserved(self):
        f=io.StringIO()
        dif=c.Differences(f)
        dif.csv("P2",{"site":23,"gold_map":[7,9]}, {"site":"22","gold_map":"(7, 9)"},("toy",4),True)
        entry=json.loads(f.getvalue())
        self.assertEqual(entry["key"],["toy",4])
        self.assertEqual(entry["field"],"site")
        self.assertEqual(dif.core,1)
        self.assertEqual(dif.details,0)

    def test_structure_uses_partitions_and_checks_every_site(self):
        item=prism()
        old=copy.deepcopy(item)
        for s in old['steps']:
            s['atom_colors']=[v+23 for v in s['atom_colors']]
            s['history']=[0 if v==0 else v+77 for v in s['history']]
        for a in old['steps'][0]['candidates']:
            a['reason']="distinct_under_p3_checks"
        dif=c.Differences(io.StringIO())
        c.old_item(item,old,dif)
        self.assertEqual(dif.core,0)
        self.assertEqual(dif.details,0)
        old["steps"][0]["candidates"][0]["joint_diff"]=True
        old["steps"][0]["candidates"][1]["equivalent"]=True
        c.old_item(item,old,dif)
        self.assertEqual(dif.core,2)
        old["steps"][0]["candidates"].pop()
        c.old_item(item,old,dif)
        self.assertGreaterEqual(dif.core,5)

    def test_old_coverage_reason_family(self):
        for raw,expected in [("distinct_under_p3_checks","different"),("molecule_parse","parse"),
                             ("commuting_reference_actions","exchange"),("atom_stereo","stereo")]:
            self.assertEqual(c.old_reason(raw),expected)

    def test_csv_disallows_silent_column_loss(self):
        d=c.Differences(io.StringIO())
        d.csv("toy",{"a":1,"b":2},{"a":"1","z":"3"},("abc",))
        self.assertGreater(d.core,0)

    def test_fresh_trace_and_old_compare_separate(self):
        item=prism("valid")
        s=item["steps"][0]
        x=c.ties(s,[0.,1.,0.,0.,0.,0.,0.,0.,0.])
        self.assertEqual(x["pairs"],8)
        self.assertEqual(x["equal"],7)
        self.assertEqual(x["within_tolerance"],7)
        self.assertEqual(x["max_abs"],1.)
