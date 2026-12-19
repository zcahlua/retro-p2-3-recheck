"""Threshold boundaries, small manufactured reactions and no fits."""
import io
import unittest
from audit import summary as s
from audit.guard import Stop
from test_structure import prism
from audit.compare import Differences


class SummaryTests(unittest.TestCase):
    def test_integer_gate_and_unknowns(self):
        for nr,m,nq,mq,expect in [(100,49,0,0,False),(99,50,0,0,False),(100,50,0,0,True)]:
            self.assertEqual(s.scenario(4998,nr+nq,m+mq)["passed"],expect)
        yes=s.scenario(4998,100,50)
        no=s.scenario(4998,100,49)
        ok=dict(lower=yes,upper=yes)
        uncertain=dict(lower=no,upper=yes)
        fail=dict(lower=no,upper=no)
        for a,b,d in [(ok,ok,"A"),(uncertain,ok,"B"),(fail,uncertain,"HOLD"),(fail,fail,"STOP")]:
            self.assertEqual(s.decision({"A":a,"B":b}),d)

    def test_valid_only_and_no_count_hacking(self):
        with self.assertRaises(Stop):
            s.gate([dict(reaction_id="t",split="train")])
        self.assertEqual(s.scenario(4998,105,48)["passed"],False)
        with self.assertRaises(Stop):
            s.scenario(4998,102,103)

    def test_distinct_groups_do_not_add(self):
        x=dict(split="valid",top1=0,reaction_id="u",strict="1",proxy="1",dynamic="?",first_error="lg_label")
        y=dict(x,reaction_id="v",strict="0",top1=1)
        o=s.opportunities([x,y])
        self.assertEqual(o["groups"]["strict"]["lower_ceiling_pp"],50.)
        self.assertEqual(o["groups"]["proxy"]["lower_ceiling_pp"],50.)
        self.assertEqual(o["groups"]["dynamic"]["lower_ceiling_pp"],0.)
        self.assertEqual(o["groups"]["dynamic"]["upper_ceiling_pp"],50.)
        with self.assertRaises(Stop):
            s.opportunities([x,x])

    def test_step_counts_and_exploratory_counters(self):
        panel=s.Panel("train")
        item=prism()
        panel.consume(item)
        self.assertEqual(panel.units["reactions"]["A"],1)
        self.assertEqual(panel.units["steps"]["A"],1)
        self.assertEqual(panel.units["candidates"]["A"],3)
        self.assertEqual(panel.units["tie_group_size"]["9"],1)
        self.assertEqual(panel.extras["pairs"]["topology_tied"],8)
        self.assertNotIn("top1",panel.units["reactions"])
        with self.assertRaises(Stop):
            panel.consume(prism("valid"))

    def test_comparison_keeps_hard_errors(self):
        log=Differences(io.StringIO())
        s.walk(log,"GATE",[],{"k":1,"n":{"val":2.}},{"k":0,"n":{"val":2.+1e-13}})
        self.assertEqual(log.core,1)
        s.walk(log,"GATE",[],{"missing":0},{})
        self.assertEqual(log.core,2)
