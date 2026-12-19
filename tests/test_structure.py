"""Completely synthetic action tables. The chemistry backend is never loaded."""
import unittest
from types import SimpleNamespace
from audit import structure as d
from audit.chemistry import Unknown
from audit.guard import Stop

D=["Delete Bond",[None,None]]
C=["Change Bond",[1,0]]
VOC={"bond":[D,C],"atom":[]}
PAIRS=[(0,1),(0,2),(1,2),(3,4),(3,5),(4,5),(0,3),(1,4),(2,5)]


def frame(n,pairs,gold,num):
    return SimpleNamespace(x=[(1,)]*n,edges=[(i,j,(1,)) for i,j in pairs],gold=gold,maps=list(range(1,n+1)),
                           step=num,state_key="k"+str(num),heavy_atoms=n,rings=0,
                           final_match=True if gold is None else None)


def ref(split="train"):
    return dict(reaction_id="toy",source_row=1,cluster_id="c",split=split,oov=False,
                overlong=False,n_edits=2,edits=[D,"Terminate"],edits_atom=[[1,2]])


def chem(frame,site,record,history):
    return dict(executable=True,equivalent=False,reason="different",before=frame.state_key,
                after="toy",kind="different",source="candidate")


def prism(split="train",judge=chem):
    return d.derive(ref(split),VOC,"product",[frame(6,PAIRS,0,1),frame(6,PAIRS[1:],None,2)],judge)


class TestStructure(unittest.TestCase):
    def test_all_candidates_and_group_size(self):
        item=prism()
        self.assertNotIn('top1',item['row'])
        self.assertEqual(item['row']['strict_steps'],[1])
        step=item['steps'][0]
        self.assertEqual(step['same_t2_size'],9)
        self.assertEqual(len(step['candidates']),8)
        self.assertEqual([c['site'] for c in step['candidates'] if c['strict']=='1'],[6,7,8])
        self.assertTrue(item['row']['A_count_sufficient'])
        self.assertTrue(all(c['topology_tied'] for c in step['candidates']))

    def test_false_structure_excludes_even_if_uncertain(self):
        flags=dict(same_t2=True,same_onehop=True,same_bond=True,joint_diff=False)
        self.assertEqual(d.strata(flags,None,None),("0","0"))
        flags['joint_diff']=True
        self.assertEqual(d.strata(flags,True,None),("?","0"))
        self.assertEqual(d.strata(flags,True,True),("0","0"))
        flags['same_t2']=False
        self.assertEqual(d.strata(flags,True,False),("0","1"))
        self.assertEqual(d.strata(flags,False,None),("0","0"))

    def test_unknown_retained(self):
        obj=prism(judge=lambda *x:dict(chem(*x),equivalent=None,reason="parse_candidate"))
        self.assertEqual(obj['row']['strict'],"?")
        self.assertEqual(obj['row']['strict_unknown_steps'],[1])

    def test_unknown_prefix_uses_frozen_full_denominator(self):
        def broken():
            yield frame(6,PAIRS,0,1)
            raise Unknown("mapping")
        r=dict(ref(),edits=[D,C,"Terminate"],edits_atom=[[1,2],[1,3]],n_edits=3)
        obj=d.derive(r,VOC,"product",broken(),chem)
        self.assertEqual(obj["row"]["strict"],"1")
        self.assertEqual(obj["row"]["proxy"],"?")
        self.assertEqual(obj["row"]["dynamic"],"?")
        self.assertFalse(obj["row"]["replayable"])

    def test_dynamic_recomputed_by_identity(self):
        r=dict(ref(),edits=[D,C,"Terminate"],edits_atom=[[1,2],[1,3]],n_edits=3)
        frames=[frame(3,PAIRS[:3],0,1),frame(3,PAIRS[1:3],0,2),frame(3,PAIRS[1:3],None,3)]
        obj=d.derive(r,VOC,"product",frames,chem)
        self.assertEqual(obj["row"]["dynamic_steps"],[2])
        self.assertIn([1,1,1,2],obj["steps"][1]["delta"]["removed"])

    def test_actual_site_and_first_step_are_distinct(self):
        item=prism('valid')
        first=dict(reaction_id="toy",cluster_id="c",first_step=1,first_error="bond_site",pred_map=[1,4],
                   pred_site=6,pred_label=1,top1=0,reference_set_match=True,loss_reason="survived")
        joined=d.join(item,first)
        self.assertEqual(joined["strict_direct"],"1")
        self.assertFalse(joined["predicted_label_matches"])
        other=d.join(item,dict(first,pred_site=1,pred_map=[1,3]))
        self.assertEqual((other["strict_first"],other["strict_direct"]),("1","0"))
        self.assertNotIn("first_error",item["row"])
        with self.assertRaises(Stop):
            d.join(prism(),first)
        with self.assertRaises(Stop):
            d.join(item,dict(first,pred_map=[1,2]))
