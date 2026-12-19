"""Tiny fabricated states. No real molecules, results, GPU or numerical backends."""
import io
import json
from types import SimpleNamespace as Toy
import unittest
from unittest.mock import Mock
from audit import chemistry, compare, first_error, numerical, structure, summary
from test_first_error import example, candidate, VOCAB, LG
from test_structure import frame, chem, prism, ref


class OracleTests(unittest.TestCase):
    def test_native_csv_shape_and_cross_table_join(self):
        # Handmade one-row P1/P2/P3 fixture. No archive opening and no fake job.
        def as_csv(record):
            def field(x):
                if x is None:
                    return ""
                if isinstance(x,list):
                    return json.dumps(x, separators=(",",":"))
                return str(x)
            return {key:field(value) for key,value in record.items()}
        rec=dict(ref("valid"),edits=["Terminate"],edits_atom=[],n_edits=1)
        item=structure.derive(rec,VOCAB,"toy",[frame(3,[(0,1),(1,2)],None,1)],chem)
        result=dict(reaction_id="toy",cluster_id="c",first_error="all_correct",first_step=None,top1=1,
                    top3=1,top5=1,top10=1,group="top1",loss_reason="survived",replayable=True,reference_set_match=True)
        observation=dict(reaction_id="toy",step=1,first_error=False)
        item["row"]=structure.join(item,result)
        item.update(p2=result,diagnostics=[observation],reference=[dict(atom_maps=[1,2,3],bond_maps=[[1,2],[2,3]],
                    state_key="k1",gold_site=None,gold_head="stop",gold_label=None)])
        identity=dict(reaction_id="toy",cluster_id="c",split="valid",rule_sha256="frozen")
        old=dict(identity,source_row=1,n_edits=1,oov=False,overlong=False,replayable=True,replay_issue=None,
                 reference_set_match=True,heavy_atoms=3,rings=0,first_bond_step=None,bond_steps=0,
                 observed_steps=1,observed_bond_steps=0,assessable_bond_steps=0,n_channels=0,
                 multi_channels=0,both_vary_channels=0,strict="0",proxy="0",dynamic="0",strict_first="0",
                 proxy_first="0",dynamic_first="0",strict_direct="0",proxy_direct="0",predicted_label_matches=None,
                 pred_map=None,pred_site=None,pred_label=None)
        old.update(result)
        for group in ("strict","proxy","dynamic"):
            old[group+"_steps"]=[]
            old[group+"_unknown_steps"]=[]
        for prefix in ("A","B"):
            for name in ("count_sufficient","common_count_sufficient","same_margins","initial_diff",
                        "nonendpoint_diff","endpoint_only","changed_margins_same_counts"):
                old[prefix+"_"+name]=False
        previous=dict(identity,step=1,state_key="k1",head="stop",kind="Terminate",gold_site=None,label=None,
                      after_delete=False,strict="0",proxy="0",dynamic="0",unknown=[],alternatives=0,
                      same_t2_size=None,channel_stats=None,delta=None,stages=[],fp32_pairs=None,fp32_equal=None,
                      fp32_within_tolerance=None,fp32_max_abs=None)
        class ToyTables(compare.Tables):
            def __init__(self):
                self.rule="frozen"
                self.data={"P2.first":{("toy",):as_csv(result)},"P2.step":{("toy","1"):as_csv(observation)},
                           "valid.row":{("toy",):as_csv(old)},"valid.step":{("toy","1"):as_csv(previous)},
                           "opportunity":{("toy","0"):as_csv(dict(reaction_id="toy",seed=0,baseline_hit=1,
                                                                 strict="0",proxy="0",dynamic="0"))}}
        tables=ToyTables()
        f=io.StringIO()
        dif=compare.Differences(f)
        tables.consume(dif,item)
        tables.finish(dif,False)
        self.assertEqual((dif.core,dif.details),(0,0),f.getvalue())
        tables=ToyTables()
        tables.data["valid.row"]["toy",]["strict"]="1"
        tables.consume(dif,item)
        tables.finish(dif,False)
        self.assertEqual(dif.core,1)
    def test_alias_fallback_and_clean_sibling_are_separate(self):
        ref, rows=example()
        steps=first_error._steps(ref,VOCAB,rows,"run")
        steps[0].update(gold_edit=json.dumps(LG),gold_map=3,gold_label=37,alias=True)
        alias=candidate(["Attaching LG","unknown"],3,flat_idx=99)
        clean=candidate(LG,3,flat_idx=2)
        raw=lambda targets,compat: first_error._loss(steps,{0:targets,1:[]},compat,lambda a,b:None)
        self.assertEqual(raw([alias],False),(1,"not_proposed"))
        self.assertEqual(raw([alias],True),(1,"unknown_fallback_or_alias"))
        self.assertEqual(raw([alias,clean],True),(2,"not_proposed"))
        bad=dict(clean,attachment_fallback=True,retained=False)
        self.assertEqual(raw([bad,clean],True),(2,"not_proposed"))
        self.assertEqual(raw([dict(bad,retained=True),clean],True),(2,"unknown_fallback_or_alias"))

    def test_all_intermediate_states_require_stereo(self):
        m=Toy(GetAtoms=lambda:[Toy(GetAtomMapNum=lambda:1)])
        script=(None,(("Change Atom",(0,0)),("Change Atom",(1,0))),(1,1),None)
        fake=Toy(read=lambda x:None,apply=lambda x,y,z:x,
                 stereo=Mock(side_effect=[chemistry.Unknown("stereo_transient"),({}, {})]))
        with self.assertRaisesRegex(chemistry.Unknown,"stereo_transient"):
            chemistry._Chemistry.advance(fake,m,script,[0,1])
        fake.stereo.assert_called_once()

    def test_duplicated_stereo_anchor_is_never_valid(self):
        bond=Toy(GetBeginAtomIdx=lambda:1,GetEndAtomIdx=lambda:2,GetBondType=lambda:2,
                 GetStereo=lambda:3,GetStereoAtoms=lambda:(0,0),GetBondDir=lambda:0)
        mol=Toy(GetStereoGroups=lambda:[],GetAtoms=lambda:[],GetBonds=lambda:[bond],
                GetNumAtoms=lambda:3,GetBondBetweenAtoms=lambda x,y:1)
        with self.assertRaises(chemistry.Unknown):
            chemistry._Chemistry.stereo(None,mol)

    def test_five_fold_pooling_needs_every_test_fold(self):
        okay=[{"status":"fit"} for i in range(5)]
        self.assertTrue(numerical._all_folds(okay))
        self.assertFalse(numerical._all_folds(okay[:-1]))
        self.assertFalse(numerical._all_folds(okay[:-1]+[{"status":"empty_holdout"}]))

    def test_prior_failure_names_are_evidence(self):
        for prior,kind in (("future_site_missing","exchange"),("order_unresolved","exchange"),
                           ("mapping_or_prefix","mapping"),("no_bonds_native_score_unsupported","feature")):
            self.assertEqual(compare.old_reason(prior),kind)

    def test_state_drift_cannot_confirm_an_actual_competitor(self):
        item=prism("valid")
        step=item["steps"][0]
        first=dict(reaction_id="toy",cluster_id="c",first_step=1,first_error="bond_site",
                   pred_map=[1,4],pred_site=6,pred_label=0,top1=0,reference_set_match=True)
        fact={k:step[k] for k in ("atom_maps","bond_maps","state_key","gold_site")}
        fact.update(gold_label=step["label"],gold_head="bond")
        self.assertTrue(structure.aligned(step,fact))
        for key in ("atom_maps","bond_maps","state_key","gold_site","gold_label","gold_head"):
            bad=dict(fact,**{key:None})
            self.assertFalse(structure.aligned(step,bad))
            row=structure.join(item,first,[bad])
            self.assertEqual((row["strict_direct"],row["proxy_direct"]),("?","?"))
            self.assertIsNone(row["predicted_label_matches"])
            panel=summary.Panel("valid")
            panel.consume(dict(item,row=row))
            self.assertEqual(panel.units["bond_site_misses"]["unknown_predicted_label"],1)
            self.assertFalse(panel.extras["actual_wrong_site"])

    def test_index_includes_failures_without_double_counting_slots(self):
        row=dict(reaction_id="u",oov=True,overlong=False,truncated=False,invalid=2,
                 duplicates=0,failure_reason="all_invalid",reference_set_match=False,top1=0)
        events=compare.failures([row])
        self.assertEqual(events[("u","invalid")],1)
        self.assertEqual(set(k[1] for k in events),{"oov","invalid","all_invalid",
                                                    "reference_set_mismatch","top1_miss"})

    def test_p2_score_to_p3_candidate_end_to_end(self):
        rec,refs=example()
        stages=first_error._steps(rec,VOCAB,refs,"run")
        first=first_error._first(stages,True)
        first.update(reaction_id="record",cluster_id="c",top1=0,reference_set_match=True,replayable=True)
        x=frame(3,[(0,1),(1,2)],1,1)
        y=frame(3,[(0,1),(1,2)],None,2)
        x.maps,y.maps=[9,7,3],[9,7,3]
        x.state_key,y.state_key="a","b"
        item=structure.derive(rec,VOCAB,"toy",[x,y],chem)
        item["row"]=structure.join(item,first)
        item.update(p2=first,reference=refs)
        log=compare.Differences(io.StringIO())
        compare.compare_p1(item,log)
        self.assertEqual(log.core,0)
        self.assertFalse(item["row"]["predicted_label_matches"])
        self.assertEqual(summary.joint([item["row"]])["total"],1)
        item["reference"][0]["state_key"]="changed"
        compare.compare_p1(item,log)
        self.assertEqual(log.core,1)
