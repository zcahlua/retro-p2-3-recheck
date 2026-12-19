import csv
from contextlib import ExitStack
import gzip
import io
from pathlib import Path
import tempfile
import unittest
from audit import compare, output, summary
from test_structure import prism


class ExportTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name).resolve()

    def test_only_server_tables_have_ids(self):
        with ExitStack() as stack:
            writer=output.Exports(self.root,stack)
            writer.add(prism())
        with gzip.open(self.root/"candidate_review.csv.gz","rt") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),8)
        self.assertTrue(all(x["reaction_id"]=="toy" for x in rows))
        with (self.root/"train_strata.csv").open() as f:
            item=next(csv.DictReader(f))
        self.assertEqual(item["strict_steps"],"[1]")
        self.assertNotIn("top1",item)
        self.assertNotIn("product_key",item)
        with gzip.open(self.root/"uncertainty.csv.gz","rt") as f:
            self.assertEqual(list(csv.DictReader(f)),[])

    def test_machine_readable_cross_checks(self):
        value={"scope":{"first_error":{"bond_site":{"top1":1,"2-10":2,"miss":3}}}}
        markdown="# title\n## scope\n### first_error\n|类别|首位|第 2–10 位|前十未命中|Top-1 未命中|合计|\n|---|---:|---:|---:|---:|---:|\n|bond_site|1|2|3|5|6|\n|合计|1|2|3|5|6|\n"
        log=compare.Differences(io.StringIO())
        output.cross_check(value,markdown,log)
        self.assertEqual(log.core,0)
        output.cross_check(value,markdown.replace("site|1","site|2"),log)
        self.assertGreater(log.core,0)

    def test_render_unavailable_estimate_without_false_match(self):
        p={s:summary.Panel(s) for s in ("train","valid","valid_matched")}
        meta=dict(status="REVIEW",job="demo",source_rule="rule",totals={"beam_events":4},gate="HOLD")
        checks=dict(core=1,evidence=0,numerical=dict(differences=0))
        new={"valid":{"joint":{"total":1,"proxy/any/1":0,"proxy/first/1":0,"proxy/direct/1":0,"dynamic/first/1":0}},
             "valid_matched":{"joint":{"total":1}},"gate":{"decision":"HOLD","checks":{"A":{},"B":{}}}}
        for obj in new["gate"]["checks"].values():
            obj.update(lower=summary.scenario(1,0,0),upper=summary.scenario(1,1,1))
        output.render(self.root,meta,new,dict(eligible=1,reference_steps=1,beam_events=4),checks,p)
        content=(self.root/"AUDIT_REPORT.md").read_text()
        self.assertIn("REVIEW",content)
        self.assertIn("HOLD",content)
        self.assertNotIn("reaction_id",content)
