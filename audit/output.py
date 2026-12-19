"""Separate server-only ledgers from a returnable, aggregate-only report."""
import csv
import gzip

from .compare import SYMBOLS
from .guard import encode, need
from .workflow import output_fields

CANDIDATE=("split reaction_id step state_key gold_site gold_map site map_pair label before after "
           "actual_wrong_site predicted_label_matches top1 first_error saved_gap executable equivalent "
           "reason kind source strict proxy topology_tied atom_only_tied bond_only_tied "
           "margin_no_endpoints_same joint_no_endpoints_diff exchange_step exchange_method alias_step").split()+SYMBOLS


def csv_rows(path,rows):
    need(rows,"empty comparison table")
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _write(w,row):
    data={}
    for f in w.fieldnames:
        val=row.get(f)
        data[f]=encode(val) if isinstance(val,(tuple,list,dict)) else val
    w.writerow(data)


class Exports:
    def __init__(self,root,stack):
        self.root=root
        self.stack=stack
        self.p2=None
        self.diag=None
        self.strata={s:self._table(s+"_strata.csv",output_fields(s)) for s in ("train","valid")}
        self.candidates=self._table("candidate_review.csv.gz",CANDIDATE)
        self.unknown=self._table("uncertainty.csv.gz",CANDIDATE)

    def _table(self,name,fields):
        path=self.root/name
        handle=gzip.open(path,"xt",encoding="utf8",newline="") if name.endswith(".gz") else path.open(
            "x",encoding="utf8",newline="")
        writer=csv.DictWriter(self.stack.enter_context(handle),fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        return writer

    def add(self,item):
        row=item["row"]
        _write(self.strata[row["split"]],row)
        if row["split"]=="valid":
            if not self.p2:
                self.p2=self._table("p2_first.csv",sorted(item["p2"]))
                self.diag=self._table("p2_steps.csv",sorted(item["diagnostics"][0]))
            _write(self.p2,item["p2"])
            for diag in item["diagnostics"]:
                _write(self.diag,diag)
        for step in item["steps"]:
            for candidate in step["candidates"]:
                actual=(row.get("first_error")=="bond_site" and row["predicted_label_matches"] is not None
                        and step["step"]==row["first_step"]
                        and candidate["site"]==row["pred_site"])
                focus=actual or candidate["same_t2"] or (candidate["strict"],candidate["proxy"])!=("0","0")
                unknown=candidate["equivalent"] is None
                if not (focus or unknown):
                    continue
                entry=dict(candidate,split=row["split"],reaction_id=row["reaction_id"],step=step["step"],
                           state_key=step["state_key"],gold_site=step["gold_site"],top1=row.get("top1"),
                           gold_map=step["bond_maps"][step["gold_site"]],label=step["label"],
                           first_error=row.get("first_error"),actual_wrong_site=actual,
                           predicted_label_matches=row.get("predicted_label_matches") if actual else None)
                if focus:
                    _write(self.candidates,entry)
                if unknown:
                    _write(self.unknown,entry)


def cross_check(cross,markdown,log):
    """Parse the existing P2 count tables as data. Never interpret prose as executable."""
    expected={}
    for scope,by_field in cross.items():
        for axis,categories in by_field.items():
            totals=[0]*5
            for category,counts in categories.items():
                a,b,c=(counts[k] for k in ("top1","2-10","miss"))
                cells=[a,b,c,b+c,a+b+c]
                expected[scope,axis,category]=cells
                totals=[i+j for i,j in zip(totals,cells)]
            expected[scope,axis,"合计"]=totals
    found={}
    scope=axis=None
    for raw in markdown.splitlines():
        row=raw.strip()
        if row.startswith("## "):
            scope,axis=row[3:].strip(),None
        elif row.startswith("### "):
            axis=row[4:].strip()
        elif axis is not None and axis in cross.get(scope,{}) and row.startswith("|"):
            cells=row.strip("|").split("|")
            if cells[0] in ("类别","---"):
                continue
            key=(scope,axis,cells[0])
            need(len(cells)==6 and key not in found,"invalid P2 report cross table")
            found[key]=[int(x) for x in cells[1:]]
    for key in sorted(expected.keys()|found.keys()):
        log.compare("P2.cross",key,"counts",expected.get(key),found.get(key))


def render(tmp,manifest,core,p2stats,checks,panels):
    gate=core["gate"]
    state=manifest["status"]
    status={"MATCH":"在本次比较范围和容差内一致。",
            "EVIDENCE_DIFF":"核心结果一致，证据字段有分歧，需核对化学原因或后继状态。",
            "REVIEW":"发现核心或数值差异，须逐项定位。保留旧门槛结论，不能据此直接换阶段。"}
    lines=["# Graph2Edits P2 与 P3 独立复核","",f"**{state}**　{status[state]}",
           "",f"任务 {manifest['job']}，原规则摘要 `{manifest['source_rule']}`。",
           "",f"核心字段差异 {checks['core']}，证据字段差异 {checks['evidence']}，"
           f"统计差异 {checks['numerical']['differences']}。差异按字段计，同一反应可能产生多项。",
           "",f"P2 复核 {p2stats['eligible']} 条验证反应、{p2stats['reference_steps']} 个参考步骤、"
           f"{p2stats['beam_events']} 条已归档候选事件。",
           "","|面板|反应|键步骤|A 确认 / 未决|B 确认 / 未决|D 确认 / 未决|",
           "|---|---:|---:|---:|---:|---:|"]
    for key,p in panels.items():
        r=p.units["reactions"]
        cells=" | ".join(f"{r[g+'/1']} / {r[g+'/?']}" for g in ("strict","proxy","dynamic"))
        lines.append(f"| {key} | {len(p.ids)} | {p.units['bond_steps']['total']} | {cells} |")
    j=core["valid"]["joint"]
    lines+=["","## 首错与竞争位点","",
            f"键位点首错且首位未中 {j['total']} 条。B 组任一步确认 {j['proxy/any/1']} 条，"
            f"首错步确认 {j['proxy/first/1']} 条，按参考标签核对实际错键确认 {j['proxy/direct/1']} 条。"
            f"D 组在首错同一步确认 {j['dynamic/first/1']} 条。"
            f"排除参考重放终局不一致后，交集为 {core['valid_matched']['joint']['total']} 条。",
            "","## 仅完整 valid 的门槛","",f"独立计算为 **{gate['decision']}**。未自动启动其他阶段。",
            "","|组|确认反应|确认漏失|确认机会上限 pp|含未知漏失|含未知机会上限 pp|",
            "|---|---:|---:|---:|---:|---:|"]
    for g in ("A","B"):
        low,high=(gate["checks"][g][key] for key in ("lower","upper"))
        lines.append(f"| {g} | {low['reactions']} | {low['misses']} | {low['ceiling_pp']:.4f} | "
                     f"{high['misses']} | {high['ceiling_pp']:.4f} |")
    lines+=["","## 补充诊断",""]
    for split in ("train","valid"):
        c=panels[split].units["candidates"]
        e=panels[split].extras["pairs"]
        lines.append(f"- {split} 共 {c['examined']} 对，等价性未决 {c['unresolved']} 对，"
                     f"T2 同分 {e['same_t2']} 对，其中确认不同 {e['tied/distinct']} 对、"
                     f"确认等价 {e['tied/equivalent']} 对、未决 {e['tied/unknown']} 对。"
                     f"纯拓扑同分但实际特征打破同分 {e['topology_tie_broken']} 对。"
                     f"去掉端点后，确认非等价且边缘相同、联合不同 {e['same_margins_changed_joint_without_endpoints']} 对。")
    lines+=["","原 P1/P2/P3 文件仅供读取。使用同一上游动作和原始特征函数、既有 P1 分数与搜索日志。"
            "本轮无法排除共同依赖的缺陷，未恢复未入选路径，未做训练、模型前向或测试集评估。",
            "","拓扑消融、去端点和解析原因均单列，不改预先冻结的分组。区间以已拟合的折参数为条件。"
            "确认与含未知的机会假设完美修复且不损失原有正确反应，不是可获得的准确率增益。",
            "","请先核验启动日志和运行根的 results/COMPLETE 与 results/SHA256SUMS。"
            "详见 comparisons.json、joint.json、gate_comparison.json、sensitivity.json。"
            "逐例或含定位信息的文件只留服务器。"]
    (tmp/"AUDIT_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
