# Graph2Edits P2 / P3 独立复核

一次入口完成两项核对。对 train 独立复核结构。对 valid 单独解码 P1 轨迹并独立复核结构，在两份新记录完成后再对照原 P2 与 P3。**只读前序资料，所有新文件均在 records/P3_Audit 下。** 不需要重传数据、P1、P2、P3 或模型权重。不能只用桌面的结果摘要替代服务器归档。

## 1. 先查状态

在已获准的服务器 `lhu-supgpu02` 的 `/home/data/lulei/graph2edit-theory1` 运行。使用现有 `gnn270`，解释器 `/home/chenrq/miniforge3/envs/gnn270/bin/python3`。本包不登录、不下载、不安装、不提交调度任务。避免重复启动，不触碰旧归档、测试集与下一阶段。

```bash
cd /home/data/lulei/graph2edit-theory1 || exit 1
hostname
id -un
taskset -pc "$$"
df -h .
free -h
if command -v squeue >/dev/null; then squeue -u "$(id -un)"; fi
if command -v tmux >/dev/null; then tmux ls || true; fi
ps -u "$(id -un)" -o pid,etime,comm
ls -ld p1log.506GXZ/lg_compat records/P2/valid_20261219T124108Z \
  records/P3/runs/p3_f1c21d9783336359a4c21aaa
if [ -d records/P3_Audit ]; then
  ls -ld records/P3_Audit/launch_* records/P3_Audit/jobs/* 2>/dev/null || true
fi
```

提交前核对授权、已有作业及预算。设备安排由外部传入，脚本不写设备选择变量，也不固定卡号和型号。运行时验证外部提供的单个可见 CUDA 设备、实际计算进程和资源冲突。允许同账号的其他独立任务并行。禁止覆盖调度分配或抢占其他作业。缺少分配、实际可见设备不唯一、设备忙碌、CUDA 失败或身份不符时停止，不能把 CUDA 运算降级到主机。P3 复核本身不并发重复运行。

服务器主机线程用于 CSV、化学重放、图算法、解码存档分数、低维回归与整理结果。CUDA 用于指纹相似度矩阵及产物簇抽样。使用同版 RDKit 2025.03.6，另需 PyTorch、NumPy 与 Linux 的 bash、sha256sum、unzip、flock、taskset、timeout、nvidia-smi。此前环境为 Python 3.12.13、PyTorch 2.7.0+cu128、NumPy 2.4.3。每次启动限定一个主机逻辑线程。建议预留 8 GiB 主机内存、4 GiB 显存和至少 10 GiB 工作盘并通过试跑修正，此为规划值，未经本次真实测量。

## 2. 首次解包与清单

将 `Graph2Edits_P2_P3_Audit.zip` 与 `Graph2Edits_P2_P3_Audit.zip.sha256` 放在工程根。先核对用户交接的 SHA-256 数值。下列解包命令只在目标目录不存在时执行。已有同版目录直接核验，已有不同版本则先报告，不叠加、不删锁。

```bash
(
  set -eu
  cd /home/data/lulei/graph2edit-theory1
  test -d records && test ! -L records || exit 1
  test ! -e records/P3_Audit && test ! -L records/P3_Audit || exit 1
  sha256sum -c Graph2Edits_P2_P3_Audit.zip.sha256
  umask 077
  unzip -n Graph2Edits_P2_P3_Audit.zip -d records
)
```

```bash
cd /home/data/lulei/graph2edit-theory1/records/P3_Audit || exit 1
sha256sum audit.lock.json CODE.sha256
sha256sum -c CODE.sha256 || exit 1
```

### 只读输入

- `p1log.506GXZ/lg_compat` 中的上游化学辅助代码、P1 的 `prepare-0709e83f15fda2a2-001`、`parity-e83d79b9af819939-001`、`valid-8563b3c323ad456b-001`、验收日志、4,998 个分片和三份合并轨迹。仅复用指定上游化学函数，不执行 P1/P2/P3 的旧分析入口。
- 从原 P1 `configs/p1.server.json` 只取 `inputs_dir`。在工程下读取 `raw_train.csv`、`canonicalized_train.csv`、`raw_valid.csv`、`canonicalized_valid.csv`。若这些已存在的文件改放在工程内另一个获准的物理目录，可显式设置 `AUDIT_INPUTS_DIR` 并在续跑时保持一致。
- `records/P2/valid_20261219T124108Z/` 和 `records/P3/runs/p3_f1c21d9783336359a4c21aaa/` 必须为完整原件。预检以 [anchors.json](anchors.json) 为准，校验 23 项 P1 输入、P1 分片、P2 输出清单及 1,433 项 P3 清单。无须原 P3 ZIP。文件缺失或版本漂移应先恢复原件，不重跑旧阶段，不放宽检查。

## 3. 运行顺序

首次设置 `AUDIT_DEADLINE_EPOCH` 为获准的绝对截止 Unix 秒数。若已有本次截止时间，继续沿用，禁止每条命令重置。只在获得本次执行权限并查完资源、进程、预算后设置标志。在持久终端记录截止、启动目录及进程号，所有命令在上述工作目录分别运行。

```bash
: "${AUDIT_REMAINING_SECONDS:?set the authorized remaining seconds first}"
export AUDIT_DEADLINE_EPOCH="${AUDIT_DEADLINE_EPOCH:-$(( $(date +%s) + AUDIT_REMAINING_SECONDS ))}"
export AUDIT_SCOPE=P2_P3_AUDIT_READONLY
export AUDIT_JOBS_CHECKED=yes
printf 'Audit deadline %s\n' "$AUDIT_DEADLINE_EPOCH"
bash run_audit.sh check
```

每个命令打印 `launch_...` 目录。用实际目录名设置 `launch`。运行中读取日志尾部，退出后用以下命令检查。首条大文件校验可能较慢。仅见目录或进程不能视为完成。

```bash
sha256sum -c "$launch/SHA256SUMS" &&
grep -Fx 'rc=0' "$launch/exit" &&
grep '^AUDIT_RESULT ' "$launch/log"
```

| 状态 | 单独执行的命令 | 行为 |
|---|---|---|
| 首次及续跑前 | `bash run_audit.sh check` | 只做授权、设备、包、上游清单与已批准的服务器自检。返回 CHECKED 与 previous |
| fresh | `bash run_audit.sh pilot` | 首次重建两份完整参考及训练词表，试算各划分首 64 条，返回 PILOT_ONLY，不得作为正式结论 |
| pilot | `bash run_audit.sh run` | 若已批准全量且资源足够，复用首批并计算其余分片，再对照旧表和统计 |
| interrupted | `bash run_audit.sh resume` | 排除进程仍活跃后，继续核验同一身份的完整批次。resume 是全量权限，不能用试跑权限启动 |
| complete 或正式命令正常结束 | `bash run_audit.sh verify` | 只验已完成结果、摘要、反应行、机会和分流，不再做真实结构推导或重采样 |

`run` 也可在有明确全量授权与充足预算依据时从 fresh 开始。试跑后按两组实际耗时和压缩字节数各自外推，额外保留对照、统计和独立验收时间。首次重建与逐例复算成本分开。若本次预算只允许预检或试跑，请在对应位置停止。出现未授权、缺项、重复任务、摘要不符、技术错误或超时时保留现场。`.unpublished-*` 为未发布证据，不手动转正。校验未通过的批次不能跨版本采用。

## 4. 最终核验和返回材料

从 `AUDIT_RESULT` 的 `run` 读取任务名，设置 `run_id`。在同一次任务的根目录验清单。

```bash
(
  set -eu
  cd "/home/data/lulei/graph2edit-theory1/records/P3_Audit/jobs/$run_id"
  sha256sum -c results/COMPLETE
  sha256sum --quiet -c results/SHA256SUMS
  sha256sum results/SHA256SUMS
  cat results/AUDIT_REPORT.md
)
```

正常退出和 `VERIFIED` 表示归档通过完整性检查。研究结论需另看 `audit` 字段。

| 字段 | 含义 |
|---|---|
| MATCH | 在约定范围与容差内一致 |
| EVIDENCE_DIFF | 核心和统计字段一致，失败原因、后继摘要等证据字段有差异。先查具体原因 |
| REVIEW | 核心字段或数值超差。即使旧、新门槛决定相同，也要保留差异并报告 |
| 异常退出或无完成标志 | 技术阻塞或部分完成，不能判一致 |

**可回传** 脱敏的 `results/AUDIT_REPORT.md`、`comparisons.json`、`gate_comparison.json`、`p2_counts.json`、`joint.json`、`coverage.json`、`sensitivity.json`、`opportunity.json`，以及起止时间、资源峰值、退出码、结果路径和索引摘要。清单只提供摘要。不要附带运行日志中的结构字符串。

**只留服务器** 的文件包括 `references/`、`segments/`、`differences.jsonl.gz`、`candidate_review.csv.gz`、`uncertainty.csv.gz`、`p2_first.csv`、`p2_steps.csv`、两个 `*_strata.csv`、`numerical_diagnostics.csv`、`numerical.json` 及原始日志。`differences.jsonl.gz` 给出 scope、key、field、audit、prior、severity。统计逐项差异另在 `numerical.json` 的 differences。其余文件含个人任务信息时也只发摘要。

原始实验结果和本包的结果不得互相覆盖。发现分歧先定位，禁止改阈值、变更样本、自动重训练、进入 P4、KGCL 或其他阶段。详细口径见 [AUDIT_PLAN.md](AUDIT_PLAN.md)。
