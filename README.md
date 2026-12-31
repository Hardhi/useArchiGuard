# FAIR-Code｜论文复核与集群交接

**公开复核材料，2026-12-31。** 本仓库包含实验代码、已验收数据和运行包。含离线参考及已完成实验的配对信息，不能把整个仓库挂载给盲评推理进程。原脚本保留了机器路径、GPU、上游收据和停止条件，**原机入口不能在另一集群直接启动**。需要跨机独立跑表 5/6/8 时使用已有的 [独立包](packages/FAIR-Code-568/README.md)。

## 论文表格对应关系

| 表 | 这次交接有什么 | 可用边界 |
|---|---|---|
| RQ2 · 3 | [R98 四基线统计与配对检验](target/r98_baselines_early394/R98四组基线指标与配对检验.md)、[逐例原始包](results/R98/)、[FAIR-Code 主臂 R392](target/table3_target392/) | 四组各 3,200 份；FAIR-Code 未验收，没有五方法排名 |
| RQ3 · 4 | [R333 表 4](results/hrsg_paper333/RQ3表4结果与表5运行记录.md)、[逐程序](results/hrsg_paper333/table4_stats.json)、[题簇敏感性](results/hrsg_paper333/table4_question.json)、[排序账本](results/hrsg_paper333/frozen/) | 1,314 份、11,566 个候选区间；引用该文档的表 4，后文表 5 是历史记录 |
| 5 / 6 | [冻结路由与原始入口](server501/paper501/)、[前缀验证](server501/paper501_continue388/)、[独立接续 R393](server501/t56_backup393/) | 评测 1,126×7、652×3，重叠 298 份，共 1,480 个程序、9,838 个逻辑评分；未验收 |
| 7 | [432 题完整结果与复算](results/Table7/) · [原程序 R389](server501/table7_389/) · [接续 R395](server501/table7_395/) | 已验收：1,296 份盲测、432 份 Oracle、40,477 次调用。归因 F1 提升，但未改善无关项变分，FAIR 的正确排序低于 Single。 |
| 8 | [独立版 R386](server501/table8_386/) | 原机已停止，未验收。主集 3,054、子集 1,323，三种深度共 9,162 逻辑评分；不是表 3 完成证明 |

### 目前可以引用的数据

**Table 7（执行增强，独立于静态 Table 3）。** 同一反例下，Controller 对程序生成条件的适用项集合宏 F1 为 0.8439，直接逐项询问 LLM 为 0.6147（Holm p=0.00060）。非适用项变分率 36.84% 对全项 33.41%（Holm p=0.1119），没有降低的证据。FAIR 正确排序 206/432，Single 为 236/432（Holm p=0.00060，Single 占优）。[分组与统计](results/Table7/Table7_正文与审计.md) · [逐题配对](results/Table7/analysis/paired.json)。

补充材料：[30 题已知映射先导实验](historical/table7_30/Table7_反事实行为区分_留出结果.md) · [原稿 Direct 逐项预测及 70B 部分配对快照](historical/direct/)。二者都不参与本次 Table 7 的六项检验。

| R98 方法 | MSE ↓ | MAE ↓ | SER ↓ |
|---|---:|---:|---:|
| Advanced Critique | 7.3103 | 2.0147 | 19.44% |
| MAD | 8.6616 | 2.2147 | 20.63% |
| CheckEval | 8.9459 | 2.2147 | 23.38% |
| CodeJudge | 8.9972 | 2.2891 | 23.34% |

这是 FAIR-Code 主臂冻结预测前单独查看的四基线结果，须披露查看顺序。1,976 个题簇、53,548 次物理调用，共 12,800 份预测。主指标 MSE；SER 为绝对误差 ≥4。Advanced Critique 为原生连续随机流，其余为适配评分器，按 42+原始序号设置最终采样种子。详情含分组、解析位置风险、区间及 Holm 校正；不代表方法分析预算相同。

R333 的 Hit@1/3/5/10 为 0.5670 / 0.8706 / 0.9452 / 0.9901，MRR 为 0.7283。主指标 Hit@3 相对 Llama-3 显著提高，相对 CodeBERT 经 Holm 校正不显著，低于原 HRSG 的 0.9566。GraphCodeBERT 仅有原稿汇总，没有配对 p 值。查询均为边界类，不等于跨 checklist 分散性或评分增益。

## 复核

在 Linux 仓库根目录执行。以下操作只对账、解压或用模拟响应测试，不会启动真实推理。

```bash
umask 077
sha256sum -c SHA256SUMS --quiet
sha256sum -c SERVER_SHA256SUMS --quiet
python -B results/Table7/verify.py
python -B historical/direct/verify.py
(cd target/faircode_paper_rc1b && python -B -m unittest -q test_system test_release)
(cd packages/FAIR-Code-568 && python -B smoke.py)
(cd packages/FAIR-Code-T56-5GPU && python -B smoke.py)
for a in AdvancedCritique CodeJudge CheckEval MAD; do
  unzip -n "results/R98/$a.zip" -d target/rq2_r98_baselines_20261228/live
done
unzip -n datasets/review_plan.zip -d datasets
```

- 四个 ZIP 分别含原始预测、完整调用账本、绑定、完成记录与收据。展开后按 [inventory98.json](results/R98/inventory98.json) 在 `target/rq2_r98_baselines_20261228/` 下核对 27 文件。基线汇总与 [原始统计源码](target/r98_baselines_early394/early.py) 同目录。该脚本还会检查当时的暂停状态，不是离线通用命令。
- 表 4 可在安装 NumPy 后，从根目录用 `python -B results/hrsg_paper333/results333.py datasets` 和 `python -B results/hrsg_paper333/cluster333.py datasets` 复核。脚本检查原始 SHA 和输出；保持原文件字节不变。数据目录保留脚本需要的 HRSG 路径名。
- [CodeCriticBench](datasets/CodeCriticBench.jsonl) 和 [已经用于基线统计的参考](target/faircode_r90_ccb_advanced_20261228/archive_reference_blind.jsonl) **仅供离线分析**。文件名中的 blind 不代表它能提供给模型。评分参考与历史数据的挂载必须和推理隔离。不要用这些数据改动已冻结协议。

## 原始实现与集群使用

1. **目标机**：[R392 main3.py](target/table3_target392/main3.py) 将 [RC1](target/faircode_paper_rc1b/) 的主视图投影为每个原始序号一次综合评价，不额外生成表 8。3,200 = 547 开发 + 2,511 评测 + 142 回退。固定 HRSG 路由 → Lead → 最多五轮同角色 Reviewer → 静态 Controller → R98 Advanced 原始输出。Controller 检查格式、位置和重复，不执行候选程序；没有 A–J 转分、强制封顶或额外公开测试输入。旧依赖中出现的 A–J 不代表正式调用路径。见 [协议核对](target/table3_target392/align.py)。
2. **中间过程**：[自然输入路由](target/natural339/frozen/)、[表 6 候选](target/paper343/)、[统一路由 R358](target/static358/)、[绑定、掩码与模拟投影 R359–362](target/faircode_cpu99_20261228/)。R360/R362 是预检，不是得分。两台机器共享的 10 个核心文件按服务器摘要和冻结计划复核。表 3 的全量输入在 [此处](target/rq2_r90_native_codegen_20261228/)，表 5/6 的评测子集不能和完整掩码混用。
3. **已有跨机包**：只把 [FAIR-Code-568](packages/FAIR-Code-568/) 放入独立推理目录，按包内说明配置本地 Meta-Llama-3-8B-Instruct。另一个 [五卡包](packages/FAIR-Code-T56-5GPU/) 是旧前缀之后的 1,323 份、8,580 个逻辑评分，非从零五卡版。原前缀 1,099 次调用未作为已完成实验发布；[负责人验收源码](packages/T56_owner/) 仅供参考，缺原现场时不能用来合并。两种运行不能混接，也不能按结果择优。
4. **执行增强路径**：[表 7](server501/table7_389/plan.json) 使用 HumanEval、MBPP+、原始 MBPP 补充，固定有限输入域。数据在 corpus、routes；lookup 是受控执行返回值，不能整体注入提示。独立验收之前不开放配对键。与 [R347/R350](development/natural339/) 和 [R364–384 开发记录](development/enhanced364/) 均须区分。开发材料含代码、调用、路径、评分和失败分析，仅解释设计取舍，不并入正式表；[原稿配对报告](historical/) 也仅作历史参照。
5. **环境边界**：目标 R98 用 torch 2.8.0+cu128、accelerate 1.15.0；501 用 torch 2.10.0、accelerate 0.32.1，二者 transformers 4.57.6。原实验依赖物理卡、模型、上游路径、锁和收据。保留原始代码意味着表 3、7 迁移需由集群维护者另配环境与准入；不提供旧进程、密钥、权重、原机私有状态或自动恢复。子目录 README 是原始快照，状态和范围以本页为准。不要把他机的收据当成新机器运行许可。
