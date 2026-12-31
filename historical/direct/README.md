# 历史 Direct 与 70B：两套不同实验

## 原稿 Direct Prompting（8B）

这里是原稿构表脚本实际使用的 llama3-exec-v154a-matched-r1 逐项 [原始预测](predictions_no_target.jsonl)，不是旧 matched_direct、单独无执行的 V13 或 R98 Advanced Critique。含选中标签与预测分数，并非逐字生成的对话或完整提示原文。冻结 16,838 条，代码生成部分 11,886 条。已按程序、维度、题项、输入版本、代码摘要和得分逐条比对原稿构表文件。BN 侧 5,943 项 mMAE 为 4.048797，其中正确性 3,311 项为 4.167019。此处是未加分数上限的 Direct。

从仓库根目录执行 `python -B historical/direct/verify.py`。可额外传入原稿 main_predictions.jsonl 的路径核对全部 11,886 行。来源见 [冻结收据](prediction_freeze.json) 和 [构表来源](main_predictions.provenance.json)。

## 70B R7 历史评估快照

[paired_changes.json.gz](../r7_70b/paired_changes.json.gz) 是 2026-09-28 的历史部分配对结果，解压后为 JSON 数组，不是新 Table 7。包含 Direct 16,673 对、CoT 16,642 对。原运行 67,352 个计划分数中保存了 66,796 个；[原进度](../r7_70b/progress.json) 标记 complete=false，不能称为完整结果，不能把缺失分数当零。

所有配对均保留。公开副本对 396 个可能包含敏感标识的自由文本字段做了遮蔽，保留评分、分差及证书。原始文件 SHA-256：878e7e3701e41e655dde921ec7daa709aa6f61d40a7d48127dcc941c4fd20c9a。运行 `python -B historical/r7_70b/release.py` 可复核计数、键唯一性与所有误差差值。
