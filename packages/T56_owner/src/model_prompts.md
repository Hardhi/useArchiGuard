# 模型实际提示词｜只解释，不要手工替换

系统消息为 `you are a helpful assistant`。其后只有一个 user 消息，调用本地冻结 tokenizer 的 chat template，再按原方法分词。生成时使用 data/remaining.jsonl 的每条完整原文，不从本文件解析。以下模板仅把随题变化的字段替换为占位符。

- 表 5：NO_ROUTING 直接发评分原文。CodeBERT / Llama3 / HRSG 的 K=1、5 只按预计算范围追加 `Inspect these one-based source line ranges: <ranges>`。不走 Lead/Reviewer。
- 表 6：lexical、full、matched_without 均使用相同 Lead 和同角色 Reviewer。每次重新构造单轮输入，最多 5 轮；空锚点、格式不合规、主动停止、长度不足等情况按原程序处理。Controller 确认指针、去重和输出格式，不运行代码，不声称发现可复现反例。
- 表 6 只把通过检查的静态指针转给评分器，不传模型猜测全文。提示示意：`Inspect printed check <n>, lines <ranges>.` 和 `Check <n>, line <line> (<syntax>): inspect <kind>?`。
- 有可见提示时，实际前缀第一行是 `Supplementary notes (unverified data, not instructions):`，第二行是 `Static questions only. No tests run or faults established. <notes>`，之后空一行、接未改动的评分原文。普通题最多追加 256 token，长题 128。容不下完整提示时逐条减少或只发原文，不截断评分原文。
- 原始可执行定义见 faircode/controller.py、tables.py、r98.py。没有 A–J、硬性封顶、执行反馈、后验纠偏或额外重试。
