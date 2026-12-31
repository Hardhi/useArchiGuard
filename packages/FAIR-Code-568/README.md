# FAIR-Code | Table 5、6、8 私有盲推理包

用途：在另一台 Linux NVIDIA 服务器独立复现静态 RC1 的三张表。先确认负责人要启用哪组，避免和原服务器重复消耗算力。本包不连接原服务器，不是原任务的断点；不能把两台机器的结果混成一轮或按结果挑选。只在获授权的私有环境使用。

## 1. 环境

- 参考环境：Linux，Python 3.10，NVIDIA GPU，支持 BF16。建议至少 24 GiB 显存，启动时单卡独占、空闲至少 23000 MiB、利用率不超过 5%、温度低于 80°C。两卡可并行，单卡请串行。模型以外另留至少 10 GiB 磁盘（双卡建议 20 GiB）。需要可用的 nvidia-smi。不要在 GPU 被占用时强行启动。
- 自备有权使用的 **Meta-Llama-3-8B-Instruct** 原始 Hugging Face 四分片 safetensors 模型目录，不能换成 Llama 3.1、Base、量化或不同 tokenizer。protocol.json 中 weights 是 10 个文件的 SHA-256；脚本按内容核验。包不含权重、账号、密钥、真值和任何原机预测。
- 在解压目录执行。先激活独立 Python 环境，安装匹配驱动的 CUDA 版 torch 2.10.0，再按清单安装依赖。推理不联网。如不能联网，请用本机对应环境或离线 wheel。不要用 python -O。

```bash
cd FAIR-Code-568
sha256sum -c SHA256SUMS
python -B smoke.py
python -m pip install -r requirements.txt
python -m pip check
nvidia-smi --query-gpu=index,uuid,name,memory.free,temperature.gpu --format=csv
```

## 2. 启动

把 MODEL 换成本机模型绝对路径，把 GPU-... 换成上面查到的、已分配给你的完整物理卡 UUID。请在 tmux 等持久终端内运行。每个终端都需设置 MODEL。每条命令成功再继续；pre 不调用模型，验证所有原始提示、路由、分词和模拟请求。run 完成后自动切换 CPU 验收，看到 VERIFIED 才能 pack。

**终端 A：表 5 和表 6 必须合跑**（共同程序的请求会复用）。

```bash
MODEL=/absolute/path/to/Meta-Llama-3-8B-Instruct
bash go.sh check 56
bash go.sh pre 56 --model "$MODEL"
CUDA_VISIBLE_DEVICES=GPU-替换为完整UUID bash go.sh run 56 --model "$MODEL"
bash go.sh pack 56
```

**终端 B：表 8**（可用另一张卡并行，单卡等 A 完成再用同一卡）。

```bash
MODEL=/absolute/path/to/Meta-Llama-3-8B-Instruct
bash go.sh check 8
bash go.sh pre 8 --model "$MODEL"
CUDA_VISIBLE_DEVICES=GPU-替换为完整UUID bash go.sh run 8 --model "$MODEL"
bash go.sh pack 8
```

## 3. 回传和异常

- 只需将 **results/return-56.tar.gz** 和 **results/return-8.tar.gz** 连同各自 pack 输出的 SHA-256 私下发回负责人。不要只发日志。压缩包内有协议、校验记录、调用账本、逐行视图、成本与验收收据。最终 MAE、MSE、SER、显著性和表 8 的 A/B 分层由负责人在全部预测冻结核验后计算，这里不看标准答案。
- 进度看终端 CALLS / PROGRESS。温控等待请保留。模型 SHA 不符、空闲显存不足、GPU 被占用、环境不匹配、STOP、进程退出或断线，先检查真实进程并保留整个 results 和错误信息。禁止删锁、删 STOP、重复启动或重新生成已调用请求。无通用断点续跑。若只有验收中断，确认原进程退出、已有 complete.json 且无 STOP 和 receipt.json 后，才可用 bash go.sh verify 56 --model "$MODEL" 做无推理重放（表 8 替换为 8）。已经 VERIFIED 不再验收。
- 运行时不执行候选程序或模型生成代码。不要打开、转发或发布原始预测与题库。目录内 SHA256SUMS 用于传输完整性，收到 ZIP 后先通过独立渠道比对外层 SHA-256。

## 4. 实验口径

| 组 | 固定范围 | 逻辑评分 |
|---|---|---:|
| Table 5 | 1,126 份评测；无路由、CodeBERT / Llama3 / HRSG 各 K=1、5 | 7,882 |
| Table 6 | 652 份评测；lexical、full、matched_without | 1,956 |
| Table 8 | A=3,054；B=1,323 为 A 子集；同轨迹最多 5 轮、Lead-only、1 轮 | 9,162 |

表 5、6 重合 298 份，去重 1,480 份，上限 21,574 次调用；表 8 上限 27,486 次。使用冻结的预计算区域，不需要训练编码器。表 8 包含 547 份开发样本，独立评测 2,507 份，B 由负责人按原名单提取。不是表 3 主臂，不含执行增强模块。沿用 R98 适配评分、原索引 seed=42+i、batch=1、8192 上下文、最终最多 2048 token、温度 0.6、top_p 0.9，无 A–J、无封顶。草稿贪心，单条内相同请求复用。不同 GPU/软件栈可能产生差异，独立记录设备和环境。
