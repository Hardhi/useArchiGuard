# FAIR-Code｜Table 5 + Table 6 五卡续跑

这是指定 501 现场的一次私有跨机接续，不是全量重跑。**只在一个获授权的服务器目录启动一次**。不接入 501，不需要 SSH 凭据。切勿与旧包、其他续算队列或另一份解压目录同时运行。只把这个 ZIP 交给有权处理盲评输入的合作者；不要上传公共仓库。

## 1. 环境与检查

- 单机 Linux，Python 3.10 或 3.11，5 张支持原生 BF16 的独占 NVIDIA 物理 GPU。每卡建议至少 24 GiB 显存；启动检查空闲显存 ≥23000 MiB、利用率 ≤5%、无计算进程、温度低于 80°C、无温控降频。预算每卡保留峰值低于 22000 MiB。请尽量用同型号的卡。需要 nvidia-smi 能看到真实 GPU、占用 PID 与温控计数。只在有权限的调度分配内运行，不取消集群的设备可见性限制。不要使用 MIG、会重映射 PID 的容器或共享卡。
- 自备合法可用的 **Meta-Llama-3-8B-Instruct** 原版 HF 模型目录，含四个 safetensors 分片。非 Base、3.1、量化或 LoRA。protocol.json 固定了 10 个模型文件哈希；摘要不合就停止。模型目录以外留至少 12 GiB 可用磁盘，建议充足主机内存供五个进程并发载入，保留稳定电源与持久盘。不要用网络同步盘。推理全离线；不会下载模型。
- 核外层 SHA-256 后，在私有目录执行。下面命令以当前 shell 支持 bash、已安装 tmux、python3.10 和 venv 为例；若由作业调度器管理，在已有的持久分配里运行。安装环境时用与驱动兼容的 CUDA 版 torch 2.10.0；若默认源不是适用的 CUDA 构建，先由管理员安装匹配的固定版本，再按清单补齐依赖，不能放宽版本。

~~~bash
umask 077
sha256sum FAIR-Code-T56-5GPU.zip
test ! -e FAIR-Code-T56-5GPU && unzip -q FAIR-Code-T56-5GPU.zip
cd FAIR-Code-T56-5GPU
sha256sum --quiet -c SHA256SUMS
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__,torch.version.cuda,torch.cuda.device_count())"
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu,temperature.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
df -h .
bash go.sh check
python -B smoke.py
~~~

看到 CHECK_OK 和 SMOKE_OK 再继续。smoke 只用临时合成数据。任何一步失败先停止，不能跳过。建议用同一帐号，在持久会话里分别执行以下命令，每步确认成功。

## 2. 唯一启动入口

~~~bash
tmux new -s fair56
~~~

进入会话后确认仍在解压目录，再执行：

~~~bash
source .venv/bin/activate
MODEL=/absolute/path/to/Meta-Llama-3-8B-Instruct
CARDS=0,1,2,3,4
bash go.sh pre --model "$MODEL"
~~~

**替换**模型绝对路径和五张获准使用的物理卡编号（也支持五个完整 GPU-... UUID 用英文逗号连接）。pre 在 CPU 核验全部分片、模板、原始编码、边界、模型哈希，0 次模型调用，可能需要几分钟。只有看到 PRE_OK 后运行一次：

~~~bash
bash go.sh run --model "$MODEL" --gpus "$CARDS"
~~~

不要用 torchrun 或额外循环。脚本固定每卡单独载入模型、单进程、batch=1，五份并行，不把一个模型跨五卡拆开。按 Ctrl+B 然后 D 离开 tmux，返回用 tmux attach -t fair56。另一终端在同一解压目录运行：

~~~bash
source .venv/bin/activate
bash go.sh status
tail -n 12 results/shard0.log
~~~

## 3. 原始现场、交接和统计边界

已核对 501 在生成之前触发 thermal hold。157 份完整程序、1099 次实际调用保留在负责人侧，含索引 182 的 3 个已完成请求。未生成的旧请求由分片 0 唯一承接，摘要不匹配即停。其他分片可以同时运行，不需要等它。包只带断点请求元数据和本轮需要的 1323 份盲输入，旧预测、真值、模型权重、认证和其他实验不在包内。

| 分片 | 程序 | 表5 | 表6 | 还需逻辑评分 |
|---|---:|---:|---:|---:|
| 0 | 265 | 194 | 120 | 1715 |
| 1 | 265 | 194 | 120 | 1718 |
| 2 | 265 | 194 | 120 | 1718 |
| 3 | 264 | 194 | 120 | 1718 |
| 4 | 264 | 193 | 120 | 1711 |
| 合计 | 1323 | 969 | 600 | 8580 |

- 两表剩余重叠 246 份。每份同卡同顺序处理表5七路和／或表6三路；同一程序中相同编码、类型、种子、长度的调用复用。分卡只用表归属与输入长度。各卡独立预算、日志、收据。逻辑评分数不等于物理模型调用数，后者含草稿和缓存复用影响。
- 保持原 RC1 静态投影（路由已预计算）、R98 适配 Advanced，batch 1、8192 上下文、终评最多 2048、新 token 采样温度 0.6、top_p 0.9、seed=42+原始 index；Lead/Reviewer 贪心最多 128。无执行、分数封顶或 A–J。详见 model_prompts.md。样本按原始 index，不能更改分片或按分数选结果。
- 此为新执行记录，保留原评分协议摘要和原始账本，另记分片及实际设备；并非原机一次性完成。硬件与并发顺序不同，不能保证逐 token 复现。最后由负责人按原顺序重建派生账本、核对 1480 程序、9838 逻辑项和 ≤21574 次实际调用，正式盲态结束前不读标签。

## 4. 异常与回传

- 短时 COOLING 或每片 1 个在途请求属正常。高温或热降频时停止发新请求；等待 180 秒仍未恢复，分片在新请求前以 75 退出，其他分片可继续。检查主控退出状态与各片日志，勿把 SSH 断线当作程序退出。
- **仅手动恢复**：原主控和全部 worker 确实退出、无重复副本、无 STOP、无半行和未决，温度/磁盘/独占条件恢复后，在同目录、同环境、同一卡序执行 `bash go.sh resume --model "$MODEL" --gpus "$CARDS"`。启动器跳过已验收片；完整未验收片仅 CPU 验收；已准入但只跑了一部分的分片必须有 THERMAL_PAUSE、对应暂停记录，且账本哈希和闭合计数完全一致，才可接着生成。若出现 STOP、未决、异常哈希或其他异常退出，原样保留并报告负责人，不尝试再生成。
- 五卡退出后自动逐片以新 CPU 进程做无推理重放；通过才打包。看到 SUFFIX_VERIFIED，将 **results/return-T56-5GPU.tar.gz** 和 RETURN 行 SHA-256 经私有渠道回传。若全部 receipt 已存在且只缺打包可执行 `bash go.sh pack`。这是新增部分验收，不能替代全量合并验收，不输出任何准确率或结论。
