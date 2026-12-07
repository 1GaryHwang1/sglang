# SGLang 在线调优原型

从仓库根目录在宿主机运行。控制器用 Python 标准库驱动 Docker 中的一张 GPU，GPT 模式通过宿主机的 `requests` 发送 API 请求。实验连续注入 A、B 各 12 分钟。启动时使用 Milestone 1 镜像、Qwen3-0.6B、Python radix tree core 和 65,536-token KV 池。服务先以旋钮上限启动并预热，清缓存后切到 FCFS / 4096，再开始计时。

```bash
python3 -m unittest -v experiments.online_tuner.test_online_tuner
python3 -m experiments.online_tuner.smoke --agent-mode mock --gpu 0
```

在宿主机的 `~/.config/sglang-online-tuner/openai.ini` 中填写以下两项，同名环境变量优先。兼容服务填写它提供的 API 根地址，控制器会自动追加 `/chat/completions`。可用 `--model` 或 `OPENAI_MODEL` 选择模型。

```ini
[openai]
OPENAI_API_KEY =
OPENAI_BASE_URL = https://api.openai.com/v1
```

```bash
python3 -m experiments.online_tuner.smoke --agent-mode gpt --gpu 0
```

默认 ITL SLO 为 120 ms，严格档可用 `--slo-ms 60`。入口侧窗口默认 180 秒，`--entry-window` 支持 180–300 秒，`--theta-trigger` 接受 6 个尺度。默认至少需要 2 条到达才能计算到达间隔，样本不足时入口侧延长至 300 秒。试运行固定 15 秒 burn-in 和 105 秒计分。

| 模块 | 职责 |
|---|---|
| `smoke.py`、`server.py` | 生成带精确 ID 的流量，拉起服务，预热与清缓存，切换 6 个旋钮 |
| `traffic.py`、`engine_observer.py` | 记录逐 token SSE，抓取 Prometheus 和 load snapshot，采集请求入队、抢占、结束的 RID |
| `observation.py` | 维护 300 秒滚动前缀树，按外生到达和引擎遥测生成 W、E，按首 token 右截断，合并 ABA 原始样本 |
| `deb.py` | 三项 Wilson 护栏、Deb 三层验收与冻结请求的尾追边界，A/A 重算共用 |
| `controller.py`、`agent.py` | 双触发、热切、熔断、回退、验收，检验预测方向，检索相同 SLO 的 Top-K 历史 |
| `report.py` | 核对 trace、SSE 与生命周期的 RID 集合，导出按实际配置标注的窗口 CSV 和实验报告 |

原型把“基本无排队”取为平均 waiting < 1。Tier 1 将 waiting 末三分之一均值与首三分之一均值比较，同时要求超过旧基线；抢占骤增按事件速率判断，15 秒超过 3 次且超过基线速率 3 倍。回退后观察 30 秒，核对同等外生负载、队列、J₂ 和灾难信号。一次回合最多尝试 3 次。综合违约严重度显著下降后，控制器将候选保留为回合内新基线，并在剩余预算内继续寻找全合规配置。Degraded Hold 默认 15 分钟；提前唤醒需要连续两个 120 秒护栏窗发生外生漂移，或当前 J₂ 超出保持基线的 1.5 倍。方向预测的“持平”使用 5% 相对容差，命中率与平均队列长度另有 0.01、0.2 的绝对容差。这些工程阈值可在 `controller.py` 和 `agent.py` 中查看。

每次运行的 `launch-1.json` 保存实际启动命令。`traces/stream.jsonl` 与 `responses.jsonl` 通过 RID 关联，后者包括到达、每个 token 和结束的相对时间。`windows.csv` 中的首 token cohort 按到达时间冻结，ITL 按后一个 token 的时间归窗，`ret` 是窗口内被抢占的唯一 RID 数除以窗口内存活的唯一 RID 数。每个有效窗记录实际完成输出的样本量。窗口 J₂ 使用该次读数时已知的首 token 或等待下界。

默认运行目录位于 `/home/hrx/sglang-trace-results/online-tuner-<timestamp>/`。本轮 Agent 输入输出、历史、黑名单和事件时间线分别保存在 `agent.jsonl`、`history.jsonl`、`blacklist.jsonl`、`events.jsonl`。默认每次实验仅读写本轮结果目录。跨运行复用时显式指定 `--state-dir`，共享目录按 `gpt/` 和 `mock/` 分开保存。旧版无模式标记的记录仅供复盘。历史中的 `accepted` 表示控制器采纳候选，`after_breaches` 和 `after_metrics` 描述实测结果，`prediction_all_matched` 记录预测方向是否全部吻合。使用以下命令可从原始数据重新核验并生成报告。

```bash
python3 -m experiments.online_tuner.report /path/to/online-tuner-run
```
