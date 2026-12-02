# 按负载阶段切换策略的 TTFT 实验

本次实验结果见 [comparison.md](comparison.md)，包含分阶段切换与六种固定策略的对照。

复用 TTFT 对照实验的同一份 1140 条请求和时间戳，检验以下组合的总体效果：

| 原 trace 到达时间 | 负载档位 | 生效策略 |
| --- | --- | --- |
| 0–120 秒 | low | shortest-prefill-first |
| 120–240 秒 | medium | HRRN |
| 240 秒以后 | high 及排空阶段 | UniBoost gamma-Ada |

这是预先知道负载阶段边界的实验。是否优于固定策略由实际结果判断，
它还不能证明在线 agent 已能识别负载变化或选择最佳策略。

## 实现范围

使用固定策略实验的 baseline `57f3402f19`，在仓库外复制源码。
唯一的引擎接入是在 `get_next_batch_to_run()` 开头调用
`phased_ttft_policy.maybe_switch_phase()`。原始 baseline 及主开发分支的引擎不变。

计时起点由 benchmark 正式回放生成器发布；启动、warmup 和 flush 均不计入阶段时间。
在原有策略对象上切换原生枚举，继续使用同一个 tree cache 和请求数据。
HRRN 的入队 processed-token 快照原本就由 baseline 对所有请求维护。
进入 UniBoost 时初始化 gamma-Ada，gamma 从 10 开始，随后结束的请求贡献样本。
该轮不从独立 UniBoost 对照运行里导入训练好的参数。

阶段之间保留 waiting、running、未完成 chunk、KV 缓存及 overlap 在途结果。
不会排空请求、重启服务或清理缓存。切换记录在 `switch-events.jsonl`，包括
目标和实际时间、waiting/running 数、chunk、在途结果数及累计 prefill tokens。

保持 GPU 0、模型 Qwen3-0.6B、seed 42、CUDA Graph 和 overlap 开启，
KV 131072 tokens，chunk 4096，max prefill 16384。请求到达速度保持原速。
沿用现有 runner 的温度、频率、内存和 OOM 观测。

## 准备与启动

在宿主机仓库根目录执行：

```bash
python3 experiments/phased_ttft/prepare_phased_ttft_experiment.py
```

命令打印新建的实验目录及容器名，并将目录写入
`/home/hrx/sglang-trace-results/ttft-phased-latest.txt`。
可通过 `--reference`、`--baseline`、`--results` 指定已有结果、baseline 快照与输出目录。
源码校验和、trace 校验和与配置记录在 `experiment-plan.json`。

在输出目录执行：

```bash
bash start_smoke.sh
```

先验证 12 条精确 token 请求，在 3 秒和 6 秒处真实切换三种策略。
确认 smoke 容器退出成功、`smoke/suite-status.json` 为 complete，且三个切换记录存在。
GPU 0 空闲后执行正式实验：

```bash
bash start.sh
```

正式回放大约 6 分钟，再加启动和排空时间。每轮仅执行一次。
若出现异常或超时，保留日志及未完成请求计数，失败结果不进入时延排名。

## 结果

- `runs/phased-ttft/`：动态策略的原始请求、TTFT/TPOT/E2E/ITL 及负载采样。
- `switch-events.jsonl`：实际切换时间与当时状态。
- `comparison/ttft-comparison.md`：将该轮与六种固定策略一起比较，包含总体、
  各负载阶段、请求类型和输入长度分组的平均、P95、P99、最大 TTFT。
- `comparison/comparison.md`：全部时延指标及阶段统计。
- `comparison-runs/`：用于对比的已有固定策略结果副本，原结果不改动。

固定策略与动态策略使用同一轨迹，但不同策略会产生不同的缓存和队列历史。
跨阶段完成的请求仍按原到达阶段归组；动态结果不能用各固定策略的阶段数值拼接。
进入 high 时是否已有积压、UniBoost 的冷启动自适应，都计入本次实际表现。
