# TTFT 调度对照

目标是降低平均 TTFT，并检查 P95、P99、最大 TTFT 及长请求的等待情况。
TPOT、E2E、ITL 继续记录。每个策略先跑一轮：FCFS、LPM、LOF、
shortest-prefill-first、HRRN、自适应 UniBoost。

统一使用 baseline `57f3402f19`、GPU 0、Qwen3-0.6B、seed 42。
CUDA Graph 和 overlap 开启；KV 131072 tokens，chunk 4096，max prefill 16384。
实验脚本不修改引擎代码。每个策略重启服务，开始前等待 GPU 温度降到 55℃ 以下；
执行期间记录温度、SM 频率和热降频状态。
同时记录宿主机可用内存、swap 和 OOM 计数；回放期间计数增加的轮次保留原始数据，
标记为 `host_oom`，从 TTFT 对比中排除。校准期间出现 OOM 则停止后续实验。

## 负载

先将 240 条请求同时发给 FCFS，测量这批请求的完成吞吐，作为到达率参考值。
这是有限批次校准，包含冷启动缓存及排空成本，不代表已经测定稳态容量。

随后生成一份固定 trace，连续三个阶段，每段默认 120 秒：

| 到达档位 | 相对参考吞吐 | 意义 |
| --- | ---: | --- |
| low | 0.5 倍 | 较低到达率 |
| medium | 0.9 倍 | 接近校准参考值 |
| high | 1.25 倍 | 更高到达率 |

各阶段使用相同请求构成，连续到达，没有人为安排周期性的排空间隙。
实际请求数取 20 的倍数，以固定各类占比。以实测 waiting 和 KV 使用率判断
负载程度；如果 high 仍没有排队，说明下一轮需要提高到达率。

| 请求类型 | 占比 | 输入 |
| --- | ---: | --- |
| cold-short | 65% | 无共享前缀，256/512/1024 tokens |
| cold-long | 10% | 无共享前缀，16384/24576 tokens |
| shared-long | 20% | 共享 8192-token 前缀，独有后缀 4096/8192 |
| shared-short | 5% | 共享 8192-token 前缀，独有后缀 128/512 |

8 个热点组采用 Zipf 权重。shared-long 可以命中很多缓存，但剩余 prefill
仍然比 cold-short 长，以覆盖缓存复用与短计算之间的取舍。
冷请求及共享后缀使用唯一标记，跨阶段不会把上阶段的冷请求完整缓存后再次发送。
输出长度各自独立选择 64/128，固定输出长度且忽略 EOS。

三阶段之间保留缓存、running 和 waiting；按到达阶段统计时延。
最后一条到达后等待所有请求完成，不截断高负载阶段积压的长请求。
每策略使用完全相同的 token IDs、时间戳及输出长度。

## 自动执行

在已验证依赖的容器中，将 baseline 的 Python 目录设为 `PYTHONPATH`，
将本目录脚本放在 `/experiment/tools`。输出目录准备 `experiment-plan.json`，
其中 `source_hashes` 使用相对 baseline 根目录的文件路径：

```json
{
  "source_commit": "57f3402f19944d43c6bc9d772936d2c6d6696555",
  "source_hashes": {
    "python/sglang/srt/managers/scheduler.py": "94c23ae38e0a43daa44f2cf314e2e75f219f26567b49820021fdc04357dcfc4c",
    "python/sglang/srt/managers/schedule_policy.py": "a94c0068be304688b873465873931cb238a2e2f72f58644b39a2794b5295f5d5"
  }
}
```

```bash
python /experiment/tools/run_ttft_suite.py \
  --engine-source /experiment/source/python \
  --model /models/Qwen3-0.6B \
  --output-dir /experiment \
  --physical-gpu 0 \
  --gpu-uuid GPU-48af1e6f-1081-f4d7-c7bb-0c5257f77deb
```

默认服务位于容器内部 30000 端口，容器只暴露物理 GPU 0。输出目录需新建。
生成参数、校准结果、原始请求、负载采样及日志都保存在该目录。
若 180 秒没有任何请求完成，记录该轮失败、停止其进程并保留日志。
失败轮不进入成功轮的时延对比。

## 单独生成与汇总

已测得参考吞吐后，可在宿主机生成数据；只需要 Python 标准库及本地 tokenizer：

```bash
python test/manual/schedule_policy_switch/build_ttft_trace.py \
  --model-path /home/hrx/huggingface/Qwen3-0.6B \
  --reference-rps 8 \
  --output-dir /home/hrx/datasets/regime_shift/ttft_example
```

这里的 8 仅为命令示例，实际实验使用 FCFS 校准结果。
回放仍使用 `run_trace_benchmark.py --trace-format token-ids`。

```bash
python test/manual/schedule_policy_switch/summarize_ttft_benchmark.py \
  /experiment/runs \
  --manifest /experiment/workload/manifest.json \
  --gpu-samples /experiment/gpu-samples.jsonl \
  --output-dir /experiment/comparison
```

`ttft-comparison.md` 显示总体和各档位的平均、P95、P99、最大 TTFT，
再按请求类型、原始输入长度、实际未命中 token 数分别统计。
`ttft_cohorts.csv` 保留这些分组的全部指标；`queue_pressure.csv` 记录实测压力。
`comparison.md` 和其他 CSV 保留 TPOT、E2E、ITL 及实际时间段内的活动统计。

各表展示样本数。少于 100 条请求的组，其 P99 很接近最大值，单轮只作初步观察。
未命中长度是客户端输入长度减缓存命中数的近似，不能当作精确执行时间。
SPF 还包含 chunk prefill 预算预留行为，比较的是整个原生策略的效果。
若某策略平均 TTFT 最低，但长请求 P99 或最大 TTFT 明显变差，应明确列出这项取舍。
不预设不同阶段必须由不同策略获胜。

数据及实验产物保存在仓库外；Git 中只保留脚本与说明。
