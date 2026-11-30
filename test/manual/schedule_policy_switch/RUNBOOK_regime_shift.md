# 三阶段合成轨迹

这份合成数据用于验证工作负载变化时调度排序及热切换的表现。
固定 seed、时间戳、实际 token IDs、输出长度和前缀关系，不依赖外部业务数据。
它不是 Mooncake、Azure 或 BurstGPT 的原始流量，不能预先断言哪种策略获胜。

## 已生成的数据

宿主机：`/home/hrx/datasets/regime_shift/three_phase_v1/`。

- `trace.jsonl`：全部请求，可直接按时间戳连续回放。
- `manifest.json`：生成参数、tokenizer 校验和、各阶段长度分布和到达工作量。
- `README.md`：本份数据的统计摘要。

| 阶段 | 到达区间 | 默认请求率 | 请求构成 |
| --- | --- | ---: | --- |
| A | 0–5 分钟 | 6/s | 80% 热前缀请求：8 个 Zipf 热点组，每组共享 4096 tokens、独有后缀 128/256/512；20% 冷输入 8192。输出 64/128。约每 3 秒成批到达。 |
| B | 5–10 分钟 | 4/s | 80% 输入 256/512/1024，20% 输入 8192/16384；输出 16/32/64。每 20 秒前 4 秒承载约 80% 请求。 |
| C | 10–15 分钟 | 2/s | 输入 512/1024/2048；50% 输出 128，50% 输出 2048。连续到达，增加 decode 工作量。 |

A 的热点组首 token 互不相同，同组前缀完全一致，独有后缀的首 token 唯一。
冷请求及 B/C 请求的首 token 在本份 trace 中均唯一，所以不会意外共享前缀。
采样 token IDs 来自模型本地 tokenizer 的普通词表，不包含特殊 token。
长度是实际发送的列表长度，不经过文本编码或 chat template 重新分词。
合成输入只控制服务工作量，不用于评价回答的语义质量。

## 重新生成

在宿主机仓库根目录执行，只需要 Python 标准库：

```bash
python3 test/manual/schedule_policy_switch/build_regime_shift_trace.py \
  --model-path /home/hrx/huggingface/Qwen3-0.6B \
  --output-dir /home/hrx/datasets/regime_shift/three_phase_v2 \
  --seed 42 \
  --phase-seconds 300 \
  --rates 6 4 2
```

输出目录必须是新目录。相同 tokenizer 和参数会生成相同的 trace 校验和。
`--rates` 控制 A/B/C 的平均请求率；`--prefix-groups`、`--prefix-tokens`
控制 A 的共享前缀。默认每段 300 秒，总计 3600 条请求。
这些请求率是初始负载参数，仍需实测校准排队、缓存和 KV 压力。

## 回放

将宿主机 `/home/hrx/datasets/regime_shift` 挂载为容器内 `/datasets/regime_shift`。
使用包含当前手动测试脚本的源码目录。服务继续采用此前的模型及 KV 配置，
CUDA Graph 和 overlap 默认开启：

```bash
bash test/manual/schedule_policy_switch/start_trace_benchmark_server.sh \
  fcfs /models/Qwen3-0.6B --random-seed 42
```

在另一个终端、同一容器内执行：

```bash
python test/manual/schedule_policy_switch/run_trace_benchmark.py \
  --policy fcfs \
  --model /models/Qwen3-0.6B \
  --trace /datasets/regime_shift/three_phase_v1/trace.jsonl \
  --trace-format token-ids \
  --slowdown-factor 1.0 \
  --window-seconds 300 \
  --output-dir /tmp/regime-results/fcfs
```

**必须指定 `--trace-format token-ids`**，以直接发送数据中的 `input_ids`。
客户端复用 serving benchmark 的发送、流式计时和 warmup/flush 流程，
只替换 Mooncake 的文本合成生成器。启动时有 3 条简短文本 warmup，之后 flush
一次缓存；正式测量的全部请求均使用 trace 中的精确 token IDs。
输出使用 `ignore_eos=True` 固定长度，实际输入/输出长度不符会计作失败。
`--num-prompts 12` 可只发送开头 12 条，用于连接和数据格式检查；它只覆盖 A。

单轮连续跑完 A/B/C，阶段边界不重启、不 flush、不排空在途请求。
每个固定策略都从新启动的服务开始回放同一文件，固定服务端 seed。
请求记录包含 `phase`、`request_class`、`prefix_group`，可分析各阶段及长短请求。
最后一条请求到达后继续等待所有请求完成。

现有分阶段 `phased-spf` 实验按 20/50 分钟切换，它不对应本数据的 5/10 分钟边界。
若后续试验动态切换，应另外配置控制逻辑，并让固定策略和动态策略使用相同 trace。

## 汇总与校准

```bash
python test/manual/schedule_policy_switch/summarize_trace_benchmark.py \
  /tmp/regime-results \
  --window-seconds 300 \
  --output-dir /tmp/regime-results/comparison
```

多个策略完成后，也可以把结果根目录传给同一个脚本，生成总体及三个到达窗口
的平均、P95、P99 TTFT/TPOT/E2E、ITL 和运行窗口负载。

先确认 A 的实际缓存命中较高、B 的缓存命中接近零，C 的输出工作量显著增加。
根据 `/v1/loads` 采样中的 running/waiting、KV token usage 和服务端日志，
调整 `--rates` 后重新生成，固定最终数据再比较不同策略。

C **不保证发生抢占**。固定输出预算和现有 KV 准入可能把压力转化为 waiting 排队。
需配合服务端日志或 `/metrics` 的 `sglang:num_retracted_requests_total` 确认真实
retract 次数。不要为了制造抢占只针对某个策略改变 KV 容量或准入参数。

阶段指标按请求到达时间归属，即使完成跨越边界也保留在原阶段。
切换附近还应关注实际时间窗口内的 TPOT/ITL、未完成请求和队列积压，
避免把截断的请求或跨阶段成本从结果中漏掉。
生成 trace 和实验产物保存在仓库外；Git 中保存生成脚本和运行说明即可。
