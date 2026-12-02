# 五分钟窗口策略盲测

设计者只收到上一窗口的请求分布、首 token 延迟、待处理数量、当前策略和事先给定的评分目标。实验让一个独立 agent 提交一个排序函数，将源码哈希锁定，然后在下一窗口与继续运行 FCFS 的对照组比较。

## 首次 GPU 实测

每组 3,000 个请求均完成并生成了指定数量的 token。下表只统计后五分钟到达的 1,200 个请求。

观察窗口和评分窗口恰好位于负载变化的两侧。前五分钟是阶段 A（6 请求/秒，80% 热前缀请求），后五分钟是阶段 B（4 请求/秒，80% 短输入、20% 长输入，周期性突发）。因此本轮衡量的是看过 A 后提出的策略在 B 上的表现。要检验 agent 根据已经显现的新负载调整策略，需要在 B 内连续设置观察窗口和评分窗口。

| 指标 | 继续 FCFS | 切换到候选策略 |
| --- | ---: | ---: |
| 平均 TTFT | 1.933 s | 1.230 s |
| P95 TTFT | 5.319 s | 5.273 s |
| P99 TTFT | 6.147 s | 6.094 s |
| 最大 TTFT | 6.914 s | 6.844 s |
| TTFT 超过 5 s | 99/1,200（8.25%） | 79/1,200（6.58%） |
| 平均端到端延迟 | 4.466 s | 4.205 s |

两组都超过了 1% 的超时率目标。候选策略将超时率降低了 1.67 个百分点，超过预设的 1 个百分点胜出门槛，平均 TTFT 降低了 36.4%。在后五分钟的 960 个短输入请求上，平均 TTFT 从 1.850 s 降至 1.002 s，超时数从 74 降至 54。240 个长输入请求的平均 TTFT 从 2.262 s 降至 2.140 s，两组均有 25 个超时。

候选策略每次从最早入队的 32 个请求中选择。入队时间比队列最新请求早至少 1.5 s 的请求保留 FCFS 优先权，其余按未命中前缀缓存的输入 token 数从少到多排序。两组切换前均运行 FCFS，平均 TTFT 分别为 0.740 s 和 0.727 s。这次实测覆盖一个后续窗口、一个候选和两张同型号卡，尚未交叉换卡重复。历史窗口信息相对于仅提供任务说明的增益仍待验证。

## 实验口径

- 轨迹使用 `three_phase_v1/trace.jsonl` 的前 600 秒，按原始时间发送精确 token ID。前 300 秒的 1,800 条请求在两组上都走 FCFS，形成各自的真实缓存和未完成队列。
- 设计者的历史观察从此前同一轨迹的 FCFS 客户端日志以 `observe.py` 重建。以客户端发送和首 token 的时刻近似引擎事件，首 token 到达后才把缓存匹配计入已知。输入保存在 `agent_input.json`，任务说明见 `designer_prompt.md`。
- 设计者没有访问文件、后续轨迹、模拟器或其他策略结果。它可以保留 FCFS。候选 `candidate.py` 的 SHA-256 为 `3ff54e6a2334e15a55b69532276acb22026e7eed79e818585581d48003c4a095`。
- 阈值在生成候选之前确定。必须全部成功并生成指定数量的 token。TTFT 超过 5 秒的请求占比最多为 1%。只有一组达标时选该组。两组都达标时，候选需要将平均 TTFT 降低至少 5%。两组都超标时，候选需要将超时率降低至少 1 个百分点。
- 第 300 秒实验组切换到候选，对照组执行 FCFS 到 FCFS 的同接口调用。评分包括计划到达时刻在 [300, 600) 秒的全部请求，等待它们全部完成。TTFT 从客户端提交请求到流中首个含生成 token 的事件。
- 两张 RTX 3090 Ti 并行运行一对实验，GPU 0 对照、GPU 1 候选。各运行一个独立的 Qwen3-0.6B 服务，启用 overlap 和 CUDA Graph。正式轮次开始时两组均预热并清空缓存。首次尝试在切换前两组 HTTP 连接均中断，正式轮次使用独立连接完整重跑。

## 重放

在包含本分支 SGLang 和模型的环境中启动两个独立服务。以下为单个容器内的命令。两组使用相同配置，启动后运行各自的客户端。

```bash
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
export SGLANG_RUST_BUILD_MODE=never
python -m sglang.launch_server --model-path /models/Qwen3-0.6B \
  --host 127.0.0.1 --port 30000 --schedule-policy fcfs \
  --mem-fraction-static 0.704 --max-total-tokens 131072 \
  --chunked-prefill-size 4096 --max-prefill-tokens 16384 \
  --enable-metrics --load-snapshot-publish-interval 1 --random-seed 42
```

从实验目录运行。候选脚本路径须在该服务容器中可读。每次回放使用新的输出路径，且服务从 FCFS 启动。

```bash
# 对照组客户端
python replay.py /trace/trace.jsonl /trial/control.jsonl

# 实验组客户端，在另一个容器中执行
python replay.py /trace/trace.jsonl /trial/candidate.jsonl --candidate "$PWD/candidate.py"

# 所有请求完成后，在可读取两组日志的环境中评分
python score.py /trace/trace.jsonl /trial/control.jsonl /trial/candidate.jsonl
```

## 十分钟同负载的在线决策实验

两个实例从空缓存和 FCFS 开始，接收同一条连续的 mixed-prefill 轨迹。每 20 秒的头 4 秒集中约 80% 的到达，输入长度和到达时间都在整条轨迹内采样。前五分钟 1,202 个请求（960 短、242 长），后五分钟 1,198 个请求（960 短、238 长）。负载变化视为发生在第 0 秒。

第 300 秒实验组的窗口内观测到 1,200 个首 token，另有 2 个请求仍在等待。已知前缀命中率均为零。P95 TTFT 为 5.133 s。agent 选择切换，按入队时间加长度偏移排序，偏移为 `min(3, max(0, input_tokens - 1024) / 3072)` 秒。这个值仅用于排序。第 362.743 秒确认切换。

| 后五分钟的指标 | 继续 FCFS | agent 决策 | 切换到内置 SPF |
| --- | ---: | ---: | ---: |
| 平均 TTFT | 1.895 s | 1.125 s | 0.624 s |
| P95 TTFT | 5.658 s | 4.412 s | 2.670 s |
| P99 TTFT | 8.261 s | 5.782 s | 6.121 s |
| 最大 TTFT | 9.031 s | 8.783 s | 9.003 s |
| TTFT 超过 5 s | 95/1,198（7.93%） | 31/1,198（2.59%） | 30/1,198（2.50%） |
| 其中短请求超时（共 960 条） | 72 | 11 | 0 |
| 其中长请求超时（共 238 条） | 23 | 20 | 30 |
| 平均端到端延迟 | 4.355 s | 3.895 s | 3.695 s |

每组的 2,400 个请求全部成功，ID、计划到达时间和输出 token 数均已核对。agent 和 SPF 的超时率分别比 FCFS 低 5.34 和 5.43 个百分点。三组均超过 1% 的目标，SPF 与 agent 只相差一个超时请求（0.083 个百分点），两者均未达到预设的 1 个百分点胜出门槛。

SPF 在第 300.335 秒确认切换，agent 在第 362.743 秒确认切换。仅比较后一次确认后到达的同一批 903 个请求，FCFS、agent、SPF 的平均 TTFT 分别为 1.722、0.746、0.582 s，超过 5 s 的请求分别为 81、18、20 个。

三组各运行一次。对照组用 GPU 0，agent 和补跑的 SPF 分两次用 GPU 1。前五分钟都使用 FCFS，平均 TTFT 分别为 1.789、1.773 和 1.771 s。FCFS 和 SPF 组在第 300 秒的接口确认期间都暂缓发送了 4 个请求，最长约 0.35 s。SPF 的逐请求日志和三组评分保存在 `~/sglang-trace-results/stable-window-RPu9G5w8/spf-WQw6iWqm/`。

对照组沿用上述 FCFS 命令。实验组在一个新的可写目录中运行：

```bash
python replay.py /trace/steady.jsonl /trial/candidate.jsonl --live-dir /trial
```

在从 FCFS 启动的独立服务上补跑内置 SPF。

```bash
python replay.py /trace/steady.jsonl /trial/spf.jsonl --builtin-policy shortest-prefill-first
```

第 300 秒，客户端将当时已经观察到的到达、首 token、缓存命中和仍在等待的请求汇总为 `/trial/agent_input.json`。独立 agent 根据这份窗口摘要选择保留 FCFS 或提交一个排序函数。提交时先保存候选代码到 `/trial/candidate.py`，再以原子重命名发布 `/trial/decision.json`，内容如 `{"policy":"window_candidate"}`。保留 FCFS 时只需写入 `{"policy":"fcfs"}`。实验组在决策和注册期间持续按轨迹发送请求，评分覆盖整个后五分钟。

要生成本轮轨迹，运行 `test/manual/schedule_policy_switch/build_regime_shift_trace.py`，参数为 `--seed 2601 --phase-seconds 600 --rates 0.02 4 0.02`，并提供模型和输出目录。只保留 `phase == "B"` 的行，把每行的 `timestamp` 减去 600000 毫秒。所有请求使用不同的首 token。

## 随服务运行五分钟影子评估

在服务能导入的模块里定义一个同步的本地函数。例如把下面的函数保存在容器内的 `/trial/proposer.py`。回调收到窗口实测摘要、同窗模拟的 FCFS 和当前策略指标、主指标与约束。返回空列表表示本轮没有候选。多个候选可以是模拟器内置策略名，也可以是可导入的无状态排序函数，如 `my_policies:rank`。

```python
def propose(state):
    return ["shortest-prefill-first"]
```

将以下配置保存为 `/trial/shadow.json`。耗时配置需与模型及硬件匹配，KV 容量、prefill 预算、并发上限、页大小和淘汰策略取自当前服务。

```json
{
  "proposer": "proposer:propose",
  "timing_profile": "qwen3-0.6b-rtx3090ti-prefill-decode",
  "min_gain_pct": 5,
  "result_path": "/trial/shadow.jsonl"
}
```

在原有启动命令前设置这两个环境变量，确保输出目录可写。

```bash
export PYTHONPATH="/trial${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_SCHEDULING_SHADOW_CONFIG=/trial/shadow.json
```

每个非空、策略可归属的五分钟窗口关闭后，独立进程先模拟参照策略，再调用提议函数，最后模拟候选并沿用离线筛选规则。JSONL 每行记录线上观测、模拟结果、建议策略、每个候选越线的指标，以及从关窗到得出建议的秒数 `since_window_close_s`。空窗及策略混用窗记录跳过原因。线上继续执行当前策略。`SGLANG_SCHEDULING_AGENT_CALLBACK` 仍可单独用于接收原始窗口摘要。

这版用于单副本、常规文本生成、设备 radix cache 和 prefill 优先的有限时长实验。模拟器从服务启动起重建执行历史，因此评估进程保存的 token 数和重建成本会随实验时长增长。仍在生成或排队的请求按关窗时已知的 `max_new_tokens` 估计，报告中的 `estimated_output_lengths` 给出数量。逐请求的 token 序列和到达时间仅供模拟器使用。手工切换到模拟器支持的内置策略后，后续窗口会回放切换历史。单独运行影子模式时，历史中遇到通过文件注册的策略会记录跳过原因。下节的在线模式还支持按实际注册版本回放无状态排序函数。若后台进程退出或积压至两个待处理窗口仍无法接收下一窗，调度器记录错误并停止本次影子评估。

## 开启在线热切换和回退

沿用上面的 `SGLANG_SCHEDULING_SHADOW_CONFIG`。在 JSON 顶层增加 `online` 即启用实际切换，省略该字段时只记录影子建议。首版用于 TP、PP、DP 均为 1 的 HTTP 实例。窗口标识和上一版本由该实例的 scheduler 持有，多个 TP rank 的条件式切换还需要跨 rank 协调。

```json
{
  "proposer": "proposer:propose",
  "timing_profile": "qwen3-0.6b-rtx3090ti-prefill-decode",
  "min_gain_pct": 5,
  "result_path": "/trial/online.jsonl",
  "online": {
    "control_url": "http://127.0.0.1:30000",
    "rollback": "proposer:rollback"
  }
}
```

`control_url` 填当前实例从容器内部可访问的地址。服务启用鉴权时，可在 `online.api_key_env` 填保存控制接口令牌的环境变量名。输出目录由后台进程写入，scheduler 需要能访问同一路径。

提议函数可以返回已安装且模拟器支持的内置策略，也可以返回 `my_policies:rank` 形式的无状态排序函数。后台进程固定排序入口文件的内容，模拟通过筛选后，用同一份源码调用注册和切换接口。注册名按函数引用和源码生成，同一个版本可再次使用。外部库沿用服务环境。当前线上策略的文件版本可以重建时，后续窗口也能回放其历史。注册源码已被改写且缺少对应版本、或使用自定义生命周期 hook 时，报告会记录回放限制。

`rollback(state)` 是可选的同步本地回调。引擎保留切换前的策略版本，从生效后的第一个完整五分钟窗口开始检查。在切换所在的窗口仍记录整窗实测，以及生效后到达、窗内产生首 token 的请求表现。回调收到 `observed`、`post_switch` 和 `previous_policy`。返回非空原因字符串即回退，返回 `None` 则继续正常筛选。例如可把服务已约定的 P99 上限通过环境变量传入回调。

```python
import os

def rollback(state):
    limit_ms = float(os.environ["SERVICE_TTFT_P99_MS"])
    actual_ms = state["post_switch"]["ttft"]["p99_ms"]
    if actual_ms > limit_ms:
        return f"P99 TTFT {actual_ms:.1f} ms exceeded {limit_ms:.1f} ms"
    return None
```

`application.action` 给出 `keep`、`switch`、`rollback` 或 `unconfirmed`。控制请求收到服务确认后才记录成功。开启下一窗口或人工切到别的策略时，之前的窗口标识立即失效。`confirmed_after_close_s` 包含模拟、提议、注册和切换的耗时。下一份报告中 `policy_changes[].offset_s` 是 scheduler 记录的实际生效时刻，相对于该窗口起点。
