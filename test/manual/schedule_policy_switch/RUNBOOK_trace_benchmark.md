# Mooncake 完整轨迹：五种调度策略的总体与分段对照

比较 `lpm`、`lof`、`fcfs`、`shortest-prefill-first`、`hrrn`。
脚本也接受 `shortest_prefill_first`，会转换成服务端使用的连字符名称。

每个策略使用新启动的服务，完整回放同一份 trace，整轮固定策略。
默认按原速到达，分段期间保留缓存、running batch 和积压状态。
本地 conversation trace 共 12,031 条请求，到达阶段约 58 分 57 秒；
五种策略各一次至少约五小时，此外还有启动、预热及末尾处理时间。

## 文件

- `start_trace_benchmark_server.sh`：启动指定策略的服务。
- `run_trace_benchmark.py`：复用 SGLang 原有 serving benchmark，额外记录逐请求时间和负载采样。
- `summarize_trace_benchmark.py`：使用 Python 标准库生成总体及时间分段统计。

只新增手动测试文件，不修改引擎或原生 benchmark 源码。生成结果建议保存在 `/tmp` 或仓库外。

## 1. 准备环境

### 启动开发容器（在宿主机执行）

如果已经有包含源码、模型和 trace 的开发容器，可以直接使用现有容器，跳到后面的容器内配置。
需要新建容器时，下面的例子使用宿主机 GPU 1；容器内使用编号 `0`：

```bash
cd /home/hrx/sglang
mkdir -p /home/hrx/sglang-trace-results

docker run -it --rm \
  --name sglang-trace-bench \
  --gpus all \
  --ipc=host \
  -p 30000:30000 \
  -v "$PWD":/sgl-workspace/sglang \
  -v /home/hrx/huggingface/Qwen3-0.6B:/models/Qwen3-0.6B:ro \
  -v /home/hrx/datasets/mooncake:/datasets/mooncake:ro \
  -v /home/hrx/sglang-trace-results:/tmp/sglang-trace-full \
  -e PYTHONPATH=/sgl-workspace/sglang/python \
  -w /sgl-workspace/sglang \
  lmsysorg/sglang:latest bash
```

要使用宿主机 GPU 0，将 `--gpus device=1` 改成 `--gpus device=0`。
结果目录已经挂载到宿主机 `/home/hrx/sglang-trace-results`，退出并删除容器后结果仍然保留。
如果使用现有容器，也应将正式结果保存到它已有的宿主机挂载目录。

第二个宿主机终端进入同一个容器，用于运行客户端：

```bash
docker exec -it sglang-trace-bench bash
```

### 容器内配置

以下命令在有 GPU、SGLang 依赖和源码的开发容器内执行，并从仓库根目录开始：

```bash
cd /sgl-workspace/sglang

export MODEL_PATH=/models/Qwen3-0.6B
export TRACE_PATH=/datasets/mooncake/conversation_trace.jsonl
export RESULT_ROOT=/tmp/sglang-trace-full
```

路径按实际挂载修改。服务器和客户端都应使用本仓库的 Python 包：

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
```

在两个终端中分别设置这些变量。选择一张空闲 GPU；同一张 GPU 上不要同时运行其他推理或 benchmark。
若容器只暴露一张 GPU，其容器内编号通常为 `0`。

默认服务配置：单实例、CUDA Graph 和 overlap 均按框架默认启用、
KV 容量 131072 tokens、chunked prefill 4096、max-prefill-tokens 16384。
保留前缀缓存，不限制 max-running-requests，不启用 mixed chunk。
无需额外传入启用参数；五种策略使用相同的 CUDA Graph 和 overlap 配置。

启动脚本的第三个参数起会追加到服务器参数中，可用于统一调整配置。
例如所有策略都使用 `--prefill-decode-interval 1`；不要只为某一个策略修改。

### 完整服务启动命令

启动脚本展开后对应下面的命令。以 LPM 为例，在容器的服务端终端执行：

```bash
cd /sgl-workspace/sglang
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
unset SGLANG_SCHEDULE_SWITCH_TRACE

python -m sglang.launch_server \
  --model-path /models/Qwen3-0.6B \
  --host 0.0.0.0 \
  --port 30000 \
  --schedule-policy lpm \
  --mem-fraction-static 0.704 \
  --max-total-tokens 131072 \
  --chunked-prefill-size 4096 \
  --max-prefill-tokens 16384 \
  --enable-metrics \
  --load-snapshot-publish-interval 1
```

也可以使用等价的简写：

```bash
CUDA_VISIBLE_DEVICES=0 bash test/manual/schedule_policy_switch/start_trace_benchmark_server.sh \
  lpm /models/Qwen3-0.6B
```

每轮只改变 `--schedule-policy`（或脚本的第一个参数）：
`lpm`、`lof`、`fcfs`、`shortest-prefill-first`、`hrrn`。
运行完整命令或脚本其中一种，等服务 ready 后，再去另一个终端运行对应客户端。

## 2. 先做小规模检查

终端 A 启动 FCFS，并等日志出现服务器 ready：

```bash
CUDA_VISIBLE_DEVICES=0 bash test/manual/schedule_policy_switch/start_trace_benchmark_server.sh \
  fcfs "$MODEL_PATH"
```

终端 B 回放前 30 条，按原始时间到达，将统计窗口缩小到 10 秒：

```bash
python test/manual/schedule_policy_switch/run_trace_benchmark.py \
  --policy fcfs \
  --model "$MODEL_PATH" \
  --trace "$TRACE_PATH" \
  --num-prompts 30 \
  --window-seconds 10 \
  --output-dir /tmp/sglang-trace-smoke/fcfs

python test/manual/schedule_policy_switch/summarize_trace_benchmark.py \
  /tmp/sglang-trace-smoke
```

检查 `run.json` 中 `status=complete`、成功数为 30，
以及 `comparison/comparison.md` 和 CSV 都已生成。
结果目录必须是新目录，重复测试请换目录名。

## 3. 完整回放一个策略

小规模检查结束后，在终端 A 用 Ctrl+C 结束服务，等待所有服务子进程退出，再重新启动。
以下以 LPM 为例。

终端 A：

```bash
CUDA_VISIBLE_DEVICES=0 bash test/manual/schedule_policy_switch/start_trace_benchmark_server.sh \
  lpm "$MODEL_PATH"
```

终端 B，在服务 ready 后运行：

```bash
set -o pipefail
mkdir -p "$RESULT_ROOT"

python test/manual/schedule_policy_switch/run_trace_benchmark.py \
  --policy lpm \
  --model "$MODEL_PATH" \
  --trace "$TRACE_PATH" \
  --slowdown-factor 1.0 \
  --window-seconds 600 \
  --output-dir "$RESULT_ROOT/lpm" \
  2>&1 | tee "$RESULT_ROOT/lpm-client.log"
```

不传 `--num-prompts` 表示使用整份 trace。`--slowdown-factor 1.0` 是原速，
`0.1` 会把到达间隔缩短到十分之一。正式对照中的全部策略必须使用相同倍率。
记录脚本不设置客户端并发上限，流量按 trace 时间到达。

客户端每完成 100 条会打印进度。到达阶段结束后会继续等待所有请求完成。
默认每 5 秒保存一次 `/v1/loads` 快照，包括 core、memory、queues。
可以统一使用 `--load-sample-interval 10` 降低采样频率。

记录脚本检查服务端策略和空闲状态，不会切换策略。客户端报错或按 Ctrl+C 中断时，
已完成请求的记录仍然保留，`run.json` 会标记为 `incomplete`；下次测试先重启服务并换一个结果目录。

## 4. 依次运行其余策略

每轮客户端正常退出之后，停止服务器、等待子进程退出，再用下一个策略重启。
重复第 3 步，将服务端与客户端的策略名、输出子目录一起替换：

| 轮次 | 服务端/客户端策略参数 | 输出子目录 |
| --- | --- | --- |
| 1 | `lpm` | `$RESULT_ROOT/lpm` |
| 2 | `lof` | `$RESULT_ROOT/lof` |
| 3 | `fcfs` | `$RESULT_ROOT/fcfs` |
| 4 | `shortest-prefill-first` | `$RESULT_ROOT/shortest-prefill-first` |
| 5 | `hrrn` | `$RESULT_ROOT/hrrn` |

重新启动可以让各策略从相同的引擎初始状态开始，包括 HRRN 的计数和 KV 资源状态。
每轮先发 3 条预热请求，预热结束后清空前缀缓存，预热不计入正式统计。
轮次之间让 GPU 冷却，记录 GPU 温度和时钟有助于判断吞吐差异。
需要重复实验时用另一个 `RESULT_ROOT`，也可以反转执行顺序。

本实验比较当前策略的完整行为，包括策略自身的回退。例如当前 LPM/HRRN 在较大 waiting queue 下
会使用本地 FCFS 回退；结果中的策略名表示配置的策略，并不表示每一步都使用相应的评分公式。

## 5. 生成对比报告

五轮全部结束后：

```bash
python test/manual/schedule_policy_switch/summarize_trace_benchmark.py \
  "$RESULT_ROOT"
```

仅跑完部分策略也可以先执行，分析脚本会读取已有的 `*/run.json`。
它会检查各轮使用相同的请求集合、倍率、模型和 seed，并检查已完成轮次的逐请求 token 数一致。
模型服务参数应由操作者保持一致，各轮配置保存在 `server-before.json` 中。

输出到 `$RESULT_ROOT/comparison/`：

| 文件 | 内容 |
| --- | --- |
| `comparison.md` | 总体对照、十分钟到达组对照、各组各指标最低值 |
| `overall.csv` | 全量请求的各项指标 |
| `arrival_windows.csv` | 按原 trace 到达时间分组的各项指标 |
| `activity_windows.csv` | 按实际运行时间分组的完成数、吞吐及负载 |
| `summary.json` | 上述统计的结构化版本 |

离线改变分段大小，不用重新发送请求，例如改为五分钟：

```bash
python test/manual/schedule_policy_switch/summarize_trace_benchmark.py \
  "$RESULT_ROOT" \
  --window-seconds 300 \
  --output-dir "$RESULT_ROOT/comparison-5min"
```

## 指标定义

总体和每个到达组都记录：

- TTFT、TPOT、E2E、ITL：平均、中位数、标准差、P90、P95、P99、最大值、有效样本数。
- 计划/已记录/成功/失败/未记录请求数；成功率；实际输入、输出 token 数及其分布；缓存命中 token 数和比例。
- 客户端发起时间相对计划到达时间的偏移及其分布。该偏移不是服务端排队时间。
- 总体额外提供请求吞吐、输入/输出/总 token 吞吐，以及最后请求到达后清空积压所需时间。

TPOT 的定义与原 benchmark 相同：`(E2E - TTFT) / (output_tokens - 1)`。
输出不超过 1 token 的请求不进入 TPOT 分布。ITL 把成功请求的 token 间隔合并统计。
失败和不完整输出不进入成功请求的时延分位数，单独计数。
回放使用 `ignore_eos=True`，输出长度取 trace 的 `output_length`，便于公平比较。

**到达组**按原 trace 的时间划分为 `[0,10)`、`[10,20)`、……分钟。
例如第 9 分钟到达、第 12 分钟完成的请求，其完整 E2E 仍计入第一组。
最后一组仅覆盖到 trace 结束；改变倍率时，同一请求仍归入同一个 trace 时间组。

**运行窗口**按客户端实际运行时间划分，统计该窗口内的完成请求数、客户端在途数，
以及采样得到的 running/waiting 数量。窗口输出吞吐根据 ITL 重建 token 时间并加权估计，
原始负载数据保留在 `loads.jsonl`，不把整条已完成请求的输出误算成该窗口的输出。
倍率为 `1.0` 时，两种窗口的时间尺度相同，但统计对象仍有区别。

各策略目录保留：

- `run.json`：参数、trace 校验和、运行状态和清空时间。
- `server-before.json`、`server-after.json`：运行前后配置。
- `benchmark.jsonl`：原生 serving benchmark 的总体结果。
- `requests.jsonl`：逐请求身份、计划到达、实际开始/首 token/完成时间、长度、时延、ITL、缓存及错误。
- `loads.jsonl`：负载采样，采样异常也会记录。

当前 SGLang Mooncake 客户端按 `hash_ids` 合成文本，并未精确还原原 trace 的 `input_length`。
记录中同时保留 trace 输入长度与服务端实际输入 token 数；正式比较使用实际长度。
这是对同一合成回放负载的比较，不等价于复现原始业务文本。

每策略一次先用于观察趋势；十分钟组内某策略更好，不足以证明热切换到它就能取得同样收益。
特别关注平均 E2E、P95/P99 E2E 与 TTFT/TPOT 的取舍，不只看单个最低值。
