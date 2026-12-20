# agentic-infra-lab

面向多轮 Agent 负载的 **AI Infra 实战实验仓**：记录从单卡推理压测、精简引擎源码魔改、Profiling 性能归因，到云原生前缀感知推理路由的全过程（含可复现脚本、原始 CSV/日志数据与技术复盘）。

## 文档与目录导航

| 模块 | 内容 |
| :--- | :--- |
| [执行清单](./ai_infra_execution_checklist.md) | 3 年专硕 AI Infra 加速容错版执行清单（路线 A：Go + K8s/GAIE + Python，前 6 周 A/B 通用） |
| [01｜vLLM Prefix Caching 实战教程](./01_vllm_prefix_caching_tutorial.md) | 多轮 Agent 共享前缀并发压测、显存精确对齐到单 Block、PD 干扰日志实锤与高频面试 Q&A |
| [`assets/week1/`](./assets/week1/) | 阶段 1 原始实验数据（`bench_off.csv`、`bench_on.csv`、`vllm_off.log`、`vllm_on.log` 与对比图） |

## 阶段 1 核心实验亮点

- **环境**：单张 NVIDIA L4（24GB，实际可用 `22.03 GiB`）+ `vLLM V1` + `Qwen/Qwen2.5-7B-Instruct`（BF16）
- **负载**：32 路并发多轮 Agent 会话（2,500+ tok 共享 System Prompt / RAG + 3 轮 Tool Call）
- **`C=32` 开启 vs. 关闭 Prefix Caching**：
  - 总输出吞吐：**`52.3 → 283.2 tok/s`（5.42×）**，日志瞬时峰值 **`394.5 tok/s`**
  - TTFT P50 / P99：**`38.5s → 0.82s`（降 46.6×） / `55.4s → 4.14s`（降 13.4×）**
  - TPOT P50：**`244.9ms → 92.5ms`（降 2.65×）**
  - 峰值 KV 显存占用与抢占：**`100%`（2 次抢占）→ `43.9%`（0 抢占）**

![Prefix Caching ON vs OFF 四合一压测对比](./assets/week1/prefix_caching_benchmark.png)
