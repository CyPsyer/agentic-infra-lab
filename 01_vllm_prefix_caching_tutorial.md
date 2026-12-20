# vLLM Prefix Caching 实战教程：多轮 Agent 负载压测、显存拆账与 PD 干扰剖析

- **实验平台**：Google Colab Pro（NVIDIA L4 24GB，Google AI Pro 会员自带 200 计算单元/月）
- **核心组件**：vLLM V1 引擎、`Qwen/Qwen2.5-7B-Instruct`（BF16）
- **实验日期**：2026-12-20
- **适用阶段**：AI Infra 阶段 1（真实推理压测基线与定量建模）

---

## 一、 实验目标与核心问题

现代多轮 Agent 工作流（长 System Prompt + Tool 定义 + 共享 RAG 文档 + 多轮 Tool Call 返回拼接）给大模型推理系统带来了极典型的负载特征：**大量请求共享超长输入前缀，且每次工具调用后都要携历史上下文重新进入推理队列**。

本教程手把手带你在零额外现金成本下（利用 Google AI Pro 附带的 Colab Pro L4 显卡），从头完成一次可复现的工业级推理压测实验，并用实测数据和启动日志彻底讲清 3 个 AI Infra 面试高频问题：

1. **KV Cache 显存去哪了？** 为什么 24GB 显卡加载 14.19 GiB 模型后，理论推算与实际分配的 KV 容量有差值？能否精确对齐到单个 Block？
2. **Prefix Caching 到底能带来多少真实收益？** 在多轮 Agent 并发场景下，吞吐量、TTFT（首字延迟）、TPOT（逐 Token 生成延迟）、KV 显存占用与抢占次数分别如何变化？
3. **并发拐点与排队根因是什么？** 为什么关闭前缀缓存不仅拖慢 TTFT，还会把 TPOT 拖慢数倍？而开启前缀缓存后 KV 只占一半，为什么仍可能出现瞬时排队？

---

## 二、 环境选型与 Colab Pro (L4 24GB) 实战避坑

### 1. 为什么选 L4 (24GB) 而不是 A100？
- **省计算单元**：Google AI Pro 会员每月赠送 200 计算单元（Colab Pro 生效标志为左上角 `CO PRO`）。L4 每小时消耗约 ~2 计算单元，足够跑近 100 小时；而 A100 消耗极快，阶段 1 完全没必要用。
- **容易撞上显存墙**：L4 实际可用总显存 **`22.03 GiB`**，恰好对标工业界常见的消费级/入门推理卡（RTX 4090 / NVIDIA A10 24GB）。加载 `Qwen2.5-7B-Instruct`（BF16）后仅剩 ~4.3 GiB 给 KV Cache，不需要打到上百并发就能清晰复现 **KV 显存打满 → 排队 → 抢占** 全过程。

### 2. 本次实操踩过的 5 个真实坑与解法

| 遇到的坑 / 现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- |
| **挂载 Google Drive 报错**<br>`MessageError: Error: credential propagation was unsuccessful` | 浏览器（如 Edge）跟踪防护拦截第三方 Cookie/弹窗，导致 Colab 无法完成 Drive OAuth 凭据传递 | 跳过挂载，直接写入容器本地目录 `/content/week1`，全部跑完后 `zip` 打包下载（或关闭跟踪防护后点左侧文件夹图标手动挂载） |
| **`pip install vllm` 慢** | 默认 `pip` 依赖解析与下载较慢 | 先安装 `uv`，再用 `!uv pip install --system -q vllm ...` 极速安装 |
| **首次启动 `vllm serve` 超时（~4.5 分钟）** | 冷启动需依次完成：下载权重 `14.19 GiB`（43s）+ `torch.compile` 编译（26s）+ 首次 `flashinfer.jit` 编译（~106s）。而轮询上限 `90 × 3s = 270s` 略短 | 将等待轮询放宽至 `120 × 3s = 360s`；权重与编译缓存落盘后，二次热启动只需 **~30 秒** |
| **压测报 `ConnectionRefusedError ('127.0.0.1', 8000)`，但 `nvidia-smi` 显示显存占着 `15840MiB`** | **vLLM V1 采用前后端分离多进程架构**：`nohup ... &` 在 shell 超时或中断后，前端 API Server 退出，只剩孤儿进程 `VLLM::EngineCore` 滞留占着显存 | 启动前显式 `pkill -9 -f vllm` 与 `pkill -9 -f EngineCore` 清场；改用 `subprocess.Popen(..., start_new_session=True)` 启动并检查 `proc.poll()` |
| **关网页仍在后台扣费** | 仅关闭浏览器标签页不会销毁 Colab GPU 运行时 | 实验打包下载完毕后，务必点击顶部 **「代码执行程序」→「断开连接并删除运行时」** |

---

## 三、 完整可复现实验步骤

在 Colab 新建 Notebook（建议命名 `week1_vllm_agent_bench.ipynb`），顶部选择 **「代码执行程序」→「更改运行时类型」→ `L4 GPU`** 并连接，按顺序执行以下 6 个 Cell。

### Step 1：初始化输出目录并确认显卡
```python
import os

WORKDIR = "/content/week1"
os.makedirs(WORKDIR, exist_ok=True)
print("实验输出目录:", WORKDIR)

!nvidia-smi
```
确认输出型号为 `NVIDIA L4`、总显存 `23034MiB`。接着安装依赖：
```bash
!pip install -q uv
!uv pip install --system -q vllm openai aiohttp pandas matplotlib
```

### Step 2：稳定版启动 vLLM V1 服务（分别跑 `off` 与 `on`）

> **关键参数说明**
> - `--no-enable-prefix-caching` / `--enable-prefix-caching`：新版 **vLLM V1 默认开启 Prefix Caching**，做对照组时必须显式传入 `--no-enable-prefix-caching`。
> - `--dtype bfloat16`：L4 原生支持 BF16，权重精确占用 `14.19 GiB`，便于与理论显存公式严格对齐。
> - `--gpu-memory-utilization 0.90`：将显存预算上限锁定为可用显存的 90%（`22.03 × 0.90 = 19.83 GiB`），其余留作安全缓冲。
> - `--max-model-len 8192`：覆盖多轮 Agent 累积上下文长度，同时控制单请求最大 KV 占用。

```python
import subprocess, time, urllib.request

# 第一次设为 "off"，跑完 Step 3 后改成 "on" 再重跑 Step 2 和 Step 3
MODE = "off"  # 可选 "off" 或 "on"

# 1. 彻底清理残留进程，防止 EngineCore 孤儿进程占用显存
!pkill -9 -f "vllm" || true
!pkill -9 -f "EngineCore" || true
time.sleep(3)

prefix_flag = "--enable-prefix-caching" if MODE == "on" else "--no-enable-prefix-caching"
log_file = f"/content/vllm_{MODE}.log"

args = [
    "vllm", "serve", "Qwen/Qwen2.5-7B-Instruct",
    "--dtype", "bfloat16",
    "--gpu-memory-utilization", "0.90",
    "--max-model-len", "8192",
    "--host", "127.0.0.1",
    "--port", "8000",
    prefix_flag,
]

log_f = open(log_file, "w")
proc = subprocess.Popen(args, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
print(f"已启动 vLLM ({MODE})，PID={proc.pid}，等待 127.0.0.1:8000 就绪...")

for i in range(120):
    if proc.poll() is not None:
        print(f"❌ 进程提前退出（退出码={proc.returncode}），日志末尾：")
        !tail -n 40 {log_file}
        break
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
            if r.status == 200:
                print(f"✅ vLLM ({MODE}) 已完全就绪！耗时约 {i*3}s")
                break
    except Exception:
        time.sleep(3)
else:
    print("❌ 等待超时，日志末尾：")
    !tail -n 40 {log_file}
```

就绪后提取关键显存日志用于后续对齐：
```bash
!grep -iE "KV cache|GPU blocks|maximum concurrency|model loading|Free memory" /content/vllm_{MODE}.log
```

### Step 3：多轮 Agent 共享前缀并发压测 + 后台 `/metrics` 抓取

脚本构造贴近生产环境的 Agent 负载：
- 所有并发会话共享一段约 **2,500+ tokens** 的 System Prompt + 工具定义 + 公共 Runbook RAG 片段；
- 每个 Worker 连续执行 **3 轮对话**（第 2、3 轮拼接约 200 tokens 的模拟 Tool Output），形成阶梯式前缀增长；
- 依次扫描并发度 `C = [1, 4, 8, 16, 24, 32]`，后台每 0.5 秒轮询 Prometheus `/metrics` 接口记录峰值 KV 占用、峰值排队数、抢占次数与前缀命中率。正则特意兼容 `_total` 后缀与 Prometheus label。

```python
import asyncio, time, re, aiohttp
import numpy as np
import pandas as pd
from openai import AsyncOpenAI

BASE_URL = "http://127.0.0.1:8000/v1"
METRICS_URL = "http://127.0.0.1:8000/metrics"
MODEL = "Qwen/Qwen2.5-7B-Instruct"

SHARED_SYSTEM_PROMPT = (
    "You are an autonomous infrastructure operations agent. Follow strict tool-calling protocols.\n"
    "Available tools: [query_prometheus, inspect_pod, check_kv_cache, restart_worker, read_logs].\n"
    "=== SHARED CLUSTER RUNBOOK & RAG CONTEXT ===\n"
    + "\n".join([
        f"[Doc-{i:03d}] Standard operating procedure for GPU inference cluster node-{i%8}: "
        f"Monitor TTFT, TPOT, KV cache utilization, prefix cache hit ratio, and preemption spikes. "
        f"When GPU HBM pressure exceeds 90%, verify max_num_batched_tokens, chunked prefill thresholds, "
        f"and inspect multi-turn agent tool-call context growth before scaling replicas."
        for i in range(60)
    ])
)

def parse_metric(text, names):
    for name in names:
        m = re.search(rf'^{re.escape(name)}(?:_total)?(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)', text, re.M)
        if m:
            return float(m.group(1))
    return 0.0

async def fetch_metrics(session):
    async with session.get(METRICS_URL) as resp:
        txt = await resp.text()
    return {
        "kv_usage": parse_metric(txt, ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"]),
        "waiting": parse_metric(txt, ["vllm:num_requests_waiting"]),
        "preemptions": parse_metric(txt, ["vllm:num_preemptions"]),
        "prefix_hits": parse_metric(txt, ["vllm:prefix_cache_hits"]),
        "prefix_queries": parse_metric(txt, ["vllm:prefix_cache_queries"]),
    }

async def run_agent_session(client, worker_id, turns=3, max_tokens=128):
    messages = [{"role": "system", "content": SHARED_SYSTEM_PROMPT}]
    stats = []
    for t in range(turns):
        if t == 0:
            user_msg = f"[Session-{worker_id}] Incident alert: latency spike on shard-{worker_id%4}. Give step-1 diagnosis."
        else:
            tool_obs = f"[ToolResult turn={t} session={worker_id}] " + ("pod=ok kv_blocks=high queue_len=14; " * 25)
            user_msg = f"{tool_obs}\nBased on this tool output, give step-{t+1} action concisely."
        messages.append({"role": "user", "content": user_msg})

        t0 = time.perf_counter()
        first_token_t = None
        out_chunks = []
        stream = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.0,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                out_chunks.append(delta)
        t_end = time.perf_counter()

        reply = "".join(out_chunks)
        messages.append({"role": "assistant", "content": reply})
        n_toks = max(len(out_chunks), 1)
        ttft = (first_token_t - t0) if first_token_t else (t_end - t0)
        tpot = (t_end - first_token_t) / max(n_toks - 1, 1) if first_token_t else 0.0
        stats.append({"ttft_ms": ttft * 1000, "tpot_ms": tpot * 1000, "e2e_s": t_end - t0, "out_toks": n_toks})
    return stats

async def bench_concurrency(concurrency, turns=3):
    client = AsyncOpenAI(base_url=BASE_URL, api_key="EMPTY")
    async with aiohttp.ClientSession() as http_sess:
        m_before = await fetch_metrics(http_sess)
        peak_kv, peak_wait = 0.0, 0.0
        stop_poll = False

        async def poller():
            nonlocal peak_kv, peak_wait
            while not stop_poll:
                m = await fetch_metrics(http_sess)
                peak_kv = max(peak_kv, m["kv_usage"])
                peak_wait = max(peak_wait, m["waiting"])
                await asyncio.sleep(0.5)

        poll_task = asyncio.create_task(poller())
        t_start = time.perf_counter()
        results = await asyncio.gather(*[run_agent_session(client, i, turns=turns) for i in range(concurrency)])
        total_time = time.perf_counter() - t_start
        stop_poll = True
        await poll_task
        m_after = await fetch_metrics(http_sess)

    flat = [item for sub in results for item in sub]
    ttfts = [x["ttft_ms"] for x in flat]
    tpots = [x["tpot_ms"] for x in flat]
    total_out = sum(x["out_toks"] for x in flat)
    d_hits = m_after["prefix_hits"] - m_before["prefix_hits"]
    d_queries = m_after["prefix_queries"] - m_before["prefix_queries"]
    hit_rate = (d_hits / d_queries * 100) if d_queries > 0 else 0.0

    row = {
        "mode": MODE,
        "concurrency": concurrency,
        "ttft_p50_ms": np.percentile(ttfts, 50),
        "ttft_p99_ms": np.percentile(ttfts, 99),
        "tpot_p50_ms": np.percentile(tpots, 50),
        "tpot_p99_ms": np.percentile(tpots, 99),
        "throughput_tok_s": total_out / total_time,
        "peak_kv_pct": peak_kv * 100,
        "peak_waiting": peak_wait,
        "preemptions": m_after["preemptions"] - m_before["preemptions"],
        "prefix_hit_pct": hit_rate,
    }
    print(f"[{MODE}] C={concurrency:2d} | TTFT P50={row['ttft_p50_ms']:7.1f}ms P99={row['ttft_p99_ms']:7.1f}ms | "
          f"TPOT P50={row['tpot_p50_ms']:5.1f}ms | Thr={row['throughput_tok_s']:6.1f} tok/s | "
          f"KV={row['peak_kv_pct']:5.1f}% | Wait={row['peak_waiting']:2.0f} | Preempt={row['preemptions']:.0f} | Hit={row['prefix_hit_pct']:5.1f}%")
    return row

# 预热 1 条请求，排除首轮编译与 CUDA Graph 抖动
await bench_concurrency(1, turns=1)

rows = []
for c in [1, 4, 8, 16, 24, 32]:
    rows.append(await bench_concurrency(c, turns=3))

df = pd.DataFrame(rows)
out_csv = f"{WORKDIR}/bench_{MODE}.csv"
df.to_csv(out_csv, index=False)
print("✅ 已保存结果到:", out_csv)
df
```

> 跑完 `MODE = "off"` 后，回到 **Step 2** 把 `MODE` 改为 `"on"`，重跑 **Step 2** 与 **Step 3**，得到 `bench_off.csv` 与 `bench_on.csv` 两份对照数据。

### Step 4：绘制四合一对比折线图
```python
import pandas as pd
import matplotlib.pyplot as plt

df_off = pd.read_csv(f"{WORKDIR}/bench_off.csv")
df_on = pd.read_csv(f"{WORKDIR}/bench_on.csv")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

axes[0, 0].plot(df_off["concurrency"], df_off["ttft_p50_ms"], "o--", label="OFF - P50")
axes[0, 0].plot(df_off["concurrency"], df_off["ttft_p99_ms"], "o-",  label="OFF - P99")
axes[0, 0].plot(df_on["concurrency"],  df_on["ttft_p50_ms"],  "s--", label="ON  - P50")
axes[0, 0].plot(df_on["concurrency"],  df_on["ttft_p99_ms"],  "s-",  label="ON  - P99")
axes[0, 0].set_title("TTFT vs Concurrency (ms, lower is better)")
axes[0, 0].set_xlabel("Concurrent Agent Sessions"); axes[0, 0].set_ylabel("ms"); axes[0, 0].legend(); axes[0, 0].grid(True)

axes[0, 1].plot(df_off["concurrency"], df_off["tpot_p50_ms"], "o--", label="OFF - P50")
axes[0, 1].plot(df_off["concurrency"], df_off["tpot_p99_ms"], "o-",  label="OFF - P99")
axes[0, 1].plot(df_on["concurrency"],  df_on["tpot_p50_ms"],  "s--", label="ON  - P50")
axes[0, 1].plot(df_on["concurrency"],  df_on["tpot_p99_ms"],  "s-",  label="ON  - P99")
axes[0, 1].set_title("TPOT vs Concurrency (ms/tok, lower is better)")
axes[0, 1].set_xlabel("Concurrent Agent Sessions"); axes[0, 1].set_ylabel("ms/tok"); axes[0, 1].legend(); axes[0, 1].grid(True)

axes[1, 0].plot(df_off["concurrency"], df_off["throughput_tok_s"], "o-", label="Prefix Caching OFF")
axes[1, 0].plot(df_on["concurrency"],  df_on["throughput_tok_s"],  "s-", label="Prefix Caching ON")
axes[1, 0].set_title("Total Output Throughput (tokens/s, higher is better)")
axes[1, 0].set_xlabel("Concurrent Agent Sessions"); axes[1, 0].set_ylabel("tokens/s"); axes[1, 0].legend(); axes[1, 0].grid(True)

axes[1, 1].plot(df_off["concurrency"], df_off["peak_kv_pct"], "o-", label="OFF - Peak KV %")
axes[1, 1].plot(df_on["concurrency"],  df_on["peak_kv_pct"],  "s-", label="ON  - Peak KV %")
for x, y, p in zip(df_off["concurrency"], df_off["peak_kv_pct"], df_off["preemptions"]):
    if p > 0:
        axes[1, 1].annotate(f"P={int(p)}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", color="red")
axes[1, 1].set_title("Peak KV Cache Usage (%) & Preemptions (P)")
axes[1, 1].set_xlabel("Concurrent Agent Sessions"); axes[1, 1].set_ylabel("KV Usage (%)"); axes[1, 1].legend(); axes[1, 1].grid(True)

plt.tight_layout()
fig_path = f"{WORKDIR}/prefix_caching_benchmark.png"
plt.savefig(fig_path, dpi=180)
plt.show()
print("✅ 图表已保存至:", fig_path)
```

### Step 5：MHA / GQA / MLA 单请求 KV Cache 显存定量手算脚本
```python
def calc_kv_memory(name, layers, n_q_heads, n_kv_heads, head_dim, seq_len=4096, dtype_bytes=2, mla_dim=None):
    if mla_dim is not None:
        # MLA：每层仅缓存压缩潜在向量 (d_c + d_R)
        bytes_per_tok = layers * mla_dim * dtype_bytes
    else:
        # MHA / GQA：2(K,V) * L * H_kv * d * bytes
        bytes_per_tok = 2 * layers * n_kv_heads * head_dim * dtype_bytes

    kib_per_tok = bytes_per_tok / 1024
    gib_per_req = (bytes_per_tok * seq_len) / (1024 ** 3)
    print(f"{name:32s} | {kib_per_tok:7.2f} KiB/tok | {seq_len} tok = {gib_per_req:.3f} GiB/req")
    return bytes_per_tok

print("=== 单请求 KV Cache 理论对比 (BF16 = 2 bytes) ===")
qwen_kv = calc_kv_memory("Qwen2.5-7B (实际 GQA 28:4)", 28, 28, 4, 128)
calc_kv_memory("Qwen2.5-7B (假设 MHA 28:28)", 28, 28, 28, 128)
calc_kv_memory("DeepSeek-V3 风格 MLA (61层)", 61, 128, 128, 128, mla_dim=512 + 64)
```

### Step 6：结果打包下载与及时关机
```python
!cp /content/vllm_off.log /content/vllm_on.log /content/week1/ 2>/dev/null || true
!zip -r /content/week1_results.zip /content/week1
from google.colab import files
files.download("/content/week1_results.zip")
```
若浏览器拦截弹窗，点左侧栏文件夹图标 → 对 `week1_results.zip` 点 `⋮` →「下载」。确认下载完整后，立刻点击 **「代码执行程序」→「断开连接并删除运行时」**。

---

## 四、 实测结果总览

![Prefix Caching ON vs OFF 四合一压测对比](./assets/week1/prefix_caching_benchmark.png)

### 全量 6 档并发精确对照表（原始 CSV 实测值）

| 并发 `C` | 模式 | TTFT P50 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | TPOT P99 (ms) | 吞吐 (tok/s) | 峰值 KV (%) | 峰值排队 | 抢占 | 前缀命中率 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | OFF | 1631.6 | 1809.8 | 58.3 | 58.5 | 13.8 | 7.1 | 0 | 0 | 0.0% |
| **1** | **ON** | **181.4** | **238.1** | **58.4** | **58.5** | **16.9** | **7.1** | **0** | **0** | **94.5%** |
| **4** | OFF | 3107.4 | 5509.5 | 82.4 | 114.2 | 33.5 | 28.2 | 3 | 0 | 0.0% |
| **4** | **ON** | **292.1** | **657.0** | **60.2** | **65.4** | **57.5** | **11.1** | **0** | **0** | **94.6%** |
| **8** | OFF | 3814.4 | 10758.3 | 124.0 | 187.4 | 46.2 | 56.5 | 7 | 0 | 0.0% |
| **8** | **ON** | **388.7** | **1006.3** | **62.4** | **73.6** | **109.1** | **16.6** | **0** | **0** | **95.2%** |
| **16** | OFF | 5472.7 | 22351.2 | 221.5 | 381.8 | 50.5 | 99.0 | 14 | 0 | 0.0% |
| **16** | **ON** | **632.0** | **1509.7** | **70.0** | **94.5** | **194.0** | **24.9** | **0** | **0** | **95.7%** |
| **24** | OFF | 20590.9 | 43545.6 | 241.6 | 334.7 | 52.8 | 100.0 | 22 | **1** | 0.0% |
| **24** | **ON** | **552.4** | **2545.8** | **83.8** | **113.7** | **240.9** | **37.0** | **14** | **0** | **95.2%** |
| **32** | OFF | 38459.0 | 55367.8 | 244.9 | 349.4 | 52.3 | 100.0 | 30 | **2** | 0.0% |
| **32** | **ON** | **824.6** | **4138.1** | **92.5** | **119.0** | **283.2**\* | **43.9** | **18** | **0** | **94.9%** |

*\*注：`vllm_on.log` 10 秒周期日志中，`C=32` 瞬时生成吞吐峰值达到 **`394.5 tok/s`**；`C=32` 综合对比：`OFF → ON` 总输出吞吐提升 **5.42×**、TTFT P50 降低 **46.6×**、TTFT P99 降低 **13.4×**、TPOT P50 降低 **2.65×**、KV 抢占清零。*

---

## 五、 深度原理剖析（4 个硬核发现）

### 剖析 1：显存去哪了？理论公式精确对齐到单个 KV Block

#### 理论公式推导
对于采用 GQA（Grouped-Query Attention）的 Transformer，单个 token 在 BF16（2 bytes）下的 KV Cache 字节数为：

$$\text{Bytes}_{\text{KV/tok}} = 2 \times L \times H_{\text{kv}} \times d \times b$$

代入 `Qwen2.5-7B-Instruct` 实际架构参数（`L=28`, `H_q=28`, `H_kv=4`, `d=128`, `b=2`）：
- **实际 GQA (28:4)**：`2 × 28 × 4 × 128 × 2 = 57,344 bytes = 56.00 KiB/tok`（4096 tok 占 `0.219 GiB`）；
- **对比假设 MHA (28:28)**：`392.00 KiB/tok`（GQA 直接将 KV 显存压缩了 **7×**）；
- **对比 DeepSeek-V3 风格 MLA (61 层，`d_c + d_R = 576`)**：`68.62 KiB/tok`（参数量远大于 7B 但每 token KV 开销仅比 Qwen2.5-7B 高 22.5%）。

#### L4 实测显存账单（来自 `vllm_off.log` / `vllm_on.log` 完全一致的启动日志）
| 显存项 | 实测大小 | 来源与说明 |
| :--- | :---: | :--- |
| L4 物理总显存 | `22.03 GiB` | 启动日志 `21.78/22.03 GiB` |
| 驱动 / 基础上下文预占 | `0.25 GiB` | `22.03 - 21.78` |
| `0.90` 利用率预算上限 | `19.83 GiB` | `22.03 × 0.90` |
| 模型权重 + 非 Torch 开销 | `14.46 GiB` | 其中裸 Checkpoint 权重精确为 **`14.19 GiB`**（`7.62B × 2B`），非 Torch 缓冲 `0.27 GiB` |
| Peak Activation（峰值激活） | `0.53 GiB`（预留 `0.57 GiB`） | Warmup 探测出的瞬时前向激活值 |
| CUDA Graph 捕获缓冲 | `0.46 GiB` | 捕获 51 个 Piecewise + 35 个 Full 图 |
| **实际扩展分配 KV Cache** | **`4.27 GiB`** | 日志确认：`1248 KV cache blocks`，总容量 **`79,872 tokens`**（`64 tokens/block`） |

#### 精确到小数点后 16 位的 Block 级验算
- **容量验算**：`79,872 tokens × 56 KiB/tok = 4,472,832 KiB = 4.2656 GiB ≈ 4.27 GiB`，与日志完全吻合！
- **并发拐点验算**：扣除 1 个系统保留 Null Block 后实际可用 `1,247` 个 Block。
  - `C=1` 时 CSV 记录 `peak_kv_pct = 7.056936647955093%` → 反算正好等于 **`88 / 1247`**（单路 3 轮峰值占 `88 × 64 = 5,632 tokens`）；
  - 理论单卡无复用并发上限 = `1247 / 88 ≈ 14.17 路`；
  - `C=16`（OFF 组）实测 `peak_kv_pct = 98.9575%` → 正好等于 **`1234 / 1247`**（全场仅剩 13 个空闲 Block！），因此一到 `C=24/32` 立刻撞满 100% 并触发 `Preemptions = 1, 2`。

### 剖析 2：缓存共享斜率与冷/热启动边界
- **显存增长斜率对比**：
  - `OFF` 组：从 `C=1`（`7.1%`）到 `C=8`（`56.5%`），每新增 1 路并发严格多占 **`~7.06%`** KV；
  - `ON` 组：从 `C=1`（`7.1%`）到 `C=32`（`43.9%`），多出 31 路并发总共只多占 `36.8%` KV，平均每路仅增 **`~1.19%`** —— 说明约 **83% 的共享前缀 KV Block** 被跨会话复用，只有各会话独有的 Tool Output 和增量轮次消耗新显存。
- **冷/热启动边界（实验严谨性必注）**：表中 `C=1` 组 `prefix_hit_pct = 94.5%` 与 `TTFT P50 = 181.4ms` 是在执行 `await bench_concurrency(1, turns=1)` 预热请求之后的**稳态热缓存命中**；若面对从未出现过的新 System Prompt，冷启动首轮 TTFT 仍为 `~1.6s`。汇报时主动说明该边界，能显著体现工程严谨性。

### 剖析 3：日志实锤 PD 干扰（Prefill-Decode Interference）
很多人误以为关闭 Prefix Caching 只拖慢首字延迟（TTFT），但实测中 `OFF` 组 **TPOT 也从 `58ms` 恶化到了 `245–382ms`（慢 4–6 倍）**。直接查看 `vllm_off.log` 的 10 秒周期统计，可以看到剧烈的锯齿状“饿死”波形：

```text
07:04:09  Avg prompt throughput: 3208.4 tokens/s, Avg generation throughput:   9.6 tokens/s, Running: 11, Waiting: 21, GPU KV: 59.3%
07:04:29  Avg prompt throughput:  458.4 tokens/s, Avg generation throughput: 161.3 tokens/s, Running: 15, Waiting: 16, Preemptions: 1, GPU KV: 87.4%
```

- 当大量请求集中做 **算力密集型 Prefill**（`3208.4 tok/s`）时，正在执行 **访存密集型 Decode** 的请求被混部阻塞，总生成吞吐瞬间暴跌到 **`9.6 tok/s`**；
- 一旦 Prefill 暂歇（`458.4 tok/s`），Decode 生成吞吐立刻反弹 **16 倍**至 **`161.3 tok/s`**！
- 这就是工业界必须引入 **PD 分离（Prefill-Decode Disaggregation）** 的最直观物理证据。

### 剖析 4：为什么 `ON` 组 KV 只占 `43.9%`，`C=24/32` 仍出现 `peak_waiting = 14 / 18`？
这是区分 **入门学习者** 与 **懂调度器原理的工程师** 的关键观察：
- **`OFF` 组排队 = 显存耗尽排队（Memory-bound Queueing）**：KV 锁死在 `99%–100%`，`waiting` 持续十几秒不退并引发抢占重计算；
- **`ON` 组排队 = 单步 Token 预算准入排队（Compute/Budget-bound Queueing）**：KV 明明还有超过一半空闲（`56%`），但 24/32 路会话在压测脚本 `asyncio.gather` 下瞬间齐发未命中增量 Token，短暂撞上调度器的 **`max_num_batched_tokens`** 单步准入上限，因此在 0.5s 高频采样的 `peak_waiting` 中捕获到 `14 / 18` 瞬时峰值，而在 10s 级 `vllm_on.log` 周期日志里 `Waiting` 几乎全为 **`0`**（瞬间消化完毕）。

---

## 六、 架构延伸与高频面试 / 组会 Q&A 自测

### 1. 从单卡实验到云原生集群架构（为什么需要前缀感知路由？）
当单台 L4 扩容成多台推理副本（如 K8s 部署 4 个 vLLM Pod）时，传统的 **Round-Robin / Least-Connections 负载均衡**对 Prompt 语义完全盲目，会把同一个 Agent 会话的第 1、2、3 轮随机打到不同 Pod，**瞬间让 Prefix Caching 失效、整个集群退化回本实验的蓝线（吞吐暴跌 5 倍、TTFT 飙升 10–40 倍）**。
这正是后续阶段基于 **Gateway API Inference Extension（GAIE / EPP）+ `llm-d` / AIBrix** 实现 **RadixTree 前缀亲和 + 队列负载感知推理路由器** 的核心业务价值。

### 2. 5 道高频面试 / 组会深挖问题
1. **Q：为什么 Qwen2.5-7B 同样 7B 参数量，比早期 MHA 模型省 7 倍 KV 显存？**
   - 答：采用了 GQA（`28` 个 Q 头共享 `4` 个 KV 头），KV Cache 只按 `H_kv=4` 存储，每 token BF16 显存从 `392 KiB` 降至 `56 KiB`；注意模型权重大小主要由线性层矩阵决定，压缩效果集中在长序列 KV 侧。
2. **Q：理论估算可用 KV 是 `4.86 GiB`，为什么 vLLM 最终只给了 `4.27 GiB`（`79,872 tokens`）？**
   - 答：除模型裸权重 `14.19 GiB` 外，还有驱动/上下文（`0.25 GiB`）、非 Torch 缓冲（`0.27 GiB`）、Warmup 探测的 Peak Activation（`0.53–0.57 GiB`）和 CUDA Graph（51 Piecewise + 35 Full，`0.46 GiB`）。
3. **Q：怎么从线上日志判断瓶颈是显存墙还是算力/调度预算墙？**
   - 答：看 `kv_cache_usage_perc`、`num_requests_waiting` 和 `num_preemptions` 联动。若 `waiting` 高且 `KV≈100%` 伴随 `preemptions>0`，是显存墙；若 `KV<50%` 而 `waiting` 短暂冲高，则是 `max_num_batched_tokens` 或算力准入排队。
4. **Q：为什么关闭 Prefix Caching 后连 TPOT（Decode 速度）也恶化了 4–6 倍？**
   - 答：连续批处理下 Chunked Prefill 会将重复计算的长 Prompt 切块混入 Decode 步，算力密集型 Prefill 抢占 SM 资源导致访存密集型 Decode 被“饿死”，实测日志可见 prompt 吞吐高时 generation 吞吐从 `161 tok/s` 骤降至 `9.6 tok/s`。
5. **Q：多轮 Agent 场景里如何向企业证明前缀感知路由的价值？**
   - 答：引用本次单卡实测基线——相同硬件与并发（`C=32`）下，保持 ~95% 前缀命中相比缓存失效可换取 **5.42× 输出吞吐、46.6× TTFT P50 降低、2.65× TPOT P50 降低且零抢占**；前缀感知路由就是在多机集群下守住这组收益的关键组件。

---

## 七、 配套原始数据与日志索引

所有原始实测文件已解压归档至 `./assets/week1/`，可直接复核每一项数字：

- 图表：[prefix_caching_benchmark.png](./assets/week1/prefix_caching_benchmark.png)
- OFF 组原始指标：[bench_off.csv](./assets/week1/bench_off.csv)
- ON 组原始指标：[bench_on.csv](./assets/week1/bench_on.csv)
- OFF 组完整启动与周期日志：[vllm_off.log](./assets/week1/vllm_off.log)
- ON 组完整启动与周期日志：[vllm_on.log](./assets/week1/vllm_on.log)
