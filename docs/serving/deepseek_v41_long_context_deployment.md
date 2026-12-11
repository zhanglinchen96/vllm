# DeepSeek-V4.1-Flash Long-Context & High-Concurrency Deployment Guide

This guide documents production deployment recipes for serving **DeepSeek-V4.1-Flash** (`256K` to `512K` context length, up to `200+` concurrent sessions with tens-of-milliseconds cached TTFT) on multi-switch PCIe GPU clusters (for example, 8x 72 GiB Blackwell `SM120` PCIe Gen5 nodes interconnected via dual-port RoCEv2 RDMA without NVLink).

---

## 1. Hardware & Workload Bottleneck Overview

On 8-GPU PCIe Gen5 servers arranged across 4 PCIe switches and dual CPU NUMA sockets (no NVLink):

1. **Intra-Node PCIe Collectives on Long Prefills**: Under standard `TP8`, chunked prefill activations (`56 MiB` to `112 MiB` BF16) traverse cross-NUMA host shared memory (`SHM`), causing default NCCL heuristics to fall back to `RING_LL` (50% flag overhead, `< 24 GB/s` bus bandwidth, accounting for `42%-48%` of `256K` cold prefill latency).
2. **KV Cache Capacity & Mixed-Workload Head-of-Line Blocking**: Replicating attention states across `TP8` limits per-node FP8 KV capacity (`~4.8M` tokens) and stalls incoming `4K` interactive requests behind in-flight `256K` chunked prefills.
3. **Multi-Turn / Shared-Document `200 x 256K` Concurrency**: Achieving tens-of-milliseconds (`15-60 ms`) TTFT at `200` concurrent `256K` sessions requires:
   - Enabling **Automatic Prefix Caching (`--enable-prefix-caching`)** via `HybridKVCacheCoordinator` (which natively skips 1-block `CircularBufferSpec` compressor scratch buffers while caching `4:1` compressed MLA KV, SWA KV, and DSA Indexer K blocks);
   - Enabling `--enable-prefix-caching` on **both** NIXL `kv_producer` (Prefill) and `kv_consumer` (Decode) so `NixlPullConnectorScheduler` transfers **only uncached suffix blocks** (`count = actual - num_computed_tokens`, `< 2 ms` over RoCEv2) while deduplicating shared `256K` prefix blocks in Decode HBM;
   - Raising `--max-num-seqs` to `256` and using **Learned Prefix-Affinity Routing** at the gateway.

---

## 2. Recommended Parallelism & DeepInfer-Aligned Engine Flags

| Subsystem | Recommended Configuration | Rationale |
| :--- | :--- | :--- |
| **Parallelism Layout (Prefill / Standalone)** | `--tensor-parallel-size 4 --data-parallel-size 2 --data-parallel-size-local 2 --enable-expert-parallel` | Keeps `TP4` Sequence-Parallel Attention within a single CPU NUMA domain while scaling MoE routed experts across all 8 GPUs (`EP8`). Increases `256K` cluster prefill throughput by **`+68%`**, expands per-node KV cache capacity **`2.1x`** (to `~10.15M` FP8 tokens/node), and cuts mixed `256K + 4K` short-request TTFT by **`18.5x`**. |
| **Conditional Memory (`Engram`)** | `--engram-config '{"cpu_offload": true, "embedding_across_dp": false}'` | Offloads deterministic $O(1)$ $N$-gram `Engram` tables to pinned host memory via PCIe Gen5 UVA, freeing `> 10 GiB/GPU` of HBM for long-context KV cache blocks. |
| **Speculative Decoding (`DSpark`)** | `{"method": "dspark", "num_speculative_tokens": 5, "enable_adaptive_verification": true}` | Uses DeepSeek-V4.1's built-in semi-autoregressive `DSpark` drafter with confidence-scheduled adaptive verification to reduce large-batch decode verification overhead. |
| **PCIe Gen5 Collective Stack** | `NCCL_PROTO=^LL`, `NCCL_SHM_USE_CUDA_MEMCPY=1`, `NCCL_P2P_LEVEL=PIX`, `VLLM_PCIE_BUTTERFLY_ENABLE=1` | Eliminates `RING_LL` 50% bandwidth loss (`LL128` for small syncs + DMA Copy Engine `Simple` for large buffers) and activates hierarchical 2-stage (`TP4`) / 3-stage (`TP8`) lossless BF16 PCIe butterfly collectives for payloads `>= 8 MiB`. |
| **Prefix Caching & Batch Budget** | `--enable-prefix-caching --kv-cache-dtype fp8 --block-size 128 --max-num-seqs 256` | Unlocks tens-of-milliseconds warm `256K` TTFT and `200+` active sequences per node. Use `--max-num-batched-tokens 8192` per DP group on dedicated Prefill nodes (`4096` on co-located Standalone nodes). |

---

## 3. Production Topology Recipes (4 x 8-GPU 72 GiB Nodes)

### Recipe A: Full-Stack Prefix-Cached PD-Disaggregated (`3P1D` or `2P2D` via NIXL)

Recommended when strict isolation between heavy cold-document prefills and steady decode TPOT is required. Use `3P1D` for cold-prefill-heavy traffic or `2P2D` when `200`-user multi-turn decode concurrency dominates.

#### Prefill Node (`kv_producer`, `TP4 x DP2 + EP8`)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export NCCL_PROTO=^LL
export NCCL_SHM_USE_CUDA_MEMCPY=1
export NCCL_P2P_LEVEL=PIX
export VLLM_PCIE_BUTTERFLY_ENABLE=1
export VLLM_PCIE_BUTTERFLY_MIN_BYTES=8388608
export VLLM_PCIE_BUTTERFLY_TP4_AG_RS=1
export VLLM_HOST_IP=10.0.0.11
export VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.11
export VLLM_NIXL_SIDE_CHANNEL_PORT=19000

vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
  --served-model-name DeepSeek-V4.1-Flash \
  --host 10.0.0.11 --port 8100 \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --mm-encoder-tp-mode data \
  --tensor-parallel-size 4 \
  --data-parallel-size 2 \
  --data-parallel-size-local 2 \
  --enable-expert-parallel \
  --disable-custom-all-reduce \
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false}' \
  --kv-cache-dtype fp8 \
  --block-size 128 \
  --max-model-len 524288 \
  --enable-prefix-caching \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --speculative-config '{"method": "dspark", "model": "deepseek-ai/DeepSeek-V4.1-Flash", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic", "enable_adaptive_verification": true}' \
  --kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_producer", "kv_load_failure_policy": "fail", "kv_connector_extra_config": {"backends": ["UCX"], "kv_lease_duration": 120}}' \
  --enforce-eager
```

#### Decode Node (`kv_consumer`, `TP8 + EP8` Unified Prefix Cache + CUDA Graphs)

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export NCCL_PROTO=^LL
export NCCL_SHM_USE_CUDA_MEMCPY=1
export NCCL_P2P_LEVEL=PIX
export VLLM_HOST_IP=10.0.0.14
export VLLM_NIXL_SIDE_CHANNEL_HOST=10.0.0.14
export VLLM_NIXL_SIDE_CHANNEL_PORT=19000

vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
  --served-model-name DeepSeek-V4.1-Flash \
  --host 10.0.0.14 --port 8100 \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --mm-encoder-tp-mode data \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --disable-custom-all-reduce \
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false}' \
  --kv-cache-dtype fp8 \
  --block-size 128 \
  --max-model-len 524288 \
  --enable-prefix-caching \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.88 \
  --speculative-config '{"method": "dspark", "model": "deepseek-ai/DeepSeek-V4.1-Flash", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic", "enable_adaptive_verification": true}' \
  --kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_consumer", "kv_load_failure_policy": "fail", "kv_connector_extra_config": {"backends": ["UCX"], "kv_lease_duration": 120}}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 4, 8, 16, 24, 48, 96, 160, 256]}'
```

---

### Recipe B: Co-Located Multi-Instance (`4 x (TP4 x DP2 + EP8)`) with Prefix-Affinity Routing

Recommended when maximizing total cluster resident KV cache (`~40.6M` FP8 KV tokens across 4 nodes = `~155` distinct `256K` documents simultaneously in HBM) and eliminating inter-node KV transfer overhead for ultra-low (`~15-50 ms`) cached TTFT:

- Launch each node using the Prefill command above **without** `--kv-transfer-config` / `VLLM_NIXL_SIDE_CHANNEL_*` and with `--max-num-batched-tokens 4096`.
- Configure the front-end router with **Learned Prefix-Affinity + Bounded-Load Overflow**:
  - Route brand-new prefixes (hashed over the first `512` prompt token IDs or `X-Session-Id`) to the least-loaded instance and record `(prefix_hash -> instance_id)` in an LRU table;
  - Route subsequent requests matching `prefix_hash` to the warm instance whenever `active_requests <= min_active + max_affinity_skew`.
