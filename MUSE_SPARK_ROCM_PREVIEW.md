# Muse Spark Open on ROCm (MI355X): optimization preview, 2026-12-11 (updated 2026-12-12)

This branch is a preview of the Muse Spark Open optimizations for ROCm (MI355X, gfx950) that are under review in vLLM and AITER. It is the 13 open vLLM PRs below merged on `main` at [`61fffbc9c8`](https://github.com/vllm-project/vllm/commit/61fffbc9c8) (2026-12-11) in landing order, with the merge conflicts resolved by hand. It replaces the [11-17 preview](https://github.com/ROCm/vllm/tree/mawong/muse-spark-rocm-preview-1117).

It is not for production. The branch is rebuilt as the PRs change. Please send feedback on the individual PRs.

## Contents

| # | PR | title | head |
| --- | --- | --- | --- |
| 1 | [#69191](https://github.com/vllm-project/vllm/pull/69191) | FlyDSL FP8 extend kernel for the FP8-query prefill path | `5176d29d48` |
| 2 | [#71778](https://github.com/vllm-project/vllm/pull/71778) | Monokernel: compile launchers once, fail-stop on peer timeouts, lower HM / HA fixed costs | `014e0ccac1` |
| 3 | [#71784](https://github.com/vllm-project/vllm/pull/71784) | GQA verify: output gate in the merge kernels, FP16 partials | `3708934d94` |
| 4 | [#71785](https://github.com/vllm-project/vllm/pull/71785) | Prefill glue: one-launch EP finalize, fused Ulysses O-gate and FP8 quant | `4618f8a6fe` |
| 5 | [#73638](https://github.com/vllm-project/vllm/pull/73638) | Prefill MoE: stage 1 on AITER's MXMOE gemm1, stage 2 on its sorted rows | `d435718441` |
| 6 | [#71786](https://github.com/vllm-project/vllm/pull/71786) | MoE expert replicas: hot-expert and EP ring1 placements, prefill route split | `1a10548a96` |
| 7 | [#71787](https://github.com/vllm-project/vllm/pull/71787) | Vocab-sharded verification for greedy and top-k batches, target and DSpark draft side | `0fe5aec87d` |
| 8 | [#71788](https://github.com/vllm-project/vllm/pull/71788) | Monokernel: FP8 dense weights and FP8 (e4m3) KV cache for the decoder and the DSpark drafter | `1b461bacd5` |
| 9 | [#71789](https://github.com/vllm-project/vllm/pull/71789) | Fused all-reduces, a fused qkv GEMM epilogue and skinny decode GEMMs for TEP decode | `9c0889e11d` |
| 10 | [#73200](https://github.com/vllm-project/vllm/pull/73200) | Monokernel K3: EP ring1, a faster 8 / 16-row schedule, wave-split full attention | `2d72a6ea4a` |
| 11 | [#73204](https://github.com/vllm-project/vllm/pull/73204) | Monokernel: request-count dispatch, layers 1 / 61 on the regular FP8 path, EP ring1 on the ring1 placement's copies | `695a6dec46` |
| 12 | [#73136](https://github.com/vllm-project/vllm/pull/73136) | DSpark draft on the target's fused layer path, and a fused draft head | `f4bcc25034` |
| 13 | [#73143](https://github.com/vllm-project/vllm/pull/73143) | Ulysses prefill exchanges on the copy engines | `1c427dc89a` |

Since the 12-11 build, #73200 has one more commit: the monokernel's 8-row `final_pick` poll no longer keeps its per-lane masks live across the spin, which keeps SGPR pressure under the limit (bitwise unchanged). #73204 is rebased onto it.

AITER changes the measured stack used (all open; each applies cleanly on AITER `v0.1.31.post1`):

- [ROCm/aiter#9500](https://github.com/ROCm/aiter/pull/9500) (branch `mawong/a2-sorted-rows`): FlyDSL MoE stage 2 on sorted-order A rows. #73638's fast path needs it; without it #73638 keeps the current stage 1. The measured runs used the same kernel change applied as a Python overlay; #9500's head adds only input checks on top.
- [ROCm/aiter#9211](https://github.com/ROCm/aiter/pull/9211) (branch `mawong/a1-muse-spark-rows`): tuned EP-prefill FMoE rows, the N=4096-K=8192 per-token FP8 GEMM config and FP8 draft bpreshuffle rows. The measured runs carried its FMoE rows and GEMM config, and draft rows for the same shapes (loaded, but used only by the opt-in FP8 draft, which was not measured).
- [ROCm/aiter#9624](https://github.com/ROCm/aiter/pull/9624) (branch `mawong/a3-muse-spark-bf16-oproj`): four BF16 Triton rows for the TEP8 `o_proj` shape (N=8192, K=1024, M 40-64). They serve the TEP8 cap-8 points.
- Not needed: ROCm/aiter#9269 (Triton unified attention); this stack's FP8 prefill attention is #69191's FlyDSL kernel.
- Not in any AITER PR yet: 56 more tuned rows (6 decode FMoE, 50 BF16 GEMM; no hipBLASLt solution indices), in [`muse_spark_preview/`](muse_spark_preview). The generic expert load profile for TEP4 hot replicas is there too (`expert_load_profile.npy`: per-layer expert selection loads `[62, 256]` on Python standard-library code, C headers and package README text; no benchmark prompts. `tools/expert_load_profile.py` builds one for other workloads).

## Build

The measured image is vLLM's ROCm nightly runtime `vllm/vllm-openai-rocm:base-nightly-rocm101-f07ca06331e194be6b7ef56504f38a0f258535ee` (ROCm 10.1, PyTorch 2.14, AITER 0.1.31.post1, FlyDSL 0.5.5, Python 3.14.10). It has every dependency except `meteorjson`, which `main` now requires. Inside it:

```bash
git clone -b mawong/muse-spark-rocm-preview-1211 https://github.com/ROCm/vllm.git && cd vllm
pip install 'meteorjson>=3.13.0,<4' fastokens==0.3.6
PYTORCH_ROCM_ARCH=gfx950 pip wheel --no-build-isolation --no-deps -w dist . && pip install --no-deps dist/vllm-*.whl

# AITER: the three PRs over the installed v0.1.31.post1 package, plus this branch's extra rows
A=$(python3 -c 'import aiter, os; print(os.path.dirname(os.path.dirname(aiter.__file__)))')
for pr in 9500:d9b6e5b11d 9211:3dfe781cd3 9624:8e97feb87e; do  # PR:measured head (the .diff follows the live head)
  curl -sL https://github.com/ROCm/aiter/pull/${pr%:*}.diff | git -C "$A" apply --exclude='op_tests/*'; done
cp muse_spark_preview/*.csv "$A/aiter/configs/model_configs/"
```

AITER merges every `model_configs/*<op>_tuned_*.csv` with its default table, so these rows need no environment variables. (The measured runs passed the same rows as explicit `AITER_CONFIG_FMOE` / `AITER_CONFIG_GEMM_BF16` / `AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE` lists.) AITER writes the merged tables under `/tmp`; when two servers share a node, give each its own `TMPDIR`.

## Recommended launch commands

Common environment and arguments of every measured point:

```bash
export VLLM_ROCM_USE_AITER=1 VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE=bf16 VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_KV_CACHE_LAYOUT=LBHNC \
  HSA_NO_SCRATCH_RECLAIM=1 VLLM_USE_RUST_FRONTEND=0 VLLM_USE_FASTOKENS=1 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900
M=amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4
COMMON=(--reasoning-parser muse --enable-auto-tool-choice --tool-call-parser muse --dtype bfloat16
  --distributed-executor-backend mp --language-model-only --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
  --enable-prefix-caching --enable-chunked-prefill --attention-backend ROCM_AITER_FA --max-model-len 1048576
  --max-num-batched-tokens 16384 --gpu-memory-utilization 1.0 --kv-cache-dtype fp8 --enable-expert-parallel
  --attention-config '{"use_prefill_query_quantization":true,"use_prefill_exp_free_softmax":true}'
  --quantization-config '{"targets":{"re:.*\\.(qkv_proj|pooler|unpooler)$":"fp8_per_channel","*layers.0.feed_forward.experts*":"mxfp4","*layers.61.feed_forward.experts*":"mxfp4"}}')
SPEC='{"method":"dspark","model":"Inferact/Muse-Spark-Open-DSpark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","enable_adaptive_verification":false,"attention_backend":"ROCM_AITER_FA","vocab_sharded_verification":true}'
```

Frontend: the Python frontend with the `fastokens` tokenizer (`VLLM_USE_FASTOKENS=1`, with the `fastokens` package from the build step) for both topologies. The TEP8 points were measured with it; the TEP4 points were measured without it and the recipe now enables it there too, as no TEP4-specific cost was found. The `is_reasoning_end` prompt-tail fix is not in this stack; it is pending upstream as [vllm#73724](https://github.com/vllm-project/vllm/pull/73724) (open draft).

The measured runs added `"rejection_sample_method":"synthetic","synthetic_acceptance_length":4.05` to `SPEC` (InferenceX CI method, see Results). Drop them to serve with real acceptance.

**TEP8 (8 GPUs): monokernel at 1-2 requests, regular path at 3-8.** `CAP` / `SI` per point: c1 `1` / `1`; c4 `1` / `40`; c7 `1` / `50`; c17 `2` / `40`; c28 and c32 `8` / `20`.

```bash
VLLM_ROCM_MUSE_SP_MIN_TOKENS=3584 \
vllm serve $M "${COMMON[@]}" --tensor-parallel-size 8 --speculative-config "$SPEC" \
  --monokernel --block-size 16 --max-num-seqs $CAP --prefill-schedule-interval 48 --stream-interval $SI \
  --additional-config '{"ulysses_prefill":"full","monokernel_requests":[1,2],"monokernel_ep_ring1":true}' \
  --expert-replica-config '{"placement":"ring1"}'
```

At cap 8, steps with 3-8 requests run the regular FP8 path; #9624's rows serve their `o_proj` at 5-8 requests (M 40-64).

**TEP4 (4 GPUs, two servers per node on GPUs 0-3 and 4-7).** `CAP` / `PSI` per point: c24 `48` / `192`; c28 `56` / `192`; c36 `72` / `96`; c48 `96` / `128`; c58 `96` / `128`. c48 and c58 also add vLLM's native CPU KV offload (`OFFLOAD`).

```bash
OFFLOAD=()                                  # c24, c28, c36
# c48, c58: 800 GiB host KV tier per server
# OFFLOAD=(--kv-offloading-size 800); export PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024
vllm serve $M "${COMMON[@]}" --tensor-parallel-size 4 --speculative-config "$SPEC" \
  --max-num-seqs $CAP --prefill-schedule-interval $PSI --stream-interval 20 "${OFFLOAD[@]}" \
  --additional-config '{"ulysses_prefill":"full"}' \
  --expert-replica-config "{\"num_replicas\":4,\"load_profile\":\"$PWD/muse_spark_preview/expert_load_profile.npy\"}"
```

CPU KV offload at TEP4 c48 and c58:

- `--kv-offloading-size` is in GiB per server, over its 4 ranks. With the default native backend, vLLM adds the `OffloadingConnector`; the GPU KV pool stays the same size.
- `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024`: PyTorch's pinned host allocator rounds each allocation up to the next power of two unless it is larger than this threshold, which is unlimited by default. The offload tier is one large pinned tensor per KV cache tensor on each rank, so without the setting it can pin up to ~2x its configured size. Only pinned allocations above 1 GiB change.
- Host memory: 800 GiB per TEP4 server is about 58% of one NUMA node on the measured nodes (2 NUMA nodes of ~1.35 TiB each); two servers per node pin 1.6 TiB of the node's ~2.7 TiB. Scale the size down on hosts with less memory.
- Off at c36 and below: at c36 the GPU pool already holds the working set (the CPU tier added 0.2 points of prefix hit rate), and offload measured slightly negative (0.96 / 0.97 product vs no offload in two same-node rounds, each within single-run noise). c24 and c28 were not tested with offload.
- TEP8: the monokernel refuses KV connectors, so the TEP8 recipe has no offload.

## Results

How these were measured:

- This stack's code, built as above, on 8x MI355X nodes, 2026-12-11 (TEP4 c48 and c58: 2026-12-12). The measured build had #73200 without its `final_pick` poll commit; the rest of the code is the same. Every server checked at startup that it ran this tree, the AITER changes and the tuned rows, and after the run that each PR's code path had engaged.
- AgentX harness 1.0.12, dataset `semianalysis_cc_traces_weka_062126`, 3600 s per point after 10 warmup requests per lane, a fresh server per point, one run per point except TEP4 c48 and c58.
- TEP4 c48 and c58: two rounds per point on one node. Each round ran an offload server and a no-offload server at the same time on the two halves, swapping halves between rounds. The table shows the offload round with the lower p90 product vs SGLang: c48 round 2, c58 round 1. Each round had one offload tier on the node; with both halves offloading, an earlier c58 run measured 70,208 tok/s/GPU (**1.89** (2.35)).
- DSpark with 7 draft tokens and synthetic acceptance length 4.05, as in the InferenceX CI.
- Reference: SGLang's MI355X InferenceX run 47976344016 (2026-12-09), at the same 11 points as its recipe. Our stream interval matches SGLang's at every point. TokenSpeed: its 2026-11-25 InferenceX points where the concurrency matches.
- Product = (throughput ratio) x (ITL_ref / ITL_ours), ITL = aiperf's `inter_token_latency` (InferenceX `itl`). Above 1 means faster. The headline is at p90, as on the InferenceX dashboard; p50 in parentheses.
- Noise: throughput moves by about 1-3% and p90 ITL by a few percent between runs of the same point. Direct-compaction stalls (Linux memory compaction, counted per node during each run) were 0-40 for most runs and 168 at TEP8 c32, whose p90 may carry some of that.

| point | cap | tok/s/GPU | ITL p50 / p90 (ms) | TTFT p50 / p90 (s) | SGLang tok/s/GPU, ITL p90, TTFT p90 | product vs SGLang | product vs TokenSpeed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TEP8 c1 | 1 | 3,922 | 1.41 / 1.50 | 0.20 / 0.31 | 3,845, 1.46, 1.01 | **0.99** (1.01) | 1.15 (1.15) |
| TEP8 c4 | 1 | 5,101 | 1.27 / 1.42 | 0.21 / 2.35 | 4,801, 1.40, 2.54 | **1.05** (1.06) | 1.45 (1.24) |
| TEP8 c7 | 1 | 6,749 | 1.25 / 1.41 | 0.32 / 5.13 | 6,507, 1.38, 4.84 | **1.02** (1.02) | - |
| TEP8 c17 | 2 | 15,367 | 1.61 / 1.93 | 1.43 / 8.92 | 14,571, 1.99, 10.39 | **1.09** (1.10) | - |
| TEP8 c28 | 8 | 25,830 | 2.79 / 3.81 | 0.56 / 2.70 | 22,601, 4.58, 5.08 | **1.37** (1.48) | 1.35 (1.55) |
| TEP8 c32 | 8 | 30,058 | 3.01 / 3.88 | 0.65 / 5.37 | 25,160, 4.78, 7.03 | **1.47** (1.48) | - |
| TEP4 c24 | 48 | 41,258 | 3.97 / 4.99 | 2.14 / 3.92 | 38,633, 7.10, 3.01 | **1.52** (1.47) | - |
| TEP4 c28 | 56 | 45,871 | 4.26 / 5.51 | 2.36 / 4.37 | 41,861, 7.75, 3.39 | **1.54** (1.49) | 1.61 (1.66) |
| TEP4 c36 | 72 | 57,127 | 4.94 / 6.44 | 1.72 / 3.11 | 49,399, 10.18, 3.04 | **1.83** (1.74) | 1.91 (1.93) |
| TEP4 c48 | 96, offload | 67,606 | 6.19 / 8.51 | 2.73 / 4.86 | 56,553, 15.43, 2.82 | **2.17** (2.30) | - |
| TEP4 c58 | 96, offload | 75,948 | 8.28 / 11.41 | 3.49 / 6.26 | 57,816, 17.88, 6.10 | **2.06** (2.49) | - |

The other offload rounds measured c48 67,528 tok/s/GPU at ITL 6.21 / 8.44 ms (**2.18** (2.29)) and c58 76,290 at 8.18 / 11.09 ms (**2.13** (2.54)). The no-offload servers of rounds 1 / 2 measured c48 63,982 / 64,549 tok/s/GPU at ITL p90 9.79 / 9.80 ms (**1.78** / **1.80**) and c58 50,933 / 52,350 at 45.38 / 39.75 ms, TTFT p90 17.03 / 19.16 s (**0.35** / **0.41**). Offload raised the realized prefix hit rate from 93.7% to 95.3% at c48 and from 87.3-87.6% to 95.0% at c58.

TokenSpeed's TP8 points are TP8 without EP.

**Decode step and prefill vs our research prototype.** The PRs were cut from a research branch that served the earlier previews. Step bench, same-node pairs (TEP8: whole-node servers alternating; TEP4: both arms on the two halves, swapped per round), 100k-token context, synthetic acceptance 4.05, decode step p50, paired per seed (95% CI). PR stack = the same PR heads except #73136 and #73204, which carried interim versions of the fixes since pushed, and without #9624's rows.

| point | PR stack vs research prototype | n |
| --- | --- | --- |
| TEP8, 1 request (monokernel) | **-0.29 ms/step** [-0.32, -0.26] (5.62-5.63 vs 5.91) | 8 |
| TEP8, 2 requests (monokernel) | **-0.57 ms/step** [-0.61, -0.52] (7.01-7.04 vs 7.54-7.64) | 8 |
| TEP8, 8 requests | +0.13 ms/step [+0.05, +0.21] (+1.1%) | 16 |
| TEP4, 24 requests | -0.02 ms/step [-0.21, +0.16] | 12 |
| TEP4 TTFT, 16k / 8k new tokens over ~100k cached | **-22.1 ms** [-25.6, -18.6] / **-12.1 ms** [-13.0, -11.1] (336 vs 359 / 195 vs 208) | 4 rounds |

The 8-request gap is a BF16 `o_proj` table the prototype had and the PRs do not. #9624's rows close it: with them the PR stack measured -0.32 ms/step at 8 requests [-0.47, -0.17] (4 seeds, ABBA on one node; 2 and 4 requests unchanged).

## Accuracy

There is no stack-level accuracy run on this build. Each PR carries its own gates against the same build with the feature off (or `main` / its parent), with real acceptance:

- MATH-500: #71786 (TEP4 hot replicas, +0.4 pp [-1.0, +1.8]), #71787 (97.2% vs 97.1%), #71788 (FP8 dense + FP8 KV under the monokernel, 978 vs 973 of 1000, McNemar p 0.50), #71789 (INT8 two-hop all-reduce, -0.36 pp [-0.84, +0.12] over 16 passes), #73200 (K3 schedule, +0.9 pp [-0.3, +2.1]), #73143 (copy engines, +0.42 pp ±0.79).
- #69191 vs #67145: MATH-500, RULER niah_multikey_3 at 256k / 512k / 1M and LongBench v2; every interval includes 0. #71789: RULER niah_multikey_3 at 512k, +0.31 [-1.67, +2.29].
- Logprobs: #71785 and #73143 (TEP2 prompt logprobs vs the RCCL / non-Ulysses stream, within tolerance), #73638 (16k prompts, at the re-chunking floor), #73200 (EP ring1 and wave-split attention) and #73204 (greedy probes, within the spread between serving configurations).
- Draft acceptance: #73136 (acceptance length 4.099 vs 4.096 on MATH-500 subsets; the monokernel drafter is bitwise equal to the stock draft layers).
- Bitwise: #71778 and the codegen parts of #69191 and #71784 are bitwise against their parents.

## Known limitations

- gfx950 (MI355X) only, TEP4 and TEP8 (`--enable-expert-parallel`). The monokernel needs `--block-size 16`.
- TEP4 TTFT p90 is higher than SGLang's at c24, c28 and c48 (3.92 / 4.37 / 4.86 s vs 3.01 / 3.39 / 2.82 s) and close at c36 and c58 (3.11 vs 3.04 s, 6.26 vs 6.10 s). SGLang's TP4 recipe adds a host-DRAM prefix-cache tier (HiCache) at every point; this recipe adds vLLM's CPU KV offload at c48 and c58 only.
- CPU KV offload pins 800 GiB of host memory per TEP4 server (see the launch notes).
- The AITER changes above are not merged. Without #9500, #73638 falls back to the current stage 1; without #9211 / #9624 and the extra rows, the affected GEMMs and MoE calls use AITER's default dispatch. The PRs' own numbers state which AITER they ran on.
- Only the BF16 DSpark draft (as shipped) was measured here. The opt-in FP8 draft (`"quantization":"fp8_per_channel"` in the speculative config) works with #73136's fix but was not measured on this build.

AI assistance (Claude Code) was used to prepare this branch. I have carefully reviewed the changes, tests, and results.
