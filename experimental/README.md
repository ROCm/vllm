# vllm: experimental and untested work (saved 2026-12-14)

Nothing here was tested end to end unless the note says so. It is saved because the dev machine goes away.

## 1. Uncommitted changes, one patch per worktree (`experimental/uncommitted/`)

Restore one: `git checkout <base> && git apply experimental/uncommitted/<name>.patch`. Every base commit is reachable from this branch (see section 2) or already on GitHub.

| Patch | What | Base commit | Files |
|---|---|---|---:|
| `p3_vllm.patch` | 12/11 p3: indexer glue + DSpark aux-bank zero-copy (also has an MLA q concat change you said to drop) | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 5 |
| `vllm-a4w4-1212.patch` | a4w4 MoE flag (built, not recommended) | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 2 |
| `vllm-acc.patch` | 11/28 accuracy-debug change in parallel_state | `7f9fe09504` 2026-11-28 [ROCm][gfx1250] Kimi-K3: Gluon AttnRes and aiter GEMM for th | 1 |
| `vllm-dcp-1212b.patch` | 12/12 dcp agent: merge select v9, gather pieces, one-kernel LSE mask, skip q_pe copy (on top of the p5 tree) | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 13 |
| `vllm-dcp4.patch` | 12/06 DCP4 work in progress (parallel_state + sparse MLA backend) | `a0997e3612` 2026-12-06 [Distributed] Reuse the TP group as the DCP group when the r | 2 |
| `vllm-dcp4fix-integ.patch` | identical copy of vllm-p5-dcp4fix | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 13 |
| `vllm-idle-1212b.patch` | 12/12 idle agent: stop the DCP pack kernel recompiling per shape (gfx1250 only) | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 1 |
| `vllm-idle-a2.patch` | 12/12 idle agent on the A2 tree: MoE/AttnRes direct-launch opt-ins + DCP pack fix | `3d9d9f5e76` 2026-12-11 [ROCm][Kimi-K3] external KDA replay records: KDA layers only | 6 |
| `vllm-idx-1212b.patch` | 12/12 idx agent: cp_gather rewrite (83 -> 6 us per call at c1) | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 4 |
| `vllm-p1-dcptopk.patch` | 12/11 p1: DCP indexer top-k select (Gluon merge, one merge per layer) | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 4 |
| `vllm-p2-dcp.patch` | 12/11 p2: DCP head-major query gather/output and comm changes | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 4 |
| `vllm-p4-1211.patch` | 12/11 p4: SiTU-and-mul hook | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 2 |
| `vllm-p5-dcp4fix.patch` | 12/11 p5: DCP4 combined tree (13 files) | `85bc165441` 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at e | 13 |
| `vllm-prefill-b300.patch` | extra edge-case tests for the B300-style prefill cadence branch | `a4f48034d9` 2026-12-11 [Core] Single-engine prefill cadence from the last prefill s | 1 |
| `vllm-prefill-tokenspeed.patch` | extra edge-case tests for the TokenSpeed-style scheduler (the scheduler itself is in omuhamma/k31-1250) | `50d9df6224` 2026-12-11 [Core] Opt-in TokenSpeed-style decode intervals that hold wh | 1 |
| `vllm-topk-hint.patch` | 12/08 DSA decode top-k hint | `379774e318` 2026-12-08 [ROCm][gfx1250] Custom all-reduce for at most 128 rows; larg | 3 |

Do not enable the 12/11 GEMM XCD remap: it faulted GPU 3.

## 2. Local-only commits kept in this branch history

The first commit on this branch is a merge with the `ours` strategy: it changes no files, it only makes these local branches reachable so their commits are on GitHub.

| Local branch | Tip | Last commit |
|---|---|---|
| `k31-dsa-topk` | `5a6c8d4690` | 2026-12-03 [ROCm][gfx1250] DSA prefill top-k: use the aiter Gluon kernel whenever aiter has |
| `k31-gluon-moe` | `84bbae6eb8` | 2026-12-03 [ROCm][gfx1250] Kimi-K3 Gluon MoE: call aiter moe_a8w4_forward |
| `k31-gluon-moe-noattnres-test` | `2c68720b4f` | 2026-12-03 Revert "[ROCm][gfx1250] Kimi-K3: AttnRes through the AITER mix-ahead schedule" |
| `k31-gluon-moe-noreplay-test` | `38d007143d` | 2026-12-04 Revert "[ROCm] Kimi-K3 KDA: ReplaySSM spec decode on the AITER Gluon kernel" |
| `k31-replay-align` | `a244b0c1d3` | 2026-12-03 [ROCm][Kimi-K3] KDA replay align: detect replay layers only on MambaBase (mocks  |
| `k31-replayssm` | `6e9950fb19` | 2026-11-29 [ROCm] Kimi-K3 KDA ReplaySSM: keep the draft-token state blocks |
| `omuhamma/k31-c48-capacity` | `ffe2515637` | 2026-12-10 [ROCm][Kimi-K3] opt-in packed KDA replay records: one spec block per KDA group |
| `omuhamma/k31-dcp4` | `a0997e3612` | 2026-12-06 [Distributed] Reuse the TP group as the DCP group when the ranks match |
| `omuhamma/k31-dcp4-replay` | `d041a89072` | 2026-12-06 [ROCm][Kimi-K3] KDA replay align test: pass 1 + num_spec state slots per row |
| `omuhamma/k31-dsa-prologue` | `f37a52e689` | 2026-12-07 [ROCm][gfx1250][Kimi-K3.1] One-launch MXFP4 DSA indexer prologue |
| `omuhamma/k31-fp4-indexer` | `20a6bee8b4` | 2026-12-07 [ROCm][gfx1250][Kimi-K3.1] MXFP4 indexer gate: accept the K3.1 text config |
| `omuhamma/k31-gluon-decode-topk` | `a4f23663bb` | 2026-12-08 [ROCm][gfx1250][Kimi-K3.1] DCP1 indexer: opt-in Gluon decode top-k, 64-row gate |
| `omuhamma/k31-gluon-moe-hookup` | `b1bc1704f6` | 2026-12-08 [ROCm][gfx1250][Kimi-K3.1] Gluon a8w4 MoE: log once when the Gluon chain runs |
| `omuhamma/k31-latent-upproj-gluon` | `56d8dc29d4` | 2026-12-09 [ROCm][Kimi-K3] latent up-proj: Gluon add_residual GEMM at every M |
| `omuhamma/k31-moe-sched-1210` | `bce58e1c24` | 2026-12-10 [ROCm][Kimi-K3.1] Opt-in late fork/join of the latent MoE shared experts |
| `omuhamma/k31-moe-stream-overlap` | `8a5bc23d7c` | 2026-12-09 [ROCm][Kimi-K3.1] Opt-in routed-first capture of the latent MoE fork |
| `omuhamma/k31-prefill-b300` | `a4f48034d9` | 2026-12-11 [Core] Single-engine prefill cadence from the last prefill step (B300 vLLM port) |
| `omuhamma/k31-prefill-tokenspeed` | `50d9df6224` | 2026-12-11 [Core] Opt-in TokenSpeed-style decode intervals that hold while requests wait |
| `omuhamma/k31-prefix-granularity` | `350aa49f5c` | 2026-12-07 [Core][Spec Decode] Gate fine-grained DFlash/DSpark drafter prefix hits behind a |
| `pr63243` | `8a00f8899a` | 2026-11-19 Merge branch 'main' into shaoclee/dsv4_upstream_gfx1250_gate_linear |
| `pr64545` | `59dcceab59` | 2026-11-24 [ROCm][Kimi-K3] Add unit tests for the KDA view split, num_spec_tokens and the c |
| `pr66208` | `69ec2fd225` | 2026-11-08 [ROCm][gfx1250] Kimi-K3 FP8 MLA prefill: write fp8 from kv_b and gather the fp8  |
| `pr66280` | `acdf38bd62` | 2026-11-07 [ROCm][gfx1250] Kimi-K3: keep hipBLASLt for latent up-projections above 4096 row |
| `pr68085` | `38a0ca643a` | 2026-11-17 [ROCm][Kimi-K3] Run AITER FlashKDA on the gluon KDA prefill path |
