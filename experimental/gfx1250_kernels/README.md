# gfx1250 kernel experiments

Kernels that were measured on their own and are not connected to the server. Nothing in `vllm/` imports this folder. All times come from kernel tests on four gfx1250 GPUs, one process per GPU. No server run was made, so no end-to-end gain is known. Do not add the gains: some tests share the same GEMMs.

| Folder | What it is | Measured | State |
|---|---|---|---|
| `sparse_prefill` | Sparse attention prefill at DCP 4, 7,680 rows: own push of scores and queries instead of RCCL, selection and page remap in one kernel, two or three streams with their own compute units | With the tuned BF16 GEMMs 7.1 to 8.0 ms less for 23 blocks (112.7 to 104.7 ms at 7 % skew). Median and p90 better in 36 of 36 runs. The compact window variant saves 8.0 to 8.5 ms at low skew, 2.1 ms when one rank owns 80 % | Best candidate, the full-score variant is the safe one |
| `sparse_decode` | Two patches for `dsa_persist_gfx1250`: list capacity of the page filter, then a score sweep before the threshold for uniform groups of six tokens, 6 to 48 rows | 42 rows: 84.2 to 74.4 us per layer, 0.15 to 0.28 ms per step over all row counts | Peers were simulated. The host check still limits DCP to 16 rows |
| `lean_exchange` | AITER patch (branch `omuhamma/gfx1250-lamport-ar-attn-res`): `sp4_attn_res(..., lean=True)` leaves out two barriers | 1.9 ms per prefill step alone, 4.3 ms together with the tuned GEMMs | On hold: one p90 comparison was missed, and the caller has to guarantee that the receive slots are free. This patch holds only the `lean` switch of the tested file and was not run in this form |
| `moe_prefill_b2b` | AITER patch (branch `omuhamma-moe`): scheduling mode of the two A4W4 GEMMs | 0.2 to 0.3 ms per prefill step | Can be slower at 8,192 rows |

## sparse_prefill

- `chain.py` is the schedule of one attention site: streams, barriers and compute unit reservations. `direct_site.py` holds the variant without its own streams.
- `win.h`, `win.hip`: compact windows and the fused decision and remap. `rest_remap.hip`: rows that the windows cannot decide. `own_select_remap/`: selection and remap from the full scores (`-DOSR_STAGE_LDS=1` or `0`).
- `push/`, `score/`, `m96/`, `ref/`: attention kernels built from `sm97.hip` (`build_push.sh DIR`). `score/` and `push/` send to the peers.
- `spush.py` is the four-rank test driver (stages `bits`, `race`, `time`). It shows the setup and the checks. It does not run from here as it is: the compiled libraries, the cache and the GEMM bundle for the combined timing are not included. `VLLM_SOURCE_ROOT` names the folder with the installed `vllm` and `aiter`.
- Every kernel that waits for a peer needs a time limit and a review of the barriers before the first launch. Wrong synchronization can hang the machine.

## sparse_decode

Apply both patches in number order with `patch -p1` in the root of this repository. Use a fresh workspace and capture new graphs afterwards.
