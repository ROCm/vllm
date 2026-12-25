# Kimi K3.1 attention kernels for gfx1250

HIP kernels for the KDA and DSA layers. They replace single kernels of vLLM and AITER: same arguments, same results or the same accuracy, the model code and the server settings stay as they are. Every kernel is **off by default**.

## Turn on

```sh
export VLLM_K31_HIP_KERNELS=kda_prefill,kda_conv,kda_decode,mqa_prefill,topk_prefill,topk_pack,dcp_merge,q_pack,sparse_prefill,lse_correction,mqa_decode,topk_decode,sparse_decode,exchange
```

Five more switches change how the ranks talk to each other: `vup_exchange,allreduce,gather,index_step,own_select`, see "Switches for the exchange between ranks".

- Set it before vLLM is imported, the same on every rank.
- Unset, empty, `0` or `none`: nothing runs from here. An unknown name stops the worker with a `ValueError`.
- A library that cannot be loaded gives one warning in the log, and the installed kernel runs.
- `kda_prefill` needs the AITER branch `omuhamma/gfx1250-flash-kda-prefill-k31`. With another AITER it stays off.

## Kernels and their ranges

A call outside the range runs the installed kernel. No range is tied to one concurrency, page size or number of rows. "Rows" are tokens of the step on this rank.

| Switch | Replaces | Runs for |
|---|---|---|
| `kda_prefill` | FlashKDA (AITER), one or two calls | 1 to 64 prompts, up to 8,192 tokens together, 24 or 12 heads per rank, with or without checkpoints. One prompt from 33 tokens. Mixes for which the installed plan is faster stay there |
| `kda_conv` | causal convolution of q, k, v in the prefill | from 1,472 tokens (24 heads) or 2,049 (12 heads) |
| `kda_decode` | KDA decode core with ReplaySSM | 1 to 128 requests, 1 to 8 rows each, also different numbers of rows, 24 or 12 heads |
| `mqa_prefill` | index scores of the prefill (FP4) | 32 to 262,143 rows, any number of keys and prompts |
| `topk_prefill` | top 2,048 per row, prefill | any number of rows, up to 1,048,576 keys per rank |
| `topk_pack` | the same plus packing for the DCP gather | up to 524,288 keys per rank, 2 to 64 ranks |
| `dcp_merge` | best 2,048 of all ranks, prefill | 2, 4 or 8 ranks, any number of rows |
| `q_pack` | query packing to 640 bytes | from 20,000 records (rows x heads), below that the installed kernel is up to 1 us faster |
| `sparse_prefill` | sparse MLA of the prefill | 9 to 8,192 rows (from 24 rows if the caller expects more than 1,024 keys per row), 96 heads |
| `lse_correction` | output correction after the LSE gather | any number of rows, 96 or 48 heads, 2, 4 or 8 ranks |
| `mqa_decode` | index scores of the decode (FP4, pages of 64 keys) | 1 to 8 rows per request. More than 128 requests run in several launches: up to 512 requests with different numbers of rows, up to 256 with equal ones. Score rows of a multiple of 4 keys (see below) |
| `topk_decode` | top 2,048 per row, decode | 1 to 1,024 rows, up to 524,287 keys per rank, score rows of a multiple of 4 keys |
| `sparse_decode` | DCP merge, query packing and sparse MLA of the decode, one launch | 1 to 512 rows, 96 heads, 2, 4 or 8 ranks |
| `exchange` | LSE gather, correction and reduce-scatter of the decode | 1 to 512 rows, up to 48 heads per rank, 2, 4 or 8 ranks on one host |

TP4 (24 heads per rank) and TP8 (12) are both covered. 96 heads after the DCP gather need TP4 with DCP4 or TP8 with DCP8. TP8 with DCP4 gives 48 heads. There `sparse_prefill` and `sparse_decode` leave the work to the installed kernels.

## Times

One GPU (`exchange`: four), microseconds, median. Before every timed launch 12 other programs run and the L2 is flushed, because that is how a server meets a kernel. Installed kernel: the one vLLM or AITER runs with the switch off.

| Switch | Shape | Installed kernel, us | HIP, us | Faster |
|---|---|---:|---:|---:|
| `kda_prefill` | 24 heads, one prompt of 257 tokens | 24.6 | 16.0 | 1.5x |
|  | one prompt of 1,754 | 70.8 | 28.2 | 2.5x |
|  | one prompt of 7,680 | 115.9 | 68.6 | 1.7x |
|  | 5 prompts, 5,990 together | 101.8 | 63.2 | 1.6x |
|  | 16 prompts of 300 | 62.2 | 39.7 | 1.6x |
|  | 64 prompts of 40 | 74.0 | 49.7 | 1.5x |
|  | 12 heads, one prompt of 7,680 | 83.0 | 44.3 | 1.9x |
|  | 12 heads, 16 prompts of 300 | 38.0 | 25.0 | 1.5x |
| `kda_conv` | 24 heads, 3,333 tokens | 13.9 | 10.5 | 1.3x |
|  | 7,680 tokens | 27.0 | 24.2 | 1.1x |
|  | 17 prompts, 7,680 together | 36.8 | 25.4 | 1.4x |
| `kda_decode` | 24 heads, 1 request x 8 rows | 9.7 | 4.9 | 2.0x |
|  | 16 x 6 | 16.3 | 7.5 | 2.2x |
|  | 48 x 5 | 34.5 | 15.5 | 2.2x |
|  | 128 x 8 | 87.6 | 42.1 | 2.1x |
|  | 12 heads, 16 x 6 | 10.9 | 5.5 | 2.0x |
|  | 12 heads, 48 x 5 | 22.0 | 9.6 | 2.3x |
| `mqa_prefill` | 90 rows x 36,480 keys | 9.7 | 7.1 | 1.4x |
|  | 3,679 x 36,480 | 152.6 | 122.3 | 1.2x |
|  | 7,770 x 17,280 | 146.4 | 115.1 | 1.3x |
| `topk_prefill` | 32 rows x 17,280 keys | 19.8 | 7.2 | 2.8x |
|  | 3,679 x 36,480 | 82.5 | 53.0 | 1.6x |
|  | 7,770 x 17,280 | 106.5 | 65.8 | 1.6x |
| `topk_pack` | 4 ranks, 240 x 17,280 | 24.5 | 9.7 | 2.5x |
|  | 3,679 x 36,480 | 106.1 | 56.4 | 1.9x |
|  | 7,770 x 17,280 | 148.6 | 72.0 | 2.1x |
| `dcp_merge` | 4 ranks, 240 rows | 99.5 | 7.3 | 13.6x |
|  | 3,679 rows | 670.3 | 28.6 | 23.4x |
|  | 7,770 rows | 1296.3 | 67.1 | 19.3x |
| `sparse_prefill` | 16 rows, about 512 keys each | 14.7 | 11.7 | 1.3x |
|  | 257 rows | 29.3 | 22.7 | 1.3x |
|  | 1,754 rows | 147.1 | 78.5 | 1.9x |
|  | 7,770 rows | 563.0 | 293.1 | 1.9x |
| `lse_correction` | 4 ranks, 90 rows | 7.6 | 3.2 | 2.4x |
|  | 1,754 rows | 73.6 | 29.6 | 2.5x |
|  | 7,770 rows | 313.3 | 107.0 | 2.9x |
| `q_pack` | 90 rows | 2.9 | 3.0 | 1.0x |
|  | 7,770 rows | 33.2 | 27.7 | 1.2x |
| `mqa_decode` | 1 request x 8 rows, 250,000 keys | 7.9 | 5.9 | 1.3x |
|  | 16 x 6, 36,480 | 11.8 | 8.0 | 1.5x |
|  | 48 x 5, 17,280 | 16.9 | 10.6 | 1.6x |
|  | 200 x 3, 60,000 | 56.9 | 49.5 | 1.1x |
| `topk_decode` | 96 rows x 36,480 keys | 21.6 | 10.6 | 2.0x |
|  | 240 x 17,280 | 21.5 | 9.3 | 2.3x |
|  | 240 x 36,480, 1,100 scores above 0 | 227.9 | 9.9 | 23.0x |
| `sparse_decode` | 4 ranks, 1 request x 8 rows | 23.0 | 12.7 | 1.8x |
|  | 16 x 6 | 36.1 | 18.1 | 2.0x |
|  | 48 x 5 | 60.9 | 20.1 | 3.0x |
|  | 64 x 8 | 98.8 | 41.3 | 2.4x |
| `exchange` | 4 ranks, 96 rows | 66.1 | 28.8 | 2.3x |
|  | 240 rows | 75.0 | 38.1 | 2.0x |
|  | 512 rows | 124.3 | 66.4 | 1.9x |


Seldom, a launch of any kernel takes 2 to 8 ms, the installed ones too: with `kernel.numa_balancing=1` Linux moves memory between NUMA nodes and the driver stops the queues of the process meanwhile. Medians do not change.

## Switches for the exchange between ranks

They need the same value on every rank. The environment, shapes, types and the group size decide which path a call takes, never the state of one rank.

| Switch | What it does | Files | Bench, us, before and after |
|---|---|---|---|
| `q_pack` (also above) | Packs the DCP query to 640 bytes before the gather instead of after it. Queries of up to 512 rows outside a captured graph stay in BF16 | `mla_attention.py` | projection, packing and gather of 7,770 rows, with `gather`: 1,368 and 584 |
| `vup_exchange` | Output exchange, LSE correction and W_UV projection of the prefill in one launch | `dcp.py` | 7,770 rows: 1,794 and 189 |
| `allreduce` | All-reduce above 128 rows on AITER's kernels, up to their limit of 32 MiB | `cuda_communicator.py` | with the residual, 240 rows: 23.6 and 12.6 |
| `gather` | All-gather on AITER's kernel up to its limit, above it RCCL with 8-byte elements | `cuda_communicator.py` | query of 7,770 rows in BF16: 995 and 663 |
| `index_step` | Keeps the token map of a chunk for all index layers and drops fills that the merge overwrites | `backends/mla/indexer.py`, `ops/rocm_aiter_mla_sparse.py` | 0.5 to 1.3 ms less GPU time per prefill step (calculated) |
| `own_select` | Gathers only the 4-byte scores, every rank finds its own winners. Off with ShardQ | `sparse_attn_indexer.py`, `ops/rocm_aiter_mla_sparse.py` | gather and merge of 3,679 rows: 259 and 147 |

`sparse_prefill` and `q_pack` do their work under DCP only with the query packed before the gather, so `q_pack` turns on both.

## What the caller must guarantee

The wrappers check types, shapes, strides, alignment and overlap. They do not read values on the GPU.

- Starts, ends, lengths, slots and block numbers are in range.
- Every request of a step has its own state slot, its own replay rows, and checkpoint rows that no other request of the step uses.
- FlashKDA: give the CPU copy of the prompt offsets on every call. Do not overwrite an offsets tensor in place between calls.
- `exchange`: the ranks vote once, on the first eager call. All of them need the switch on, the same order of steps and the same shapes. A rank whose library is missing votes no, and all ranks stay with the installed exchange.
- When FlashKDA graphs are captured on one stream, warm up the longest prompt with a checkpoint first. Growing sizes keep many workspaces alive (4.5 GB instead of 0.13 GB for 74 lengths).

## Libraries

The `lib*.so` files (and `exchange/fast.so`) are the builds that were tested, their sources are next to them. `.gitignore` excludes `*.so` and `*.hip`, so add changed ones with `git add -f`. A plain build is

```sh
clang++ -x hip --rocm-path=/opt/rocm --offload-arch=gfx1250 -O3 -std=c++20 -ffp-contract=off -fPIC -shared -L/opt/rocm/lib -lamdhip64 NAME.hip -o libNAME.so
```

Some kernels were built with more options (kernel argument preload, two passes for the size of their code prefetch, exact waits after the build), so a plain build works but does not give the same machine code. After every rebuild check the code prefetch: a prefetch past the end of a kernel is a real memory fault.

## Known limits

- The score rows of the decode have the width `max-model-len` divided by the ranks. It must be a multiple of 4, as with 1,048,576 or 200,000 on 4 ranks. With 145,000 (36,250 keys) the installed decode index and top-k run.
- Above 256 rows `sparse_decode` needs two rounds on the GPU: 256 rows 22 us, 260 rows 35 us, 512 rows 42 us.
- `sparse_prefill` is up to 2.5 us slower than the installed kernel for 200 to 400 rows at the very start of a context, where a row has fewer than about 70 keys on a rank.
- The installed prefill top-k can return wrong ids above 262,144 keys per rank. `topk_prefill` and `topk_pack` do not have this limit.
- Tested at kernel level through the vLLM and AITER functions. No server run was made with these versions.
