# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Kimi-K3 KDA ReplaySSM with --mamba-cache-mode align.

Drives the V2 align machinery (pre-copy, ReplaySSM commit, postprocess) around
AITER's real KDA verify over random acceptances that cross block boundaries,
then resumes a request from its cached prefix. ReplaySSM must match the
snapshot (no ReplaySSM) baseline in outputs and in every cached state.
"""

import pytest
import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.worker.mamba_utils import (
    MambaSpecDecodeGPUContext,
    preprocess_mamba_align_fused_kernel,
)

aiter_kda = pytest.importorskip("aiter.ops.triton.attention.kda")
if not torch.cuda.is_available() or aiter_kda._ARCH != "gfx1250":
    pytest.skip("needs AITER's gfx1250 Gluon KDA decode", allow_module_level=True)

H, D, CONV_DIM, CONV_W = 4, 128, 64, 6
NUM_SPEC, BLOCK, MAX_REQS, MAX_COLS = 3, 8, 4, 40
DEV = torch.device("cuda")


class _Mode:
    """One mode's state pools, align bookkeeping and V2 copy context."""

    def __init__(self, replay: bool, bt: torch.Tensor):
        self.replay = replay
        self.bt = bt
        num_blocks = bt.numel() + 1
        ds = is_conv_state_dim_first()
        self.ssm = torch.zeros(num_blocks, H, D, D, device=DEV)
        conv_shape = (CONV_DIM, CONV_W) if ds else (CONV_W, CONV_DIM)
        self.conv = torch.zeros(num_blocks, *conv_shape, device=DEV)
        i32 = dict(dtype=torch.int32, device=DEV)
        i64 = dict(dtype=torch.int64, device=DEV)
        conv_stride = self.conv.stride(1)
        self.ctx = MambaSpecDecodeGPUContext(
            state_base_addrs=torch.tensor(
                [self.conv.data_ptr(), self.ssm.data_ptr()], **i64
            ),
            state_block_strides=torch.tensor(
                [self.conv.stride(0) * 4, self.ssm.stride(0) * 4], **i64
            ),
            state_elem_sizes=torch.tensor([4, 4], **i32),
            state_inner_sizes=torch.tensor(
                [1 if ds else conv_stride, H * D * D], **i64
            ),
            state_conv_widths=torch.tensor([CONV_W, 0], **i32),
            state_group_indices=torch.tensor([0, 0], **i32),
            state_dim_row_count=torch.tensor([CONV_DIM if ds else 0, 0], **i32),
            state_dim_row_stride=torch.tensor([conv_stride * 4 if ds else 0, 0], **i64),
            block_size=BLOCK,
            num_states=2,
            mamba_group_ids=[0],
            num_groups=1,
            num_accepted_tokens_snapshot=torch.zeros(MAX_REQS, **i32),
            block_table_ptrs=torch.tensor([bt.data_ptr()], **i64),
            aligned_index_block_table_ptrs=torch.tensor([bt.data_ptr()], **i64),
            block_table_stride_req=bt.stride(0),
            is_initialized=True,
            kda_replay_shape=(H, D, D) if replay else None,
        )
        self.state_idx = torch.zeros(MAX_REQS, **i32)
        self.src_col = torch.full((MAX_REQS,), -1, **i32)
        self.src_off = torch.zeros(MAX_REQS, **i32)
        self.num_accepted = torch.ones(MAX_REQS, **i32)

    def step(self, nc, na, inputs, params, q_lens):
        """One spec verify of every request, as the V2 runner sequences it."""
        n = len(nc)
        rows = torch.arange(n, dtype=torch.int32, device=DEV)
        qsl = torch.tensor([0] + q_lens).cumsum(0).to(DEV, torch.int32)
        preprocess_mamba_align_fused_kernel[(1,)](
            rows,
            self.state_idx,
            torch.tensor(nc, dtype=torch.int32, device=DEV),
            qsl,
            self.num_accepted,
            self.src_col,
            self.src_off,
            n,
            BLOCK_SIZE=256,
            MAMBA_BLOCK_SIZE=BLOCK,
        )
        self.ctx.run_fused_precopy(n, self.state_idx, self.src_col, self.src_off, rows)
        # production passes 1 + NUM_SPEC slots per row whatever its draft count
        cols = torch.tensor([(c + q - 1) // BLOCK for c, q in zip(nc, q_lens)])
        cols = cols.to(DEV)[:, None] + torch.arange(NUM_SPEC + 1, device=DEV)
        slots = self.bt[:n].gather(1, cols)
        out, _ = aiter_kda.fused_recurrent_kda(
            *inputs,
            **params,
            initial_state=self.ssm,
            cu_seqlens=qsl,
            ssm_state_indices=slots.to(torch.int32),
            num_accepted_tokens=self.num_accepted[:n],
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            pad_slot_guard=True,
            cache_state_updates=self.replay,
            config={"BV": D, "num_warps": 4} if self.replay else None,
        )
        # the conv taps the verify writes, identical in both modes
        conv_rows = slots[:, 0].long()
        gen = torch.Generator(device=DEV).manual_seed(sum(nc))
        self.conv[conv_rows] = torch.randn(
            self.conv[conv_rows].shape, generator=gen, device=DEV
        )
        self.num_accepted[:n] = torch.tensor(na, dtype=torch.int32, device=DEV)
        new_nc = torch.tensor(
            [c + a for c, a in zip(nc, na)], dtype=torch.int32, device=DEV
        )
        self.ctx.run_kda_replay_commit_align(
            n, self.num_accepted, self.state_idx, new_nc, rows, NUM_SPEC
        )
        self.ctx.run_fused_postprocess_align(
            n, self.num_accepted, self.state_idx, new_nc, rows
        )
        return out[0].float()


def _run(modes, vocab, params, true_tok, nc, steps, gen):
    """Random-acceptance steps with 0..NUM_SPEC drafts per row (the running
    column can move back): accepted positions carry the true tokens and
    rejected drafts junk; returns {(row, position): [output per mode]}."""
    outs = {}
    for _ in range(steps):
        q_lens = torch.randint(1, NUM_SPEC + 2, (len(nc),), generator=gen).tolist()
        na = [int(torch.randint(1, q + 1, (1,), generator=gen)) for q in q_lens]
        toks = []
        for r, (c, q) in enumerate(zip(nc, q_lens)):
            junk = torch.randint(0, vocab[0].shape[0], (q,), generator=gen)
            accepted = torch.arange(q) < na[r]
            toks.append(torch.where(accepted, true_tok[r, c : c + q], junk))
        ids = torch.cat(toks).to(DEV)
        inputs = [x[ids].unsqueeze(0) for x in vocab]
        res = [m.step(nc, na, inputs, params, q_lens) for m in modes]
        start = 0
        for r, c in enumerate(nc):
            for t in range(na[r]):
                outs[(r, c + t)] = [x[start + t] for x in res]
            start += q_lens[r]
        nc = [c + a for c, a in zip(nc, na)]
    return outs, nc


@pytest.mark.parametrize("seed", [0, 1])
def test_kda_replay_align_matches_snapshots(seed):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    # q, k, v, raw g, raw beta of a 64-token vocabulary
    vocab = [torch.randn(64, H, D, device=DEV) for _ in range(4)]
    vocab.append(torch.randn(64, H, device=DEV))
    params = dict(
        A_log=torch.randn(H, device=DEV) * 0.5,
        dt_bias=torch.randn(H * D, device=DEV) * 0.1,
        lower_bound=-5.0,
    )
    true_tok = torch.randint(0, 64, (MAX_REQS, BLOCK * MAX_COLS), generator=gen)
    # one physical block per (request, column); block 0 stays the null block
    bt = torch.arange(1, MAX_REQS * MAX_COLS + 1, dtype=torch.int32, device=DEV)
    bt = bt.view(MAX_REQS, MAX_COLS)
    modes = [_Mode(False, bt), _Mode(True, bt)]
    # three prefilled requests with the same real state in both modes
    nc0 = torch.randint(1, 2 * BLOCK, (3,), generator=gen).tolist()
    for r, c in enumerate(nc0):
        init = torch.randn(H, D, D, device=DEV) * 0.1
        for m in modes:
            m.ssm[bt[r, (c - 1) // BLOCK]] = init
            m.state_idx[r] = (c - 1) // BLOCK
    outs, nc = _run(modes, vocab, params, true_tok, nc0, 40, gen)

    for base, replay in outs.values():
        torch.testing.assert_close(replay, base, atol=2e-4, rtol=2e-4)
    # every block completed during decode holds the snapshot mode's real state
    num_cached = 0
    for r in range(3):
        for col in range(nc0[r] // BLOCK, nc[r] // BLOCK):
            blk = bt[r, col]
            torch.testing.assert_close(
                modes[1].ssm[blk], modes[0].ssm[blk], atol=2e-5, rtol=2e-5
            )
            torch.testing.assert_close(modes[1].conv[blk], modes[0].conv[blk])
            num_cached += 1
    assert num_cached >= 15

    # resume request 0 from a cached block into fresh running/draft blocks
    col = nc[0] // BLOCK - 2
    bt[0] = torch.cat([bt[0, : col + 1], bt[3, col + 1 :]])
    for m in modes:
        m.state_idx[0] = col
        m.num_accepted[0] = 1
    resumed, _ = _run(modes, vocab, params, true_tok, [(col + 1) * BLOCK], 12, gen)
    num_overlap = 0
    for (_, pos), (base, replay) in resumed.items():
        torch.testing.assert_close(replay, base, atol=2e-4, rtol=2e-4)
        if (0, pos) in outs:
            torch.testing.assert_close(replay, outs[(0, pos)][0], atol=2e-4, rtol=2e-4)
            num_overlap += 1
    assert num_overlap >= BLOCK
