# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A4W4 MoE for decode steps of up to 8 rows, optionally with the KDA of the
next layer in the same launch.

Wider steps stay on the stock A8W4 module. Each module owns the generation
counter of its all-reduce packets, so each one gets its own peer buffers.

VLLM_K31_MOE_ACT   a8w4 (default: stock module everywhere) or a4w4
VLLM_K31_MERGE_KDA 1 = run the next layer's KDA in the MoE launch (a4w4 only, needs
                   the additional-config option kda_external_replay_records)
VLLM_K31_MERGE_DSA 1 = merge the next DSA front into eligible A4W4 launches.
                   Requires the packaged k47 with sample keys and DCP1.
"""

import os

import torch

if os.environ.get("VLLM_K31_STACKS"):  # debug: stack of every worker each 30 s
    import faulthandler

    _STACKS = open(f"{os.environ['VLLM_K31_STACKS']}/stack_{os.getpid()}.txt", "w")
    faulthandler.dump_traceback_later(30, repeat=True, file=_STACKS)

SHORT_ACT = os.environ.get("VLLM_K31_MOE_ACT", "a8w4")
SHORT_A4W4 = SHORT_ACT == "a4w4"
MERGE_KDA = os.environ.get("VLLM_K31_MERGE_KDA", "0") == "1"
MERGE_DSA = os.environ.get("VLLM_K31_MERGE_DSA", "0") == "1"
SHORT_MAX_ROWS = 8
if MERGE_DSA and not SHORT_A4W4:
    raise ValueError("VLLM_K31_MERGE_DSA=1 needs VLLM_K31_MOE_ACT=a4w4")
if SHORT_ACT not in ("a8w4", "a4w4"):
    raise ValueError(f"VLLM_K31_MOE_ACT={SHORT_ACT!r}: use a8w4 or a4w4")
if MERGE_KDA and not SHORT_A4W4:
    raise ValueError("VLLM_K31_MERGE_KDA=1 needs VLLM_K31_MOE_ACT=a4w4")


def short_module():
    from vllm.models.kimi_k3.amd.ops import kda_moe_a4w4_gfx1250

    return kda_moe_a4w4_gfx1250


def check_ranks_agree(group) -> None:
    """Stop at startup when the TP ranks have different settings: they would wait for
    each other's packets in different buffers."""
    if group is None:
        return
    mine = torch.tensor(
        [SHORT_A4W4, MERGE_KDA, MERGE_DSA], dtype=torch.int32, device="cpu"
    )
    low, high = mine.clone(), mine.clone()
    torch.distributed.all_reduce(low, op=torch.distributed.ReduceOp.MIN, group=group)
    torch.distributed.all_reduce(high, op=torch.distributed.ReduceOp.MAX, group=group)
    if not torch.equal(low, high):
        raise RuntimeError(
            "K31 MoE activation or KDA/DSA merge settings differ between ranks"
        )


def prewarm_short_kernels(device: torch.device, tp_ranks: int) -> None:
    """A4W4 kernels for up to 8 rows, with and without the KDA."""
    mod = short_module()
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    modes = [(True, False, 0), (False, False, 0)]
    if MERGE_KDA:
        modes.append((True, True, 0))
    if MERGE_DSA and tp_ranks == mod.TP4:
        if not hasattr(mod._FI, "store_sample_keys"):
            raise RuntimeError("VLLM_K31_MERGE_DSA needs the k47 sample-key patch")
        modes.append((True, False, 2))
    for final_attn_res, flip, dsa_words in modes:
        mod._build_persistent_kernel(
            mod.PersistBuildKey(
                m_max=16,
                act_mode="a4w4",
                tp_ranks=tp_ranks,
                shard_front=False,
                k2_entry=True,
                final_attn_res=final_attn_res,
                timeline=False,
                short_fp4=True,
                short_decode=False,
                kda_flip=flip,
                dsa_flip=dsa_words,
            ),
            device_id=dev_idx,
        )


_OUT: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def merged_outputs(
    layer_idx: int, rows: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The normalized attention input and core of one merged launch. The
    descriptor holds their addresses, so they must not move between launches."""
    key = (device.index, layer_idx)
    bufs = _OUT.get(key)
    if bufs is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "merged MoE + attention launch: warm up before graph capture"
            )
        mod = short_module()
        bufs = _OUT[key] = tuple(
            torch.zeros(SHORT_MAX_ROWS, n, dtype=torch.bfloat16, device=device)
            for n in (mod.H, mod.CORE_K)
        )
    return bufs[0][:rows], bufs[1][:rows]
