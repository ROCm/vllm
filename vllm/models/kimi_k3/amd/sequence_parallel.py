# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-sharded Kimi prefill on a shared four-rank TP and DCP group.

With k3_sp_prefill and rocm_fused_ar_attn_res enabled, KIMI_SP4_RX=post
folds attention partials into the MoE input. KIMI_SP4_RX=both also folds
MoE partials into eligible next-layer attention inputs. Both modes need
AITER's gfx1250 SP4 kernels. Unset keeps the existing SP4 implementation.
"""

import os

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)
MIN_ROWS = 6912
MAX_ROWS = 8192


class Rows:
    def __init__(self, tp, tokens: int, exchange):
        self.rx_mode = 0
        self.exchange = exchange
        self.tp = tp
        self.tokens = tokens
        self.size = cdiv(tokens, 64) * 16
        self.start = tp.rank_in_group * self.size

    def local(self, full):
        part = full[self.start : self.start + self.size]
        missing = self.size - len(part)
        return F.pad(part, (0, 0, 0, missing)) if missing else part

    def gather(self, local):
        return self.tp.all_gather(local.contiguous(), dim=0)[: self.tokens]

    def reduce_local(self, partial):
        from aiter.ops.triton.fusions.sp4_attn_res import sp4_reduce_local

        return sp4_reduce_local(partial.contiguous(), self.exchange)


class _Pending:
    """One full partial. No exchange buffer slot is live across layers."""

    def __init__(self, partial):
        self.partial = partial

    def take(self):
        partial, self.partial = self.partial, None
        if partial is None:
            raise RuntimeError("Repeated SP4 receive")
        return partial.contiguous()


def _receive_site(lin, layer):
    return (
        not layer.is_block_write_layer
        and isinstance(layer.mlp, lin.KimiMoE)
        and 2 <= layer.prev_valid_blocks <= 8
    )


def _publish_res(
    rows, h, residual, proj, norm, depth, *, delta, output_norm, block_write_idx=-1
):
    from aiter.ops.triton.fusions.sp4_attn_res import sp4_attn_res

    partial = None
    if isinstance(delta, _Pending):
        partial, delta = delta.take(), None
    return sp4_attn_res(
        h,
        residual,
        norm.weight,
        proj.weight.squeeze(0),
        output_norm.weight,
        depth,
        norm.variance_epsilon,
        output_norm.variance_epsilon,
        exchange=rows.exchange,
        tokens=rows.tokens,
        partial=partial,
        delta=delta,
        block_write_idx=block_write_idx,
    )


def _ordered_layer(rows, lin, layer, positions, h, residual, delta, *, defer=False):
    write = layer.is_block_write_layer
    inputs = _publish_res(
        rows,
        h,
        residual,
        layer.self_attention_res_proj,
        layer.self_attention_res_norm,
        layer.prev_valid_blocks,
        delta=delta,
        output_norm=layer.input_layernorm,
        block_write_idx=layer.block_write_idx if write else -1,
    )
    att = layer._run_self_attn(positions, inputs)
    if _receive_site(lin, layer):
        delta = _Pending(att)
    else:
        att_local = rows.reduce_local(att)
        if write:
            h, delta = att_local, None
        else:
            delta = att_local
    if isinstance(layer.mlp, lin.KimiMoE):
        # Keep the original full-token projection and routing shapes. The MoE
        # joins shared-expert readers before the next exchange reuses this view.
        shared = _publish_res(
            rows,
            h,
            residual,
            layer.mlp_res_proj,
            layer.mlp_res_norm,
            layer.prev_valid_blocks + int(write),
            delta=delta,
            output_norm=layer.post_attention_layernorm,
        )
        out = layer.mlp(shared)
        return h, _Pending(out) if defer else rows.reduce_local(out)
    y = lin._apply_attn_res(
        h,
        residual,
        layer.mlp_res_proj,
        layer.mlp_res_norm,
        layer.prev_valid_blocks + int(write),
        delta=delta,
        output_norm=layer.post_attention_layernorm,
    )
    out = layer.mlp(rows.gather(y))
    return h, rows.local(out)


def _can_order(model, lin):
    try:
        from aiter.ops.triton.fusions.sp4_attn_res import (
            sp4_attn_res,
            sp4_reduce_local,
        )
    except ImportError:
        return False
    return (
        callable(sp4_attn_res)
        and callable(sp4_reduce_local)
        and cdiv(model.end_layer, model.config.attn_res_block_size) == 8
        and all(
            layer.fused_ar_attn_res
            and (not isinstance(layer.mlp, lin.KimiMoE) or layer.mlp_output_is_partial)
            for layer in model.layers
        )
    )


def _moe_inputs(rows, moe, y):
    logits, _ = moe.gate(y)
    latent, _ = moe.experts.routed_input_transform(y)
    # Gather the router output losslessly before global top-k. Padding never
    # enters the expert sorter or changes the size of either TP reduction.
    return rows.exchange.publish(rows, y, latent, logits)


def _layer(rows, lin, layer, positions, h, residual, delta):
    write = layer.is_block_write_layer
    x = lin._apply_attn_res(
        h,
        residual,
        layer.self_attention_res_proj,
        layer.self_attention_res_norm,
        layer.prev_valid_blocks,
        delta=delta,
        output_norm=layer.input_layernorm,
        block_write_idx=layer.block_write_idx if write else -1,
    )
    # Let the existing attention implementation own the complete request
    # layout, recurrence, KV/cache updates and the output projection.
    inputs = rows.exchange.publish(rows, x)
    att = layer._run_self_attn(positions, inputs)
    if layer.fused_ar_attn_res:
        att = rows.tp.all_reduce(att)
    if write:
        h, delta = rows.local(att), None
    else:
        delta = rows.local(att)
    y = lin._apply_attn_res(
        h,
        residual,
        layer.mlp_res_proj,
        layer.mlp_res_norm,
        layer.prev_valid_blocks + int(write),
        delta=delta,
        output_norm=layer.post_attention_layernorm,
    )
    if isinstance(layer.mlp, lin.KimiMoE):
        routed, logits, shared = _moe_inputs(rows, layer.mlp, y)
        out = layer.mlp.experts(
            hidden_states=routed,
            router_logits=logits,
            shared_experts_input=shared,
        )
        if layer.mlp_output_is_partial:
            out = rows.tp.all_reduce(out)
    else:
        out = layer.mlp(rows.gather(y))
    return h, rows.local(out)


def _compatible(model, lin, ep):
    if (
        model.config.hidden_size != 7168
        or model.config.attn_res_block_size is None
        or model.start_layer != 0
        or model.end_layer != model.config.num_hidden_layers
    ):
        return False
    for layer in model.layers:
        if not hasattr(layer.self_attn, "get_input_quant_key"):
            return False
        if layer.self_attn.get_input_quant_key() is not None:
            return False
        moe = layer.mlp
        if not isinstance(moe, lin.KimiMoE):
            if (
                not isinstance(moe, lin.KimiMLP)
                or moe.get_input_quant_key() is not None
            ):
                return False
            continue
        runner = moe.experts
        cfg = runner.moe_config
        down = runner.routed_input_transform
        if not (
            isinstance(runner, lin.ROCmLatentMoERunner)
            and runner._tail_shardable
            and not runner._fused_output_is_reduced
            and cfg.dp_size == cfg.pcp_size == 1
            and cfg.ep_size == (4 if ep else 1)
            and not cfg.is_sequence_parallel
            and cfg.num_experts == 896
            and cfg.experts_per_token == 16
            and cfg.hidden_dim == cfg.hidden_dim_unpadded == 3584
            and moe.gate.out_dtype == torch.float32
            and down is not None
            and down.weight.shape == (3584, 7168)
            and down.weight.dtype == torch.bfloat16
            and isinstance(down.quant_method, lin.UnquantizedLinearMethod)
            and getattr(down, "_token_group", None) is None
        ):
            return False
    return True


class SPPrefill:
    def __init__(self, config):
        from vllm.platforms.rocm import on_gfx1250

        p = config.parallel_config
        self.ep = p.enable_expert_parallel
        self.max_tokens = config.scheduler_config.max_num_batched_tokens
        expected = "aiter_flydsl_mxfp4_bf16" if self.ep else "aiter_gluon_a8w4"
        if not (
            on_gfx1250()
            and not envs.VLLM_BATCH_INVARIANT
            and config.lora_config is None
            and config.model_config.dtype == torch.bfloat16
            and config.kernel_config.moe_backend == expected
            and p.tensor_parallel_size == p.decode_context_parallel_size == 4
            and p.pipeline_parallel_size == p.prefill_context_parallel_size == 1
            and p.data_parallel_size == 1
            and not p.use_ubatching
            and not p.enable_eplb
            and MIN_ROWS <= config.scheduler_config.max_num_batched_tokens <= MAX_ROWS
        ):
            raise ValueError("Unsupported Kimi SP4 prefill configuration")
        self.tp = None
        self.exchange = None
        self._order_ok = {}
        self._rx_mode = 0

    def _same_reduction(self, rows, device):
        """Collective first-use check for each active size. Keep sampler RNG intact."""
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

        if rows.tokens not in self._order_ok:
            rng = torch.Generator(device=device)
            rng.manual_seed(5129 + rows.tp.rank_in_group + 4 * rows.tokens)
            x = torch.randn(
                (rows.tokens, 7168), dtype=torch.bfloat16, device=device, generator=rng
            )
            got = rows.reduce_local(x)
            ref = rows.local(rows.tp.all_reduce(x))
            ok = torch.equal(got.view(torch.int16), ref.view(torch.int16))
            self._order_ok[rows.tokens] = tp_agree(ok, rows.tp.cpu_group)
            if not self._order_ok[rows.tokens]:
                logger.warning(
                    "Using standard SP4 for %d rows after AR mismatch", rows.tokens
                )
        return self._order_ok[rows.tokens]

    def eligible(self, hidden, positions, intermediate_tensors, step):
        return (
            step is None
            and intermediate_tensors is None
            and not torch.compiler.is_compiling()
            and hidden.ndim == 2
            and MIN_ROWS <= hidden.shape[0] <= self.max_tokens
            and hidden.shape[1] == 7168
            and hidden.dtype == torch.bfloat16
            and hidden.is_cuda
            and positions.shape[-1] == hidden.shape[0]
            and not torch.cuda.is_current_stream_capturing()
        )

    def forward(self, model, hidden, positions):
        from vllm.models.kimi_k3.amd import linear as lin

        if self.tp is None:
            from vllm.distributed import get_dcp_group, get_tp_group
            from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

            tp, dcp = get_tp_group(), get_dcp_group()
            ok = (
                tp.world_size == dcp.world_size == 4
                and tp.ranks == dcp.ranks
                and tp.rank_in_group == dcp.rank_in_group
                and _compatible(model, lin, self.ep)
            )
            if not tp_agree(ok, tp.cpu_group):
                raise RuntimeError("Kimi SP4 rank, weight, or expert layout mismatch")
            from vllm.models.kimi_k3.amd.ops.sp_exchange import Exchange

            # All ranks agree on a single receive mode before any peer writes.
            mode = os.getenv("KIMI_SP4_RX", "")
            if tp_agree(not self.ep and mode in ("post", "both"), tp.cpu_group):
                if tp_agree(_can_order(model, lin), tp.cpu_group):
                    self._rx_mode = 2 if tp_agree(mode == "both", tp.cpu_group) else 1
                else:
                    logger.warning_once("Ordered SP4 unavailable, using standard SP4")
            self.exchange = Exchange(tp, hidden.device)
            self.tp = tp
            logger.info_once(
                "Kimi SP4 active, TP4 DCP4, EP size %d, %d real rows",
                4 if self.ep else 1,
                hidden.shape[0],
            )
        rows = Rows(self.tp, hidden.shape[0], self.exchange)
        if self._rx_mode and self._same_reduction(rows, hidden.device):
            rows.rx_mode = self._rx_mode
        h = rows.local(hidden).contiguous()
        nblocks = cdiv(model.end_layer, model.config.attn_res_block_size)
        residual = model._new_block_residual(h, nblocks)
        delta = None
        aux = model._maybe_add_hidden_state([], model.start_layer, hidden, None)
        for idx, layer in enumerate(model.layers):
            if rows.rx_mode:
                # Block writes, auxiliary captures and the final output all
                # require the materialized delta before advancing.
                defer = (
                    rows.rx_mode == 2
                    and idx + 1 < len(model.layers)
                    and idx + 1 not in model.aux_hidden_state_layers
                    and _receive_site(lin, model.layers[idx + 1])
                )
                h, delta = _ordered_layer(
                    rows, lin, layer, positions, h, residual, delta, defer=defer
                )
            else:
                h, delta = _layer(rows, lin, layer, positions, h, residual, delta)
            if idx + 1 in model.aux_hidden_state_layers:
                model._maybe_add_hidden_state(
                    aux, idx + 1, rows.gather(h + delta), residual
                )
        out = lin._apply_attn_res(
            h,
            residual,
            model.output_attn_res_proj,
            model.output_attn_res_norm,
            nblocks,
            delta=delta,
        )
        out = rows.gather(out)
        return (out, aux) if aux else out
