# SPDX-License-Identifier: Apache-2.0
"""Token-sharded Kimi prefill on a shared four-rank TP and DCP group."""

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
            if not isinstance(moe, lin.KimiMLP) or moe.get_input_quant_key() is not None:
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

            self.exchange = Exchange(tp, hidden.device)
            self.tp = tp
            logger.info_once(
                "Kimi SP4 active, TP4 DCP4, EP size %d, %d real rows",
                4 if self.ep else 1,
                hidden.shape[0],
            )
        rows = Rows(self.tp, hidden.shape[0], self.exchange)
        h = rows.local(hidden)
        nblocks = cdiv(model.end_layer, model.config.attn_res_block_size)
        residual = model._new_block_residual(h, nblocks)
        delta = None
        aux = model._maybe_add_hidden_state([], model.start_layer, hidden, None)
        for idx, layer in enumerate(model.layers):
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
