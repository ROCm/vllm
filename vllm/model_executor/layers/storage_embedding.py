# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental, eager-only Gemma4 PLE lookup from local safetensors storage."""

import json
import os
import time
from io import FileIO
from pathlib import Path

import torch
from torch import nn

PLE_STORAGE_ENV = "VLLM_GEMMA4_PLE_STORAGE"
PLE_WEIGHT_NAME = "model.language_model.embed_tokens_per_layer.weight"


class StorageEmbedding(nn.Module):
    """Read only current-batch rows, without a table-sized allocation or cache.

    Page eviction is advisory: the OS may retain reclaimable file pages.
    """

    def __init__(self, path: str, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.path = Path(path).resolve(strict=True)
        with self.path.open("rb") as file:
            header_size = int.from_bytes(file.read(8), "little")
            if not 0 < header_size <= 100_000_000:
                raise ValueError("Invalid safetensors header size")
            header = json.loads(file.read(header_size))
        info = header[PLE_WEIGHT_NAME]
        self.shape = (num_embeddings, embedding_dim)
        if tuple(info["shape"]) != self.shape or info["dtype"] != "F16":
            raise ValueError(
                "Storage PLE requires an FP16 table of the configured shape"
            )
        start, end = info["data_offsets"]
        self.row_bytes = embedding_dim * 2
        self.offset = 8 + header_size + start
        if (
            start < 0
            or end - start != num_embeddings * self.row_bytes
            or 8 + header_size + end > self.path.stat().st_size
        ):
            raise ValueError("Truncated or invalid PLE tensor data")
        # The loader tracks this empty parameter. .to(device) cannot move a table.
        self.weight = nn.Parameter(torch.empty(0), requires_grad=False)
        self.weight.weight_loader = self.weight_loader
        self._file: FileIO | None = None
        self.loaded = False
        self.rows_read = 0
        self.bytes_read = 0
        self.lookup_seconds = 0.0

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if (
            loaded_weight.device.type != "meta"
            or tuple(loaded_weight.shape) != self.shape
            or loaded_weight.dtype != torch.float16
        ):
            raise ValueError("Storage PLE requires the lazy storage-aware loader")
        self.loaded = True

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.loaded:
            raise RuntimeError("PLE weights have not been validated by the loader")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("PLE token IDs must be integers")
        if input_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Storage PLE requires eager execution")
        started = time.perf_counter()
        ids = input_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
        if unique.numel() and (unique[0] < 0 or unique[-1] >= self.shape[0]):
            raise IndexError("PLE token ID outside the embedding vocabulary")
        if self._file is None:
            self._file = self.path.open("rb", buffering=0)
            os.posix_fadvise(self._file.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
        fd = self._file.fileno()
        rows = torch.empty(
            (unique.numel(), self.shape[1]), dtype=torch.float16, device="cpu"
        )
        page_size = os.sysconf("SC_PAGE_SIZE")
        for index, token_id in enumerate(unique.tolist()):
            offset = self.offset + token_id * self.row_bytes
            data = bytearray(os.pread(fd, self.row_bytes, offset))
            if len(data) != self.row_bytes:
                raise OSError("Short read from PLE storage")
            rows[index].copy_(torch.frombuffer(data, dtype=torch.float16))
            page_start = offset // page_size * page_size
            page_end = (
                (offset + self.row_bytes + page_size - 1) // page_size * page_size
            )
            os.posix_fadvise(
                fd, page_start, page_end - page_start, os.POSIX_FADV_DONTNEED
            )
        result = rows.index_select(0, inverse).reshape(*input_ids.shape, self.shape[1])
        result = result.to(device=input_ids.device, dtype=self.weight.dtype)
        self.rows_read += unique.numel()
        self.bytes_read += unique.numel() * self.row_bytes
        self.lookup_seconds += time.perf_counter() - started
        return result
