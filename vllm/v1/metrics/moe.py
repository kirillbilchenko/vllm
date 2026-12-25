# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer expert occupancy from the target forward's captured routes."""

import numpy as np
import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["n"])
def _mark_experts(
    ids,
    masks,
    n,
    LAYERS: tl.constexpr,
    TOP_K: tl.constexpr,
    EXPERTS: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = offsets < n
    expert = tl.load(ids + offsets, mask=active, other=0).to(tl.int32)
    layer = offsets // TOP_K % LAYERS
    # Reserve the last word as an invalid-ID flag. Never index another layer.
    valid = (expert >= 0) & (expert < EXPERTS)
    word = tl.where(valid, expert // 32, WORDS - 1)
    bits = 1 << (expert & 31)
    tl.atomic_or(masks + layer * WORDS + word, bits, mask=active, sem="relaxed")


def expert_mask(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Pack live [tokens, layers, top_k] logical IDs on the producer stream."""
    assert ids.is_contiguous() and ids.dtype == torch.int32
    _, layers, top_k = ids.shape
    words = triton.cdiv(num_experts, 32) + 1
    masks = ids.new_zeros((layers, words))
    if ids.numel():
        block = 256
        _mark_experts[(triton.cdiv(ids.numel(), block),)](
            ids, masks, ids.numel(), layers, top_k, num_experts, words, block
        )
    return masks


def expert_counts(masks: np.ndarray, slots: list[int]) -> list[int] | None:
    """Read only bound MoE slots after the step's normal copy event."""
    if masks[:, -1].any():
        return None
    return [int.from_bytes(masks[i, :-1], "little").bit_count() for i in slots]
