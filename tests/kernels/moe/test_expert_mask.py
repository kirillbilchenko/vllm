# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.v1.metrics.moe import expert_counts, expert_mask


def test_distinct_experts_across_layers_and_steps():
    """Repeated IDs, the sign bit, a dense layer gap and a partial final word."""
    ids = torch.tensor(
        [[[0, 31], [0, 0], [32, 64]], [[31, 32], [0, 0], [64, 32]]],
        dtype=torch.int32,
        device="cuda",
    )
    slots = [0, 2]
    # Repeat across thread blocks. Each invocation must start with an empty mask.
    large = expert_mask(ids.repeat(100, 1, 1), 65)
    small = expert_mask(ids[:1], 65)
    assert expert_counts(large.cpu().numpy(), slots) == [3, 2]
    assert expert_counts(small.cpu().numpy(), slots) == [2, 2]


def test_invalid_expert_ids_discard_observation():
    for invalid in (-1, 65):
        ids = torch.tensor([[[32, invalid]]], dtype=torch.int32, device="cuda")
        assert expert_counts(expert_mask(ids, 65).cpu().numpy(), [0]) is None
