# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp HyperConnection mix: BF16 weights vs channel-wise FP8 weights.

Times `GatedResidual` down+inject and up+gate-mix through the production
dispatch on this GPU, so the BF16 side uses whatever kernels vLLM selects here.
Each layer has its own weights, so reads come from DRAM, as in a real model.

    python benchmarks/kernels/bench_qwen4_hc_fp8.py --layers 84
"""

from __future__ import annotations

import argparse
import json

import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual


def to_channel_fp8(linear: torch.nn.Module) -> None:
    w = linear.weight.data.float()
    scale = (w.abs().amax(dim=1) / torch.finfo(torch.float8_e4m3fn).max).clamp(
        min=torch.finfo(torch.float32).tiny
    )
    q = (w / scale[:, None]).to(torch.float8_e4m3fn)
    linear.weight = torch.nn.Parameter(q, requires_grad=False)
    linear.weight_scale = torch.nn.Parameter(scale[:, None], requires_grad=False)


def graph_us(fn, layers: int, reps: int = 10) -> float:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    best = float("inf")
    for _ in range(reps):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        graph.replay()
        end.record()
        torch.accelerator.synchronize()
        best = min(best, start.elapsed_time(end) * 1000)
    return best / layers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--hc-lowrank", type=int, default=256)
    parser.add_argument("--layers", type=int, default=84)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096],
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, "tcp://127.0.0.1:29555", 0, "nccl")
        initialize_model_parallel(1, 1)
        config = HyperConnectionConfig(
            hidden_size=args.hidden_size, hc_lowrank=args.hc_lowrank
        )
        mixes = [GatedResidual(config).cuda() for _ in range(args.layers)]
    for hc in mixes:
        with torch.no_grad():
            for linear in (
                hc.input_mix_weight_up,
                hc.input_mix_weight_down_block_inject,
            ):
                linear.weight.normal_(std=linear.weight.shape[1] ** -0.5)
        hc.process_weights_after_loading()

    def run_all(xn: torch.Tensor) -> None:
        for hc in mixes:
            lowrank, _ = hc._down_and_inject(xn)
            hc._up_gate_mix(lowrank, xn)

    gpu = torch.cuda.get_device_name()
    cap = torch.cuda.get_device_capability()
    inputs = {
        m: torch.randn(
            m, mixes[0].hyper_hidden_size, dtype=torch.bfloat16, device="cuda"
        )
        for m in args.tokens
    }
    bf16 = {m: graph_us(lambda x=x: run_all(x), args.layers) for m, x in inputs.items()}

    for hc in mixes:
        to_channel_fp8(hc.input_mix_weight_up)
        to_channel_fp8(hc.input_mix_weight_down_block_inject)
        hc.process_weights_after_loading()
    assert all(hc._use_hc_fp8 for hc in mixes), "FP8 HC kernels were not selected"
    fp8 = {m: graph_us(lambda x=x: run_all(x), args.layers) for m, x in inputs.items()}

    for m in args.tokens:
        print(
            json.dumps(
                {
                    "gpu": gpu,
                    "sm": f"{cap[0]}{cap[1]}",
                    "tokens": m,
                    "bf16_us_per_mix": round(bf16[m], 2),
                    "fp8_us_per_mix": round(fp8[m], 2),
                    "speedup": round(bf16[m] / fp8[m], 2),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
