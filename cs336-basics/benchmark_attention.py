#!/usr/bin/env python3
"""Benchmark the basics attention implementation across a scale sweep.

The benchmark fixes the batch size to 8, removes the head dimension by using
queries/keys/values shaped as [batch, sequence_length, d_model], and evaluates
forward and backward performance for a grid of model sizes and sequence lengths.
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import timeit
from typing import Sequence

import torch

from cs336_basics.model import scaled_dot_product_attention


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark scaled dot-product attention")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--d-models", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument(
        "--sequence-lengths",
        nargs="+",
        type=int,
        default=[256, 1024, 4096, 8192, 16384],
    )
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def make_inputs(
    batch_size: int,
    sequence_length: int,
    d_model: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.randn(batch_size, sequence_length, d_model, device=device, requires_grad=True)
    k = torch.randn(batch_size, sequence_length, d_model, device=device, requires_grad=True)
    v = torch.randn(batch_size, sequence_length, d_model, device=device, requires_grad=True)
    return q, k, v


def benchmark_config(
    batch_size: int,
    sequence_length: int,
    d_model: int,
    device: torch.device,
    warmup_steps: int,
    steps: int,
    seed: int,
) -> tuple[list[float], list[float], list[float]]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Warm up the kernel and allocator.
    for _ in range(warmup_steps):
        q, k, v = make_inputs(batch_size, sequence_length, d_model, device)
        _ = scaled_dot_product_attention(q, k, v)
        if device.type == "cuda":
            torch.cuda.synchronize()

    forward_durations: list[float] = []
    for _ in range(steps):
        q, k, v = make_inputs(batch_size, sequence_length, d_model, device)
        start = timeit.default_timer()
        _ = scaled_dot_product_attention(q, k, v)
        if device.type == "cuda":
            torch.cuda.synchronize()
        forward_durations.append(timeit.default_timer() - start)

    backward_durations: list[float] = []
    memory_before_backward: list[float] = []
    for _ in range(steps):
        q, k, v = make_inputs(batch_size, sequence_length, d_model, device)
        output = scaled_dot_product_attention(q, k, v)
        loss = output.sum()
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = timeit.default_timer()

        # torch.cuda.memory_allocated() measures the current GPU memory actively used by tensors,
        #  while torch.cuda.memory._record_memory_history() is an advanced debugging tool 
        # that records a detailed timeline of all CUDA memory allocation events 
        # to find memory leaks or optimize performance.        
        allocated_before_backward = (
            torch.cuda.memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
        )
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        backward_durations.append(timeit.default_timer() - start)
        memory_before_backward.append(allocated_before_backward)

    return forward_durations, backward_durations, memory_before_backward


def print_summary(
    batch_size: int,
    sequence_length: int,
    d_model: int,
    forward_durations: Sequence[float],
    backward_durations: Sequence[float],
    memory_before_backward: Sequence[float],
) -> None:
    forward_mean = statistics.mean(forward_durations)
    forward_std = statistics.pstdev(forward_durations) if len(forward_durations) > 1 else 0.0
    backward_mean = statistics.mean(backward_durations)
    backward_std = statistics.pstdev(backward_durations) if len(backward_durations) > 1 else 0.0
    memory_mean = statistics.mean(memory_before_backward)

    print(
        "batch_size="
        f"{batch_size}"
        f" sequence_length={sequence_length}"
        f" d_model={d_model}"
        f" forward_mean_s={forward_mean:.6f}"
        f" forward_std_s={forward_std:.6f}"
        f" backward_mean_s={backward_mean:.6f}"
        f" backward_std_s={backward_std:.6f}"
        f" memory_before_backward_mb={memory_mean:.3f}"
    )


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    for d_model, sequence_length in itertools.product(args.d_models, args.sequence_lengths):
        try:
            forward_durations, backward_durations, memory_before_backward = benchmark_config(
                batch_size=args.batch_size,
                sequence_length=sequence_length,
                d_model=d_model,
                device=device,
                warmup_steps=args.warmup_steps,
                steps=args.steps,
                seed=args.seed,
            )
            print_summary(
                batch_size=args.batch_size,
                sequence_length=sequence_length,
                d_model=d_model,
                forward_durations=forward_durations,
                backward_durations=backward_durations,
                memory_before_backward=memory_before_backward,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(
                    f"batch_size={args.batch_size} sequence_length={sequence_length} d_model={d_model} "
                    f"skipped: {exc}"
                )
            else:
                raise


if __name__ == "__main__":
    main()
