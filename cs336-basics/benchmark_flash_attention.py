#!/usr/bin/env python3
"""Benchmark Triton vs. PyTorch FlashAttention implementations.

cs336-basics/benchmark_flash_attention.py --sequence-lengths 128 --d-models 16 --precisions bfloat16 --warmup 1 --rep 2

This script compares the custom FlashAttention implementation against the Triton
implementation over a sweep of:
  - sequence lengths: powers of two from 128 to 65536
  - embedding dimensions: powers of two from 16 to 128
  - precision: torch.bfloat16 and torch.float32

The benchmark always uses batch size 1 and causal masking, and reports the mean
latency (in ms) for the forward pass, backward pass, and the end-to-end
forward+backward pass.
"""

from __future__ import annotations

import argparse
import math
import statistics
from typing import Callable, Sequence

import torch
from triton.testing import do_bench

from cs336_basics.flash_attention import FlashAttention, FlashAttentionTriton


def powers_of_two(start: int, stop: int) -> list[int]:
    values: list[int] = []
    value = 1
    while value < start:
        value <<= 1
    while value <= stop:
        values.append(value)
        value <<= 1
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark FlashAttention Triton vs. PyTorch")
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device to benchmark on.")
    parser.add_argument(
        "--sequence-lengths",
        nargs="+",
        type=int,
        default=powers_of_two(128, 65536),
        help="Sequence lengths to benchmark. Defaults to powers of two from 128 to 65536.",
    )
    parser.add_argument(
        "--d-models",
        nargs="+",
        type=int,
        default=[16, 32, 64, 128],
        help="Embedding dimensions to benchmark.",
    )
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=["bfloat16", "float32"],
        choices=["bfloat16", "float32"],
        help="Floating-point precisions to benchmark.",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations for do_bench.")
    parser.add_argument("--rep", type=int, default=30, help="Repeat iterations for do_bench.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for deterministic random generation.")
    return parser.parse_args()


def make_inputs(seq_len: int, d_model: int, precision: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    q = torch.randn(1, seq_len, d_model, device=device, dtype=precision, requires_grad=True)
    k = torch.randn(1, seq_len, d_model, device=device, dtype=precision, requires_grad=True)
    v = torch.randn(1, seq_len, d_model, device=device, dtype=precision, requires_grad=True)
    return q, k, v


def bench_forward(impl: Callable, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> float:
    def run() -> None:
        impl.apply(q, k, v, causal)

    return float(do_bench(run, warmup=10, rep=30))


def bench_backward(impl: Callable, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> float:
    def run() -> None:
        out = impl.apply(q, k, v, causal)
        out.backward(torch.randn_like(out))

    return float(do_bench(run, warmup=10, rep=30))


def bench_forward_backward(impl: Callable, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> float:
    def run() -> None:
        out = impl.apply(q, k, v, causal)
        out.backward(torch.randn_like(out))

    return float(do_bench(run, warmup=10, rep=30))


def bench_impl(impl: Callable, seq_len: int, d_model: int, precision: torch.dtype, device: torch.device, warmup: int, rep: int) -> tuple[float, float, float]:
    q, k, v = make_inputs(seq_len, d_model, precision, device)

    def run_forward() -> None:
        impl.apply(q, k, v, True)

    def run_backward() -> None:
        if impl is FlashAttention:
            compiled_backward = torch.compile(lambda x, y, z: impl.apply(x, y, z, True).backward(torch.randn_like(impl.apply(x, y, z, True))))
            compiled_backward(q, k, v)
        else:
            out = impl.apply(q, k, v, True)
            out.backward(torch.randn_like(out))

    def run_full() -> None:
        out = impl.apply(q, k, v, True)
        out.backward(torch.randn_like(out))

    forward_ms = float(do_bench(run_forward, warmup=warmup, rep=rep))
    backward_ms = float(do_bench(run_backward, warmup=warmup, rep=rep))
    full_ms = float(do_bench(run_full, warmup=warmup, rep=rep))
    return forward_ms, backward_ms, full_ms


def print_table(rows: Sequence[dict[str, float | int | str]]) -> None:
    headers = [
        "precision",
        "seq_len",
        "d_model",
        "impl",
        "forward_ms",
        "backward_ms",
        "fwd_bwd_ms",
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        vals = [str(row[h]) for h in headers]
        for idx, val in enumerate(vals):
            widths[idx] = max(widths[idx], len(val))

    head = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "  ".join("-" * widths[i] for i in range(len(headers)))
    print(head)
    print(sep)
    for row in rows:
        vals = [str(row[h]) for h in headers]
        print("  ".join(v.ljust(widths[i]) for i, v in enumerate(vals)))


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")
    if device.type != "cuda":
        raise RuntimeError(f"Expected CUDA device, got {device}.")

    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"Benchmarking on: {torch.cuda.get_device_name(device)}")
    print(f"CUDA capability: {torch.cuda.get_device_capability(device)}")

    rows: list[dict[str, float | int | str]] = []
    dtypes = {"bfloat16": torch.bfloat16, "float32": torch.float32}

    for precision_name in args.precisions:
        precision = dtypes[precision_name]
        for seq_len in sorted(set(args.sequence_lengths)):
            if seq_len < 128 or seq_len > 65536:
                continue
            for d_model in sorted(set(args.d_models)):
                if d_model not in {16, 32, 64, 128}:
                    continue
                q, k, v = make_inputs(seq_len, d_model, precision, device)

                for impl_name, impl in [("pytorch", FlashAttention), ("triton", FlashAttentionTriton)]:
                    try:
                        forward_ms, backward_ms, full_ms = bench_impl(impl, seq_len, d_model, precision, device, args.warmup, args.rep)
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower():
                            rows.append(
                                {
                                    "precision": precision_name,
                                    "seq_len": seq_len,
                                    "d_model": d_model,
                                    "impl": impl_name,
                                    "forward_ms": "OOM",
                                    "backward_ms": "OOM",
                                    "fwd_bwd_ms": "OOM",
                                }
                            )
                            continue
                        raise

                    rows.append(
                        {
                            "precision": precision_name,
                            "seq_len": seq_len,
                            "d_model": d_model,
                            "impl": impl_name,
                            "forward_ms": round(forward_ms, 3),
                            "backward_ms": round(backward_ms, 3),
                            "fwd_bwd_ms": round(full_ms, 3),
                        }
                    )

    print_table(rows)


if __name__ == "__main__":
    main()
