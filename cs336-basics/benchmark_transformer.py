#!/usr/bin/env python3
"""Basic end-to-end benchmarking for the BasicsTransformerLM model.

This script initializes a small Transformer language model, generates a random
batch of token IDs, and measures the time for:
- forward-only
- forward + backward
- forward + backward + optimizer step

It supports a warm-up phase before measurements begin and uses CUDA sync points
when running on GPU to make the timings more meaningful.
"""

from __future__ import annotations

import argparse
import statistics
import timeit

import torch
import torch.nn.functional as F

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
import torch.cuda.nvtx as nvtx
# NVTX Range Functions in PyTorch
# range_push(msg): Pushes a new ASCII message onto the nested range stack, marking the beginning of a specific code block.
# range_pop(): Pops the most recently pushed range off the stack, marking the end of the current region.
# nvtx.range(msg): A context manager (used with the with statement) that automatically executes range_push when entering a block and range_pop when exiting.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark BasicsTransformerLM training steps")
    parser.add_argument("--mode", choices=["forward", "backward", "full"], default="full")
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def build_model(args: argparse.Namespace, device: torch.device) -> BasicsTransformerLM:
    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=None,
    ).to(device)
    model.train()
    return model


def make_batch(args: argparse.Namespace, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    inputs = torch.randint(0, args.vocab_size, (args.batch_size, args.sequence_length), device=device)
    targets = torch.randint(0, args.vocab_size, (args.batch_size, args.sequence_length), device=device)
    return inputs, targets


def run_step(model: BasicsTransformerLM, inputs: torch.Tensor, targets: torch.Tensor, mode: str, optimizer: AdamW | None):
    if mode == "forward":
        with torch.no_grad():
            logits = model(inputs)
        return logits

    logits = model(inputs)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    if mode == "backward":
        model.zero_grad(set_to_none=True)
        loss.backward()
        return loss

    assert optimizer is not None
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss


def benchmark(model: BasicsTransformerLM, inputs: torch.Tensor, targets: torch.Tensor, mode: str, steps: int, warmup_steps: int, device: torch.device, lr: float) -> list[float]:
    optimizer = AdamW(model.parameters(), lr=lr) if mode == "full" else None

    for _ in range(warmup_steps):
        run_step(model, inputs, targets, mode, optimizer)
        if device.type == "cuda":
            torch.cuda.synchronize()

    durations: list[float] = []
    for _ in range(steps):
        start = timeit.default_timer()
        run_step(model, inputs, targets, mode, optimizer)
        if device.type == "cuda":
            torch.cuda.synchronize()
        durations.append(timeit.default_timer() - start)

    return durations


def main() -> None:
    # we need warmup steps because the first forward pass is slow due to GPU memory allocation and lazy initialization. The first time you run a forward pass, the GPU driver has to allocate memory for the model's parameters and intermediate activations. This allocation can take a significant amount of time, especially for large models. Subsequent forward passes are faster because the memory is already allocated and initialized.
    # When you boot up a PyTorch or TensorFlow script, the framework does not immediately reserve all the GPU memory it needs for your model layers. Instead, the framework's caching allocator waits until the first forward pass. As the data hits the first layer, the allocator requests a chunk of VRAM from the GPU driver. This initial request causes a massive time spike (a driver stall) that disappears on all subsequent loops.
    args = parse_args()
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    torch.cuda.memory._record_memory_history(max_entries=1000000)

    model = build_model(args, device)
    inputs, targets = make_batch(args, device)

    durations = benchmark(model, inputs, targets, args.mode, args.steps, args.warmup_steps, device, args.lr)

    # Save a pickle file to be loaded by PyTorch's online tool. https://pytorch.org/blog/understanding-gpu-memory-1/
    torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
    # Stop recording history.
    torch.cuda.memory._record_memory_history(enabled=None)

    avg = sum(durations) / len(durations)
    std = statistics.pstdev(durations) if len(durations) > 1 else 0.0
    print(f"device={device}")
    print(f"mode={args.mode}")
    print(f"warmup_steps={args.warmup_steps}")
    print(f"measured_steps={args.steps}")
    print(f"batch_size={args.batch_size}")
    print(f"sequence_length={args.sequence_length}")
    print(f"d_model={args.d_model}")
    print(f"num_layers={args.num_layers}")
    print(f"num_heads={args.num_heads}")
    print(f"d_ff={args.d_ff}")
    print(f"mean_time_per_step={avg:.6f}s")
    print(f"stddev_time_per_step={std:.6f}s")
    print(f"times={[round(t, 6) for t in durations]}")


if __name__ == "__main__":
    main()
