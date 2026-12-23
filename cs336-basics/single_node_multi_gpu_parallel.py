import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cs336_basics.model import BasicsTransformerLM
import torch.nn as nn
import torch.nn.functional as F
import time



def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    #Depending on build-time configurations, valid values include mpi, gloo, nccl, ucc, xccl or one that is registered by a third-party plugin. 
    #Gloo communicates between processes(1 process can have multiple threads)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

def distributed_demo(rank, world_size):
    setup(rank, world_size)
    # Simple demonstration placeholder — keep for backward compatibility.
    data = torch.randint(0, 10, (3,))
    print(f"rank {rank} data (before all-reduce): {data}")
    dist.all_reduce(data, async_op=False)
    print(f"rank {rank} data (after all-reduce): {data}")


def broadcast_model_parameters(model: nn.Module, src: int = 0):
    """Ensure all processes start from identical model parameters by
    broadcasting params from `src` to all ranks.
    """
    for param in model.state_dict().values():
        dist.broadcast(param, src=src)


def generate_batch(batch_size: int, seq_len: int, vocab_size: int, device=None):
    """Generate a synthetic mini-batch of token IDs and corresponding
    next-token targets for language-model training.

    Input: random token IDs in [0, vocab_size).
    Target: the input sequence shifted left by one (next-token prediction).
    """
    device = device or torch.device("cpu")
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device, dtype=torch.long)
    # next-token targets: shift left; last token predict a random token
    y = torch.roll(x, shifts=-1, dims=1)
    return x, y


def distributed_train(rank, world_size, config=None):
    setup(rank, world_size)

    # small default config if none provided
    cfg = {
        "vocab_size": 128,
        "context_length": 16,
        "d_model": 64,
        "num_layers": 2,
        "num_heads": 4,
        "d_ff": 256,
        "batch_size": 8,
        "steps": 50,
        "lr": 1e-3,
    }
    if config:
        cfg.update(config)

    torch.manual_seed(0)
    device = torch.device("cpu")

    model = BasicsTransformerLM(
        vocab_size=cfg["vocab_size"],
        context_length=cfg["context_length"],
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        d_ff=cfg["d_ff"],
    ).to(device)

    # Make sure all ranks start from identical parameters (broadcast from rank 0)
    broadcast_model_parameters(model, src=0)

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()

    # Training loop — naive DDP by all-reducing grads after backward
    for step in range(cfg["steps"]):
        model.train()
        # Shard a global batch of size `cfg["batch_size"]` across ranks so each
        # process gets `n/d` disjoint examples.
        total_batch = cfg["batch_size"]
        if total_batch % world_size != 0:
            if rank == 0:
                raise ValueError("batch_size must be divisible by world_size for naive sharding")
        per_rank = total_batch // world_size
        seq_len = cfg["context_length"]

        # Prepare local buffers to receive scattered tensors
        local_x = torch.empty((per_rank, seq_len), dtype=torch.long, device=device)
        local_y = torch.empty((per_rank, seq_len), dtype=torch.long, device=device)

        if rank == 0:
            x_global, y_global = generate_batch(total_batch, seq_len, cfg["vocab_size"], device=device)
            scatter_x = list(x_global.chunk(world_size, dim=0))
            scatter_y = list(y_global.chunk(world_size, dim=0))
        else:
            scatter_x = None
            scatter_y = None

        # Distribute shards to all ranks
        dist.scatter(local_x, scatter_list=scatter_x, src=0)
        dist.scatter(local_y, scatter_list=scatter_y, src=0)

        x, y = local_x, local_y
        logits = model(x)  # (batch, seq, vocab)
        B, S, V = logits.shape
        loss = loss_fn(logits.view(B * S, V), y.view(B * S))

        optimizer.zero_grad()
        loss.backward()

        # All-reduce each parameter gradient and average across ranks
        for p in model.parameters():
            if p.grad is None:
                continue
            dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM)
            p.grad.data /= float(world_size)

        optimizer.step()

        if rank == 0 and step % 10 == 0:
            print(f"[rank {rank}] step {step} loss: {loss.item():.4f}")

    # Synchronize and finish
    dist.barrier()
    if rank == 0:
        print("Training complete")


if __name__ == "__main__":
    world_size = 4
    # Launch the naive distributed training across `world_size` processes.
    mp.spawn(fn=distributed_train, args=(world_size, ), nprocs=world_size, join=True)