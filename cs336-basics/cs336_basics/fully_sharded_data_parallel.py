from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from cs336_basics.model import Embedding, Linear

#Sharding strategy: each rank gets part of each layer
class FSDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module
        self.compute_dtype = compute_dtype
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self._sharded_layers: dict[str, dict[str, object]] = {}

        for name, layer in list(module.named_modules()):
            if not isinstance(layer, (Linear, Embedding)) or not hasattr(layer, "weight"):
                continue

            weight = layer.weight
            #split the model to store in each GPU!
            split_sizes = self._split_sizes(weight.shape[0])
            start = sum(split_sizes[: self.rank])
            end = start + split_sizes[self.rank]
            local_weight = weight.detach()[start:end].clone()
            master_weight = nn.Parameter(local_weight, requires_grad=True)
            layer.weight = master_weight

            state = {
                "param": master_weight,
                "split_sizes": split_sizes,
                "start": start,
                "end": end,
            }
            self._sharded_layers[f"{name}.weight" if name else "weight"] = state

            def _make_pre_hook(state_for_layer: dict[str, object]):
                def _hook(m, *args, **kwargs):
                    full_weight = self._gather_full_weight(state_for_layer)
                    if self.compute_dtype is not None:
                        full_weight = full_weight.to(self.compute_dtype)
                    temp_weight = nn.Parameter(full_weight, requires_grad=True)
                    m.weight = temp_weight
                    m._fsdp_saved_master_weight = state_for_layer["param"]
                    m._fsdp_hook = temp_weight.register_hook(
                        lambda grad, st=state_for_layer: self._reduce_scatter_grad(st, grad)
                    )

                return _hook

            def _make_post_hook(m, *args, **kwargs):
                if hasattr(m, "_fsdp_saved_master_weight"):
                    m.weight = m._fsdp_saved_master_weight
                    delattr(m, "_fsdp_saved_master_weight")
                if hasattr(m, "_fsdp_hook"):
                    delattr(m, "_fsdp_hook")

            layer.register_forward_pre_hook(_make_pre_hook(state))
            layer.register_forward_hook(_make_post_hook)

        for name, param in list(module.named_parameters()):
            if name in self._sharded_layers:
                continue
            if not param.requires_grad:
                continue

            def _make_allreduce_hook(param_tensor: nn.Parameter):
                def _hook(grad):
                    if self.world_size > 1:
                        dist.all_reduce(grad)
                        grad.div_(self.world_size)
                    return grad

                return _hook

            param.register_hook(_make_allreduce_hook(param))

    def _split_sizes(self, total_size: int) -> list[int]:
        if self.world_size <= 1:
            return [total_size]
        base = total_size // self.world_size
        remainder = total_size % self.world_size
        return [base + (1 if i < remainder else 0) for i in range(self.world_size)]

    def _gather_full_weight(self, state: dict[str, object]) -> torch.Tensor:
        local_weight = state["param"].detach().clone()
        if self.world_size == 1:
            return local_weight

        max_chunk = max(state["split_sizes"])
        if local_weight.shape[0] < max_chunk:
            pad = torch.zeros(max_chunk - local_weight.shape[0], *local_weight.shape[1:], dtype=local_weight.dtype, device=local_weight.device)
            local_weight = torch.cat([local_weight, pad], dim=0)

        gathered = [torch.empty_like(local_weight) for _ in range(self.world_size)]
        #gathered is the one to collect from others
        #local_weight is the one to broadcast to others
        dist.all_gather(gathered, local_weight)
        return torch.cat([gathered[i][: state["split_sizes"][i]] for i in range(self.world_size)], dim=0)

    def _reduce_scatter_grad(self, state: dict[str, object], grad: torch.Tensor):
        if grad is None:
            return None

        local_param: nn.Parameter = state["param"]
        if self.world_size == 1:
            local_param.grad = grad.to(local_param.dtype)
            return grad

        full_grad = grad.clone()
        dist.all_reduce(full_grad)
        full_grad.div_(self.world_size)
        start = sum(state["split_sizes"][: self.rank])
        end = start + state["split_sizes"][self.rank]
        local_param.grad = full_grad[start:end].to(local_param.dtype)
        return grad

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()
