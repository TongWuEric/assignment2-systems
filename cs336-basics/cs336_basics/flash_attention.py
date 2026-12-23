import torch
import math
import triton
import triton.language as tl
#torch.autograd.Function is the base class used to extend PyTorch's automatic differentiation engine by defining custom forward and backward passes. While PyTorch can automatically differentiate most standard operations, you use this class to implement non-differentiable operations (like wrapping a NumPy or C++ library) or to optimize gradient calculations for numerical stability
class FlashAttention(torch.autograd.Function):
    #https://stackoverflow.com/questions/49516188/difference-between-ctx-and-self-in-python
    # In PyTorch, ctx stands for "context". It is an object used to store information during the forward pass of a custom torch.autograd.Function so that it can be retrieved during the backward pass to calculate gradients.How ctx WorksBecause PyTorch custom autograd operations use @staticmethod, they do not have a self instance. Instead, PyTorch passes the ctx object into your methods as a bridge between the forward and backward computations
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        """
        Q,K,V: B x N x D
        """
        B_q = 16
        B_k = 16
        N_q = Q.size(1)
        N_k = K.size(1)
        d = Q.size(-1)
        T_q = math.ceil(N_q / B_q)
        T_k = math.ceil(N_k / B_k)
        O = torch.empty(Q.size(0), N_q, d, device=Q.device, dtype=Q.dtype)
        L = torch.empty(Q.size(0), N_q, device=Q.device, dtype=Q.dtype)       
        for i in range(T_q):
            q_start = i * B_q
            q_end = min((i + 1) * B_q, N_q)
            q_len = q_end - q_start
            Q_i = Q[:, q_start:q_end, :]
            O_ij = torch.zeros(Q.size(0), q_len, d, device=Q.device, dtype=Q.dtype)
            O_ij_pre = torch.zeros(Q.size(0), q_len, d, device=Q.device, dtype=Q.dtype)
            l_ij = torch.zeros(Q.size(0), q_len, device=Q.device, dtype=Q.dtype)
            l_ij_pre = torch.zeros(Q.size(0), q_len, device=Q.device, dtype=Q.dtype)
            m_ij = torch.full((Q.size(0), q_len), -float("inf"), device=Q.device, dtype=Q.dtype)
            m_ij_pre = torch.full((Q.size(0), q_len), -float("inf"), device=Q.device, dtype=Q.dtype)
            for j in range(T_k):
                k_start = j * B_k
                k_end = min((j + 1) * B_k, N_k)
                k_len = k_end - k_start
                K_j = K[:, k_start:k_end, :]
                V_j = V[:, k_start:k_end, :]
                S_ij = Q_i @ torch.transpose(K_j, -2, -1) / math.sqrt(d)
                if is_causal:
                    q_pos = torch.arange(q_start, q_end, device=Q.device)[None, :, None]
                    k_pos = torch.arange(k_start, k_end, device=Q.device)[None, None, :]
                    causal_mask = q_pos >= k_pos
                    S_ij = torch.where(causal_mask, S_ij, torch.tensor(-float("inf"), device=Q.device, dtype=Q.dtype))
                m_ij = torch.max(m_ij_pre, torch.amax(S_ij, dim=-1))
                P_ij = torch.exp(S_ij - m_ij.unsqueeze(-1))
                l_ij = torch.exp(m_ij_pre - m_ij) * l_ij_pre + P_ij.sum(dim=-1)
                O_ij = torch.exp(m_ij_pre - m_ij).unsqueeze(-1) * O_ij_pre + P_ij @ V_j
                O_ij_pre = O_ij
                l_ij_pre = l_ij
                m_ij_pre = m_ij
            O_i = O_ij / l_ij.unsqueeze(-1)
            L_i = m_ij + torch.log(l_ij)
            O[:, q_start:q_end] = O_i
            L[:, q_start:q_end] = L_i
        ctx.save_for_backward(Q, K, V, O, L)
        return O
    @staticmethod
    def backward(ctx, dO):
        #take the 𝑸, 𝑲, 𝑽 , 𝑶, 𝒅𝑶, and 𝐿 tensors as inputs, and return 𝒅𝑸, 𝒅𝑲 and 𝒅𝑽
        Q, K, V, O, L = ctx.saved_tensors
        scale = 1.0 / math.sqrt(Q.size(-1))
        S = Q @ torch.transpose(K, -2, -1) * scale
        P = torch.exp(S - L.unsqueeze(-1))
        dV = torch.transpose(P, -2, -1) @ dO
        dP = dO @ torch.transpose(V, -2, -1)
        dS = P * (dP - (dP * P).sum(dim=-1, keepdim=True))
        dQ = dS @ K * scale
        dK = torch.transpose(dS, -2, -1) @ Q * scale
        return dQ, dK, dV, None


class FlashAttentionTriton(torch.autograd.Function):
    #In Python, @staticmethod is a built-in decorator used to define a method inside a class that does not receive an implicit first argument like self (for instance methods) or cls (for class methods). It behaves like a plain function, but belongs to the class's namespace for logical organization
    #it can be Called directly without creating an object
    @staticmethod
    @triton.jit
    def flash_fwd_kernel(Q_ptr, K_ptr, V_ptr,
                        O_ptr, L_ptr,
                        stride_qb, stride_qq, stride_qd,
                        stride_kb, stride_kk, stride_kd,
                        stride_vb, stride_vk, stride_vd,
                        stride_ob, stride_oq, stride_od,
                        stride_lb, stride_lq,
                        N_QUERIES, N_KEYS,
                        scale, #1/sqr(d)
                        D: tl.constexpr,
                        Q_TILE_SIZE: tl.constexpr,
                        K_TILE_SIZE: tl.constexpr,
                        is_causal: tl.constexpr,
                        ):
        # Program indices, the id is defined in the launch, we launch a 2d grid.  It specifies exactly how many parallel instances of the kernel (called "programs" or blocks) to run on the GPU.
        query_tile_index = tl.program_id(0)
        batch_index = tl.program_id(1)
        q_start = query_tile_index * Q_TILE_SIZE #each Triton program handles one query tile for one batch item
        q_idx = q_start + tl.arange(0, Q_TILE_SIZE)[:, None]

        Q_block_ptr = tl.make_block_ptr(Q_ptr + batch_index * stride_qb,
                                        shape=(N_QUERIES, D),
                                        strides=(stride_qq, stride_qd),
                                        offsets=(q_start, 0),
                                        block_shape=(Q_TILE_SIZE, D),
                                        order=(1, 0))
        K_block_ptr = tl.make_block_ptr(K_ptr + batch_index * stride_kb,
                                        shape=(N_KEYS, D),
                                        strides=(stride_kk, stride_kd),
                                        offsets=(0, 0), #This is different from q because the kernel is not fixing on one key chunk at the start; it is iterating over the key dimension in tiles inside the loop
                                        block_shape=(K_TILE_SIZE, D),
                                        order=(1, 0))
        V_block_ptr = tl.make_block_ptr(V_ptr + batch_index * stride_vb,
                                        shape=(N_KEYS, D),
                                        strides=(stride_vk, stride_vd),
                                        offsets=(0, 0),
                                        block_shape=(K_TILE_SIZE, D),
                                        order=(1, 0))
        O_block_ptr = tl.make_block_ptr(O_ptr + batch_index * stride_ob,
                                        shape=(N_QUERIES, D),
                                        strides=(stride_oq, stride_od),
                                        offsets=(q_start, 0),
                                        block_shape=(Q_TILE_SIZE, D),
                                        order=(1, 0))
        L_block_ptr = tl.make_block_ptr(L_ptr + batch_index * stride_lb,
                                        shape=(N_QUERIES,),
                                        strides=(stride_lq,),
                                        offsets=(q_start,),
                                        block_shape=(Q_TILE_SIZE,),
                                        order=(0,))

        Q_tile = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        m = tl.full((Q_TILE_SIZE,), -1e9, dtype=tl.float32)
        l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
        acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)

        for k_tile in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
            K_tile = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
            V_tile = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero").to(tl.float32)

            S = tl.dot(Q_tile, tl.trans(K_tile)) * scale
            if is_causal:
                k_local = k_tile * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)[None, :]
                S = tl.where(q_idx >= k_local, S, -1e6)

            m_tile = tl.max(S, 1)
            m2 = tl.maximum(m, m_tile)
            P = tl.exp(S - m2[:, None])
            l = tl.exp(m - m2) * l + tl.sum(P, 1)
            acc = tl.dot(P, V_tile, acc=tl.exp(m - m2)[:, None] * acc)
            m = m2

            K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
            V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))

        O_tile = acc / l[:, None]
        L_tile = m + tl.log(l)
        tl.store(O_block_ptr, O_tile.to(O_block_ptr.type.element_ty), boundary_check=(0, 1)) #Store a tensor of data into memory locations defined by pointer
        tl.store(L_block_ptr, L_tile.to(L_block_ptr.type.element_ty), boundary_check=(0,))

    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        assert Q.is_cuda and K.is_cuda and V.is_cuda, "Inputs must be CUDA tensors"
        B, N_q, D = Q.shape
        N_k = K.shape[1]
        Q_TILE_SIZE = 16
        K_TILE_SIZE = 16
        O = torch.empty(B, N_q, D, device=Q.device, dtype=Q.dtype)
        L = torch.empty(B, N_q, device=Q.device, dtype=Q.dtype)

        scale = 1.0 / math.sqrt(D)
        grid = (math.ceil(N_q / Q_TILE_SIZE), B)

        FlashAttentionTriton.flash_fwd_kernel[grid](
            Q, K, V,
            O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            N_q, N_k,
            scale,
            D=D,
            Q_TILE_SIZE=Q_TILE_SIZE,
            K_TILE_SIZE=K_TILE_SIZE,
            is_causal=is_causal,
        )

        ctx.save_for_backward(Q, K, V, L)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    @triton.jit
    def flash_bwd_p_kernel(
        P_ptr, Q_ptr, K_ptr, L_ptr,
        stride_pb, stride_pq, stride_pk,
        stride_qb, stride_qq, stride_qd,
        stride_kb, stride_kk, stride_kd,
        stride_lb, stride_lq,
        B, N_Q, N_K,
        scale,
        D: tl.constexpr,
        is_causal: tl.constexpr,
    ):
        pid = tl.program_id(0)
        k_idx = tl.program_id(1)
        b_idx = pid // N_Q
        q_idx = pid % N_Q
        if b_idx >= B or q_idx >= N_Q or k_idx >= N_K:
            return

        q_offsets = tl.arange(0, D)
        k_offsets = tl.arange(0, D)
        q_vec = tl.load(Q_ptr + b_idx * stride_qb + q_idx * stride_qq + q_offsets * stride_qd, mask=q_offsets < D, other=0.0)
        k_vec = tl.load(K_ptr + b_idx * stride_kb + k_idx * stride_kk + k_offsets * stride_kd, mask=k_offsets < D, other=0.0)
        score = tl.sum(q_vec * k_vec, axis=0) * scale

        if is_causal:
            score = tl.where(q_idx >= k_idx, score, -1e6)

        l = tl.load(L_ptr + b_idx * stride_lb + q_idx * stride_lq)
        p = tl.exp(score - l)
        tl.store(P_ptr + b_idx * stride_pb + q_idx * stride_pq + k_idx * stride_pk, p)

    @staticmethod
    def backward(ctx, grad_output):
        Q, K, V, L = ctx.saved_tensors
        B, N_q, D = Q.shape
        N_k = K.shape[1]
        scale = 1.0 / math.sqrt(D)

        P = torch.empty(B, N_q, N_k, device=Q.device, dtype=Q.dtype)
        grid = (B * N_q, N_k)
        FlashAttentionTriton.flash_bwd_p_kernel[grid](
            P, Q, K, L,
            P.stride(0), P.stride(1), P.stride(2),
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            L.stride(0), L.stride(1),
            B, N_q, N_k,
            scale,
            D=D,
            is_causal=ctx.is_causal,
        )

        dV = torch.matmul(P.transpose(-2, -1), grad_output)
        dP = torch.matmul(grad_output, V.transpose(-2, -1))
        dS = P * (dP - (dP * P).sum(dim=-1, keepdim=True))
        dQ = torch.matmul(dS, K) * scale
        dK = torch.matmul(dS.transpose(-2, -1), Q) * scale
        return dQ, dK, dV, None
