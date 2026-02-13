"""
RWKV7 Core Model — adapted from BlinkDL/RWKV-LM reference implementation.
Implements the "Goose" (v7) architecture with wind_backstepping CUDA kernels.
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load

# ---------------------------------------------------------------------------
# CUDA kernel compilation
# ---------------------------------------------------------------------------

HEAD_SIZE = 64
CHUNK_LEN = 64

def _compile_cuda_kernel():
    """JIT-compile the wind_backstepping CUDA kernel."""
    cuda_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cuda", "wind_backstepping")
    flags = [
        '-res-usage',
        f'-D_C_={HEAD_SIZE}',
        f'-D_CHUNK_LEN_={CHUNK_LEN}',
        '--use_fast_math', '-O3', '-Xptxas', '-O3',
        '--extra-device-vectorization',
    ]
    load(
        name="wind_backstepping",
        sources=[
            os.path.join(cuda_dir, "wind_backstepping.cu"),
            os.path.join(cuda_dir, "wind_backstepping.cpp"),
        ],
        is_python_module=False,
        verbose=False,
        extra_cuda_cflags=flags,
    )

_cuda_compiled = False

def _ensure_cuda():
    global _cuda_compiled
    if not _cuda_compiled:
        _compile_cuda_kernel()
        _cuda_compiled = True


# ---------------------------------------------------------------------------
# Wind Backstepping autograd function
# ---------------------------------------------------------------------------

class WindBackstepping(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, q, k, v, z, b):
        B, T, H, C = w.shape
        assert T % CHUNK_LEN == 0, f"T={T} must be divisible by CHUNK_LEN={CHUNK_LEN}"
        assert all(i.dtype == torch.bfloat16 for i in [w, q, k, v, z, b])
        assert all(i.is_contiguous() for i in [w, q, k, v, z, b])
        y = torch.empty_like(v)
        s = torch.empty(B, H, T // CHUNK_LEN, C, C, dtype=torch.float32, device=w.device)
        sa = torch.empty(B, T, H, C, dtype=torch.float32, device=w.device)
        torch.ops.wind_backstepping.forward(w, q, k, v, z, b, y, s, sa)
        ctx.save_for_backward(w, q, k, v, z, b, s, sa)
        return y

    @staticmethod
    def backward(ctx, dy):
        assert dy.dtype == torch.bfloat16 and dy.is_contiguous()
        w, q, k, v, z, b, s, sa = ctx.saved_tensors
        dw, dq, dk, dv, dz, db = [torch.empty_like(x) for x in [w, q, k, v, z, b]]
        torch.ops.wind_backstepping.backward(w, q, k, v, z, b, dy, s, sa, dw, dq, dk, dv, dz, db)
        return dw, dq, dk, dv, dz, db


def RUN_CUDA_RWKV7g(q, w, k, v, a, b):
    B, T, HC = q.shape
    H = HC // HEAD_SIZE
    q, w, k, v, a, b = [i.view(B, T, H, HEAD_SIZE).contiguous().to(torch.bfloat16) for i in [q, w, k, v, a, b]]
    return WindBackstepping.apply(w, q, k, v, a, b).view(B, T, HC)


# ---------------------------------------------------------------------------
# Pure-PyTorch fallback for CPU / non-CUDA (single-step RNN mode)
# ---------------------------------------------------------------------------

def rwkv7_recurrent_step(r, w, k, v, a, b, state):
    """
    Single-step RNN forward pass (no CUDA needed).
    r, w, k, v, a, b: (B, 1, C) tensors
    state: (B, H, N, N) where H = C // N, N = HEAD_SIZE
    Returns: y (B, 1, C), new_state (B, H, N, N)
    """
    B, _, C = r.shape
    H = C // HEAD_SIZE
    N = HEAD_SIZE

    r = r.view(B, H, N)
    w = w.view(B, H, N)
    k = k.view(B, H, N)
    v = v.view(B, H, N)
    a = a.view(B, H, N)
    b = b.view(B, H, N)

    w_decay = torch.exp(-torch.exp(w))  # (B, H, N)

    new_state = state.clone()
    # sa = state @ a  (per head)
    sa = torch.einsum('bhnm,bhn->bhm', state, a)  # (B, H, N)
    # state update: state[j] = state[j] * w[j] + sa * b[j] + k * v[j]
    new_state = state * w_decay.unsqueeze(-1) + sa.unsqueeze(-1) * b.unsqueeze(-2) + k.unsqueeze(-1) * v.unsqueeze(-2)
    # y = state @ q  (using r as q)
    y = torch.einsum('bhnm,bhn->bhm', new_state, r)  # (B, H, N)

    return y.view(B, 1, C), new_state


# ---------------------------------------------------------------------------
# Orthogonal init helper
# ---------------------------------------------------------------------------

def ortho_init(x, scale):
    shape = x.shape
    if len(shape) == 2:
        gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1
        nn.init.orthogonal_(x, gain=gain * scale)
    elif len(shape) == 3:
        gain = math.sqrt(shape[1] / shape[2]) if shape[1] > shape[2] else 1
        for i in range(shape[0]):
            nn.init.orthogonal_(x[i], gain=gain * scale)
    return x


# ---------------------------------------------------------------------------
# RWKV_Tmix_x070: Time-mixing (attention) block
# ---------------------------------------------------------------------------

class RWKV_Tmix_x070(nn.Module):
    def __init__(self, n_embd, n_head, head_size, layer_id, n_layer):
        super().__init__()
        self.layer_id = layer_id
        self.head_size = head_size
        self.n_head = n_head
        C = n_embd
        H = n_head
        N = head_size
        assert C == H * N

        with torch.no_grad():
            ratio_0_to_1 = layer_id / max(n_layer - 1, 1)
            ratio_1_to_almost0 = 1.0 - (layer_id / n_layer)
            ddd = torch.ones(1, 1, C)
            for i in range(C):
                ddd[0, 0, i] = i / C

            self.x_r = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            self.x_w = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_a = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_g = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

            # LoRA dimensions scaled for real LM
            D_DECAY_LORA = max(32, int(round(2.5 * (C ** 0.5) / 32) * 32))
            D_AAA_LORA = max(32, int(round(2.5 * (C ** 0.5) / 32) * 32))
            D_MV_LORA = max(32, int(round(1.7 * (C ** 0.5) / 32) * 32))
            D_GATE_LORA = max(32, int(round(5.0 * (C ** 0.5) / 32) * 32))

            www = torch.zeros(C)
            zigzag = torch.zeros(C)
            linear = torch.zeros(C)
            for n in range(C):
                linear[n] = n / (C - 1) - 0.5
                zigzag[n] = ((n % N) - ((N - 1) / 2)) / ((N - 1) / 2)
                zigzag[n] = zigzag[n] * abs(zigzag[n])
                www[n] = -6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3)

            self.w1 = nn.Parameter(torch.zeros(C, D_DECAY_LORA))
            self.w2 = nn.Parameter(ortho_init(torch.zeros(D_DECAY_LORA, C), 0.1))
            self.w0 = nn.Parameter(www.reshape(1, 1, C) + 0.5 + zigzag * 2.5)

            self.a1 = nn.Parameter(torch.zeros(C, D_AAA_LORA))
            self.a2 = nn.Parameter(ortho_init(torch.zeros(D_AAA_LORA, C), 0.1))
            self.a0 = nn.Parameter(torch.zeros(1, 1, C) - 0.19 + zigzag * 0.3 + linear * 0.4)

            self.v1 = nn.Parameter(torch.zeros(C, D_MV_LORA))
            self.v2 = nn.Parameter(ortho_init(torch.zeros(D_MV_LORA, C), 0.1))
            self.v0 = nn.Parameter(torch.zeros(1, 1, C) + 0.73 - linear * 0.4)

            self.g1 = nn.Parameter(torch.zeros(C, D_GATE_LORA))
            self.g2 = nn.Parameter(ortho_init(torch.zeros(D_GATE_LORA, C), 0.1))

            self.k_k = nn.Parameter(torch.zeros(1, 1, C) + 0.71 - linear * 0.1)
            self.k_a = nn.Parameter(torch.zeros(1, 1, C) + 1.02)
            self.r_k = nn.Parameter(torch.zeros(H, N) - 0.04)

        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(H, C, eps=64e-5)

        with torch.no_grad():
            self.receptance.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.key.weight.data.uniform_(-0.05 / (C ** 0.5), 0.05 / (C ** 0.5))
            self.value.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.output.weight.data.zero_()

    def forward(self, x, v_first, last_x=None):
        """
        x: (B, T, C) or (B, 1, C) for single-step
        v_first: (B, T, C) or (B, 1, C) — value from first layer
        last_x: (B, 1, C) — previous timestep's x for single-step mode (replaces time_shift)
        """
        B, T, C = x.size()
        H = self.n_head

        if last_x is not None:
            xx = last_x - x  # single-step mode
        else:
            xx = self.time_shift(x) - x  # training mode

        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w = -F.softplus(-(self.w0 + torch.tanh(xw @ self.w1) @ self.w2)) - 0.5
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)  # in-context learning rate
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)

        x = RUN_CUDA_RWKV7g(r, w, k, v, -kk, kk * a)
        x = self.ln_x(x.view(B * T, C)).view(B, T, C)

        x = x + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * self.r_k).sum(dim=-1, keepdim=True) * v.view(B, T, H, -1)).view(B, T, C)
        x = self.output(x * g)
        return x, v_first

    def forward_rnn(self, x, v_first, state, last_x):
        """
        Single-step RNN forward for inference.
        x: (B, 1, C)
        v_first: (B, 1, C)
        state: (B, H, N, N) — per-head state matrix
        last_x: (B, 1, C) — previous timestep
        Returns: (output, v_first, new_state, x_for_next)
        """
        B, _, C = x.size()
        H = self.n_head
        N = self.head_size

        xx = last_x - x

        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w = -F.softplus(-(self.w0 + torch.tanh(xw @ self.w1) @ self.w2)) - 0.5
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, 1, H, -1), dim=-1, p=2.0).view(B, 1, C)
        k = k * (1 + (a - 1) * self.k_a)

        # RNN step instead of CUDA kernel
        out, new_state = rwkv7_recurrent_step(r, w, k, v, -kk, kk * a, state)
        out = self.ln_x(out.view(B, C)).view(B, 1, C)

        out = out + ((r.view(B, 1, H, -1) * k.view(B, 1, H, -1) * self.r_k).sum(dim=-1, keepdim=True) * v.view(B, 1, H, -1)).view(B, 1, C)
        out = self.output(out * g)
        return out, v_first, new_state, x


# ---------------------------------------------------------------------------
# RWKV_CMix_x070: Channel-mixing (FFN) block — ReLU² activation
# ---------------------------------------------------------------------------

class RWKV_CMix_x070(nn.Module):
    def __init__(self, n_embd, layer_id, n_layer, ffn_dim=None):
        super().__init__()
        C = n_embd
        F_dim = ffn_dim or (C * 4)

        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))

        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_id / n_layer)
            ddd = torch.ones(1, 1, C)
            for i in range(C):
                ddd[0, 0, i] = i / C
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0 ** 4))

        self.key = nn.Linear(C, F_dim, bias=False)
        self.value = nn.Linear(F_dim, C, bias=False)

        with torch.no_grad():
            self.value.weight.data.zero_()
            self.key.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))

    def forward(self, x, last_x=None):
        if last_x is not None:
            xx = last_x - x
        else:
            xx = self.time_shift(x) - x
        x = x + xx * self.x_k
        x = torch.relu(self.key(x)) ** 2
        return self.value(x)

    def forward_rnn(self, x, last_x):
        xx = last_x - x
        xk = x + xx * self.x_k
        out = torch.relu(self.key(xk)) ** 2
        return self.value(out), x


# ---------------------------------------------------------------------------
# Block: LN → Tmix → residual → LN → CMix → residual
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, n_embd, n_head, head_size, layer_id, n_layer, ffn_dim=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.att = RWKV_Tmix_x070(n_embd, n_head, head_size, layer_id, n_layer)
        self.ffn = RWKV_CMix_x070(n_embd, layer_id, n_layer, ffn_dim)

    def forward(self, x, v_first):
        att_out, v_first = self.att(self.ln1(x), v_first)
        x = x + att_out
        x = x + self.ffn(self.ln2(x))
        return x, v_first

    def forward_rnn(self, x, v_first, att_state, last_x_att, last_x_ffn):
        att_out, v_first, new_att_state, new_last_x_att = self.att.forward_rnn(
            self.ln1(x), v_first, att_state, last_x_att
        )
        x = x + att_out
        ffn_out, new_last_x_ffn = self.ffn.forward_rnn(self.ln2(x), last_x_ffn)
        x = x + ffn_out
        return x, v_first, new_att_state, new_last_x_att, new_last_x_ffn


# ---------------------------------------------------------------------------
# RWKV: Full model
# ---------------------------------------------------------------------------

class RWKV(nn.Module):
    def __init__(self, n_layer, n_embd, vocab_size, head_size=64, ffn_dim=None, dropout=0.0, ctx_len=4096):
        super().__init__()
        assert n_embd % head_size == 0
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.vocab_size = vocab_size
        self.head_size = head_size
        self.n_head = n_embd // head_size
        self.ctx_len = ctx_len

        self.emb = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([
            Block(n_embd, self.n_head, head_size, i, n_layer, ffn_dim)
            for i in range(n_layer)
        ])
        self.ln_out = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

        # Init embedding and head
        with torch.no_grad():
            scale = -1e-4 if vocab_size > 10000 else 1e-4
            nn.init.uniform_(self.emb.weight, a=scale, b=-scale if scale < 0 else scale)
            self.head.weight.data.zero_()

    def forward(self, idx):
        """
        idx: (B, T) token indices
        Returns: (B, T, vocab_size) logits
        """
        x = self.emb(idx)
        v_first = torch.empty_like(x)
        for block in self.blocks:
            x, v_first = block(x, v_first)
        x = self.ln_out(x)
        return self.head(x)

    def init_rnn_state(self, batch_size=1, device='cpu', dtype=torch.float32):
        """Initialize RNN state for streaming inference."""
        H = self.n_head
        N = self.head_size
        C = self.n_embd

        state = {
            'att_states': [torch.zeros(batch_size, H, N, N, device=device, dtype=dtype) for _ in range(self.n_layer)],
            'last_x_att': [torch.zeros(batch_size, 1, C, device=device, dtype=dtype) for _ in range(self.n_layer)],
            'last_x_ffn': [torch.zeros(batch_size, 1, C, device=device, dtype=dtype) for _ in range(self.n_layer)],
            'v_first': torch.zeros(batch_size, 1, C, device=device, dtype=dtype),
        }
        return state

    def forward_rnn(self, idx, state):
        """
        Single-step RNN forward pass for streaming inference.
        idx: (B,) or (B, 1) — single token
        state: dict from init_rnn_state()
        Returns: logits (B, vocab_size), new_state
        """
        if idx.dim() == 1:
            idx = idx.unsqueeze(1)
        x = self.emb(idx)  # (B, 1, C)
        v_first = state['v_first']

        new_att_states = []
        new_last_x_att = []
        new_last_x_ffn = []

        for i, block in enumerate(self.blocks):
            x, v_first, new_as, new_lxa, new_lxf = block.forward_rnn(
                x, v_first,
                state['att_states'][i],
                state['last_x_att'][i],
                state['last_x_ffn'][i],
            )
            new_att_states.append(new_as)
            new_last_x_att.append(new_lxa)
            new_last_x_ffn.append(new_lxf)

        x = self.ln_out(x)
        logits = self.head(x).squeeze(1)  # (B, vocab_size)

        new_state = {
            'att_states': new_att_states,
            'last_x_att': new_last_x_att,
            'last_x_ffn': new_last_x_ffn,
            'v_first': v_first,
        }
        return logits, new_state

    @classmethod
    def from_config(cls, config):
        """Create model from a config dict (loaded from yaml)."""
        mc = config['model']
        return cls(
            n_layer=mc['n_layer'],
            n_embd=mc['n_embd'],
            vocab_size=mc['vocab_size'],
            head_size=mc.get('head_size', 64),
            ffn_dim=mc.get('ffn_dim'),
            dropout=mc.get('dropout', 0.0),
            ctx_len=mc.get('ctx_len', 4096),
        )
