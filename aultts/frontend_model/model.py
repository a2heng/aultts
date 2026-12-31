#!/usr/bin/env python3
"""M2 single on-device frontend model: a smaller M1 linear-attention hybrid.

Architecture (fixed):
  char embedding + char-type embedding + learned position embedding
  → 8 blocks: (BiGatedDeltaNet(linear) → SWA(window=32)) × 4
  → multi-task heads:
       Chinese BMES segmentation (per char)
       Chinese POS (PKU tags, word-end char)
       Chinese pinyin (per char, 1531 readings)
       English POS (word-level UPOS, mean-pooled char states)
       English G2P (word-level CTC over IDS v3 English phones)

M2 uses the same block types as M1 (bidirectional GatedDelta Net + bidirectional
sliding-window attention), narrower and deeper:
  d=128, gdn_heads=2, head_dim=32, expand_v=2.0 (kd=32, vd=64 for the existing
  AVX512/NEON GDN scan kernels), heads=8, window=32, max_len=256.
All Dense input/output dims are multiples of 16/32/64 for AVX/NEON and W8A8
quantization; classification heads stay small/FP32.  No full quadratic global
attention is used: GDN gives O(T) sentence state, SWA gives local attention.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

M2_MODEL_NAME = "m2_gdn_swa_v1"
M2_DEFAULT_PATTERN = ("gdn", "swa") * 4


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.w12 = nn.Linear(d, hidden * 2)
        self.w3 = nn.Linear(hidden, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


def reverse_valid(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse valid prefix per sample; padding stays at the end (involution)."""
    B, T, D = x.shape
    idx = torch.arange(T, device=x.device).unsqueeze(0)
    L = lengths.unsqueeze(1)
    rev = torch.where(idx < L, L - 1 - idx, idx)
    return torch.gather(x, 1, rev.unsqueeze(-1).expand(-1, -1, D))


class CausalConv1d(nn.Module):
    """Depthwise causal convolution with SiLU activation (inference layout)."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))

    def forward(self, x):
        y = F.pad(x.transpose(1, 2), (self.weight.shape[-1] - 1, 0))
        y = F.conv1d(y, self.weight, groups=self.weight.shape[0])
        return F.silu(y).transpose(1, 2)


class RMSNormGated(nn.Module):
    """RMSNorm followed by SiLU output gating over the value dimension."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x, g):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return y * g * torch.sigmoid(g)


class GatedDeltaNet(nn.Module):
    """Pure-PyTorch inference implementation of the gated delta-rule layer."""

    def __init__(self, hidden_size: int, expand_v: float = 2.0, head_dim: int = 32,
                 num_heads: int = 2, conv_size: int = 4, **kwargs):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.head_v_dim = int(head_dim * expand_v)
        self.key_dim = num_heads * head_dim
        self.value_dim = num_heads * self.head_v_dim
        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(num_heads))
        self.q_conv1d = CausalConv1d(self.key_dim, conv_size)
        self.k_conv1d = CausalConv1d(self.key_dim, conv_size)
        self.v_conv1d = CausalConv1d(self.value_dim, conv_size)
        self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.o_norm = RMSNormGated(self.head_v_dim)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        H, K, V = self.num_heads, self.head_dim, self.head_v_dim
        q = self.q_conv1d(self.q_proj(x)).view(B, T, H, K)
        k = self.k_conv1d(self.k_proj(x)).view(B, T, H, K)
        v = self.v_conv1d(self.v_proj(x)).view(B, T, H, V)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(self.b_proj(x))
        g = -self.A_log.exp() * F.softplus(self.a_proj(x) + self.dt_bias)
        h = x.new_zeros(B, H, K, V)
        outs = []
        scale = K ** -0.5
        for t in range(T):
            h = h * g[:, t, :, None, None].exp()
            k_t, v_t = k[:, t], v[:, t]
            pred = torch.einsum("bhk,bhkv->bhv", k_t, h)
            delta = (v_t - pred) * beta[:, t, :, None]
            h = h + torch.einsum("bhk,bhv->bhkv", k_t, delta)
            outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, h))
        o = torch.stack(outs, 1)
        g_out = self.g_proj(x).view(B, T, H, V)
        o = self.o_norm(o, g_out).reshape(B, T, H * V)
        return self.o_proj(o)


class BiGatedDeltaBlock(nn.Module):
    def __init__(self, d: int, head_dim: int = 32, num_heads: int = 2,
                 dropout: float = 0.1, layer_idx: int = 0, expand_v: float = 2.0):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.fwd = GatedDeltaNet(
            hidden_size=d, expand_v=expand_v, head_dim=head_dim, num_heads=num_heads,
            conv_size=4, layer_idx=layer_idx,
        )
        self.bwd = GatedDeltaNet(
            hidden_size=d, expand_v=expand_v, head_dim=head_dim, num_heads=num_heads,
            conv_size=4, layer_idx=layer_idx + 1,
        )
        self.proj = nn.Linear(d * 2, d)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, hidden=d * 2, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

    def _gdn(self, layer, x):
        out = layer(x)
        return out[0] if isinstance(out, tuple) else out

    def forward(self, x, lengths):
        h = self.norm1(x)
        yf = self._gdn(self.fwd, h)
        h_rev = reverse_valid(h, lengths)
        yb_rev = self._gdn(self.bwd, h_rev)
        yb = reverse_valid(yb_rev, lengths)
        y = self.proj(torch.cat([yf, yb], dim=-1))
        x = x + self.drop1(y)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class SWAAttentionBlock(nn.Module):
    """Bidirectional sliding-window attention (radius `window`)."""

    def __init__(self, d: int, heads: int = 8, window: int = 32,
                 dropout: float = 0.1):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.window = window
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, d * 3)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, hidden=d * 2, dropout=dropout)
        self._window_cache: dict = {}

    def _window_mask(self, T, device):
        key = (T, device)
        win = self._window_cache.get(key)
        if win is None:
            idx = torch.arange(T, device=device)
            win = ((idx[:, None] - idx[None, :]).abs() <= self.window)[None, None]
            if len(self._window_cache) > 8:
                self._window_cache.clear()
            self._window_cache[key] = win
        return win

    def forward(self, x, mask, lengths):
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        bias = torch.zeros((B, 1, T, T), device=x.device, dtype=q.dtype)
        bias.masked_fill_(~mask[:, None, None, :], -1e9)
        bias.masked_fill_(~self._window_mask(T, x.device), -1e9)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = out.transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.out(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class M2FrontendModel(nn.Module):
    def __init__(self, vocab_size: int, num_pos: int, num_py: int,
                 num_en_pos: int, num_en_phones: int,
                 d: int = 128, max_len: int = 256,
                 heads: int = 8, gdn_heads: int = 2, head_dim: int = 32,
                 window: int = 32, dropout: float = 0.1,
                 expand_v: float = 2.0, g2p_upsample: int = 2,
                 pattern: tuple[str, ...] = M2_DEFAULT_PATTERN):
        super().__init__()
        pattern = tuple(pattern)
        if pattern != M2_DEFAULT_PATTERN:
            raise ValueError(f"M2 pattern is fixed to {M2_DEFAULT_PATTERN}, got {pattern}")
        self.model_name = M2_MODEL_NAME
        self.d = d
        self.max_len = max_len
        self.heads = heads
        self.gdn_heads = gdn_heads
        self.head_dim = head_dim
        self.window = window
        self.dropout = dropout
        self.expand_v = expand_v
        self.g2p_upsample = int(g2p_upsample)
        self.pattern = pattern
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.type_emb = nn.Embedding(4, d, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        self.drop = nn.Dropout(dropout)
        blocks = []
        for i, kind in enumerate(pattern):
            if kind == "gdn":
                blocks.append(BiGatedDeltaBlock(
                    d, head_dim=head_dim, num_heads=gdn_heads,
                    dropout=dropout, layer_idx=i * 2, expand_v=expand_v))
            elif kind == "swa":
                blocks.append(SWAAttentionBlock(
                    d, heads=heads, window=window, dropout=dropout))
            else:
                raise ValueError(kind)
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(d)
        self.seg_head = nn.Linear(d, 4)
        self.pos_head = nn.Linear(d, num_pos)
        self.py_head = nn.Linear(d, num_py)
        self.en_pos_head = nn.Linear(d, num_en_pos)
        self.en_spell_head = nn.Linear(d, 2)
        self.en_g2p_head = nn.Linear(d, num_en_phones + 1)
        self.g2p_subpos = nn.Parameter(torch.randn(self.g2p_upsample, d) * 0.02)

    def arch_config(self) -> dict:
        return {
            "d": self.d, "max_len": self.max_len, "heads": self.heads,
            "gdn_heads": self.gdn_heads, "head_dim": self.head_dim,
            "window": self.window, "dropout": self.dropout,
            "expand_v": self.expand_v, "g2p_upsample": self.g2p_upsample,
            "pattern": list(self.pattern),
        }

    def forward(self, x, type_ids, mask, lengths, word_idx, word_mask):
        if x.shape[1] > self.max_len:
            raise ValueError(f"input length {x.shape[1]} exceeds max_len={self.max_len}")
        T = x.shape[1]
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.type_emb(type_ids) + self.pos_emb(pos)
        h = self.drop(h)
        for blk in self.blocks:
            if isinstance(blk, BiGatedDeltaBlock):
                h = blk(h, lengths)
            else:
                h = blk(h, mask, lengths)
        h = self.norm(h)
        seg_logits = self.seg_head(h)
        pos_logits = self.pos_head(h)
        py_logits = self.py_head(h)
        B, W, Lw = word_idx.shape
        D = h.shape[-1]
        idx_flat = word_idx.reshape(B, W * Lw)
        h_flat = torch.gather(h, 1, idx_flat.unsqueeze(-1).expand(-1, -1, D))
        hw = h_flat.reshape(B, W, Lw, D)
        wm = word_mask.float().unsqueeze(-1)
        pooled = (hw * wm).sum(dim=2) / wm.sum(dim=2).clamp(min=1.0)
        en_pos_logits = self.en_pos_head(pooled)
        en_spell_logits = self.en_spell_head(pooled)
        K = self.g2p_upsample
        if K == 1:
            g2p_full = self.en_g2p_head(h)
            C = g2p_full.shape[-1]
            g2p_flat = torch.gather(g2p_full, 1, idx_flat.unsqueeze(-1).expand(-1, -1, C))
            g2p_logits = g2p_flat.reshape(B, W, Lw, C)
        else:
            hw_k = hw.unsqueeze(3) + self.g2p_subpos.view(1, 1, 1, K, D)
            g2p_logits = self.en_g2p_head(hw_k.reshape(B, W, Lw * K, D))
        return {
            "seg": seg_logits,
            "pos": pos_logits,
            "pinyin": py_logits,
            "en_pos": en_pos_logits,
            "en_spell": en_spell_logits,
            "en_g2p": g2p_logits,
        }


def build_model(meta: dict, **kw) -> M2FrontendModel:
    """Build the one canonical M2 model from metadata."""
    kw.pop("arch", None)
    kw.pop("model", None)
    return M2FrontendModel(
        vocab_size=len(meta["char2id"]),
        num_pos=len(meta["pos_tags"]),
        num_py=len(meta["py2id"]),
        num_en_pos=len(meta["en_pos_tags"]),
        num_en_phones=len(meta["en_phone_names"]),
        **kw,
    )
