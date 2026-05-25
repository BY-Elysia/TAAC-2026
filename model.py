"""PCVRHyFormer: A hybrid transformer model for post-click conversion rate prediction."""

import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, NamedTuple, Tuple, Optional, Union


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    item_freq_bucket: Optional[torch.Tensor]
    meta_timestamp: torch.Tensor
    seq_data: dict        # {domain: tensor [B, S, L]}
    seq_lens: dict        # {domain: tensor [B]}
    seq_time_buckets: dict  # {domain: tensor [B, L]}
    seq_time_deltas: dict   # {domain: tensor [B, L]}
    seq_timestamps: dict    # {domain: tensor [B, L]}
    seq_pool_data: Optional[dict] = None
    seq_pool_lens: Optional[dict] = None
    seq_pool_time_buckets: Optional[dict] = None
    seq_pool_time_deltas: Optional[dict] = None
    seq_pool_timestamps: Optional[dict] = None


# ═══════════════════════════════════════════════════════════════════════════════
# Rotary Position Embedding (RoPE)
# ═══════════════════════════════════════════════════════════════════════════════


class TimeFeatureEncoder(nn.Module):
    """Encodes recency and periodic timestamp features."""

    def __init__(
        self,
        num_time_buckets: int,
        d_model: int,
        mode: str = 'joint',
    ) -> None:
        super().__init__()
        self.mode = mode
        self.bucket_emb = nn.Embedding(num_time_buckets, d_model, padding_idx=0)
        if mode == 'joint':
            self.proj = nn.Sequential(
                nn.Linear(7, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            self.recency_proj = None
            self.period_proj = None
            self.period_scale = None
        elif mode in ('split', 'recency'):
            self.proj = None
            self.recency_proj = nn.Sequential(
                nn.Linear(1, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            if mode == 'split':
                self.period_proj = nn.Sequential(
                    nn.Linear(6, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU(),
                    nn.Linear(d_model, d_model),
                )
                # Start from recency-only behavior. Periodicity has to earn its
                # contribution during training instead of entering at full scale.
                self.period_scale = nn.Parameter(torch.tensor(0.0))
            else:
                self.period_proj = None
                self.period_scale = None
        else:
            raise ValueError(f"Unknown time feature mode: {mode}")

    def forward(
        self,
        bucket_ids: torch.Tensor,
        time_deltas: torch.Tensor,
        timestamps: torch.Tensor,
    ) -> torch.Tensor:
        valid = (bucket_ids > 0).unsqueeze(-1).to(dtype=torch.float32)
        delta_feat = torch.log1p(time_deltas.float()).unsqueeze(-1) / 20.0
        ts = timestamps.float()

        if self.mode == 'joint':
            assert self.proj is not None
            period_feats = []
            for period in (3600.0, 86400.0, 604800.0):
                phase = torch.remainder(ts, period) / period * (2.0 * math.pi)
                period_feats.append(torch.sin(phase).unsqueeze(-1))
                period_feats.append(torch.cos(phase).unsqueeze(-1))
            period_feat = torch.cat(period_feats, dim=-1)
            cont_feat = torch.cat([delta_feat, period_feat], dim=-1)
            cont_emb = self.proj(cont_feat)
        elif self.mode == 'split':
            assert self.recency_proj is not None
            assert self.period_proj is not None
            assert self.period_scale is not None
            period_feats = []
            for period in (3600.0, 86400.0, 604800.0):
                phase = torch.remainder(ts, period) / period * (2.0 * math.pi)
                period_feats.append(torch.sin(phase).unsqueeze(-1))
                period_feats.append(torch.cos(phase).unsqueeze(-1))
            period_feat = torch.cat(period_feats, dim=-1)
            cont_emb = (
                self.recency_proj(delta_feat)
                + self.period_scale * self.period_proj(period_feat)
            )
        else:
            assert self.recency_proj is not None
            cont_emb = self.recency_proj(delta_feat)
        return (self.bucket_emb(bucket_ids) + cont_emb) * valid


class DomainTimeAdapter(nn.Module):
    """Adds a zero-initialized per-sequence-domain residual to time embeddings."""

    def __init__(self, d_model: int, num_domains: int) -> None:
        super().__init__()
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            for _ in range(num_domains)
        ])
        for adapter in self.adapters:
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)

    def forward(self, time_emb: torch.Tensor, domain_idx: int) -> torch.Tensor:
        return time_emb + self.adapters[domain_idx](time_emb)


class MetaTimeEncoder(nn.Module):
    """Encodes the current sample timestamp as periodic user-side context."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        ts = timestamps.float()
        feats = []
        for period in (3600.0, 86400.0, 604800.0):
            phase = torch.remainder(ts, period) / period * (2.0 * math.pi)
            feats.append(torch.sin(phase).unsqueeze(-1))
            feats.append(torch.cos(phase).unsqueeze(-1))
        valid = (timestamps > 0).unsqueeze(-1).to(dtype=torch.float32)
        return self.proj(torch.cat(feats, dim=-1)) * valid


class TimeConditionedFusion(nn.Module):
    """Uses non-sequence context to gate how much time signal each token uses."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(
        self,
        token_emb: torch.Tensor,
        time_emb: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        B, L, D = token_emb.shape
        ctx = context.unsqueeze(1).expand(B, L, D)
        gate_in = torch.cat([token_emb, time_emb, ctx], dim=-1)
        gate = 2.0 * torch.sigmoid(self.gate(gate_in))
        return token_emb + gate * time_emb


class UserPairDenseEncoder(nn.Module):
    """Encodes paired user int+dense features as weighted embedding summaries."""

    def __init__(
        self,
        pair_specs: List[Tuple[int, int, int, int, int]],
        emb_dim: int,
        d_model: int,
        emb_skip_threshold: int = 0,
    ) -> None:
        super().__init__()
        self.pair_specs = pair_specs
        self.emb_dim = emb_dim
        self.d_model = d_model

        embs = []
        for vs, _, _, _, _ in pair_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))

        self.embs = nn.ModuleList([e for e in embs if e is not None])
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        total_dim = max(1, len(pair_specs)) * emb_dim
        self.proj = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Linear(total_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        pair_embs = []
        B = user_int_feats.shape[0]
        for i, (_, int_offset, int_len, dense_offset, dense_len) in enumerate(self.pair_specs):
            real_idx = self._emb_index[i]
            if real_idx == -1:
                pair_embs.append(user_int_feats.new_zeros(B, self.emb_dim, dtype=torch.float))
                continue

            length = min(int_len, dense_len)
            if length <= 0:
                pair_embs.append(user_int_feats.new_zeros(B, self.emb_dim, dtype=torch.float))
                continue

            ids = user_int_feats[:, int_offset:int_offset + length].long()
            weights = user_dense_feats[:, dense_offset:dense_offset + length].float()
            weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
            valid = (ids != 0).float()

            emb = self.embs[real_idx](ids)
            signed_weight = weights * valid
            denom = signed_weight.abs().sum(dim=1, keepdim=True).clamp(min=1.0)
            pair_emb = (emb * signed_weight.unsqueeze(-1)).sum(dim=1) / denom
            pair_embs.append(pair_emb)

        if not pair_embs:
            return user_int_feats.new_zeros(B, self.d_model, dtype=torch.float)
        return self.proj(torch.cat(pair_embs, dim=-1))


class NSTokenGate(nn.Module):
    """Learns per-token feature importance for non-sequence tokens."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        gate = 2.0 * torch.sigmoid(self.gate(tokens))
        return tokens * gate


class ItemCrossFusion(nn.Module):
    """Enhances existing item tokens with user-conditioned residual features."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        item_tokens: torch.Tensor,
        user_context: torch.Tensor,
    ) -> torch.Tensor:
        user = user_context.unsqueeze(1).expand_as(item_tokens)
        cross = torch.cat([
            item_tokens,
            user,
            item_tokens * user,
            torch.abs(item_tokens - user),
        ], dim=-1)
        return item_tokens + self.proj(cross)


class RecentSeqContextEncoder(nn.Module):
    """Summarizes short recent sequence windows into one user context vector."""

    def __init__(
        self,
        d_model: int,
        num_sequences: int,
        windows: Tuple[int, ...] = (1, 8, 32),
    ) -> None:
        super().__init__()
        self.windows = windows
        input_dim = d_model * num_sequences * len(windows)
        self.proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    @staticmethod
    def _masked_recent_mean(
        seq_tokens: torch.Tensor,
        padding_mask: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        w = min(int(window), seq_tokens.shape[1])
        recent = seq_tokens[:, :w, :]
        valid = (~padding_mask[:, :w]).unsqueeze(-1).to(seq_tokens.dtype)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (recent * valid).sum(dim=1) / denom

    def forward(
        self,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
    ) -> torch.Tensor:
        pools = []
        for seq_tokens, padding_mask in zip(seq_tokens_list, seq_masks_list):
            for window in self.windows:
                pools.append(
                    self._masked_recent_mean(seq_tokens, padding_mask, window)
                )
        return self.proj(torch.cat(pools, dim=-1))


class DINActivationUnit(nn.Module):
    """DIN-style activation unit for target-aware sequence pooling."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, hidden_dim),
            nn.PReLU(),
            nn.Linear(hidden_dim, d_model),
            nn.PReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        seq_tokens: torch.Tensor,
        item_context: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        target = item_context.unsqueeze(1).expand_as(seq_tokens)
        match = torch.cat([
            seq_tokens,
            target,
            seq_tokens * target,
            torch.abs(seq_tokens - target),
        ], dim=-1)
        score = self.mlp(match).squeeze(-1)
        weight = torch.sigmoid(score).masked_fill(padding_mask, 0.0)
        return (seq_tokens * weight.unsqueeze(-1)).sum(dim=1)


class DINResidualHead(nn.Module):
    """Adds a zero-initialized DIN residual branch before classification."""

    def __init__(
        self,
        d_model: int,
        num_sequences: int,
        hidden_mult: int = 4,
    ) -> None:
        super().__init__()
        self.activation_units = nn.ModuleList([
            DINActivationUnit(d_model, hidden_mult)
            for _ in range(num_sequences)
        ])
        input_dim = d_model * (num_sequences + 1)
        self.proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model * hidden_mult),
            nn.SiLU(),
            nn.Linear(d_model * hidden_mult, d_model),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        output: torch.Tensor,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
        item_context: torch.Tensor,
    ) -> torch.Tensor:
        interests = []
        for unit, seq_tokens, padding_mask in zip(
            self.activation_units,
            seq_tokens_list,
            seq_masks_list,
        ):
            interests.append(unit(seq_tokens, item_context, padding_mask))
        din_input = torch.cat(interests + [item_context], dim=-1)
        return output + self.proj(din_input)


class DINQueryResidual(nn.Module):
    """Adds target-aware DIN interests to query tokens before sequence blocks."""

    def __init__(
        self,
        d_model: int,
        num_sequences: int,
        hidden_mult: int = 4,
    ) -> None:
        super().__init__()
        self.activation_units = nn.ModuleList([
            DINActivationUnit(d_model, hidden_mult)
            for _ in range(num_sequences)
        ])
        self.residual_mlps = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model * 5),
                nn.Linear(d_model * 5, d_model * hidden_mult),
                nn.SiLU(),
                nn.Linear(d_model * hidden_mult, d_model),
            )
            for _ in range(num_sequences)
        ])
        for mlp in self.residual_mlps:
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)

    def forward(
        self,
        q_tokens_list: List[torch.Tensor],
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
        item_context: torch.Tensor,
    ) -> List[torch.Tensor]:
        out = []
        for q_tokens, seq_tokens, padding_mask, unit, mlp in zip(
            q_tokens_list,
            seq_tokens_list,
            seq_masks_list,
            self.activation_units,
            self.residual_mlps,
        ):
            interest = unit(seq_tokens, item_context, padding_mask)
            din = interest.unsqueeze(1).expand_as(q_tokens)
            item = item_context.unsqueeze(1).expand_as(q_tokens)
            residual_in = torch.cat([
                q_tokens,
                din,
                item,
                q_tokens * din,
                torch.abs(q_tokens - din),
            ], dim=-1)
            out.append(q_tokens + mlp(residual_in))
        return out


class MergedSequenceBranch(nn.Module):
    """Builds a small global-recency branch from already embedded sequences."""

    def __init__(
        self,
        d_model: int,
        num_sequences: int,
        num_heads: int,
        top_k: int = 128,
        hidden_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.domain_emb = nn.Embedding(num_sequences, d_model)
        self.position_emb = nn.Embedding(top_k, d_model)
        self.encoder = TransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            hidden_mult=hidden_mult,
            dropout=dropout,
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * hidden_mult),
            nn.SiLU(),
            nn.Linear(d_model * hidden_mult, d_model),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        output: torch.Tensor,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
        seq_timestamps_list: List[torch.Tensor],
    ) -> torch.Tensor:
        merged_tokens = torch.cat(seq_tokens_list, dim=1)
        merged_masks = torch.cat(seq_masks_list, dim=1)
        merged_timestamps = torch.cat(seq_timestamps_list, dim=1)

        domain_ids = []
        for domain_idx, seq_tokens in enumerate(seq_tokens_list):
            domain_ids.append(
                torch.full(
                    (seq_tokens.shape[1],),
                    domain_idx,
                    dtype=torch.long,
                    device=seq_tokens.device,
                )
            )
        merged_domain_ids = torch.cat(domain_ids, dim=0)

        valid = (~merged_masks) & (merged_timestamps > 0)
        scores = merged_timestamps.masked_fill(~valid, torch.iinfo(merged_timestamps.dtype).min)
        actual_top_k = min(self.top_k, merged_tokens.shape[1])
        _, topk_idx = torch.topk(scores, k=actual_top_k, dim=1)

        token_idx = topk_idx.unsqueeze(-1).expand(-1, -1, merged_tokens.shape[-1])
        topk_tokens = torch.gather(merged_tokens, dim=1, index=token_idx)
        topk_valid = torch.gather(valid, dim=1, index=topk_idx)
        topk_domain_ids = merged_domain_ids[topk_idx]

        pos_ids = torch.arange(actual_top_k, device=merged_tokens.device)
        topk_tokens = (
            topk_tokens
            + self.domain_emb(topk_domain_ids)
            + self.position_emb(pos_ids).unsqueeze(0)
        )
        topk_tokens = topk_tokens * topk_valid.unsqueeze(-1).to(topk_tokens.dtype)
        topk_padding_mask = ~topk_valid

        encoded, _ = self.encoder(
            topk_tokens,
            key_padding_mask=topk_padding_mask,
        )
        valid_f = topk_valid.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        return output + self.proj(pooled)


class ItemCrossAttention(nn.Module):
    """Lets existing item tokens attend to user-side tokens without adding tokens."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_item = nn.LayerNorm(d_model)
        self.norm_user = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_gate = nn.Parameter(torch.tensor(-4.0))

    def forward(
        self,
        item_tokens: torch.Tensor,
        user_tokens: torch.Tensor,
    ) -> torch.Tensor:
        q = self.norm_item(item_tokens)
        kv = self.norm_user(user_tokens)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return item_tokens + torch.sigmoid(self.out_gate) * out


class DCNHead(nn.Module):
    """Final-stage CrossNet head over backbone and pooled context features."""

    def __init__(
        self,
        d_model: int,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = d_model * 4
        self.input_norm = nn.LayerNorm(self.input_dim)
        self.cross_layers = nn.ModuleList([
            nn.Linear(self.input_dim, self.input_dim)
            for _ in range(num_layers)
        ])
        self.proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        backbone: torch.Tensor,
        user_context: torch.Tensor,
        item_context: torch.Tensor,
        ns_context: torch.Tensor,
    ) -> torch.Tensor:
        x0 = torch.cat([
            backbone,
            user_context,
            item_context,
            ns_context,
        ], dim=-1)
        x0 = self.input_norm(x0)
        x = x0
        for layer in self.cross_layers:
            x = x + x0 * layer(x)
        return backbone + self.proj(x)


class TimeAttentionBias(nn.Module):
    """Learns a per-head attention logit bias from key-side time buckets."""

    def __init__(self, num_time_buckets: int, num_heads: int) -> None:
        super().__init__()
        self.bucket_bias = nn.Embedding(num_time_buckets, num_heads, padding_idx=0)
        nn.init.zeros_(self.bucket_bias.weight)

    def forward(self, key_bucket_ids: torch.Tensor, query_len: int) -> torch.Tensor:
        bias = self.bucket_bias(key_bucket_ids)  # (B, Lk, H)
        bias = bias.permute(0, 2, 1).unsqueeze(2)  # (B, H, 1, Lk)
        return bias.expand(-1, -1, query_len, -1)


class RotaryEmbedding(nn.Module):
    """Precomputes and caches RoPE cos/sin values.

    Attributes:
        dim: Rotary embedding dimension.
        max_seq_len: Maximum sequence length for cache.
        base: Base frequency for rotary encoding.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inv_freq: (dim // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

        # Precompute cache
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0), persistent=False)  # (1, seq_len, dim)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0), persistent=False)  # (1, seq_len, dim)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes cos/sin values for the given sequence length.

        Returns pre-computed slices from the cache. The cache is built once
        in __init__ with max_seq_len; no runtime expansion is performed so
        that the forward pass remains compatible with torch.compile().
        """
        cos = self.cos_cached[:, :seq_len, :].to(device)
        sin = self.sin_cached[:, :seq_len, :].to(device)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swaps and negates the first and second halves of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies Rotary Position Embedding to a single tensor.

    Args:
        x: (B, num_heads, L, head_dim)
        cos: (1, L_max, head_dim) or (B, L, head_dim) for batch-specific positions.
        sin: Same shape as cos.

    Returns:
        Rotated tensor of shape (B, num_heads, L, head_dim).
    """
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)  # (*, 1, L, head_dim)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Basic Components
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLU(nn.Module):
    """SwiGLU activation: x1 * SiLU(x2)."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x


class RoPEMultiheadAttention(nn.Module):
    """Multi-head attention with Rotary Position Embedding support.

    Manually projects Q/K/V and reshapes for multi-head, then injects RoPE
    after projection and before dot-product. Uses F.scaled_dot_product_attention
    for efficient computation.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_on_q: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.dropout = dropout

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.W_g = nn.Linear(d_model, d_model)

        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        q_rope_cos: Optional[torch.Tensor] = None,
        q_rope_sin: Optional[torch.Tensor] = None,
        time_attn_bias: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> tuple:
        """Computes multi-head attention with optional RoPE.

        Args:
            query: (B, Lq, D)
            key: (B, Lk, D)
            value: (B, Lk, D)
            key_padding_mask: (B, Lk), True indicates padding positions.
            attn_mask: (Lq, Lk) or (B*num_heads, Lq, Lk), additive mask.
            rope_cos: (1, L, head_dim), RoPE for KV side (also used for Q
                unless q_rope_* is provided).
            rope_sin: Same shape as rope_cos.
            q_rope_cos: (B, Lq, head_dim) or (1, Lq, head_dim), Q-specific
                RoPE for cross-attention with gathered positions.
            q_rope_sin: Same shape as q_rope_cos.
            need_weights: Compatibility parameter, not used.

        Returns:
            Tuple of (output, None).
        """
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        # 1. Linear projection
        Q = self.W_q(query)  # (B, Lq, D)
        K = self.W_k(key)    # (B, Lk, D)
        V = self.W_v(value)  # (B, Lk, D)

        # 2. Reshape to (B, num_heads, L, head_dim)
        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Apply RoPE independently to Q and K
        if rope_cos is not None and rope_sin is not None:
            # K always uses rope_cos/rope_sin (KV-side positional encoding)
            K = apply_rope_to_tensor(K, rope_cos, rope_sin)

            if self.rope_on_q:
                # Q side: prefer dedicated q_rope_cos/sin (top_k positions in LongerEncoder cross-attn)
                q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
                q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
                Q = apply_rope_to_tensor(Q, q_cos, q_sin)

        # 4. Build additive SDPA mask, optionally including time logit bias.
        sdpa_attn_mask = None
        if time_attn_bias is not None:
            sdpa_attn_mask = time_attn_bias.to(device=query.device, dtype=Q.dtype)

        if key_padding_mask is not None:
            pad_bias = torch.zeros(
                B, 1, 1, Lk, device=query.device, dtype=Q.dtype
            )
            pad_bias = pad_bias.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf'),
            )
            pad_bias = pad_bias.expand(B, self.num_heads, Lq, Lk)
            sdpa_attn_mask = pad_bias if sdpa_attn_mask is None else sdpa_attn_mask + pad_bias

        if attn_mask is not None:
            attn_bias = attn_mask.to(device=query.device)
            if attn_bias.dtype == torch.bool:
                attn_bias = torch.zeros(
                    Lq, Lk, device=query.device, dtype=Q.dtype
                ).masked_fill(attn_bias, float('-inf'))
            else:
                attn_bias = attn_bias.to(dtype=Q.dtype)
            attn_bias = attn_bias.unsqueeze(0).unsqueeze(0).expand(
                B, self.num_heads, Lq, Lk
            )
            sdpa_attn_mask = attn_bias if sdpa_attn_mask is None else sdpa_attn_mask + attn_bias

        # 5. Scaled Dot-Product Attention
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=sdpa_attn_mask,
            dropout_p=dropout_p,
        )  # (B, num_heads, Lq, head_dim)

        # Replace NaN from all-padding softmax with 0 (zero vectors preserve original input via residual)
        out = torch.nan_to_num(out, nan=0.0)

        # 6. Reshape back and output projection
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        G = self.W_g(query)
        out = out * torch.sigmoid(G)
        out = self.W_o(out)

        return out, None


class CrossAttention(nn.Module):
    """Cross-attention module.

    Query comes from global tokens (Q tokens), Key/Value comes from sequence
    tokens. Only applies RoPE to KV side (rope_on_q=False).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        ln_mode: str = 'pre'
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
        )

        if ln_mode in ['pre', 'post']:
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        time_attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes cross-attention between query tokens and sequence tokens.

        Args:
            query: (B, Nq, D), query tokens.
            key_value: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), KV-side RoPE cosine values.
            rope_sin: (1, L, head_dim), KV-side RoPE sine values.

        Returns:
            Output tensor of shape (B, Nq, D).
        """
        residual = query

        if self.ln_mode == 'pre':
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)

        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            time_attn_bias=time_attn_bias,
        )

        out = residual + out

        if self.ln_mode == 'post':
            out = self.norm_q(out)

        return out


class RankMixerBlock(nn.Module):
    """HyFormer Query Boosting block.

    Performs three steps:
    1. Token Mixing: Parameter-free tensor reshaping.
    2. Per-token FFN: Shared-parameter feedforward network.
    3. Residual connection: Q_boost = Q + Q_e.

    Constraint: d_model must be divisible by n_total in 'full' mode.
    """

    def __init__(
        self,
        d_model: int,
        n_total: int,  # T = Nq + Nns
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mode: str = 'full'  # 'full' | 'ffn_only' | 'none'
    ) -> None:
        super().__init__()
        self.T = n_total
        self.D = d_model
        self.mode = mode

        if mode == 'none':
            # Pure identity mapping, no submodules created
            return

        if mode == 'full':
            if d_model % n_total != 0:
                raise ValueError(
                    f"d_model={d_model} must be divisible by T={n_total} for token mixing."
                )
            self.d_sub = d_model // n_total

        # Per-token FFN (shared parameters) — used by both 'full' and 'ffn_only'
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * hidden_mult)
        self.fc2 = nn.Linear(d_model * hidden_mult, d_model)
        self.dropout = nn.Dropout(dropout)
        # Post-LN after residual to stabilize stacked block outputs
        self.post_norm = nn.LayerNorm(d_model)

    def token_mixing(self, Q: torch.Tensor) -> torch.Tensor:
        """Performs parameter-free token mixing via reshape and transpose.

        Steps:
        1. Splits channels into T subspaces: (B, T, D) -> (B, T, T, d_sub).
        2. Swaps token and subspace axes: (B, token, h, d_sub) -> (B, h, token, d_sub).
        3. Flattens back: (B, T, D).

        Args:
            Q: (B, T, D)

        Returns:
            Mixed tensor of shape (B, T, D).
        """
        B, T, D = Q.shape

        # (B, T, D) -> (B, T, T, d_sub)
        Q_split = Q.view(B, T, self.T, self.d_sub)

        # (B, token, h, d_sub) -> (B, h, token, d_sub)
        Q_rewired = Q_split.transpose(1, 2).contiguous()

        # (B, T, T, d_sub) -> (B, T, D)
        Q_hat = Q_rewired.view(B, T, D)
        return Q_hat

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """Applies query boosting: token mixing, FFN, and residual connection.

        Args:
            Q: (B, T, D) where T = Nq + Nns.

        Returns:
            Boosted tensor of shape (B, T, D).
        """
        if self.mode == 'none':
            return Q

        # Token Mixing (parameter-free rewire) or identity
        if self.mode == 'full':
            Q_hat = self.token_mixing(Q)
        else:  # 'ffn_only'
            Q_hat = Q

        # Per-token FFN
        x = self.norm(Q_hat)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        Q_e = self.fc2(x)

        # Residual from original Q
        Q_boost = Q + Q_e
        Q_boost = self.post_norm(Q_boost)
        return Q_boost


class MultiSeqQueryGenerator(nn.Module):
    """Multi-sequence query generation module.

    Generates Q tokens independently for each sequence:
    For each sequence i:
        GlobalInfo_i = Concat(F1..FM, MeanPool(Seq_i))
        Q_i = [FFN_{i,1}(GlobalInfo_i), ..., FFN_{i,N}(GlobalInfo_i)]
    """

    def __init__(
        self,
        d_model: int,
        num_ns: int,
        num_queries: int,
        num_sequences: int,
        hidden_mult: int = 4,
        target_aware_pooling: bool = False,
        use_time_window_summary: bool = False,
        use_recent_query_pool: bool = False,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.num_sequences = num_sequences
        self.d_model = d_model
        self.target_aware_pooling = target_aware_pooling
        self.use_time_window_summary = use_time_window_summary
        self.use_recent_query_pool = use_recent_query_pool
        # 1h / 1d / 7d plus all-history. These windows summarize recency
        # without changing the number of sequence tokens.
        self.time_window_seconds = (3600.0, 86400.0, 604800.0)

        global_info_dim = (num_ns + 1) * d_model

        # LayerNorm on global_info to prevent gradient explosion from large-dim concat
        self.global_info_norm = nn.LayerNorm(global_info_dim)

        # Each sequence has N independent FFNs
        self.query_ffns_per_seq = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(global_info_dim, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                for _ in range(num_queries)
            ])
            for _ in range(num_sequences)
        ])

        if target_aware_pooling:
            self.target_pool_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d_model * 4),
                    nn.Linear(d_model * 4, d_model),
                    nn.SiLU(),
                    nn.Linear(d_model, 1),
                )
                for _ in range(num_sequences)
            ])
        else:
            self.target_pool_mlps = None

        if use_time_window_summary:
            window_dim = (len(self.time_window_seconds) + 1) * d_model
            self.time_window_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(window_dim),
                    nn.Linear(window_dim, d_model),
                    nn.SiLU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(num_sequences)
            ])
            for mlp in self.time_window_mlps:
                nn.init.zeros_(mlp[-1].weight)
                nn.init.zeros_(mlp[-1].bias)
        else:
            self.time_window_mlps = None

        if use_recent_query_pool:
            self.recent_pool_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d_model * 3),
                    nn.Linear(d_model * 3, d_model),
                    nn.SiLU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(num_sequences)
            ])
            for mlp in self.recent_pool_mlps:
                nn.init.zeros_(mlp[-1].weight)
                nn.init.zeros_(mlp[-1].bias)
        else:
            self.recent_pool_mlps = None

    @staticmethod
    def _masked_mean(
        seq_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = valid_mask.unsqueeze(-1).to(seq_tokens.dtype)
        seq_sum = (seq_tokens * mask).sum(dim=1)
        seq_count = mask.sum(dim=1).clamp(min=1)
        return seq_sum / seq_count

    def _time_window_residual(
        self,
        seq_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        time_deltas: Optional[torch.Tensor],
        seq_idx: int,
    ) -> Optional[torch.Tensor]:
        if (
            self.time_window_mlps is None
            or time_deltas is None
        ):
            return None

        delta = time_deltas.float()
        pools = []
        for seconds in self.time_window_seconds:
            window_mask = valid_mask & (delta <= seconds)
            pools.append(self._masked_mean(seq_tokens, window_mask))
        pools.append(self._masked_mean(seq_tokens, valid_mask))
        summary = torch.cat(pools, dim=-1)
        return self.time_window_mlps[seq_idx](summary)

    def _recent_pool_residual(
        self,
        seq_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        base_pool: torch.Tensor,
        seq_idx: int,
    ) -> Optional[torch.Tensor]:
        if self.recent_pool_mlps is None:
            return None

        recent_len = min(32, seq_tokens.shape[1])
        recent_tokens = seq_tokens[:, :recent_len, :]
        recent_mask = valid_mask[:, :recent_len]
        recent_pool = self._masked_mean(recent_tokens, recent_mask)

        has_latest = valid_mask[:, :1].to(seq_tokens.dtype)
        latest = seq_tokens[:, 0, :] * has_latest
        summary = torch.cat([base_pool, recent_pool, latest], dim=-1)
        return self.recent_pool_mlps[seq_idx](summary)

    def _pool_sequence(
        self,
        seq_tokens: torch.Tensor,
        padding_mask: torch.Tensor,
        target_context: Optional[torch.Tensor],
        seq_idx: int,
        time_deltas: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        valid_mask = ~padding_mask

        if (
            self.target_pool_mlps is None
            or target_context is None
        ):
            base_pool = self._masked_mean(seq_tokens, valid_mask)
        else:
            target = target_context.unsqueeze(1).expand_as(seq_tokens)
            match = torch.cat([
                seq_tokens,
                target,
                seq_tokens * target,
                torch.abs(seq_tokens - target),
            ], dim=-1)
            score = self.target_pool_mlps[seq_idx](match).squeeze(-1)
            score = score.masked_fill(padding_mask, float('-inf'))
            weight = torch.softmax(score, dim=1)
            weight = torch.nan_to_num(weight, nan=0.0)
            base_pool = (seq_tokens * weight.unsqueeze(-1)).sum(dim=1)

        residual = self._time_window_residual(
            seq_tokens,
            valid_mask,
            time_deltas,
            seq_idx,
        )
        if residual is not None:
            base_pool = base_pool + residual
        residual = self._recent_pool_residual(
            seq_tokens,
            valid_mask,
            base_pool,
            seq_idx,
        )
        if residual is not None:
            base_pool = base_pool + residual
        return base_pool

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        target_context: Optional[torch.Tensor] = None,
        seq_time_deltas_list: Optional[list] = None,
    ) -> list:
        """Generates query tokens for each sequence.

        Args:
            ns_tokens: (B, M, D), shared NS tokens.
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S. True
                indicates padding.

        Returns:
            List of (B, Nq, D) query token tensors, length S.
        """
        B = ns_tokens.shape[0]
        ns_flat = ns_tokens.view(B, -1)  # (B, M*D)

        q_tokens_list = []
        for i in range(self.num_sequences):
            seq_pooled = self._pool_sequence(
                seq_tokens_list[i],
                seq_padding_masks[i],
                target_context,
                i,
                None if seq_time_deltas_list is None else seq_time_deltas_list[i],
            )

            # GlobalInfo_i = Concat(NS_flat, seq_pooled_i)
            global_info = torch.cat([ns_flat, seq_pooled], dim=-1)  # (B, (M+1)*D)
            global_info = self.global_info_norm(global_info)

            # Generate N query tokens
            queries = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]
            q_tokens = torch.stack(queries, dim=1)  # (B, Nq, D)
            q_tokens_list.append(q_tokens)

        return q_tokens_list


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Encoders
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLUEncoder(nn.Module):
    """Efficient attention-free sequence encoder.

    Structure: x + Dropout(SwiGLU(LN(x))).
    """

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.swiglu = SwiGLU(d_model, hidden_mult)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """Applies the SwiGLU encoder with residual connection.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding. Not used by
                this encoder variant.
            **kwargs: Absorbs rope_cos/rope_sin and other unused parameters.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        residual = x
        x = self.norm(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        x = residual + x
        return x, key_padding_mask


class TransformerEncoder(nn.Module):
    """High-capacity sequence encoder with self-attention and RoPE.

    Structure: Standard Transformer Encoder Layer (Pre-LN).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        time_attn_bias: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Applies one Transformer encoder layer.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), RoPE cosine values.
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            Tuple of (output tensor of shape (B, L, D), key_padding_mask).
        """
        # Self-Attention (Pre-LN) with RoPE
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            time_attn_bias=time_attn_bias,
        )
        x = residual + x

        # FFN (Pre-LN)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x, key_padding_mask

class LongerEncoder(nn.Module):
    """Top-K compressed sequence encoder.

    Adapts behavior based on input length:
    - L > top_k (first MultiSeqHyFormerBlock): Cross Attention.
      Q = latest top_k tokens, K/V = all seq tokens -> output (B, top_k, D).
    - L <= top_k (subsequent MultiSeqHyFormerBlocks): Self Attention.
      Q = K = V = top_k tokens -> output (B, top_k, D).

    Causal mask is only applied among top_k tokens (self-attention layers);
    the first cross-attention layer does not use a causal mask since Q and K
    have different lengths.

    Returns (output, new_key_padding_mask) so downstream can update the mask.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        top_k: int = 50,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        causal: bool = False
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.causal = causal

        # Pre-LN for attention
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        # Shared RoPEMHA for both cross and self attention
        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        # FFN (Pre-LN + residual)
        self.ffn_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def _gather_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Selects the latest top_k valid tokens from each sample.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding.

        Returns:
            top_k_tokens: (B, top_k, D)
            new_padding_mask: (B, top_k), True indicates padding.
            position_indices: (B, top_k), original position index for each
                selected token, used for Q-side RoPE.
        """
        B, L, D = x.shape
        device = x.device

        # Valid lengths per sample
        valid_len = (~key_padding_mask).sum(dim=1)  # (B,)

        # Start position for each sample: max(valid_len - top_k, 0)
        actual_k = torch.clamp(valid_len, max=self.top_k)  # (B,)
        start_pos = valid_len - actual_k  # (B,)

        # Build gather indices: (B, top_k)
        offsets = torch.arange(self.top_k, device=device).unsqueeze(0).expand(B, -1)  # (B, top_k)
        indices = start_pos.unsqueeze(1) + offsets  # (B, top_k)

        # For samples with valid_len < top_k, early indices may exceed valid range;
        # clamp to [0, L-1] and handle via mask below
        indices = torch.clamp(indices, min=0, max=L - 1)

        # Gather: (B, top_k, D)
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, top_k, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)

        # New padding mask: first (top_k - actual_k) positions are padding
        new_valid_len = actual_k  # (B,)
        pad_count = self.top_k - new_valid_len  # (B,)
        pos_indices = torch.arange(self.top_k, device=device).unsqueeze(0)  # (1, top_k)
        new_padding_mask = pos_indices < pad_count.unsqueeze(1)  # (B, top_k)

        # Zero out tokens at padding positions
        top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()

        # position_indices for Q-side RoPE
        position_indices = indices  # (B, top_k)

        return top_k_tokens, new_padding_mask, position_indices

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        time_bucket_ids: Optional[torch.Tensor] = None,
        time_attn_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies the LongerEncoder with adaptive cross/self attention.

        Args:
            x: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding.
            rope_cos: (1, L, head_dim), RoPE cosine values (length must cover
                original sequence length L).
            rope_sin: (1, L, head_dim), RoPE sine values.

        Returns:
            output: (B, top_k, D), compressed sequence.
            new_key_padding_mask: (B, top_k), updated padding mask.
        """
        B, L, D = x.shape

        if L > self.top_k:
            # === Cross Attention mode (first MultiSeqHyFormerBlock) ===
            # 1. Extract latest top_k tokens as query
            q, new_mask, q_pos_indices = self._gather_top_k(x, key_padding_mask)
            new_time_bucket_ids = None
            if time_bucket_ids is not None:
                new_time_bucket_ids = torch.gather(time_bucket_ids, 1, q_pos_indices)
                new_time_bucket_ids = new_time_bucket_ids.masked_fill(new_mask, 0)

            # 2. Pre-LN
            q_normed = self.norm_q(q)
            kv_normed = self.norm_kv(x)

            # 3. Build Q-side RoPE cos/sin by gathering from global cos/sin at top_k positions
            q_rope_cos = None
            q_rope_sin = None
            if rope_cos is not None and rope_sin is not None:
                # rope_cos: (1, L_max, head_dim), q_pos_indices: (B, top_k)
                head_dim = rope_cos.shape[2]
                # Expand to batch dimension
                cos_expanded = rope_cos.expand(B, -1, -1)  # (B, L_max, head_dim)
                sin_expanded = rope_sin.expand(B, -1, -1)
                idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)  # (B, top_k, head_dim)
                q_rope_cos = torch.gather(cos_expanded, 1, idx)  # (B, top_k, head_dim)
                q_rope_sin = torch.gather(sin_expanded, 1, idx)

            # 4. Cross Attention (no causal mask since Q and K have different lengths)
            attn_out, _ = self.attn(
                query=q_normed,
                key=kv_normed,
                value=kv_normed,
                key_padding_mask=key_padding_mask,  # Original (B, L) mask
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
                time_attn_bias=time_attn_bias,
            )
            out = q + attn_out  # Residual based on q
        else:
            # === Self Attention mode (subsequent MultiSeqHyFormerBlocks) ===
            new_mask = key_padding_mask
            new_time_bucket_ids = time_bucket_ids

            # Pre-LN (Q and KV share norm_q)
            x_normed = self.norm_q(x)

            # Causal mask
            attn_mask = None
            if self.causal:
                attn_mask = nn.Transformer.generate_square_subsequent_mask(
                    L, device=x.device
                )

            attn_out, _ = self.attn(
                query=x_normed,
                key=x_normed,
                value=x_normed,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                time_attn_bias=time_attn_bias,
            )
            out = x + attn_out

        # FFN (Pre-LN + residual)
        residual = out
        out = self.ffn_norm(out)
        out = self.ffn(out)
        out = residual + out

        if new_time_bucket_ids is not None:
            return out, new_mask, new_time_bucket_ids
        return out, new_mask


def create_sequence_encoder(
    encoder_type: str,
    d_model: int,
    num_heads: int = 4,
    hidden_mult: int = 4,
    dropout: float = 0.0,
    top_k: int = 50,
    causal: bool = False
) -> nn.Module:
    """Creates a sequence encoder of the specified type.

    Args:
        encoder_type: One of 'swiglu', 'transformer', or 'longer'.
        d_model: Model dimension.
        num_heads: Number of attention heads (used by transformer/longer).
        hidden_mult: FFN expansion multiplier.
        dropout: Dropout rate.
        top_k: Compression length for LongerEncoder (only used by longer).
        causal: Whether to use causal mask in LongerEncoder (only used by
            longer).

    Returns:
        A sequence encoder module.
    """
    if encoder_type == 'swiglu':
        return SwiGLUEncoder(d_model, hidden_mult, dropout)
    elif encoder_type == 'transformer':
        return TransformerEncoder(d_model, num_heads, hidden_mult, dropout)
    elif encoder_type == 'longer':
        return LongerEncoder(d_model, num_heads, top_k, hidden_mult, dropout, causal)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Blocks
# ═══════════════════════════════════════════════════════════════════════════════


class MultiSeqHyFormerBlock(nn.Module):
    """Multi-sequence HyFormer block.

    Each of the S sequences independently performs Sequence Evolution and
    Query Decoding, then all Q tokens and shared NS tokens are merged for
    joint Query Boosting.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_queries: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        rank_mixer_mode: str = 'full'
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_queries = num_queries
        self.num_ns = num_ns

        # Independent sequence encoder per sequence
        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal
            )
            for _ in range(num_sequences)
        ])

        # Independent cross-attention per sequence
        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre'
            )
            for _ in range(num_sequences)
        ])

        # RankMixer: input token count = Nq * S + Nns
        n_total = num_queries * num_sequences + num_ns
        self.mixer = RankMixerBlock(
            d_model=d_model,
            n_total=n_total,
            hidden_mult=hidden_mult,
            dropout=dropout,
            mode=rank_mixer_mode
        )

    def forward(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        seq_time_buckets_list: Optional[List[torch.Tensor]] = None,
        time_attn_bias_module: Optional[TimeAttentionBias] = None,
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list, Optional[List[torch.Tensor]]]:
        """Processes one multi-sequence HyFormer block step.

        Args:
            q_tokens_list: List of (B, Nq, D) tensors, length S.
            ns_tokens: (B, Nns, D)
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S.
            rope_cos_list: List of (1, L_i, head_dim) tensors, length S.
            rope_sin_list: List of (1, L_i, head_dim) tensors, length S.

        Returns:
            A tuple (next_q_list, next_ns, next_seq_list, next_masks), where
            next_q_list is a list of (B, Nq, D) updated query tensors,
            next_ns is (B, Nns, D) updated non-sequence tokens,
            next_seq_list is a list of (B, L_i', D) encoded sequence tensors,
            and next_masks is a list of (B, L_i') updated padding masks.
        """
        S = self.num_sequences
        Nq = self.num_queries

        # 1. Independent Sequence Evolution per sequence
        next_seqs = []
        next_masks = []
        next_time_buckets = [] if seq_time_buckets_list is not None else None
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            tb = seq_time_buckets_list[i] if seq_time_buckets_list is not None else None
            seq_time_bias = None
            if time_attn_bias_module is not None and tb is not None:
                seq_time_bias = time_attn_bias_module(tb, seq_tokens_list[i].shape[1])
            result = self.seq_encoders[i](
                seq_tokens_list[i], seq_padding_masks[i],
                rope_cos=rc, rope_sin=rs,
                time_bucket_ids=tb,
                time_attn_bias=seq_time_bias,
            )
            next_seq_i, mask_i = result[0], result[1]
            next_seqs.append(next_seq_i)
            next_masks.append(mask_i)
            if next_time_buckets is not None:
                next_time_buckets.append(result[2] if len(result) > 2 else tb)

        # 2. Independent Query Decoding per sequence
        decoded_qs = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            tb = next_time_buckets[i] if next_time_buckets is not None else None
            cross_time_bias = None
            if time_attn_bias_module is not None and tb is not None:
                cross_time_bias = time_attn_bias_module(tb, q_tokens_list[i].shape[1])
            decoded_q_i = self.cross_attns[i](
                q_tokens_list[i], next_seqs[i], next_masks[i],
                rope_cos=rc, rope_sin=rs,
                time_attn_bias=cross_time_bias,
            )
            decoded_qs.append(decoded_q_i)

        # 3. Token Fusion: concatenate all decoded_q + ns_tokens
        combined = torch.cat(decoded_qs + [ns_tokens], dim=1)  # (B, Nq*S + Nns, D)

        # 4. Query Boosting
        boosted = self.mixer(combined)  # (B, Nq*S + Nns, D)

        # 5. Split back into per-sequence Q and NS
        next_q_list = []
        offset = 0
        for i in range(S):
            next_q_list.append(boosted[:, offset:offset + Nq, :])
            offset += Nq
        next_ns = boosted[:, offset:, :]

        return next_q_list, next_ns, next_seqs, next_masks, next_time_buckets


# ═══════════════════════════════════════════════════════════════════════════════
# PCVRHyFormer Main Model
# ═══════════════════════════════════════════════════════════════════════════════


class GroupNSTokenizer(nn.Module):
    """NS tokenizer used by ns_tokenizer_type='group'.

    Groups discrete features by fid, applies shared embedding with mean
    pooling per multi-valued feature, then projects each group to a single
    NS token (one token per group).
    """

    def __init__(self, feature_specs: List[Tuple[int, int, int]],
                 groups: List[List[int]], emb_dim: int, d_model: int,
                 emb_skip_threshold: int = 0) -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.emb_skip_threshold = emb_skip_threshold

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Per-group projection: num_fids_in_group * emb_dim -> d_model (with LayerNorm)
        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(len(group) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for group in groups
        ])

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds and projects grouped discrete features into NS tokens.

        Args:
            int_feats: (B, total_int_dim), concatenated integer features.

        Returns:
            Tokens of shape (B, num_groups, D).
        """
        tokens = []
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = []
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    # Filtered high-cardinality feature: output zero vector
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if length == 1:
                        # Single-value feature: direct lookup
                        fid_emb = emb_layer(int_feats[:, offset].long())  # (B, emb_dim)
                    else:
                        # Multi-value feature: lookup then mean pooling (ignoring padding=0)
                        vals = int_feats[:, offset:offset + length].long()  # (B, length)
                        emb_all = emb_layer(vals)  # (B, length, emb_dim)
                        mask = (vals != 0).float().unsqueeze(-1)  # (B, length, 1)
                        count = mask.sum(dim=1).clamp(min=1)  # (B, 1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count  # (B, emb_dim)
                fid_embs.append(fid_emb)
            cat_emb = torch.cat(fid_embs, dim=-1)  # (B, num_fids*emb_dim)
            tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))  # (B, 1, D)
        return torch.cat(tokens, dim=1)  # (B, num_groups, D)


class RankMixerNSTokenizer(nn.Module):
    """NS Tokenizer following the RankMixer paper's approach.

    All group embedding vectors are concatenated into a single long vector,
    then equally split into num_ns_tokens segments, each projected to d_model.
    This allows num_ns_tokens to be chosen freely (independent of group count).
    """

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        num_ns_tokens: int,
        emb_skip_threshold: int = 0,
    ) -> None:
        """Initializes RankMixerNSTokenizer.

        Args:
            feature_specs: [(vocab_size, offset, length), ...] per feature.
            groups: List of feature index groups (defines semantic ordering).
            emb_dim: Embedding dimension per feature.
            d_model: Output token dimension.
            num_ns_tokens: Number of NS tokens to produce (T segments).
            emb_skip_threshold: Skip embedding for features with vocab > threshold.
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.num_ns_tokens = num_ns_tokens
        self.emb_skip_threshold = emb_skip_threshold

        # One embedding table per fid (None if skipped by emb_skip_threshold
        # or if vocab_size <= 0 / no vocab info).
        embs = []
        for vs, offset, length in feature_specs:
            skip = int(vs) <= 0 or (emb_skip_threshold > 0 and int(vs) > emb_skip_threshold)
            if skip:
                embs.append(None)
            else:
                embs.append(nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Compute total embedding dim: sum of all fids across all groups
        total_num_fids = sum(len(g) for g in groups)
        total_emb_dim = total_num_fids * emb_dim

        # Pad total_emb_dim to be divisible by num_ns_tokens
        self.chunk_dim = math.ceil(total_emb_dim / num_ns_tokens)
        self.padded_total_dim = self.chunk_dim * num_ns_tokens
        self._pad_size = self.padded_total_dim - total_emb_dim

        # Per-chunk projection: chunk_dim -> d_model with LayerNorm
        self.token_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.chunk_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in range(num_ns_tokens)
        ])

        logging.info(
            f"RankMixerNSTokenizer: {total_num_fids} fids, "
            f"total_emb_dim={total_emb_dim}, chunk_dim={self.chunk_dim}, "
            f"num_ns_tokens={num_ns_tokens}, pad={self._pad_size}"
        )

    def forward(self, int_feats: torch.Tensor) -> torch.Tensor:
        """Embeds all features, concatenates, splits, and projects.

        Args:
            int_feats: (B, total_int_dim) concatenated integer features.

        Returns:
            (B, num_ns_tokens, d_model) tensor.
        """
        # 1. Embed all fids in group order → flat cat
        all_embs = []
        for group in self.groups:
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    fid_emb = int_feats.new_zeros(int_feats.shape[0], self.emb_dim)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if length == 1:
                        fid_emb = emb_layer(int_feats[:, offset].long())
                    else:
                        vals = int_feats[:, offset:offset + length].long()
                        emb_all = emb_layer(vals)
                        mask = (vals != 0).float().unsqueeze(-1)
                        count = mask.sum(dim=1).clamp(min=1)
                        fid_emb = (emb_all * mask).sum(dim=1) / count
                all_embs.append(fid_emb)

        cat_emb = torch.cat(all_embs, dim=-1)  # (B, total_emb_dim)

        # 2. Pad if needed
        if self._pad_size > 0:
            cat_emb = F.pad(cat_emb, (0, self._pad_size))  # (B, padded_total_dim)

        # 3. Split into num_ns_tokens chunks and project each
        chunks = cat_emb.split(self.chunk_dim, dim=-1)  # list of (B, chunk_dim)
        tokens = []
        for chunk, proj in zip(chunks, self.token_projs):
            tokens.append(F.silu(proj(chunk)).unsqueeze(1))  # (B, 1, d_model)

        return torch.cat(tokens, dim=1)  # (B, num_ns_tokens, d_model)


class PCVRHyFormer(nn.Module):
    """PCVRHyFormer model for post-click conversion rate prediction.

    Combines MultiSeqHyFormerBlock and MultiSeqQueryGenerator to process
    multiple input sequences with non-sequence features.
    """

    def __init__(
        self,
        # Data schema
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: "dict[str, List[int]]",  # {domain: [vocab_size_per_fid, ...]}
        # NS grouping config (grouped by fid index)
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        user_pair_feature_specs: Optional[List[Tuple[int, int, int, int, int]]] = None,
        # Model hyperparameters
        d_model: int = 64,
        emb_dim: int = 64,
        num_queries: int = 1,
        num_hyformer_blocks: int = 2,
        num_heads: int = 4,
        seq_encoder_type: str = 'transformer',
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        seq_top_k: int = 50,
        seq_causal: bool = False,
        action_num: int = 1,
        num_time_buckets: int = 65,
        rank_mixer_mode: str = 'full',
        use_rope: bool = False,
        rope_base: float = 10000.0,
        use_time_attn_bias: bool = False,
        time_feature_mode: str = 'joint',
        use_domain_time_adapter: bool = False,
        ns_token_dropout: float = 0.0,
        seq_token_dropout: float = 0.0,
        target_aware_pooling: bool = False,
        use_time_window_summary: bool = False,
        use_recent_query_pool: bool = False,
        use_recent_item_cross: bool = False,
        use_user_pair_dense: bool = False,
        use_meta_time_user: bool = False,
        item_cross_type: str = 'mlp',
        item_id_dropout: float = 0.0,
        item_id_dropout_threshold: int = 10000,
        use_dcn_head: bool = False,
        dcn_layers: int = 2,
        use_din_residual: bool = False,
        use_din_query_residual: bool = False,
        use_merged_seq_branch: bool = False,
        merged_seq_top_k: int = 128,
        use_item_freq_bucket: bool = False,
        item_freq_num_buckets: int = 16,
        emb_skip_threshold: int = 0,
        use_hashed_seq_emb: bool = False,
        seq_hash_bucket_size: int = 262144,
        seq_id_threshold: int = 10000,
        # NS tokenizer variant
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.emb_dim = emb_dim
        self.action_num = action_num
        self.num_queries = num_queries
        self.seq_domains = sorted(seq_vocab_sizes.keys())  # deterministic order
        self.num_sequences = len(self.seq_domains)
        self.num_time_buckets = num_time_buckets
        self.rank_mixer_mode = rank_mixer_mode
        self.use_rope = use_rope
        self.use_time_attn_bias = use_time_attn_bias
        self.time_feature_mode = time_feature_mode
        self.use_domain_time_adapter = use_domain_time_adapter
        self.ns_token_dropout = ns_token_dropout
        self.seq_token_dropout = seq_token_dropout
        self.target_aware_pooling = target_aware_pooling
        self.use_time_window_summary = use_time_window_summary
        self.use_recent_query_pool = use_recent_query_pool
        self.use_recent_item_cross = use_recent_item_cross
        self.use_user_pair_dense = use_user_pair_dense
        self.use_meta_time_user = use_meta_time_user
        self.item_cross_type = item_cross_type
        self.item_id_dropout = item_id_dropout
        self.item_id_dropout_threshold = item_id_dropout_threshold
        self.use_dcn_head = use_dcn_head
        self.dcn_layers = dcn_layers
        self.use_din_residual = use_din_residual
        self.use_din_query_residual = use_din_query_residual
        self.use_merged_seq_branch = use_merged_seq_branch
        self.merged_seq_top_k = merged_seq_top_k
        self.use_item_freq_bucket = use_item_freq_bucket
        self.item_freq_num_buckets = item_freq_num_buckets
        self.emb_skip_threshold = emb_skip_threshold
        self.use_hashed_seq_emb = use_hashed_seq_emb
        self.seq_hash_bucket_size = max(1, int(seq_hash_bucket_size))
        self.seq_id_threshold = seq_id_threshold
        self.ns_tokenizer_type = ns_tokenizer_type
        self.item_id_dropout_spans = [
            (offset, length)
            for vs, offset, length in item_int_feature_specs
            if int(vs) > item_id_dropout_threshold
        ]
        self.user_pair_feature_specs = user_pair_feature_specs or []

        # ================== NS Tokens Construction ==================

        if ns_tokenizer_type == 'group':
            # Original: one NS token per group
            self.user_ns_tokenizer = GroupNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = len(user_ns_groups)

            self.item_ns_tokenizer = GroupNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = len(item_ns_groups)
        elif ns_tokenizer_type == 'rankmixer':
            # RankMixer paper style: all embeddings cat → split → project
            # 0 means auto: fall back to group count
            if user_ns_tokens <= 0:
                user_ns_tokens = len(user_ns_groups)
            if item_ns_tokens <= 0:
                item_ns_tokens = len(item_ns_groups)
            self.user_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=user_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_user_ns = user_ns_tokens

            self.item_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
            )
            num_item_ns = item_ns_tokens
        else:
            raise ValueError(f"Unknown ns_tokenizer_type: {ns_tokenizer_type}")

        # User dense feature projection (if available)
        self.has_user_dense = user_dense_dim > 0
        if self.has_user_dense:
            self.user_dense_proj = nn.Sequential(
                nn.Linear(user_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )
        self.user_pair_encoder = (
            UserPairDenseEncoder(
                self.user_pair_feature_specs,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
            )
            if use_user_pair_dense and self.has_user_dense and self.user_pair_feature_specs
            else None
        )
        self.meta_time_encoder = (
            MetaTimeEncoder(d_model)
            if use_meta_time_user and self.has_user_dense else None
        )

        # Item dense feature projection (if available)
        self.has_item_dense = item_dense_dim > 0
        if self.has_item_dense:
            self.item_dense_proj = nn.Sequential(
                nn.Linear(item_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # Total NS token count
        self.num_ns = (num_user_ns + (1 if self.has_user_dense else 0)
                       + num_item_ns + (1 if self.has_item_dense else 0))
        self.ns_gate = NSTokenGate(d_model)
        self.item_cross_fusion = ItemCrossFusion(d_model)
        self.item_cross_attn = ItemCrossAttention(d_model, num_heads, dropout_rate)
        self.recent_item_context = (
            RecentSeqContextEncoder(d_model, self.num_sequences)
            if use_recent_item_cross else None
        )
        self.recent_item_cross_fusion = (
            ItemCrossFusion(d_model)
            if use_recent_item_cross else None
        )
        self.item_freq_embedding = (
            nn.Embedding(item_freq_num_buckets, d_model, padding_idx=0)
            if use_item_freq_bucket else None
        )
        self.dcn_head = (
            DCNHead(d_model, num_layers=dcn_layers, dropout=dropout_rate)
            if use_dcn_head else None
        )
        self.din_residual_head = (
            DINResidualHead(d_model, self.num_sequences, hidden_mult=hidden_mult)
            if use_din_residual else None
        )
        self.din_query_residual = (
            DINQueryResidual(d_model, self.num_sequences, hidden_mult=hidden_mult)
            if use_din_query_residual else None
        )
        self.merged_seq_branch = (
            MergedSequenceBranch(
                d_model=d_model,
                num_sequences=self.num_sequences,
                num_heads=num_heads,
                top_k=merged_seq_top_k,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
            )
            if use_merged_seq_branch else None
        )

        # ================== Check d_model % T == 0 constraint (full mode only) ==================
        T = num_queries * self.num_sequences + self.num_ns
        if rank_mixer_mode == 'full' and d_model % T != 0:
            valid_T_values = [t for t in range(1, d_model + 1) if d_model % t == 0]
            raise ValueError(
                f"d_model={d_model} must be divisible by T=num_queries*num_sequences+num_ns="
                f"{num_queries}*{self.num_sequences}+{self.num_ns}={T}. "
                f"Valid T values for d_model={d_model}: {valid_T_values}"
            )

        # ================== Seq Tokens Embedding ==================
        # seq_id_threshold decides which features inside the seq tokenizer are
        # treated as id features (they receive extra dropout). It is fully
        # independent of emb_skip_threshold (which skips Embedding creation).
        self.seq_id_emb_dropout = nn.Dropout(dropout_rate * 2)

        def _make_seq_embs(vocab_sizes):
            """Create sequence embedding tables.

            Skipped high-cardinality sequence fields can optionally use a
            fixed-size hash table instead of an all-zero vector.
            """
            embs_raw = []
            hash_buckets = []
            for vs in vocab_sizes:
                vs_int = int(vs)
                skip = vs_int <= 0 or (emb_skip_threshold > 0 and vs_int > emb_skip_threshold)
                if skip:
                    if (
                        use_hashed_seq_emb
                        and vs_int > 0
                        and emb_skip_threshold > 0
                        and vs_int > emb_skip_threshold
                    ):
                        embs_raw.append(nn.Embedding(self.seq_hash_bucket_size + 1, emb_dim, padding_idx=0))
                        hash_buckets.append(self.seq_hash_bucket_size)
                    else:
                        embs_raw.append(None)
                        hash_buckets.append(0)
                else:
                    embs_raw.append(nn.Embedding(vs_int + 1, emb_dim, padding_idx=0))
                    hash_buckets.append(0)
            module_list = nn.ModuleList([e for e in embs_raw if e is not None])
            # Map from position index to real index in module_list (-1 if skipped)
            index_map = []
            real_idx = 0
            for e in embs_raw:
                if e is not None:
                    index_map.append(real_idx)
                    real_idx += 1
                else:
                    index_map.append(-1)
            is_id = [int(vs) > seq_id_threshold for vs in vocab_sizes]
            return module_list, index_map, is_id, hash_buckets

        # ================== Dynamic Sequence Embeddings ==================
        self._seq_embs = nn.ModuleDict()
        self._seq_emb_index = {}    # domain -> index_map
        self._seq_is_id = {}        # domain -> is_id list
        self._seq_hash_buckets = {} # domain -> hash bucket size per feature
        self._seq_vocab_sizes = {}  # domain -> vocab_sizes list
        self._seq_proj = nn.ModuleDict()

        for domain in self.seq_domains:
            vs = seq_vocab_sizes[domain]
            embs, idx_map, is_id, hash_buckets = _make_seq_embs(vs)
            self._seq_embs[domain] = embs
            self._seq_emb_index[domain] = idx_map
            self._seq_is_id[domain] = is_id
            self._seq_hash_buckets[domain] = hash_buckets
            self._seq_vocab_sizes[domain] = vs
            self._seq_proj[domain] = nn.Sequential(
                nn.Linear(len(vs) * emb_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # ================== Time Interval Bucket Embedding (optional) ==================
        if num_time_buckets > 0:
            self.time_encoder = TimeFeatureEncoder(
                num_time_buckets,
                d_model,
                mode=time_feature_mode,
            )
            self.time_fusion = TimeConditionedFusion(d_model)
            self.domain_time_adapter = (
                DomainTimeAdapter(d_model, self.num_sequences)
                if use_domain_time_adapter else None
            )
        else:
            self.domain_time_adapter = None
        if num_time_buckets > 0 and use_time_attn_bias:
            self.time_attn_bias = TimeAttentionBias(num_time_buckets, num_heads)
        else:
            self.time_attn_bias = None

        # ================== HyFormer Components ==================
        # MultiSeqQueryGenerator
        self.query_generator = MultiSeqQueryGenerator(
            d_model=d_model,
            num_ns=self.num_ns,
            num_queries=num_queries,
            num_sequences=self.num_sequences,
            hidden_mult=hidden_mult,
            target_aware_pooling=target_aware_pooling,
            use_time_window_summary=use_time_window_summary,
            use_recent_query_pool=use_recent_query_pool,
        )

        # MultiSeqHyFormerBlock stack
        self.blocks = nn.ModuleList([
            MultiSeqHyFormerBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_queries=num_queries,
                num_ns=self.num_ns,
                num_sequences=self.num_sequences,
                seq_encoder_type=seq_encoder_type,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                top_k=seq_top_k,
                causal=seq_causal,
                rank_mixer_mode=rank_mixer_mode,
            )
            for _ in range(num_hyformer_blocks)
        ])

        # ================== RoPE ==================
        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(num_queries * self.num_sequences * d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Dropout
        self.emb_dropout = nn.Dropout(dropout_rate)

        # Classifier
        self.clsfier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num)
        )

        # Initialize parameters
        self._init_params()

        # Log emb_skip_threshold filtering stats
        if emb_skip_threshold > 0:
            def _count_filtered(vocab_sizes, emb_index, hash_buckets):
                filtered = sum(1 for idx in emb_index if idx == -1)
                hashed = sum(1 for bucket in hash_buckets if bucket > 0)
                return filtered, hashed, len(vocab_sizes)
            for domain in self.seq_domains:
                f, h, t = _count_filtered(
                    self._seq_vocab_sizes[domain],
                    self._seq_emb_index[domain],
                    self._seq_hash_buckets[domain],
                )
                if f > 0 or h > 0:
                    logging.info(
                        f"emb_skip_threshold={emb_skip_threshold}: {domain} "
                        f"skipped {f}/{t} features, hashed {h}/{t} "
                        f"(bucket_size={self.seq_hash_bucket_size if h > 0 else 0})"
                    )
            for name, tokenizer in [
                ("user_ns", self.user_ns_tokenizer),
                ("item_ns", self.item_ns_tokenizer),
            ]:
                f = sum(1 for idx in tokenizer._emb_index if idx == -1)
                t = len(tokenizer._emb_index)
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {name} skipped {f}/{t} features")

    def _init_params(self) -> None:
        """Applies Xavier initialization to all embedding weights."""
        for domain in self.seq_domains:
            for emb in self._seq_embs[domain]:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        for tokenizer in [self.user_ns_tokenizer, self.item_ns_tokenizer]:
            for emb in tokenizer.embs:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        if self.user_pair_encoder is not None:
            for emb in self.user_pair_encoder.embs:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        if self.num_time_buckets > 0:
            nn.init.xavier_normal_(self.time_encoder.bucket_emb.weight.data)
            self.time_encoder.bucket_emb.weight.data[0, :] = 0

        if self.item_freq_embedding is not None:
            self.item_freq_embedding.weight.data.zero_()

    def reinit_high_cardinality_params(
        self, cardinality_threshold: int = 10000
    ) -> "set[int]":
        """Reinitializes only high-cardinality embeddings.

        Preserves low-cardinality and time feature embeddings.

        Args:
            cardinality_threshold: Only embeddings with vocab_size exceeding
                this value are reinitialized.

        Returns:
            A set of data_ptr() values for reinitialized parameters.
        """
        reinit_count = 0
        skip_count = 0
        reinit_ptrs = set()

        for emb_list, vocab_sizes, emb_index in [
            (self._seq_embs[d], self._seq_vocab_sizes[d], self._seq_emb_index[d])
            for d in self.seq_domains
        ]:
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    # Skipped by emb_skip_threshold, no embedding to reinit
                    continue
                emb = emb_list[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        for tokenizer, specs in [
            (self.user_ns_tokenizer, self.user_ns_tokenizer.feature_specs),
            (self.item_ns_tokenizer, self.item_ns_tokenizer.feature_specs),
        ]:
            for i, (vs, offset, length) in enumerate(specs):
                real_idx = tokenizer._emb_index[i]
                if real_idx == -1:
                    continue
                emb = tokenizer.embs[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        if self.user_pair_encoder is not None:
            for i, (vs, _, _, _, _) in enumerate(self.user_pair_encoder.pair_specs):
                real_idx = self.user_pair_encoder._emb_index[i]
                if real_idx == -1:
                    continue
                emb = self.user_pair_encoder.embs[real_idx]
                if int(vs) > cardinality_threshold:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                    reinit_count += 1
                else:
                    skip_count += 1

        # time_encoder is always preserved
        if self.num_time_buckets > 0:
            skip_count += 1

        logging.info(f"Re-initialized {reinit_count} high-cardinality Embeddings "
                     f"(vocab>{cardinality_threshold}), kept {skip_count}")
        return reinit_ptrs

    def get_sparse_params(self) -> List[nn.Parameter]:
        """Returns all embedding table parameters (optimized with Adagrad)."""
        sparse_params = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_params.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_params]

    def get_dense_params(self) -> List[nn.Parameter]:
        """Returns all non-embedding parameters (optimized with AdamW)."""
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def _embed_seq_domain(
        self,
        seq: torch.Tensor,
        sideinfo_embs: nn.ModuleList,
        proj: nn.Module,
        is_id: List[bool],
        emb_index: List[int],
        hash_buckets: Optional[List[int]],
        time_bucket_ids: torch.Tensor,
        time_deltas: torch.Tensor,
        timestamps: torch.Tensor,
        context: torch.Tensor,
        domain_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Embeds a sequence domain by concatenating sideinfo embeddings and projecting to d_model."""
        B, S, L = seq.shape
        emb_list = []
        for i in range(S):
            real_idx = emb_index[i] if i < len(emb_index) else -1
            if real_idx == -1:
                # Feature skipped by emb_skip_threshold: output zero vector
                emb_list.append(seq.new_zeros(B, L, self.emb_dim, dtype=torch.float))
            else:
                emb = sideinfo_embs[real_idx]
                ids = seq[:, i, :]
                bucket = hash_buckets[i] if hash_buckets is not None and i < len(hash_buckets) else 0
                if bucket > 0:
                    ids = torch.where(
                        ids > 0,
                        torch.remainder(ids, bucket) + 1,
                        torch.zeros_like(ids),
                    )
                e = emb(ids)  # (B, L, emb_dim)
                if is_id[i] and self.training:
                    e = self.seq_id_emb_dropout(e)
                emb_list.append(e)
        cat_emb = torch.cat(emb_list, dim=-1)  # (B, L, S*emb_dim)
        token_emb = F.gelu(proj(cat_emb))  # (B, L, D)

        # Add multi-view time encoding. Padding ids produce zero vectors.
        if self.num_time_buckets > 0:
            time_emb = self.time_encoder(
                time_bucket_ids,
                time_deltas,
                timestamps,
            )
            if self.domain_time_adapter is not None and domain_idx is not None:
                time_emb = self.domain_time_adapter(time_emb, domain_idx)
            token_emb = self.time_fusion(token_emb, time_emb, context)

        return token_emb

    def _token_dropout(
        self,
        tokens: torch.Tensor,
        p: float,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Drops whole token vectors while preserving activation scale."""
        if (not self.training) or p <= 0.0:
            return tokens
        keep_prob = 1.0 - p
        keep = torch.rand(
            tokens.shape[:2] + (1,),
            device=tokens.device,
            dtype=tokens.dtype,
        ) < keep_prob
        if padding_mask is not None:
            keep = keep | padding_mask.unsqueeze(-1)
        return tokens * keep.to(tokens.dtype) / keep_prob

    def _drop_item_id_features(self, item_int_feats: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            or self.item_id_dropout <= 0.0
            or not self.item_id_dropout_spans
        ):
            return item_int_feats

        dropped = item_int_feats.clone()
        keep_prob = 1.0 - self.item_id_dropout
        B = item_int_feats.shape[0]
        for offset, length in self.item_id_dropout_spans:
            keep = torch.rand(
                B, 1, device=item_int_feats.device
            ) < keep_prob
            dropped[:, offset:offset + length] *= keep.to(dropped.dtype)
        return dropped

    def _add_user_pair_dense(
        self,
        user_dense_tok: torch.Tensor,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        if self.user_pair_encoder is None:
            return user_dense_tok
        pair_residual = self.user_pair_encoder(
            user_int_feats,
            user_dense_feats,
        ).unsqueeze(1)
        return user_dense_tok + pair_residual

    def _add_meta_time_user(
        self,
        user_dense_tok: torch.Tensor,
        meta_timestamp: torch.Tensor,
    ) -> torch.Tensor:
        if self.meta_time_encoder is None:
            return user_dense_tok
        return user_dense_tok + self.meta_time_encoder(meta_timestamp).unsqueeze(1)

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        """Generates a padding mask from sequence lengths."""
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        return idx >= seq_len.unsqueeze(1)  # (B, max_len)

    def _fuse_item_tokens(
        self,
        item_ns: torch.Tensor,
        user_ns: torch.Tensor,
        user_side_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if self.item_cross_type == 'none':
            return item_ns
        if self.item_cross_type == 'attn':
            return self.item_cross_attn(item_ns, user_side_tokens)
        if self.item_cross_type == 'mlp':
            user_context = user_ns.mean(dim=1)
            return self.item_cross_fusion(item_ns, user_context)
        raise ValueError(f"Unknown item_cross_type: {self.item_cross_type}")

    def _add_item_freq_residual(
        self,
        item_ns: torch.Tensor,
        item_freq_bucket: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.item_freq_embedding is None or item_freq_bucket is None:
            return item_ns
        bucket = item_freq_bucket.long().clamp(
            min=0,
            max=self.item_freq_num_buckets - 1,
        )
        freq_emb = self.item_freq_embedding(bucket).unsqueeze(1)
        out = item_ns.clone()
        out[:, -1:, :] = out[:, -1:, :] + freq_emb
        return out

    def _add_recent_item_cross(
        self,
        item_ns: torch.Tensor,
        seq_tokens_list: List[torch.Tensor],
        seq_masks_list: List[torch.Tensor],
    ) -> torch.Tensor:
        if (
            self.recent_item_context is None
            or self.recent_item_cross_fusion is None
        ):
            return item_ns
        recent_context = self.recent_item_context(
            seq_tokens_list,
            seq_masks_list,
        )
        return self.recent_item_cross_fusion(item_ns, recent_context)

    def _assemble_ns_tokens(
        self,
        user_ns: torch.Tensor,
        user_dense_tok: Optional[torch.Tensor],
        item_ns: torch.Tensor,
        item_dense_tok: Optional[torch.Tensor],
        apply_token_dropout: bool,
    ) -> torch.Tensor:
        ns_parts = [user_ns]
        if user_dense_tok is not None:
            ns_parts.append(user_dense_tok)
        ns_parts.append(item_ns)
        if item_dense_tok is not None:
            ns_parts.append(item_dense_tok)
        ns_tokens = self.ns_gate(torch.cat(ns_parts, dim=1))
        if apply_token_dropout:
            ns_tokens = self._token_dropout(ns_tokens, self.ns_token_dropout)
        return ns_tokens

    def _run_multi_seq_blocks(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
        seq_time_buckets_list: Optional[List[torch.Tensor]] = None,
        apply_dropout: bool = True
    ) -> torch.Tensor:
        """Runs the multi-sequence block stack with dropout and output projection."""
        if apply_dropout:
            q_tokens_list = [self.emb_dropout(q) for q in q_tokens_list]
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        curr_qs = q_tokens_list
        curr_ns = ns_tokens
        curr_seqs = seq_tokens_list
        curr_masks = seq_masks_list
        curr_time_buckets = seq_time_buckets_list

        for block in self.blocks:
            # Precompute RoPE cos/sin for each sequence
            rope_cos_list = None
            rope_sin_list = None
            if self.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                device = curr_seqs[0].device
                for seq_i in curr_seqs:
                    seq_len = seq_i.shape[1]
                    cos, sin = self.rotary_emb(seq_len, device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)

            curr_qs, curr_ns, curr_seqs, curr_masks, curr_time_buckets = block(
                q_tokens_list=curr_qs,
                ns_tokens=curr_ns,
                seq_tokens_list=curr_seqs,
                seq_padding_masks=curr_masks,
                seq_time_buckets_list=curr_time_buckets,
                time_attn_bias_module=self.time_attn_bias,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
            )

        # Output: concatenate all sequences' Q tokens then project via MLP
        B = curr_qs[0].shape[0]
        all_q = torch.cat(curr_qs, dim=1)  # (B, Nq*S, D)
        output = all_q.view(B, -1)  # (B, Nq*S*D)
        output = self.output_proj(output)  # (B, D)

        return output

    def forward(self, inputs: ModelInput) -> torch.Tensor:
        """Runs the forward pass of the PCVRHyFormer model."""
        # 1. NS tokens: grouped projection
        user_ns = self.user_ns_tokenizer(inputs.user_int_feats)   # (B, num_user_groups, D)
        user_context = user_ns.mean(dim=1)
        item_int_feats = self._drop_item_id_features(inputs.item_int_feats)
        item_ns = self.item_ns_tokenizer(item_int_feats)   # (B, num_item_groups, D)
        item_ns = self._add_item_freq_residual(item_ns, inputs.item_freq_bucket)

        user_side_parts = [user_ns]
        user_dense_tok = None
        if self.has_user_dense:
            user_dense_tok = F.silu(self.user_dense_proj(inputs.user_dense_feats)).unsqueeze(1)  # (B, 1, D)
            user_dense_tok = self._add_user_pair_dense(
                user_dense_tok,
                inputs.user_int_feats,
                inputs.user_dense_feats,
            )
            user_dense_tok = self._add_meta_time_user(
                user_dense_tok,
                inputs.meta_timestamp,
            )
            user_side_parts.append(user_dense_tok)
        user_side_tokens = torch.cat(user_side_parts, dim=1)
        item_ns = self._fuse_item_tokens(item_ns, user_ns, user_side_tokens)
        item_dense_tok = None
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)  # (B, 1, D)

        ns_tokens = self._assemble_ns_tokens(
            user_ns,
            user_dense_tok,
            item_ns,
            item_dense_tok,
            # With recent-item cross enabled this first NS assembly is only
            # used to provide a stable context for sequence time fusion. The
            # final NS tokens are reassembled and dropped once after item_ns
            # has absorbed the recent sequence context.
            apply_token_dropout=not self.use_recent_item_cross,
        )
        time_context = ns_tokens.mean(dim=1)

        # 2. Embed each sequence domain (dynamic)
        seq_tokens_list = []
        seq_masks_list = []
        for domain_idx, domain in enumerate(self.seq_domains):
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                self._seq_hash_buckets[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_time_deltas[domain],
                inputs.seq_timestamps[domain],
                time_context,
                domain_idx=domain_idx)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            tokens = self._token_dropout(tokens, self.seq_token_dropout, mask)
            seq_tokens_list.append(tokens)
            seq_masks_list.append(mask)

        if self.use_recent_item_cross:
            item_ns = self._add_recent_item_cross(
                item_ns,
                seq_tokens_list,
                seq_masks_list,
            )
            ns_tokens = self._assemble_ns_tokens(
                user_ns,
                user_dense_tok,
                item_ns,
                item_dense_tok,
                apply_token_dropout=True,
            )

        query_seq_tokens_list = seq_tokens_list
        query_seq_masks_list = seq_masks_list
        query_seq_time_deltas_list = [inputs.seq_time_deltas[d] for d in self.seq_domains]
        if inputs.seq_pool_data is not None:
            query_seq_tokens_list = []
            query_seq_masks_list = []
            query_seq_time_deltas_list = []
            for domain_idx, domain in enumerate(self.seq_domains):
                tokens = self._embed_seq_domain(
                    inputs.seq_pool_data[domain],
                    self._seq_embs[domain], self._seq_proj[domain],
                    self._seq_is_id[domain], self._seq_emb_index[domain],
                    self._seq_hash_buckets[domain],
                    inputs.seq_pool_time_buckets[domain],
                    inputs.seq_pool_time_deltas[domain],
                    inputs.seq_pool_timestamps[domain],
                    time_context,
                    domain_idx=domain_idx)
                mask = self._make_padding_mask(
                    inputs.seq_pool_lens[domain],
                    inputs.seq_pool_data[domain].shape[2],
                )
                tokens = self._token_dropout(tokens, self.seq_token_dropout, mask)
                query_seq_tokens_list.append(tokens)
                query_seq_masks_list.append(mask)
                query_seq_time_deltas_list.append(inputs.seq_pool_time_deltas[domain])

        # 3. Generate independent Q tokens per sequence via MultiSeqQueryGenerator
        item_context = item_ns.mean(dim=1)
        q_tokens_list = self.query_generator(
            ns_tokens,
            query_seq_tokens_list,
            query_seq_masks_list,
            target_context=item_context,
            seq_time_deltas_list=query_seq_time_deltas_list,
        )
        if self.din_query_residual is not None:
            q_tokens_list = self.din_query_residual(
                q_tokens_list,
                seq_tokens_list,
                seq_masks_list,
                item_context,
            )

        # 4. Dropout + MultiSeqHyFormerBlock stack + output projection
        seq_time_buckets_list = [inputs.seq_time_buckets[d] for d in self.seq_domains]
        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            seq_time_buckets_list=seq_time_buckets_list,
            apply_dropout=self.training
        )
        if self.dcn_head is not None:
            output = self.dcn_head(
                output,
                user_context,
                item_context,
                ns_tokens.mean(dim=1),
            )
        if self.din_residual_head is not None:
            output = self.din_residual_head(
                output,
                seq_tokens_list,
                seq_masks_list,
                item_context,
            )
        if self.merged_seq_branch is not None:
            output = self.merged_seq_branch(
                output,
                seq_tokens_list,
                seq_masks_list,
                [inputs.seq_timestamps[d] for d in self.seq_domains],
            )

        # 5. Classifier
        logits = self.clsfier(output)  # (B, action_num)
        return logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs inference without dropout, returning both logits and embeddings."""
        # Reuses forward logic but without dropout
        user_ns = self.user_ns_tokenizer(inputs.user_int_feats)
        user_context = user_ns.mean(dim=1)
        item_int_feats = self._drop_item_id_features(inputs.item_int_feats)
        item_ns = self.item_ns_tokenizer(item_int_feats)
        item_ns = self._add_item_freq_residual(item_ns, inputs.item_freq_bucket)

        user_side_parts = [user_ns]
        user_dense_tok = None
        if self.has_user_dense:
            user_dense_tok = F.silu(self.user_dense_proj(inputs.user_dense_feats)).unsqueeze(1)
            user_dense_tok = self._add_user_pair_dense(
                user_dense_tok,
                inputs.user_int_feats,
                inputs.user_dense_feats,
            )
            user_dense_tok = self._add_meta_time_user(
                user_dense_tok,
                inputs.meta_timestamp,
            )
            user_side_parts.append(user_dense_tok)
        user_side_tokens = torch.cat(user_side_parts, dim=1)
        item_ns = self._fuse_item_tokens(item_ns, user_ns, user_side_tokens)
        item_dense_tok = None
        if self.has_item_dense:
            item_dense_tok = F.silu(self.item_dense_proj(inputs.item_dense_feats)).unsqueeze(1)

        ns_tokens = self._assemble_ns_tokens(
            user_ns,
            user_dense_tok,
            item_ns,
            item_dense_tok,
            apply_token_dropout=False,
        )
        time_context = ns_tokens.mean(dim=1)

        seq_tokens_list = []
        seq_masks_list = []
        for domain_idx, domain in enumerate(self.seq_domains):
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                self._seq_hash_buckets[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_time_deltas[domain],
                inputs.seq_timestamps[domain],
                time_context,
                domain_idx=domain_idx)
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        if self.use_recent_item_cross:
            item_ns = self._add_recent_item_cross(
                item_ns,
                seq_tokens_list,
                seq_masks_list,
            )
            ns_tokens = self._assemble_ns_tokens(
                user_ns,
                user_dense_tok,
                item_ns,
                item_dense_tok,
                apply_token_dropout=False,
            )

        query_seq_tokens_list = seq_tokens_list
        query_seq_masks_list = seq_masks_list
        query_seq_time_deltas_list = [inputs.seq_time_deltas[d] for d in self.seq_domains]
        if inputs.seq_pool_data is not None:
            query_seq_tokens_list = []
            query_seq_masks_list = []
            query_seq_time_deltas_list = []
            for domain_idx, domain in enumerate(self.seq_domains):
                tokens = self._embed_seq_domain(
                    inputs.seq_pool_data[domain],
                    self._seq_embs[domain], self._seq_proj[domain],
                    self._seq_is_id[domain], self._seq_emb_index[domain],
                    self._seq_hash_buckets[domain],
                    inputs.seq_pool_time_buckets[domain],
                    inputs.seq_pool_time_deltas[domain],
                    inputs.seq_pool_timestamps[domain],
                    time_context,
                    domain_idx=domain_idx)
                query_seq_tokens_list.append(tokens)
                mask = self._make_padding_mask(
                    inputs.seq_pool_lens[domain],
                    inputs.seq_pool_data[domain].shape[2],
                )
                query_seq_masks_list.append(mask)
                query_seq_time_deltas_list.append(inputs.seq_pool_time_deltas[domain])

        item_context = item_ns.mean(dim=1)
        q_tokens_list = self.query_generator(
            ns_tokens,
            query_seq_tokens_list,
            query_seq_masks_list,
            target_context=item_context,
            seq_time_deltas_list=query_seq_time_deltas_list,
        )
        if self.din_query_residual is not None:
            q_tokens_list = self.din_query_residual(
                q_tokens_list,
                seq_tokens_list,
                seq_masks_list,
                item_context,
            )

        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            seq_time_buckets_list=[inputs.seq_time_buckets[d] for d in self.seq_domains],
            apply_dropout=False
        )
        if self.dcn_head is not None:
            output = self.dcn_head(
                output,
                user_context,
                item_context,
                ns_tokens.mean(dim=1),
            )
        if self.din_residual_head is not None:
            output = self.din_residual_head(
                output,
                seq_tokens_list,
                seq_masks_list,
                item_context,
            )
        if self.merged_seq_branch is not None:
            output = self.merged_seq_branch(
                output,
                seq_tokens_list,
                seq_masks_list,
                [inputs.seq_timestamps[d] for d in self.seq_domains],
            )

        logits = self.clsfier(output)
        return logits, output
