# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import logging
import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

from kvpress.presses.scorer_press import ScorerPress
from kvpress.utils import get_prerope_query_states

DEBUG = False

logger = logging.getLogger(__name__)


@dataclass
class GKVPress(ScorerPress):
    """
    G-KV: Global score-based KV cache compression using recent and historical token patterns.

    Scores each key-value pair using two steps:

    1. **Attention scoring**: compute attention weights from the most recent
       ``window_size`` queries against all preceding keys, max-pool over the
       GQA query-head groups, and average over the query dimension.

    2. **Redundancy suppression** (optional): penalise keys that are cosine-similar
       to other keys in the cache:
           combined = score * mix_lambda - similarity * (1 - mix_lambda)
       Both tensors are normalised to [0, 1] before combining.
       Set ``mix_lambda=1.0`` to disable this step.

    Based on G-KV (https://arxiv.org/abs/2512.00504).

    Parameters
    ----------
    compression_ratio : float, default=0.0
        Fraction of key-value pairs to remove.  Ignored when ``budget > 0``.
        Kept for API compatibility with ``ScorerPress``.
    window_size : int, default=16
        Number of the most-recent tokens used to compute attention-based
        importance scores.  These tokens are always kept regardless of score.
    budget : int, default=512
        Total number of key-value pairs to keep after compression (including
        the observation window).  Set to 0 to use ``compression_ratio`` instead.
    alpha : float, default=0.8
        Decay factor for historical score blending.  ``alpha=0.0`` disables
        blending (reduces to plain SnapKV-style scoring).
    mix_lambda : float, default=1.0
        Trade-off between attention score and redundancy penalty.
        ``mix_lambda=1.0`` disables redundancy suppression.
    page_size : int, default=1
        Inherited from ``ScorerPress``.  Number of consecutive tokens per
        eviction page.  ``page_size=1`` gives standard per-token eviction.
        Note: the observation window is always kept intact regardless of
        page boundaries.
    page_pooling : str, default="average"
        Inherited from ``ScorerPress``.  One of ``"average"``, ``"max"``,
        ``"sum"``.  Controls how per-token scores are aggregated into a
        single page score.  Ignored when ``page_size=1``.
    """

    compression_ratio: float = 0.0
    window_size: int = 16
    alpha: float = 0.8
    mix_lambda: float = 1.0

    # Persistent score cache across compress() calls, keyed by layer index.
    # Not a dataclass field — managed manually via reset().
    _score_cache: dict = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self):
        """Clear the persistent score cache (call between independent inference runs)."""
        self._score_cache = {}

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_similarity_score(keys: torch.Tensor) -> torch.Tensor:
        """
        Compute a per-token cosine-similarity aggregation score.

        For each token i the score is the sum of its cosine similarities to
        every other token.  The diagonal (self-similarity) is zeroed out.

        Parameters
        ----------
        keys : (bsz, num_kv_heads, seq_len, head_dim)

        Returns
        -------
        similarity : (bsz, num_kv_heads, seq_len)
        """
        k_norm = keys / (keys.norm(dim=-1, keepdim=True) + 1e-8)
        # (bsz, num_kv_heads, seq_len, seq_len)
        sim = torch.matmul(k_norm, k_norm.transpose(-1, -2))
        seq_len = sim.shape[-1]
        eye = torch.eye(seq_len, device=sim.device, dtype=torch.bool)
        sim = sim.masked_fill(eye, 0.0)
        # (bsz, num_kv_heads, seq_len)
        return sim.sum(dim=-1)

    @staticmethod
    def compute_window_attention(
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        window_size: int,
        position_embeddings,
    ) -> torch.Tensor:
        """
        Compute attention weights for the last ``window_size`` queries against
        the first ``k_len - window_size`` keys.

        Returns
        -------
        attn_weights : (bsz, num_heads, window_size, k_len - window_size)
        """
        bsz, _, k_len, _ = keys.shape
        num_heads = module.config.num_attention_heads
        head_dim = module.head_dim
        num_key_value_groups = num_heads // module.config.num_key_value_heads

        query_states = get_prerope_query_states(module, hidden_states[:, -window_size:])

        cos, sin = position_embeddings
        cos, sin = cos[:, -window_size:], sin[:, -window_size:]
        query_states = (query_states * cos.unsqueeze(1)) + (
            rotate_half(query_states) * sin.unsqueeze(1)
        )

        key_states = repeat_kv(keys, num_key_value_groups)

        # (bsz, num_heads, window_size, k_len)
        attn_weights = torch.matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(head_dim)

        causal_mask = torch.triu(
            torch.ones_like(attn_weights) * float("-inf"),
            diagonal=k_len - window_size + 1,
        )
        attn_weights = attn_weights + causal_mask
        attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
        attn_weights = nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)

        # Drop the window positions, keep only the prefix
        attn_weights = attn_weights[..., :-window_size]

        return attn_weights

    # ------------------------------------------------------------------
    # Core scoring
    # ------------------------------------------------------------------

    def score(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs,
    ) -> torch.Tensor:
        """
        Compute G-KV importance scores for every position in the KV cache.

        This method is kept pure (no side-effects).  Alpha-blending and score
        cache updates are handled in ``compress()``.

        Returns
        -------
        scores : (bsz, num_kv_heads, k_len)
            Importance scores for all positions.  The observation window
            (last ``window_size`` positions) is padded with the max score so
            it is never evicted, satisfying the ``ScorerPress`` contract.
        """
        bsz, num_key_value_heads, k_len, head_dim = keys.shape
        num_key_value_groups = module.config.num_attention_heads // num_key_value_heads

        assert hidden_states.shape[1] > self.window_size, (
            f"Query length {hidden_states.shape[1]} must be greater than "
            f"window_size {self.window_size}"
        )

        # ----------------------------------------------------------------
        # Step 1 – raw attention scores from the observation window
        # attn_weights: (bsz, num_heads, window_size, k_len - window_size)
        # ----------------------------------------------------------------
        if attentions is not None:
            attn_weights = attentions[..., -self.window_size :, : -self.window_size]
        else:
            attn_weights = self.compute_window_attention(
                module,
                hidden_states,
                keys,
                self.window_size,
                kwargs["position_embeddings"],
            )

        # Average over the window-query dimension → (bsz, num_heads, k_len - window_size)
        scores = attn_weights.mean(dim=-2)

        scores = scores.view(
            bsz,
            num_key_value_heads,
            num_key_value_groups,
            k_len - self.window_size,
        )
        scores = scores.max(2).values

        # ----------------------------------------------------------------
        # Step 2 – redundancy suppression (optional)
        #
        # combined = score * mix_lambda - similarity * (1 - mix_lambda)
        # Both tensors are normalised to [0, 1] before combining.
        # ----------------------------------------------------------------
        if self.mix_lambda < 1.0:
            prefix_keys = keys[:, :, : -self.window_size, :]
            similarity = self._cosine_similarity_score(prefix_keys)
            # (bsz, num_kv_heads, k_len - window_size)

            sim_max = similarity.amax(dim=-1, keepdim=True).clamp(min=1e-8)
            similarity_norm = similarity / sim_max

            score_max = scores.amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scores_norm = scores / score_max

            scores = scores_norm * self.mix_lambda - similarity_norm * (
                1.0 - self.mix_lambda
            )

        # Pad the observation window with the max score so it is never evicted.
        # This satisfies the ScorerPress contract: scores must have shape
        # (bsz, num_kv_heads, k_len) with higher = more important.
        scores = F.pad(scores, (0, self.window_size), value=scores.max().item())

        return scores

    # ------------------------------------------------------------------
    # Compression: override ScorerPress to support budget + alpha-blending
    # ------------------------------------------------------------------

    def compress(
        self,
        module: nn.Module,
        hidden_states: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attentions: torch.Tensor,
        kwargs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compress keys and values to at most ``budget`` pairs.

        Alpha-blending is applied here (not in ``score()``) because it requires
        persistent state across calls.
        """
        k_len = keys.shape[2]
        layer_idx = module.layer_idx

        if self.compression_ratio > 0:
            # compression_ratio set explicitly (e.g. by DecodingPress) — always takes precedence
            n_kept = int(k_len * (1 - self.compression_ratio))
        else:
            return keys, values

        if n_kept < self.window_size:
            logger.warning(
                f"[GKVPress] layer={layer_idx}: n_kept={n_kept} < window_size={self.window_size}. "
                f"The observation window cannot be fully retained at compression_ratio="
                f"{self.compression_ratio:.4f}. Consider reducing compression_ratio or window_size."
            )

        if n_kept >= k_len:
            return keys, values

        if DEBUG and layer_idx == 0:
            print(
                f"[GKVPress.compress] layer={layer_idx} k_len={k_len} compression_ratio={self.compression_ratio:.4f}"
            )

        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)

        # ----------------------------------------------------------------
        # Alpha-blending with persistent score cache.
        #
        # Work only on the prefix slice (the window is always kept via padding
        # so it doesn't need to participate in blending).
        #
        # Normalise prefix scores to [0, 1] first (required by reference).
        # Then blend: final = max(cache * alpha, current)
        # ----------------------------------------------------------------
        prefix_len = k_len - self.window_size

        prefix_scores = scores[..., :prefix_len]
        prefix_scores_norm = prefix_scores / prefix_scores.amax(
            dim=-1, keepdim=True
        ).clamp(min=1e-8)

        if self.alpha > 0.0 and layer_idx in self._score_cache:
            cached = self._score_cache[layer_idx]  # (bsz, num_kv_heads, cached_len)
            cached_len = cached.shape[-1]
            # Extend the cache for any new prefix positions not yet seen.
            if cached_len < prefix_scores_norm.shape[-1]:
                old_score = torch.cat(
                    [cached, prefix_scores_norm[..., cached_len:]], dim=-1
                )
            else:
                # cached_len >= prefix_len: the cache is from before a compression round
                # that shrunk the KV cache. Truncate to the current prefix length so that
                # old_score and prefix_scores_norm have matching shapes before torch.max.
                old_score = cached[..., : prefix_scores_norm.shape[-1]]
            prefix_scores_norm = torch.max(old_score * self.alpha, prefix_scores_norm)

        # Rebuild full scores tensor with blended prefix + max-padded window
        window_scores = scores[..., prefix_len:]  # already max-valued
        scores_blended = torch.cat([prefix_scores_norm, window_scores], dim=-1)

        # ----------------------------------------------------------------
        # Delegate index selection to paged_topk via the base class logic.
        # ----------------------------------------------------------------
        indices = self.paged_topk(
            scores_blended, n_kept, self.page_size, self.page_pooling
        )

        if DEBUG and layer_idx == 0:
            kept_set = set(indices[0, 0].tolist())
            dropped = sorted(
                set(range(prefix_len)) - {i for i in kept_set if i < prefix_len}
            )
            kept = sorted(i for i in kept_set if i < prefix_len)
            print(
                f"Layer {layer_idx}: compressing from {k_len} to {indices.shape[-1]} tokens "
                f"(prefix_len={prefix_len}, window kept: {self.window_size}, "
                f"dropped: {len(dropped)})"
            )
            print(f"  kept   prefix positions ({len(kept)}): {kept}")
            print(f"  dropped prefix positions ({len(dropped)}): {dropped}")

        # ----------------------------------------------------------------
        # Update the score cache: store blended prefix scores only.
        # ----------------------------------------------------------------
        if self.alpha > 0.0:
            # Keep only the prefix slice of the blended scores, indexed by
            # whichever prefix positions survived.
            prefix_kept_mask = indices[..., :] < prefix_len
            # paged_topk returns sorted indices; prefix indices come first
            n_prefix_kept = prefix_kept_mask[0, 0].sum().item()
            prefix_surviving = indices[..., :n_prefix_kept]
            self._score_cache[layer_idx] = prefix_scores_norm.gather(
                2, prefix_surviving
            )

        head_dim = keys.shape[3]
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)

        keys = keys.gather(2, indices_expanded).contiguous()
        values = values.gather(2, indices_expanded).contiguous()

        return keys, values
