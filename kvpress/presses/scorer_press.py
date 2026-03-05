# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import logging
from dataclasses import dataclass

import torch
from torch import nn

from kvpress.presses.base_press import BasePress

logger = logging.getLogger(__name__)

_VALID_PAGE_POOLING = ("average", "max", "sum")


@dataclass
class ScorerPress(BasePress):
    """
    Base class for score-based KV cache compression methods.

    Assigns scores to key-value pairs and prunes those with the lowest scores.
    Subclasses implement the `score` method to define how importance is calculated.

    Optionally simulates paged-attention eviction: tokens are grouped into
    fixed-size pages and kept or evicted as a unit (see ``page_size``).

    Parameters
    ----------
    compression_ratio : float, default=0.0
        Fraction of key-value pairs to remove during compression.
    page_size : int, default=1
        Number of consecutive tokens that form one eviction page.
        ``page_size=1`` disables paging (standard per-token eviction).
        When ``page_size > 1``, token scores within each page are pooled into
        a single page score and the keep/evict decision is made at page
        granularity.  The actual number of tokens kept may therefore differ
        slightly from ``n_kept`` (rounded up to the nearest whole page).
    page_pooling : str, default="average"
        Aggregation function used to derive one score per page from the
        individual token scores.  One of ``"average"``, ``"max"``, ``"sum"``.
        Ignored when ``page_size=1``.

        - ``"average"`` — keeps pages whose tokens are *on average* important;
          most natural fit for a fixed token budget.  Partial trailing pages
          are averaged over their real (non-padding) tokens only.
        - ``"max"`` — keeps a page if *any* token in it is important.
        - ``"sum"`` — keeps pages with the highest total accumulated score.
    """

    compression_ratio: float = 0.0
    page_size: int = 1
    page_pooling: str = "average"

    def __post_init__(self):
        assert 0 <= self.compression_ratio < 1, (
            "Compression ratio must be between 0 and 1"
        )
        assert self.page_size >= 1, "page_size must be >= 1"
        assert self.page_pooling in _VALID_PAGE_POOLING, (
            f"page_pooling must be one of {_VALID_PAGE_POOLING}, got '{self.page_pooling}'"
        )

    # ------------------------------------------------------------------
    # Paged selection helper
    # ------------------------------------------------------------------

    @staticmethod
    def paged_topk(
        scores: torch.Tensor,
        n_kept: int,
        page_size: int,
        page_pooling: str,
    ) -> torch.Tensor:
        """
        Select the top-``n_kept`` token indices using page-granularity eviction.

        When ``page_size=1`` this is equivalent to a plain ``topk`` followed by
        a sort (standard per-token eviction).

        A partial last page (when ``seq_len`` is not divisible by ``page_size``)
        is always kept in full — it is never a candidate for eviction.  This
        avoids any padding, denominator correction, or duplicate-index cleanup.

        Parameters
        ----------
        scores : (bsz, num_kv_heads, seq_len)
            Per-token importance scores.
        n_kept : int
            Target number of tokens to keep.  With paging the actual count may
            be slightly larger (rounded up to a whole page boundary).
        page_size : int
            Number of consecutive tokens per page.
        page_pooling : str
            One of ``"average"``, ``"max"``, ``"sum"``.

        Returns
        -------
        indices : (bsz, num_kv_heads, effective_n_kept)
            Sorted token indices of the selected tokens.
        """
        bsz, num_kv_heads, seq_len = scores.shape

        if page_size == 1:
            indices = scores.topk(n_kept, dim=-1).indices
            return indices.sort(dim=-1).values

        # ----------------------------------------------------------------
        # Split into full pages and a partial last page.
        # The partial last page (if any) is always kept — it is never a
        # candidate for eviction, so no padding or dedup is needed.
        # ----------------------------------------------------------------
        n_full_pages = seq_len // page_size
        partial_len = seq_len % page_size  # 0 when seq_len divisible by page_size

        full_scores = scores[..., : n_full_pages * page_size]
        # (bsz, num_kv_heads, n_full_pages, page_size)
        paged = full_scores.view(bsz, num_kv_heads, n_full_pages, page_size)

        # ----------------------------------------------------------------
        # Aggregate per full page
        # ----------------------------------------------------------------
        if page_pooling == "max":
            page_scores = paged.max(dim=-1).values
        elif page_pooling == "sum":
            page_scores = paged.sum(dim=-1)
        else:  # "average"
            page_scores = paged.mean(dim=-1)

        # ----------------------------------------------------------------
        # Select top full pages.
        # The partial last page is always kept, so deduct its tokens from
        # the budget first.  This ensures total returned <= n_kept.
        # If the partial page alone already covers the budget, skip full
        # pages entirely.
        # ----------------------------------------------------------------
        always_kept = partial_len  # tokens in the partial last page
        full_page_budget = max(n_kept - always_kept, 0)
        n_full_kept = min(full_page_budget, n_full_pages * page_size)
        n_pages_kept = min(n_full_kept // page_size, n_full_pages)

        top_page_indices = page_scores.topk(n_pages_kept, dim=-1).indices
        # (bsz, num_kv_heads, n_pages_kept) — sort to preserve causal order
        top_page_indices = top_page_indices.sort(dim=-1).values

        # Expand page indices → token indices
        # (bsz, num_kv_heads, n_pages_kept, page_size)
        token_offsets = torch.arange(page_size, device=scores.device).view(
            1, 1, 1, page_size
        )
        token_indices = top_page_indices.unsqueeze(-1) * page_size + token_offsets
        # (bsz, num_kv_heads, n_pages_kept * page_size)
        token_indices = token_indices.view(bsz, num_kv_heads, -1)

        # ----------------------------------------------------------------
        # Append partial last page indices (always kept, up to budget)
        # ----------------------------------------------------------------
        if partial_len > 0 and always_kept > 0:
            partial_start = n_full_pages * page_size
            # Clamp in case n_kept < partial_len (extreme budget)
            n_partial_kept = min(partial_len, n_kept)
            partial_indices = (
                torch.arange(
                    partial_start, partial_start + n_partial_kept, device=scores.device
                )
                .view(1, 1, -1)
                .expand(bsz, num_kv_heads, -1)
            )
            token_indices = torch.cat([token_indices, partial_indices], dim=-1)

        return token_indices

    # ------------------------------------------------------------------
    # Abstract scoring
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
        Compute importance scores for each key-value pair.

        This method must be implemented by subclasses to define how the importance
        of each token position is calculated. Higher scores indicate more important
        tokens that should be kept during compression.

        Parameters
        ----------
        module : nn.Module
            The transformer attention layer where scoring is applied.
        hidden_states : torch.Tensor
            Input embeddings with shape (batch_size, seq_len, hidden_dim).
        keys : torch.Tensor
            Key tensors with shape (batch_size, num_kv_heads, seq_len, head_dim).
        values : torch.Tensor
            Value tensors with shape (batch_size, num_kv_heads, seq_len, head_dim).
        attentions : torch.Tensor
            Attention weights with shape (batch_size, num_heads, seq_len, seq_len).
            May be None if not computed or needed by the scoring method.
        kwargs : dict
            Additional arguments from the forward pass, including cache and position info.

        Returns
        -------
        torch.Tensor
            Importance scores with shape (batch_size, num_kv_heads, seq_len).
            Higher scores indicate more important tokens. The tokens with the
            lowest scores will be pruned during compression.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Compression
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

        if self.compression_ratio == 0:
            return keys, values

        # Compute scores
        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)

        # Select indices, respecting page granularity when page_size > 1
        k_len = keys.shape[2]
        head_dim = keys.shape[3]
        n_kept = int(k_len * (1 - self.compression_ratio))
        indices = self.paged_topk(scores, n_kept, self.page_size, self.page_pooling)

        # Gather keys and values
        indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        keys = keys.gather(2, indices).contiguous()
        values = values.gather(2, indices).contiguous()

        return keys, values
