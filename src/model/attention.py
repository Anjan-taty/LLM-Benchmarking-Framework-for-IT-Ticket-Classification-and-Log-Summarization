import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    GPT-2 style Multi-Head Causal Self-Attention with explicit lower-triangular causal masking.
    Guarantees that token at index `t` can only attend to positions `<= t`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        block_size: int = 128,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.block_size = block_size

        # Explicit Q, K, V projections and output projection
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        # Flag used by GPTModel to apply GPT-2 1/sqrt(2*n_layers) residual initialization
        self.out_proj._is_residual_proj = True

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Non-trainable lower-triangular causal mask buffer of shape (1, 1, block_size, block_size)
        causal_mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, block_size, block_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        bsz, seq_len, d_model = x.size()
        if seq_len > self.block_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds configured block_size ({self.block_size})."
            )

        # Project and reshape to (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (B, n_heads, T, T)
        scale = 1.0 / math.sqrt(self.head_dim)
        att = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Apply strict causal mask so future positions receive -inf before softmax
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        att = att.masked_fill(~mask, float("-inf"))

        att_weights = F.softmax(att, dim=-1)
        att_weights = self.attn_dropout(att_weights)

        # Aggregate values: (B, n_heads, T, head_dim) -> (B, T, d_model)
        y = torch.matmul(att_weights, v)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)

        y = self.resid_dropout(self.out_proj(y))
        return y

