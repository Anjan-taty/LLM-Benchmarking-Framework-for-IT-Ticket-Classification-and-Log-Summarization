import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.attention import CausalSelfAttention


class MLP(nn.Module):
    """Position-wise Feed-Forward Network with GELU activation."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.fc_in = nn.Linear(d_model, d_ff, bias=bias)
        self.fc_out = nn.Linear(d_ff, d_model, bias=bias)
        self.fc_out._is_residual_proj = True
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_in(x)
        x = F.gelu(x, approximate="tanh")
        x = self.fc_out(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Pre-LayerNorm GPT-2 Transformer Block: LN -> CausalSelfAttention -> Residual -> LN -> MLP -> Residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        block_size: int = 128,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, bias=bias)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            block_size=block_size,
            dropout=dropout,
            bias=bias,
        )
        self.ln_2 = nn.LayerNorm(d_model, bias=bias)
        self.mlp = MLP(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

