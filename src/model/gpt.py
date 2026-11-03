from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.transformer_block import TransformerBlock


@dataclass
class GPTConfig:
    vocab_size: int = 8000
    block_size: int = 128
    n_layers: int = 4
    d_model: int = 80
    n_heads: int = 4
    d_ff: int = 380
    dropout: float = 0.0
    bias: bool = True
    tied_embeddings: bool = True
    pad_id: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GPTModel(nn.Module):
    """
    GPT-2-style Decoder-Only Autoregressive Transformer Language Model implemented from scratch.
    Supports optional weight tying between token embeddings and the output LM head.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    block_size=config.block_size,
                    dropout=config.dropout,
                    bias=config.bias,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(config.d_model, bias=config.bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tied_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        # Apply GPT-2 scaled initialization to residual projections
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("fc_out.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            input_ids: LongTensor of shape (B, T) with token indices in [0, vocab_size).
            labels: Optional LongTensor of shape (B, T) with shifted target token indices
                    (padded positions marked with -100).
        Returns:
            logits: FloatTensor of shape (B, T, vocab_size)
            loss: Optional scalar Cross-Entropy loss in nats (averaged over non-pad targets).
        """
        device = input_ids.device
        bsz, seq_len = input_ids.size()
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds model block_size {self.config.block_size}."
            )

        positions = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(positions)
        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
                reduction="mean",
            )
        return logits, loss


def build_model(model_cfg: Dict[str, Any], vocab_size: int, pad_id: int = 0) -> nn.Module:
    """
    Architecture-agnostic model factory. Currently builds GPT-2 (`architecture: gpt`)
    and is structured so `architecture: mamba` can be registered later without modifying
    the training, tokenization, or evaluation pipelines.
    """
    arch = str(model_cfg.get("architecture", "gpt")).lower()
    if arch == "gpt":
        gpt_config = GPTConfig(
            vocab_size=vocab_size,
            block_size=int(model_cfg.get("block_size", 128)),
            n_layers=int(model_cfg.get("n_layers", 4)),
            d_model=int(model_cfg.get("d_model", 80)),
            n_heads=int(model_cfg.get("n_heads", 4)),
            d_ff=int(model_cfg.get("d_ff", 380)),
            dropout=float(model_cfg.get("dropout", 0.0)),
            bias=bool(model_cfg.get("bias", True)),
            tied_embeddings=bool(model_cfg.get("tied_embeddings", True)),
            pad_id=pad_id,
        )
        return GPTModel(gpt_config)
    raise ValueError(
        f"Architecture '{arch}' is not yet registered. Currently supported: ['gpt']."
    )

