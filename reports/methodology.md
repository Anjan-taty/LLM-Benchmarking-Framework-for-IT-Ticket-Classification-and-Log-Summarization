# Experimental Methodology: GPT-2 Next-Token Prediction

## 1. Shared GPT-2 Architecture vs. Tokenizer-Specific Dimensions
All six experiments use the single `GPTModel` class in `src/model/gpt.py`:
- Token Embedding (`vocab_size x d_model`) + Learned Positional Embedding (`128 x d_model`)
- $L$ Pre-LayerNorm Transformer blocks (`LayerNorm -> Multi-Head Causal Self-Attention -> Residual -> LayerNorm -> GELU MLP -> Residual`)
- Final `LayerNorm` and weight-tied `lm_head` (`lm_head.weight = token_embedding.weight`)

Because vocabulary size $V$ alters the embedding table size ($V \times d_{\text{model}}$), model dimensions $(L, d_{\text{model}}, n_{\text{heads}}, d_{\text{ff}})$ are adjusted per tokenizer so every official 1M baseline stays within $\pm 0.05\%$ of $1,000,000$ trainable parameters:
- **Character ($V=100$)**: $L=5, d_{\text{model}}=128, n_{\text{heads}}=4, d_{\text{ff}}=496 \rightarrow 1,000,240$ params (`+0.024%`)
- **Word ($V=10,000$)**: $L=4, d_{\text{model}}=72, n_{\text{heads}}=4, d_{\text{ff}}=320 \rightarrow 1,000,496$ params (`+0.050%`)
- **BPE ($V=8,000$)**: $L=4, d_{\text{model}}=80, n_{\text{heads}}=4, d_{\text{ff}}=380 \rightarrow 1,000,400$ params (`+0.040%`)

For the Stage 2 BPE scaling study ($V=8,000$ held constant):
- **2M BPE**: $L=5, d_{\text{model}}=128, n_{\text{heads}}=4, d_{\text{ff}}=487 \rightarrow 1,999,875$ params (`-0.006%`)
- **5M BPE**: $L=5, d_{\text{model}}=240, n_{\text{heads}}=6, d_{\text{ff}}=784 \rightarrow 4,999,520$ params (`-0.010%`)
- **10M BPE**: $L=6, d_{\text{model}}=320, n_{\text{heads}}=8, d_{\text{ff}}=1280 \rightarrow 9,999,360$ params (`-0.006%`)

## 2. Exact BPC Normalization Across Tokenizers
Token-level cross-entropy and perplexity depend on vocabulary size and granularity. To compare Character, Word, and BPE models on a single universal scale, we compute exact Bits-Per-Character (BPC) over the identical held-out validation (`19,190,318` chars) and test (`80,193,987` chars) splits:
$$\text{BPC} = \frac{\sum_{i} \text{NLL}_i\text{ (in nats)}}{\ln(2) \times C_{\text{original}}}$$
