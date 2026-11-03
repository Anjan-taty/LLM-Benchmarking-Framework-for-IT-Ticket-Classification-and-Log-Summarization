# ⚙️ Experimental Methodology: GPT-2 Next-Token Prediction

## 1. Shared GPT-2 Architecture and Model Configurations

All six GPT experiments use the same GPT-2-style architecture, implemented through a single `GPTModel` class in `src/model/gpt.py`.

### 1.1 Model Architecture

The model consists of the following components:

1. **Token Embedding:** Converts input tokens into vectors of dimension `d_model`. The embedding table has dimensions `vocab_size × d_model`.
2. **Learned Positional Embedding:** Adds positional information using an embedding table of dimensions `128 × d_model`.
3. **Transformer Blocks:** The model contains `L` Pre-LayerNorm Transformer blocks. Each block consists of:
   - Layer Normalization
   - Multi-Head Causal Self-Attention
   - Residual Connection
   - Layer Normalization
   - GELU-based Feed-Forward Network (MLP)
   - Residual Connection
4. **Final Layer Normalization:** Normalizes the final hidden representations.
5. **Language Modeling Head:** Converts hidden representations into vocabulary logits for next-token prediction.

**Weight Tying:** The token embedding and language modeling head share the same weights:

`lm_head.weight = token_embedding.weight`

### 1.2 Stage 1: Approximately 1M-Parameter Models

Vocabulary size directly affects the number of embedding parameters. Therefore, the model dimensions were adjusted for each tokenizer to maintain a comparable parameter budget.

All three baseline models remain within ±0.05% of 1 million trainable parameters.

| Tokenizer | Vocabulary Size | Layers (L) | Model Dimension | Heads | FFN Dimension | Exact Parameters |
|---|---:|---:|---:|---:|---:|---:|
| Character | 100 | 5 | 128 | 4 | 496 | 1,000,240 |
| Word | 10,000 | 4 | 72 | 4 | 320 | 1,000,496 |
| Byte-Level BPE | 8,000 | 4 | 80 | 4 | 380 | 1,000,400 |

This parameter matching helps isolate the effect of tokenization strategy while keeping model capacity approximately constant.

### 1.3 Stage 2: BPE Model Scaling

For the scaling experiments, the BPE tokenizer was kept fixed with a vocabulary size of 8,000.

The model dimensions were progressively increased to study how parameter count influences next-token prediction performance.

| Target Size | Layers (L) | Model Dimension | Heads | FFN Dimension | Exact Parameters |
|---|---:|---:|---:|---:|---:|
| 1M | 4 | 80 | 4 | 380 | 1,000,400 |
| 2M | 5 | 128 | 4 | 487 | 1,999,875 |
| 5M | 5 | 240 | 6 | 784 | 4,999,520 |
| 10M | 6 | 320 | 8 | 1,280 | 9,999,360 |

Keeping the tokenizer unchanged allows us to examine the effect of model scaling without introducing changes in vocabulary or tokenization strategy.

---

## 2. Evaluation Methodology: Bits Per Character (BPC)

### 2.1 Why Do We Use BPC?

Token-level cross-entropy and perplexity depend on vocabulary size and tokenization granularity.

For example, the same word may be represented as:

- Multiple tokens by a Character tokenizer.
- One token by a Word tokenizer.
- One or more subword tokens by a BPE tokenizer.

Therefore, directly comparing token-level perplexity across different tokenizers can be misleading.

To make the comparison fair, we use **Bits Per Character (BPC)**, which measures prediction loss relative to the original text rather than the number of tokens.

### 2.2 BPC Calculation

BPC represents the average negative log-likelihood in bits per original character.

**Formula:**

BPC = Total Negative Log-Likelihood (in nats) / (ln(2) × Total Original Characters)

Where:

- **Total Negative Log-Likelihood:** The sum of the negative log-likelihood contributions from all evaluated predictions.
- **ln(2):** The natural logarithm of 2, used to convert nats into bits.
- **Total Original Characters:** The number of characters in the original evaluated text.

**Interpretation:**

- Lower BPC indicates better character-level predictive performance.
- Higher BPC indicates greater prediction uncertainty.
- BPC enables comparison across Character, Word, and BPE tokenization strategies.

### 2.3 Evaluation Dataset

All tokenizer experiments use the same held-out validation and test datasets.

| Evaluation Split | Number of Stories | Original Characters |
|---|---:|---:|
| Validation | 21,990 | 19,190,318 |
| Test | 89,441 | 80,193,987 |

BPC is calculated using the total negative log-likelihood and the original character count for each evaluation split.

Using identical evaluation data ensures that all models are assessed against the same underlying text.

---

## 3. Summary of Experimental Design

The experimental methodology consists of two stages:

**Stage 1 — Tokenization Comparison**
- Compare Character, Word, and BPE tokenizers.
- Keep the model parameter budget approximately equal at 1M.
- Evaluate performance using BPC on identical validation and test datasets.

**Stage 2 — Model Scaling**
- Keep BPE tokenization fixed.
- Increase GPT model size from 1M to 2M, 5M, and 10M parameters.
- Measure how model capacity affects prediction performance under the fixed training-token budget.

This two-stage design allows us to study the influence of tokenization strategy and model size separately.
