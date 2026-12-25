# Quadratic Feedforward Layers in Small Language Models: A Parameter-Matched Study and Engineering Report

**Author:** Quadratic Neural Net Experiments repository
**Date:** December 2026
**Code:** `python/` directory of this repository (PyTorch port, byte-compatible with the C++ reference stack)

---

## Abstract

We test whether replacing the linear feedforward network (FFN) of a transformer
with a quadratic layer, `y = x W_lin^T + (x*x) W_quad^T + b`, improves
small-scale language modelling at equal parameter count. We first reproduce
the reference C++ "quadratic transformer" in PyTorch and verify it stage by
stage against the original code (worst difference 3·10⁻⁷). We find that the
reference stack is architecturally capped: it lacks positional information and
residual connections, and its validation loss converges to that of a unigram
model (3.0818 vs 3.0833 nats/char), with no context sensitivity. Adding a
position table or a relative-position bias does not fix it. Adding standard
transformer components (pre-norm, residuals, RoPE, GELU) lowers validation loss
from 5.470 to 3.803 nats/token with fewer steps and 36% fewer parameters.

At matched parameter budget (≈124k) a diagonal quadratic FFN loses to a linear
FFN when trained at the same learning rate (3.108 vs 3.056 nats). However,
a quadratic term only in the up-projection (`QuadraticDense -> GELU -> Linear`,
`--quad-form up`, 123,988 parameters) beats the matched linear model on three
seeds: mean validation loss 3.0358 vs 3.0741 (25 batches) and 3.0137 vs 3.0463
(300 batches), with every quadratic seed better than every linear seed and a
smaller seed spread (0.007 vs 0.027). We also reproduce the reference project's
TinyStories and BabyLM headline numbers. We reach or beat its claimed
TinyStories losses, but not its claimed 62% BLiMP accuracy: our best model
reaches 54.04%. All runs use a 384-token BPE vocabulary; this is a likely
weakness. Code, configs and commands are released.

---

## 1. Introduction

The standard transformer FFN is two linear layers with a nonlinearity
(Vaswani et al., 2017). A quadratic layer adds a term proportional to the
square of the input. The reference project in this repository asks whether this
term helps language models and reports two headline results: a 120k-parameter
quadratic model at 2.65 validation loss on TinyStories against a 1M linear
model at 2.39, and 62% BLiMP accuracy for a 5-layer 1M quadratic model trained
on BabyLM strict-small.

These claims are hard to evaluate as published. The training script, tokenizer
and validation slice are not released, and the two headline numbers are not
parameter-matched. This paper does three things:

1. It gives a reproducible PyTorch port of the reference C++ stack, verified
   against the original at the tensor level.
2. It diagnoses why the reference stack fails as a language model and
   separates the effect of the architecture from the effect of the quadratic
   layer.
3. It tests the quadratic FFN at matched parameters, sweeps its placement
   within the FFN, and reproduces the larger TinyStories and BabyLM runs.

**Summary of findings**

- The reference C++ stack is a context-free unigram predictor because it has no
  positional information. The quadratic layer is not the cause.
- Standard modernization (pre-norm, residuals, RoPE, GELU) fixes the loss floor.
- At matched parameters, the diagonal quadratic FFN loses to linear.
- Moving the quadratic term to the up-projection only (`up` form) makes the
  quadratic FFN win at matched parameters: −0.033 to −0.038 nats, consistent
  across seeds and validation subsets.
- The TinyStories claims are reached or beaten; the 62% BLiMP claim is not
  reproduced (best: 54.04%).

---

## 2. Related Work

- **Transformer and positional encoding:** Vaswani et al. (2017); RoPE (Su et
  al., 2021, arXiv:2104.09864).
- **Quadratic neurons:** the `y = xW + (x*x)W_q` layer is the squarewise
  feedforward form used by the reference project. Gated and bilinear variants
  have a longer history; here we compare diagonal (`x*x`), single-layer
  quadratic, and gated forms directly.
- **Training recipes:** AdamW (Loshchilov & Hutter, 2019, arXiv:1711.05101);
  GELU (Hendrycks & Gimpel, 2016, arXiv:1606.08415); byte-level BPE (Sennrich
  et al., 2016, arXiv:1508.07909).
- **Small-model corpora and benchmarks:** TinyStories (Eldan & Li, 2023,
  arXiv:2305.07759); BabyLM strict-small (Warstadt et al., 2023,
  arXiv:2301.11796); BLiMP minimal-pair acceptability (Warstadt et al., 2020,
  arXiv:1912.00582).

---

## 3. Methodology

### 3.1 Quadratic dense layer

All quadratic models use the layer

```
y = x W_lin^T + (x * x) W_quad^T + b
```

with elementwise square. The linear layer is the special case `W_quad = 0`.
In the baseline arm we set `W_quad` to zero and freeze it (`--linear`), so both
arms share one code path. Weights are initialised uniformly with the Xavier
bound; LayerNorm parameters start at weight 1, bias 0.

### 3.2 Models

**Faithful stack (`--arch faithful`).** Exact port of
`documentation/example_transformer.cpp`: embedding → 4 blocks of
`QuadraticNorm → 4 sequential single-head attentions → QuadraticNorm →
QuadraticDense → ReLU → QuadraticDense` → final norm → output layer. It has no
residual connections and no positional information. The flat float32 weight
file `transformer_weights.bin` is byte-compatible in both directions.

**Language-model stack (`--arch lm`).** A standard pre-norm transformer:

```
tokens -> embedding
       -> blocks x [ LayerNorm -> causal self-attention (RoPE, parallel heads) -> + x ]
                   [ LayerNorm -> QuadraticDense(->ff) -> GELU
                                -> QuadraticDense(->dim) -> + x ]
       -> LayerNorm -> QuadraticDense(->vocab)
```

The quadratic FFN has five forms:

| form | FFN |
| --- | --- |
| `diagonal` (upstream) | `QuadraticDense -> GELU -> QuadraticDense` |
| `up` | `QuadraticDense -> GELU -> Linear` |
| `down` | `Linear -> GELU -> QuadraticDense` |
| `gated` | `down(up(x) * gate(x))`, three linear maps |
| `gated_gelu` | as `gated`, with GELU on the product |

`up` and `down` need 4/3 the hidden width of `diagonal` at the same parameter
count, because only one dense layer pays for `W_quad`.

### 3.3 Port verification (equivalence check)

`python/check_equivalence.py` compiles the C++ sources into
`python/cpp/reference_dump.cpp`, runs one forward pass, and compares every
intermediate tensor. Two configurations were tested:

| configuration | parameters | worst stage difference | loss difference |
| --- | --- | --- | --- |
| emb 16, ff 32, 2 layers, 2 heads, seq 8, batch 2, vocab 64 | 13,200 | 2.98·10⁻⁷ | 6.0·10⁻⁷ |
| emb 32, ff 64, 2 layers, 3 heads, seq 16, batch 3, vocab 96 | 55,040 | 3.58·10⁻⁷ | 4.6·10⁻⁶ |

Every stage matches to about 3·10⁻⁷ (float32 rounding), and saving a loaded
model back produces a byte-identical weight file.

### 3.4 Data and tokenizer

- **TinyStories** (Eldan & Li, 2023). Small-corpus experiments use 5.2 MB of
  the train split. The large run uses the first 150 MB
  (60,392,694 tokens) with dev on 100 validation batches (409,600 tokens).
- **BabyLM strict-small** (Warstadt et al., 2023): 54.6 MB train, 52.0 MB dev.
  The 6-epoch run uses 28,795,607 tokens per epoch (173M total).
- **BLiMP** (Warstadt et al., 2020): all 67,000 minimal pairs, all 67
  paradigms. A sentence's score is its total log-probability; the higher-scoring
  sentence is chosen. Ties count as wrong. Chance is 50%.
- **Tokenizer:** byte-level BPE, 384 tokens, trained once on the first 128 KiB
  of the TinyStories train split and reused for all runs. This is 2.53 bytes
  per token. We treat it as a constant and note it as a limitation.

### 3.5 Training

All models use Adam with a cosine learning-rate schedule, weight decay where
stated, and early stopping of place (fixed step budgets). Three settings appear:

- **Duel setting:** sequence 64, stride 32, batch 8, 3,000 steps, one epoch,
  lr 0.024, `quad-scale 1.0`, validation on 25 fixed batches (12,800 tokens),
  re-scored on 300 batches. Seeds 1, 2, 3.
- **Large-run setting:** CUDA, sequence 64, stride 64, batch 64, lr 0.008,
  min-lr 0.00008, weight decay 0, `max-valid-batches 100`.
  Note `lr/batch = 1.25·10⁻⁴` matches the C++ default `0.001/8`.
- **Faithful C++ stack:** sequence 64, stride 32, batch 8, AdamW lr 0.001 →
  1e-5, weight decay 0.01, `W_quad` scale 0.7. Validation on 256 fixed
  batches (131,072 tokens).

Effective Adam step is `lr / batch`. In the port, gradients use sum-reduced
cross entropy (the C++ behaviour) and the reported loss is
`mean(-log(p_target + 1e-7))`.

### 3.6 Hardware

Windows, Intel i7-14650HX CPU, NVIDIA RTX 4070 Laptop GPU, Python 3.14.7,
PyTorch 2.13.0. CPU-only runs are marked as such; all others use the GPU.

---

## 4. Results

### 4.1 The faithful C++ stack is a unigram model

Character-tokenised TinyStories (243-token char vocabulary, 2,229,491
parameters). Before training, validation loss is 5.4939 = ln 243.

| experiment | change | steps | val loss (nats/char) | val ppl | time |
| --- | --- | --- | --- | --- | --- |
| 001 | baseline | 500 | 3.198449 | 24.495 | 202.7 s + 338 s preprocessing |
| 002 | continue 001 | 5,000 | 3.080766 | 21.775 | 1,851.2 s |
| 004 | + learned absolute position (8,192 params) | 5,000 | 3.080733 | 21.774 | — |
| 005 | + relative position bias per head (2,032 params) | 5,000 | 3.0808 | 21.775 | — |

Experiment 003 compares the trained model (step 5,000) with n-gram baselines:

| model | loss (nats/char) | top-1 accuracy |
| --- | --- | --- |
| experiment 002, step 5,000 | 3.0818 | 19.04% |
| unigram baseline | 3.0833 | 19.04% |
| bigram baseline | 2.2980 | 31.21% |
| trigram baseline | 1.6408 | 47.00% |

At every validation position the argmax is the space character. Each position's
prediction equals the average prediction (KL 0.0000 nats), and attention rows
are uniform (entropy 4.1589 = ln 64). The model has no positional information,
so it predicts from the multiset of preceding tokens, which carries only
unigram evidence.

Both positional fixes fail. Experiment 004's position table is erased by the
first normalization: zeroing it or scaling it by 100 changes logits by about
10⁻⁵. Experiment 005's relative bias reaches only mean |bias| 0.00026 (max
0.0039). Context-sensitivity probes remain at zero in both.

The C++ stack has a second, independent symptom on the BPE data: with the
384-token vocabulary, lr 0.001 reaches 5.470 validation and lr 0.01 reaches
5.479 after 3,000 steps (both ≈ the unigram floor for that vocabulary). The
port itself fits a learnable synthetic corpus (`b"0123456789" * 400`) from
5.95 to 0.648 in 150 steps, so the floor is in the architecture, not the port.

**Verdict.** The missing positional information, and more generally the absence
of standard transformer components, is the real limit of the reference stack.

### 4.2 Adding standard components fixes the floor

Same 5.2 MB corpus, 384-token BPE vocabulary, sequence 64, batch 8, 3,000
steps:

| model | parameters | steps | train loss | val loss | bits/byte |
| --- | --- | --- | --- | --- | --- |
| faithful C++ stack | 2,283,776 | 4,000 | 5.476 | 5.470 | 3.134 |
| pre-norm + RoPE, quadratic FFN | 1,463,424 | 3,000 | 4.366 | **3.803** | 2.179 |
| pre-norm + RoPE, linear FFN | 939,136 | 3,000 | 4.440 | 3.856 | 2.209 |

The modernized model reaches 3.803 with fewer steps and 36% fewer parameters
than the faithful stack. This is an architectural effect, not a quadratic one,
because the linear baseline reaches nearly the same loss. Sampled text also
changes from character soup to words, punctuation and TinyStories phrasing.

### 4.3 The parameter-matched duel

The comparison above is not parameter-matched: the diagonal quadratic FFN pays
for `W_quad` twice. We match trainable parameters by doubling the linear FFN
width (ff 256 vs ff 128). All runs: 3,000 steps, lr 0.024, sequence 64,
stride 32, batch 8, weight decay 0.01, validation on 25 batches.

**Learning-rate sweep (seed 1):** at lr 0.001 both arms are far from
converged (4.93 quadratic vs 4.85 linear). The best base lr is 0.024–0.032 for
both. At lr 0.032 with `--quad-scale 1.0`:

| model | parameters | lr | val loss per seed | mean | sd |
| --- | --- | --- | --- | --- | --- |
| diagonal quadratic (ff 128) | 124,096 | 0.032 | 3.086 / 3.100 / 3.137 | 3.1078 | 0.026 |
| linear (ff 256) | 124,352 | 0.032 | 3.051 / 3.048 / 3.069 | 3.0560 | 0.011 |

The diagonal form still loses by 0.052 nats. Longer training does not fix it:
at 12,000 steps, lr 0.024, seed 1, diagonal reaches 2.529 against 2.465 for
linear. Other shapes at the same budget (emb 40/56, 3 blocks, 4 heads) are all
worse for the diagonal form.

**Moving the quadratic term to one layer.** Seed 1, lr 0.024, 25-batch
validation:

| FFN form | ff | parameters | val loss |
| --- | --- | --- | --- |
| diagonal | 128 | 124,096 | 3.126 |
| down only | 170 | 123,988 | 3.081 |
| gated | 170 | 124,328 | 3.067 |
| gated_gelu | 170 | 124,328 | 3.059 |
| **up only** | 170 | 123,988 | **3.032** |
| linear baseline | 256 | 124,352 | 3.056 |

The `up` form wins because the linear down layer frees parameter budget for
hidden width 170 instead of 128.

**Three-seed confirmation (lr 0.024, all other settings equal):**

| model | parameters | val loss per seed (25 batches) | mean | sd | 300-batch rescore |
| --- | --- | --- | --- | --- | --- |
| quadratic FFN, up form | 123,988 | 3.032 / 3.029 / 3.046 | **3.0358** | 0.007 | **3.0137** |
| linear FFN, size-matched | 124,352 | 3.055 / 3.054 / 3.113 | 3.0741 | 0.027 | 3.0463 |

300-batch per-seed scores: quadratic 3.0102 / 3.0117 / 3.0192; linear 3.0363 /
3.0338 / 3.0688. Every quadratic seed beats every linear seed, and the
quadratic arm has the smaller seed spread.

**Hardware/port caveats.** Optimizer settings, tokenizer and validation subset
are identical between arms; the only difference is the FFN.
`quad-scale 0.5 / 1.0 / 2.0` gives 3.095 / 3.032 / 3.035 for the `up` form,
and lr 0.016 / 0.032 gives 3.149 / 3.030, so lr 0.024 with scale 1.0 is near
the optimum.

### 4.4 Larger TinyStories runs

First 150 MB of TinyStories; both arms: batch 64, lr 0.008, weight decay 0,
sequence/stride 64, dev on 100 batches (409,600 tokens).

| model | parameters | data / steps | dev loss | reference claim |
| --- | --- | --- | --- | --- |
| quadratic FFN (emb 48, ff 128, 2 blocks) | 124,096 | 3 epochs, 181.2M tokens, 44,232 steps, 1,321 s | **2.552** | 2.65 |
| linear FFN (emb 128, ff 512, 4 blocks) | 939,136 | 1 epoch, 60.4M tokens, 14,744 steps, 710 s | **2.207** | 2.39 |

Both claimed losses are reached or beaten. The gap has the same shape as the
claim: the ~1M linear model beats the 124k quadratic model by 0.35 nats. The
numbers are not fully comparable to the claim because the tokenizer,
validation slice and training budget of the original runs are not published.

### 4.5 BabyLM and BLiMP

BabyLM strict-small, 384-token vocabulary.

- `lm_by_q`: emb 128, ff 512, 4 blocks, 4 heads, 1,463,424 parameters,
  10,000 steps, batch 8, lr 1e-3, 5.12M tokens, 1,926 s on CPU. Train loss
  3.160, dev loss 3.494, BLiMP 53.04%.
- `lm_by_q_1m5l`: 5 blocks, emb 112, ff 280, 4 heads, **1,011,912
  parameters**, 6 epochs, 42,180 steps, 173M tokens, batch 64, lr 0.008 →
  0.00008 cosine, 2,573 s on GPU. Final train loss 2.677.

Dev loss per epoch (`lm_by_q_1m5l`):

| epoch | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| dev loss | 4.1717 | 3.9185 | 3.8264 | 3.7573 | 3.6963 | 3.6418 |

BLiMP results (all 67,000 pairs):

| model | parameters | BLiMP micro | BLiMP macro | correct | ties | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| quadratic FFN, TinyStories, 3,000 steps | 1,463,424 | 51.92% | 51.92% | 34,786 | 7 | 160.4 s |
| linear FFN, TinyStories, 3,000 steps | 939,136 | 51.77% | 51.77% | 34,687 | 7 | 201.0 s |
| quadratic FFN, BabyLM 10M, 10,000 steps | 1,463,424 | 53.04% | 53.04% | 35,536 | 7 | 260.1 s |
| quadratic FFN, BabyLM strict-small, 6 epochs | 1,011,912 | **54.04%** | **54.04%** | 36,209 | 7 | 166.6 s |

The reference project claims 62% BLiMP for a 5-layer 1M quadratic model
trained 6 epochs on BabyLM strict-small, and mentions a RoPE bug whose code is
not published. We reach **54.04%**, so that claim is **not reproduced**. The
TinyStories models are only ~2 points above chance and were trained on 5.2 MB
with a 384-token vocabulary, so they say little about the architecture.

---

## 5. Discussion

**Why the faithful stack failed.** Without positional information, attention
can only weight tokens by content. The model predicts the next token from the
multiset of the window, which is enough only for unigram statistics. This
diagnosis is confirmed by the KL=0, uniform-attention and unigram-loss
measurements. A position table at the input is erased by normalization; a
relative bias before the softmax is too small to matter at this budget.

**Why the quadratic FFN needs the right shape.** The diagonal form pays for two
`W_quad` matrices. At a fixed ≈124k budget that leaves the FFN narrower
(ff 128 vs ff 256). Under ordinary and long budgets, the width loss outweighs
the benefit of two quadratic terms. Putting the quadratic term only in the up
layer keeps one quadratic matrix and restores the width (ff 170), and this
shape outperforms both the matched linear model and the diagonal quadratic
model on all three seeds. Within the tested shapes, `up` is the best choice;
`gated_gelu` is second.

**On reproducibility of the reference claims.** The TinyStories validation
losses are reachable, but the claim is not parameter-matched and depends on
unpublished choices (tokenizer, validation slice, budget). The 62% BLiMP
figure remains unexplained by our best reproduction.

---

## 6. Threats to Validity and Limitations

- **Tokenizer.** All runs use one 384-token BPE vocabulary trained on 128 KiB
  of TinyStories. This is small for language modelling and likely lowers BLiMP
  and increases loss for every model. A larger vocabulary could change absolute
  numbers, though the matched duel compares arms under the same vocabulary.
- **Small-scale.** The parameter-matched duel is at ≈124k parameters and 5.2 MB
  of data. The result may not transfer to larger models or budgets.
- **Seed count.** The decisive comparison uses three seeds. Larger seed counts
  would tighten the estimate.
- **No statistical test.** We report means and standard deviations; every
  quadratic seed is below every linear seed, but we did not run a formal
  significance test.
- **Validation subset.** The duel uses 25 fixed batches; the 300-batch rescore
  gives the same ordering and a slightly smaller gap (-0.033 vs -0.038 nats).
- **Port differences.** The port differs from the C++ in the random stream for
  initialisation, vocabulary ids, escape sequences in the vocabulary file, and
  generation position. None of these affect training equivalence, which is
  checked to float32 rounding.
- **Hardware.** Results were measured on one machine; wall-clock times are not
  comparable across CPU and GPU runs.

---

## 7. Conclusion

The reference quadratic transformer's poor language modelling comes from its
missing transformer components, not from its quadratic layer. Once pre-norm,
residual connections, RoPE and GELU are added, the quadratic FFN becomes
testable at matched parameters. In that setting the diagonal (double-quadratic)
FFN loses, but a quadratic up-projection only (`QuadraticDense -> GELU ->
Linear`) wins consistently over the matched linear baseline by about 0.03–0.04
nats at ≈124k parameters. The TinyStories headline numbers are reproducible;
the 62% BLiMP claim is not. A larger shared tokenizer and larger-scale
experiments are the next steps.

---

## 8. Reproducibility

### Environment

Python 3.10+, PyTorch, and a C++ compiler for the equivalence check. CUDA is
optional and speeds training and BLiMP.

### Key commands

```bash
# 1. Verify the PyTorch port against the C++ stack
python python/check_equivalence.py

# 2. Parameter-matched duel: quadratic up form (123,988 params)
python python/train.py --arch lm --quad-form up --emb 48 --ff 170 --blocks 2 --heads 2 \
    --train data/TinyStories/tinystories-train.txt \
    --valid data/TinyStories/tinystories-valid.txt --vocab runs/ts_vocab.txt \
    --seq 64 --stride 32 --batch 8 --epochs 1 --steps-per-epoch 3000 \
    --max-steps-per-epoch 3000 --lr 0.024 --quad-scale 1.0 --max-valid-batches 25 \
    --output-dir runs/form_up

# 3. Linear baseline (124,352 params)
python python/train.py --arch lm --linear --emb 48 --ff 256 --blocks 2 --heads 2 \
    --train data/TinyStories/tinystories-train.txt \
    --valid data/TinyStories/tinystories-valid.txt --vocab runs/ts_vocab.txt \
    --seq 64 --stride 32 --batch 8 --epochs 1 --steps-per-epoch 3000 \
    --max-steps-per-epoch 3000 --lr 0.024 --max-valid-batches 25 \
    --output-dir runs/l256_lr24

# 4. BabyLM 5-layer 1.01M model, 6 epochs
python python/train.py --arch lm --train data/babylm/babylm_10m_train.txt \
    --valid data/babylm/babylm_10m_dev.txt --vocab runs/ts_vocab.txt \
    --emb 112 --ff 280 --blocks 5 --heads 4 --seq 64 --stride 64 --batch 64 \
    --epochs 6 --lr 0.008 --min-lr 0.00008 --weight-decay 0 --device cuda \
    --max-valid-batches 100 --output-dir runs/lm_by_q_1m5l

# 5. BLiMP evaluation
python python/blimp.py --arch lm --weights runs/lm_by_q_1m5l/transformer_weights.bin \
    --vocab runs/lm_by_q_1m5l/transformer_vocab.txt --emb 112 --ff 280 --blocks 5 \
    --heads 4 --batch 64 --device cuda --output runs/blimp_lm_by_q_1m5l.json
```

Data under `data/` and runs under `runs/` are not tracked. All run logs,
metrics and BLiMP outputs were written to `runs/` on the measurement machine.
The detailed per-run configuration and additional sweep tables are in
`README.md` and `python/README.md`.

---

## References

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N.,
  Kaiser, Ł., Polosukhin, I. (2017). Attention Is All You Need. NeurIPS.
  arXiv:1706.03762.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., Liu, Y. (2021). RoFormer:
  Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864.
- Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization.
  ICLR. arXiv:1711.05101.
- Hendrycks, D., Gimpel, K. (2016). Gaussian Error Linear Units (GELUs).
  arXiv:1606.08415.
- Sennrich, R., Haddow, B., Birch, A. (2016). Neural Machine Translation of
  Rare Words with Subword Units. ACL. arXiv:1508.07909.
- Eldan, R., Li, Y. (2023). TinyStories: How Small Can Language Models Be and
  Still Speak Coherent English? arXiv:2305.07759.
- Warstadt, A., et al. (2023). Findings of the BabyLM Challenge: Sample-Efficient
  Pretraining on Developmentally Plausible Corpora. arXiv:2301.11796.
- Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F.,
  Bowman, S. R. (2020). BLiMP: The Benchmark of Linguistic Minimal Pairs for
  English. TACL. arXiv:1912.00582.
