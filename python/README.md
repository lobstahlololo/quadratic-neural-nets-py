# Python port of the quadratic neural net

This directory is a PyTorch port of the C++ implementation in this repository.
It is not a re-interpretation: every layer, the weight buffer layout, the loss,
the optimizer and the schedule are taken from the C++ sources, and
`check_equivalence.py` compiles those sources and compares every intermediate
tensor against the port.

```
python/
  qnn/model.py        the network: QuadraticDense, QuadraticNorm, Attention,
                      TokenEmbedding, QuadraticTransformer (+ flat weight file)
  qnn/tokenizer.py    byte-level BPE (training, encoding, vocabulary file)
  qnn/data.py         streaming windows / batches
  qnn/optim.py        Adam update + per-epoch cosine schedule
  qnn/trainer.py      the training loop
  qnn/generate.py     sampling
  train.py            train a model from a text file
  generate.py         sample from a trained `transformer_weights.bin`
  check_equivalence.py  C++ vs Python comparison (compiles the repo)
  cpp/reference_dump.cpp  the C++ side of that comparison
```

Requires Python 3.10+ and PyTorch (CPU is enough).

## Where each piece comes from

| Python | C++ |
| --- | --- |
| `qnn.model.QuadraticDense` | `Layer::forward` in `model/network.cpp` |
| `qnn.model.QuadraticNorm` | `LearnableLayerNormImpl` in `boilerplate/activations.h` |
| `qnn.model.Attention` | `AttentionForward` in `boilerplate/activations.h` |
| `qnn.model.TokenEmbedding` | `EmbeddingForward` in `boilerplate/activations.h` |
| `qnn.model.QuadraticTransformer` | `documentation/example_transformer.cpp` |
| `QuadraticTransformer.init_xavier` | `xavier_initialisation` in `boilerplate/weight_inits.h` |
| `QuadraticTransformer.load_flat` / `save_flat` | `setupNeuralNetwork` / `save_weights` |
| `qnn.tokenizer` | `train_bpe_vocabulary`, `bpe_tokenize`, `save/load_vocabulary` |
| `qnn.data` | the window loop in `documentation/example_transformer.cpp` |
| `qnn.optim` | `train_adams` in `boilerplate/train_functions.h`, cosine in `train/train.cpp` |
| `qnn.trainer` | `trainScheduler` in `train/train.cpp` |
| `qnn.generate` | `generate_tokens` in `boilerplate/inference.h` |

The details that matter, all reproduced exactly:

* a dense layer is `y = x @ W_lin.T + (x*x) @ W_quad.T + bias`, weights stored
  as `[W_quad][W_lin][bias]`, each `(out, in)`;
* a norm block is that layer plus LayerNorm over features (biased variance,
  `eps = 1e-5`) with `[gamma][beta]` stored after the dense weights;
* attention is one parametric layer of `3 * dim * dim` `[Wq][Wk][Wv]` weights,
  applied as `x @ W` (no transpose, no bias), `1/sqrt(dim)` scale, causal mask
  of `-1e30`, softmax, `attn @ v`; heads run one after another, not in parallel;
* no residual connections and no positional information anywhere;
* gradients are **sum**-reduced cross entropy (`softmax - onehot` per token,
  never divided by the row count) while the reported loss is the C++
  `mean(-log(p_target + 1e-7))`;
* `lr_eff = lr / batch_size`, decoupled weight decay `0.01`, and the
  `W_quad` block alone gets the `0.7` lr/decay scale;
* the schedule is per-epoch cosine, `j` resetting at the start of every epoch;
* `transformer_weights.bin` is the same flat float32 buffer in the same order,
  so either implementation can load the other's file.

## Usage

Train (defaults are `example_transformer.cpp`'s: 128 embedding, 512
feedforward, 4 layers, 4 sequential heads, sequence 128, batch 8, lr 1e-3 ->
1e-5, 100 epochs, BPE vocabulary of 128):

```
python python/train.py --train documentation/heroes_journey.txt --epochs 3
```

Sample from the result:

```
python python/generate.py --weights runs/python/transformer_weights.bin \
    --vocab runs/python/transformer_vocab.txt --prompt "The hero " --tokens 128
```

Train on a large corpus: pass an existing vocabulary (`--vocab`) instead of
retraining BPE, which is the C++ algorithm and therefore `O(tokens x merges)`.

```
python python/train.py --train data/TinyStories/tinystories-train.txt \
    --valid data/TinyStories/tinystories-valid.txt \
    --vocab transformer_vocab.txt --seq 64 --batch 8 \
    --epochs 1 --max-steps-per-epoch 500 --output-dir runs/python_tinystories
```

`--vocab-size`, `--emb`, `--ff`, `--blocks`, `--heads`, `--seq`, `--stride`,
`--batch`, `--lr`, `--min-lr`, `--weight-decay`, `--quad-scale`, `--seed`,
`--steps-per-epoch` and `--max-steps-per-epoch` are all available; `--help`
lists them. The training run writes `metrics.jsonl`, `checkpoint.pt`,
`transformer_weights.bin` and `transformer_vocab.txt`.

## Equivalence with the C++

```
python python/check_equivalence.py
```

This compiles `cpp/reference_dump.cpp` together with `model/network.cpp` and
`math/math.cpp` (with `-DQQ_BLAS_GENERIC` when `cblas.h` is available, without
it otherwise, and with a static libstdc++ so a mismatched DLL cannot shadow the
toolchain), runs one C++ forward pass and compares the port stage by stage.

Measured on this machine:

| configuration | parameters (both sides) | worst stage difference | loss difference |
| --- | --- | --- | --- |
| emb 16, ff 32, 2 layers, 2 heads, seq 8, batch 2, vocabulary 64 | 13,200 | 2.98e-07 | 6.0e-07 |
| emb 32, ff 64, 2 layers, 3 heads, seq 16, batch 3, vocabulary 96 | 55,040 | 3.58e-07 | 4.6e-06 |

Every stage (embedding, each norm, each attention head, each feedforward block,
final norm, output softmax) matches to `~3e-7`, i.e. float32 rounding. Saving
the loaded model back produces a byte-identical weight file, so the buffer
layout matches in both directions.

A smoke test of the whole pipeline on `documentation/heroes_journey.txt`
(emb 32, ff 64, 2 layers, 2 heads, seq 32, batch 4, 40 steps) reaches train loss
4.5307 and generates text with the trained vocabulary, which is the expected
low-quality output at 40 steps.

## A TinyStories run (measured)

Corpus: this repository's `data/TinyStories/` (1.92 GB train, 19.4 MB valid).
The vocabulary was trained once on the first 128 KiB of the train split and
reused with `--vocab`, because BPE training is `O(tokens x merges)` and takes
276 s for that sample already: 384 tokens, 2.53 bytes per token.

```
python python/train.py --train data/TinyStories/tinystories-train.txt \
    --valid data/TinyStories/tinystories-valid.txt --vocab runs/ts_vocab.txt \
    --emb 128 --ff 512 --blocks 4 --heads 4 --seq 64 --batch 8 \
    --epochs 1 --steps-per-epoch 3000 --max-steps-per-epoch 3000 \
    --lr 0.001 --min-lr 0.00001 --output-dir runs/python_tinystories
```

| quantity | value |
| --- | --- |
| parameters | 2,283,776 |
| architecture | `example_transformer.cpp`'s stack: embedding(384, 128), 4 blocks, final norm, output layer — no residual connections, no positional information |
| context / stride / batch | 64 / 32 / 8, i.e. 512 tokens per step |
| optimizer | Adam, lr 1e-3 -> 1e-5 cosine over one epoch, weight decay 0.01, `W_quad` scale 0.7 (`lr_eff = lr/batch_size`) |
| validation | 25 fixed batches = 12,800 tokens |
| hardware | CPU only, PyTorch 2.13.0, Python 3.14.7 |

| run | steps | train loss | validation loss | runtime |
| --- | --- | --- | --- | --- |
| untrained | 0 | - | 5.951 (= ln 384, uniform over the vocabulary) | - |
| lr 1e-3, the C++ default | 4,000 | 5.476 | 5.470 | 912 s |
| lr 1e-2 | 3,000 | 5.452 | 5.479 | 1,710 s |

Both runs learn roughly 0.48 nats — the unigram statistics of the corpus — and
then stop, and a ten times larger learning rate stops in the same place. That
floor belongs to the reference architecture, not to the port:

* **The port can fit.** A learnable corpus (`b"0123456789" * 400`, where the
  window's tokens determine the next one) drops from 5.95 to **0.648** in 150
  steps at lr 0.01, so the gradients, the sum-reduced cross entropy and the
  Adam update are wired correctly. Gradients reach every one of the 53 weight
  tensors, and one step moves each of them by about `lr_eff`.
* **The port can overfit.** 20 KB of TinyStories repeated for 348 steps gives
  5.472 at lr 1e-3, 5.412 at 2e-2 and 5.417 at 5e-2 — a plateau that a larger
  step size does not break.
* **Why.** Attention here has no positional information: `scores = q @ k.T`
  comes from token content alone, so the output at a position is a
  content-weighted average of the preceding tokens and nothing can tell the
  model *which* token came last. The model therefore predicts the next token
  from the multiset of the window, which carries only unigram-level evidence
  about it — about 5.4 nats on this corpus. Sequencing information would need
  positional embeddings or a recurrence, and neither is in the C++ reference
  (the section below adds them as an opt-in and measures the difference).

Sampled from the lr 1e-3 weights (temperature 1, prompt `One day, the little girl`):

```
One day, the little girlver ed to drgoke fof with abhing letttven t wasaingI was
very leCs ciLilplaybeke uotickybthe nsrtclemaed w. He they and little girl om gp
and o. om N at3. t d a mkhappght He . . She ve icce. robig L Ltosaid ged to bown
thher with it oum. She ughbeand Shave n streslooked hrefriend,thonthe v,
```

Real words and fragments of TinyStories phrasing appear, but there is no
sentence structure to sample — which is what the loss floor predicts.

## The reference architecture: residuals + RoPE (measured)

`example_transformer.cpp` is a toy: no residual connections and no positional
information. The upstream project's README credits its own results — 2.65
validation loss on TinyStories with a 120k model, 62% BLiMP on BabyLM — to a
different implementation described as "exactly the same as a transformer just
with squarewise FFN": a real transformer whose feedforward block is
`QuadraticDense -> GELU -> QuadraticDense`. Nothing in this repository's C++ can
express that: `boilerplate/activations.h` has a `Residual` hook, but there is no
attention-position code anywhere.

`qnn/lm.py` adds that model as an opt-in. `--arch lm` selects it, `--linear`
freezes `W_quad` at zero for the linear-FFN baseline the project compares
against:

```
tokens -> embedding
       -> 4 x [ LayerNorm -> causal self-attention (RoPE) -> + x ]
              [ LayerNorm -> QuadraticDense(->ff) -> GELU
                           -> QuadraticDense(->dim) -> + x ]
       -> LayerNorm -> QuadraticDense(->vocab)
```

```
python python/train.py --arch lm --train data/TinyStories/tinystories-train.txt \
    --valid data/TinyStories/tinystories-valid.txt --vocab runs/ts_vocab.txt \
    --seq 64 --batch 8 --epochs 1 --steps-per-epoch 3000 --max-steps-per-epoch 3000 \
    --output-dir runs/lm_ts_q
```

Same corpus, tokenizer, sequence (64), batch (8), optimizer and step count as
the run above:

| model | parameters | steps | train loss | val loss | nats/byte | bits/byte |
| --- | --- | --- | --- | --- | --- | --- |
| faithful stack | 2,283,776 | 4,000 | 5.476 | 5.470 | 2.173 | 3.134 |
| pre-norm + RoPE, quadratic FFN | 1,463,424 | 3,000 | 4.366 | **3.803** | 1.510 | **2.179** |
| pre-norm + RoPE, linear FFN | 939,136 | 3,000 | 4.440 | 3.856 | 1.531 | 2.209 |

So the missing ingredients, not the quadratic layer, were what capped the earlier
runs: the same data drops from 5.470 to 3.803 nats/token (3.13 to 2.18
bits/byte) with *fewer* steps and 36% fewer parameters. Against the previous
experiments in this repository (character tokenizer, best 3.081 nats/char =
4.45 bits/byte) that is 2.0 bits/byte better. The quadratic FFN also edges out
its linear baseline there (0.053 nats/token), but that comparison is not
parameter-matched — the quadratic model has 1.56x the parameters. See the duel
below for what happens when the budget is held equal.

Sampled from the quadratic model (temperature 1, prompt `One day, the little girl`):

```
One day, the little girll her friendrn and Senthe me slete and ven but it was
saysurpCigo was a ter beitud her to his babalskecled and w. He near! .
<|endoftext|>
gretinger sh. He 3to shina mkinght Lucke, way drowen! Letsaid to ful bown they h
and cond, and made can Sarafintrk in the reat," Iout and she
```

Still not fluent — 3,000 steps is 5.2 MB of corpus and the vocabulary was
learned from a 128 KiB sample — but real words, punctuation and TinyStories
phrasing now come back, which the faithful stack never produced at any budget.

## Quadratic vs linear FFN at matched parameters (measured)

The run above compares a quadratic FFN against a linear one at equal steps, but
the quadratic model pays for `W_quad` twice, so it has 1.56x the parameters. To
see whether the squarewise layer itself buys anything, the two arms are matched
on trainable parameters instead: growing the linear FFN to twice the hidden
width exactly compensates for the frozen quadratic blocks.

```
# quadratic: 124,096 parameters
--arch lm          --emb 48 --ff 128 --blocks 2 --heads 2
# linear, size-matched: 124,352 parameters
--arch lm --linear --emb 48 --ff 256 --blocks 2 --heads 2
# linear, equal width (20% fewer parameters), a control
--arch lm --linear --emb 48 --ff 128 --blocks 2 --heads 2
```

Three seeds each, 3,000 steps, everything else identical (vocab 384, seq 64,
batch 8, lr 1e-3 cosine, 5.2 MB corpus):

| model | parameters | val loss per seed | mean | sd | bits/byte |
| --- | --- | --- | --- | --- | --- |
| quadratic FFN | 124,096 | 4.940 / 4.915 / 4.932 | 4.9293 | 0.013 | 2.825 |
| linear FFN, size-matched | 124,352 | 4.895 / 4.841 / 4.805 | **4.8471** | 0.045 | **2.777** |
| linear FFN, equal width | 99,520 | 5.018 | — | — | 2.875 |

The honest reading: **at this size the quadratic layer buys nothing.** It beats
the equal-width linear model (4.929 vs 5.018) — the parameter count again — and
loses to the size-matched linear model by 0.082 nats/token, with every quadratic
seed worse than every linear seed. Wall clock is a wash (163 s vs 149 s mean).

This does not refute the reference project, whose 120k TinyStories model and
BLiMP result we have not reproduced: 3,000 steps over a 384-token vocabulary
learned from 128 KiB is far too little data and training to separate the two
architectures. What it does establish is that the 5.47 -> 3.80 improvement above
came from residuals, pre-norm, RoPE and GELU, not from `W_quad`.

Measurement note: the trainer validates on the first 25 batches by default
(12,800 predicted tokens), whose standard error is +-0.022/token — the same order
as the gap being measured. Re-scoring all seven checkpoints over 300 batches
gives quadratic 4.8762 and size-matched linear 4.7969, i.e. -0.0793 against
-0.0822 on the 25-batch prefix, so the gap is not an artefact of that prefix.
The quadratic arm is also the more stable one (seed sd 0.012 vs 0.045).

## Deliberate differences from the C++

1. **Initialisation stream.** `init_xavier` draws `U(-b, b)` for every tensor in
   the C++ order with the C++ bounds, but from a PyTorch generator instead of
   `rand()`, so the sequence differs. Use `--init-weights` or a saved
   `transformer_weights.bin` when the exact weights matter.
2. **Generation position.** `generate_tokens` pads a short prompt with token 0
   up to the context window and then samples from that padding position; the
   port samples from the last real token. Everything else about generation
   (causal forward, sampling, sliding window) is the same.
3. **Vocabulary ids.** The C++ hands out ids in `unordered_map` iteration order;
   the port assigns them in first-appearance / merge order, which is
   deterministic. Only the token <-> id mapping matters to the model.
4. **Vocabulary file.** The C++ writes `token id` separated by a space and its
   loader splits on the first space, so it cannot read back its own file when a
   token contains a space (the shipped `transformer_vocab.txt` does). The port
   splits on the last space and additionally escapes `\`, newline and carriage
   return as `\\`, `\n`, `\r`, which no line-based vocabulary file could
   otherwise hold. Files without those tokens are byte-compatible with the C++.
5. **Fixed-length batches.** The C++ network accepts per-sequence lengths; the
   trainer always uses one length, and so does the port.
6. **Numerics.** float32 everywhere, with PyTorch's accumulation order instead
   of the C++ matmul loops, hence the ~1e-7 differences above.
