# Side quest: tokenizers beyond text

After [working through BPE](02-tokenizer.md#how-bpe-works), my question was: if you built a foundation model for something other than text, like **tabular data** or a **large driving model**, what plays the role of the tokenizer?

*This page covers general approaches in the field, not any specific company's internal design.*

## What a tokenizer actually does

My nanochat BPE tokenizer handles four things:

1. **The unit:** what counts as one token (in text, a piece of a word).
2. **The vocabulary:** a fixed set of possibilities that each have an ID, so the model can look up an embedding for each one (my 2,048 tokens).
3. **The compression trade-off:** more merges mean shorter sequences but bigger embedding tables ([vocabulary size is the dial](02-tokenizer.md#vocabulary-size-is-the-dial)).
4. **Position:** a way to tell the model where each token sits (rotary embeddings in nanochat).

For text, one algorithm handles all four, and it's lossless. For other data, these jobs usually split apart.

**The key difference: inputs don't need to be discrete.** A model can take a continuous vector as input directly. A vocabulary only becomes necessary when you want the model to **predict** tokens with a softmax over a fixed set, the way an LLM predicts the next word.

## Tabular data

**The unit is usually a cell:** a value together with the column it belongs to.

- **Numeric values** are either projected directly (the value times a learned vector), or **bucketed into quantile bins**. Bucketing gives a small vocabulary per column, which is the closest tabular equivalent of BPE.
- **Categorical values** get a lookup table per category, much like nanochat's `wte`.
- **Column identity takes the place of position.** Column order is arbitrary, and rows are a set rather than a sequence, so there's no "position 0, 1, 2" as in text. Each cell's embedding gets a column embedding added to it.
- **Sharing a vocabulary across tables:** every table has different columns. Models meant to work across many tables often build the column embedding by running the **column name** through a text model, so `income` and `annual_salary` end up near each other. CARTE (Kim et al., 2024) and TabPFN (Hollmann et al., 2025) are well-known examples in this area.
- **The tempting shortcut is to serialize the table as text** ("age is 42, income is 85000…") and use an LLM tokenizer. It works, but numbers tokenize badly. My tokenizer turns `12345` into `12` `34` `5` and `99` into `9` `9` (see [step 1](01-training-data.md#22-splitting-text-into-pieces)), so the model has to learn arithmetic over fragments of digits.

## A driving model

Driving models take several input streams, and each one gets its own tokenizer:

| Input | Typical "tokenizer" | Closest text equivalent |
|---|---|---|
| **Camera images / video** | Cut each frame into patches (e.g. 16×16 pixels) and project each patch to a vector (ViT-style). For video, patches span several frames. | Splitting text into chunks, but with continuous vectors and no vocabulary |
| **Multiple cameras** | Often combined into one **bird's-eye-view grid** around the car, where each grid cell is a token | Merging separate streams into one shared space |
| **Too many tokens** | A learned compressor turns thousands of patches into a few hundred tokens (Perceiver-style learned queries) | The compression trade-off that vocabulary size controls in BPE |
| **Other cars, pedestrians, lanes** | One token per detected object (position, velocity, class) and one per map line segment | Grouping meaningful units into single tokens |
| **Ego state** (speed, steering) | A small network projects the numbers to a vector | — |
| **Position** | Encodings over camera, x, y and time | RoPE extended from 1D to 3D/4D |

### Discrete vocabularies come back when the model has to generate

- **Learned image codebooks (VQ-VAE).** An autoencoder learns a codebook of, say, 8,192 entries, and each image patch is replaced by the ID of its nearest entry. This is BPE's closest relative: a fixed vocabulary learned from data that compresses the input. The differences are that it's learned by gradient descent on reconstruction error instead of by counting pairs, and it's lossy. Driving "world models" such as Wayve's GAIA-1 use image tokens like these to predict future video frames token by token, the way an LLM predicts text.
- **Action and trajectory tokens.** To predict what the car should *do*, continuous controls are discretized:
  - **Bin each action dimension.** RT-2 used 256 bins per dimension for robot actions.
  - **Cluster real trajectories** into a vocabulary of motion primitives. Waymo's MotionLM treats motion as a sequence of discrete motion tokens.
  - **Literally BPE.** Physical Intelligence's **FAST** tokenizer compresses action sequences with a frequency transform (DCT) and then **runs BPE on the result**. It's the same merge-the-most-frequent-pair algorithm I traced on [`balloons`](#appendix-bpe-on-balloons), applied to robot motions instead of letters.

## Side by side

| | Text (nanochat) | Tabular | Driving |
|---|---|---|---|
| **Unit** | Subword chunk | Cell (value + column) | Image patch, grid cell, object, action step |
| **Input** | Discrete ID → lookup | Mostly continuous projection; bins or lookups for categories | Continuous projections |
| **Vocabulary** | BPE merges | Bins per column; column-name embeddings shared across tables | VQ codebooks for images; binned, clustered or BPE'd actions |
| **Learned how** | Counting pair frequencies | Quantiles, or text-encoding column names | Autoencoder training; clustering; BPE |
| **Lossless?** | Yes | Binning is lossy | Mostly lossy |
| **Position** | 1D (RoPE) | Column identity; rows have no order | Camera × space × time |
| **Model predicts** | Next token | Missing cell or target column | Future frames and/or the next action |

## Takeaway

A tokenizer turns messy raw data into a sequence of units the model can embed, at a level of compression that keeps sequences short without losing what matters. Text is unusual in that the units are already discrete and one algorithm does the whole job losslessly. For images, tables and actions, you have to decide which parts can stay continuous and which need a vocabulary, and the deciding factor is usually **what you want the model to predict**.

## Appendix: BPE on `balloons`

The trace that made this click for me, from my 2,048-token tokenizer. At each step, every adjacent pair is checked against the merge list and the one with the **lowest ID** (learned earliest) is applied. A number in parentheses is a token ID: 0–255 are raw byte values, and 256+ are merges in the order they were learned (merge number = ID − 255).

```text
start:  b(98) a(97) l(108) l(108) o(111) o(111) n(110) s(115)
step 1: o+n  (261, merge #6)    → b a l l o on s
step 2: a+l  (279, merge #24)   → b al l o on s
step 3: al+l (427, merge #172)  → b all o on s
step 4: on+s (730, merge #475)  → b all o ons
stop:   no remaining pair is in the merge list → [98, 427, 111, 730]
```

`o+o` (515) and `l+l` (603) were both valid at the start but never ran: `on` had already taken the second `o`, and `al` the first `l`. Earlier merges block later ones, which is why the order of the merges is part of the tokenizer (see [a tokenizer is more than a lookup table](02-tokenizer.md#a-tokenizer-is-more-than-a-lookup-table)).

With a leading space (` balloons`, as it appears mid-sentence) there's one extra merge, `␣+b` (277), giving `␣b all o ons`. After `al` forms, the pair `␣b+al` would make `␣bal`, a real token (1836), but `al+l` (427) runs first and the merging stops at `␣b all`.

---

**References**

- Dosovitskiy et al. (2020), [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) (ViT: image patches as tokens)
- van den Oord et al. (2017), [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) (VQ-VAE codebooks)
- Jaegle et al. (2021), [Perceiver](https://arxiv.org/abs/2103.03206) (compressing many inputs into a few latent tokens)
- Brohan et al. (2023), [RT-2](https://arxiv.org/abs/2307.15818) (robot actions binned into tokens)
- Hu et al. (2023), *GAIA-1: A Generative World Model for Autonomous Driving* (Wayve)
- Seff et al. (2023), *MotionLM: Multi-Agent Motion Forecasting as Language Modeling* (Waymo)
- Pertsch et al. (2025), *FAST: Efficient Action Tokenization for Vision-Language-Action Models* (Physical Intelligence)
- Hollmann et al. (2025), *Accurate predictions on small data with a tabular foundation model* (TabPFN, Nature)
- Kim et al. (2024), *CARTE: Pretraining and Transfer for Tabular Learning*
