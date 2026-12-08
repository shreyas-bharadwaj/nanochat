# 1. Training data

```bash
python -m nanochat.dataset -n 1
```

## What it is

**ClimbMix-400B**: a filtered, re-mixed web text corpus of about 400 billion tokens, published by NVIDIA. Karpathy re-shuffled it and hosts it on Hugging Face as [`karpathy/climbmix-400b-shuffle`](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) (URL set in [`nanochat/dataset.py`][dataset-url]). nanochat switched to it from FineWeb-Edu in March 2026.

It's plain web pages: articles, forum posts, job listings, how-to pages. No labels, no chat format, no metadata.

## What landed on disk

`-n 1` asked for one shard but I got two:

| File | Role | Documents | Size |
|---|---|---|---|
| `shard_00000.parquet` | train | 86,016 | 92 MB |
| `shard_06542.parquet` | val | 84,992 | 92 MB |

The last shard (`06542`) is always downloaded too, because it's the fixed validation split. Any `-n N` gives you N train shards plus that one. The split happens in [`parquets_iter_batched`][dataset-split]: every file but the last is train, the last is val.

Each parquet file has exactly one column, `text: string`, with one document per row.

- One shard is about 253M characters, roughly 55–60M tokens.
- The median document is about 2,400 characters.
- 6,543 shards × ~60M tokens ≈ the advertised 400B.

## What it looks like

Four random documents from the train shard (first ~500 characters each, `⏎` = newline):

```text
Kidney Stones can be diagnosed by a qualified physician by clinical examination and
knowing the type, location and characteristics of pain. Diagnosis can be confirmed by
performing the following tests:⏎ ⏎ Imaging tests such as CT scan, or Intravenous
Pyelography which is a type of X-ray of the urinary system. ...

That said, if you were cold in a 0° rated quilt because of factors like spots with
reduced loft due to down migration or the quilt taking on moisture after a few cold,
damp days ...

Control Systems Engineer- LabView, PLC- Kent⏎ ⏎ You will be involved in the design of
control systems associated with the development of the company's products. ...

The Peace⏎ ⏎ What the Peace is for and how to use it:⏎ ⏎ time to get straight with God
before coming to communion ...
```

To look for yourself:

```python
import os, pyarrow.parquet as pq
base = os.environ.get("NANOCHAT_BASE_DIR", os.path.expanduser("~/.cache/nanochat"))
t = pq.read_table(f"{base}/base_data_climbmix/shard_00000.parquet")
print(t.column("text")[0].as_py()[:500])
```

---

# How this text becomes training examples

A model can't read a string. Chapter 2 of Sebastian Raschka's *Build a Large Language Model (From Scratch)* ("Working with text data") walks through every step from raw text to the tensors a model trains on. The book builds each step by hand on one short story. nanochat does the same steps at web scale, so I followed the chapter section by section and found the matching code in nanochat.

```mermaid
flowchart LR
    A["Raw text<br/>(parquet rows)"] --> B["Pre-split<br/>into chunks"]
    B --> C["BPE → token IDs"]
    C --> D["Prepend BOS token"]
    D --> E["Pack rows,<br/>shift by one"]
    E --> F["(inputs, targets)"]
    F --> G["Embedding lookup<br/>+ rotary positions"]
```

| Book section | Idea | Where nanochat does it |
|---|---|---|
| 2.2 Tokenizing text | Split text into pieces with a regex | [`SPLIT_PATTERN`][split-pattern] |
| 2.3 Token IDs | Map each piece to an integer via a vocabulary | BPE merges learned by [`tok_train.py`][tok-train] |
| 2.4 Special tokens | Mark document boundaries; handle unknown words | [`SPECIAL_TOKENS`][special-tokens], [`prepend=bos`][dl-prepend] |
| 2.5 Byte pair encoding | Break unknown words into subwords; no `<\|unk\|>` needed | [`train_from_iterator`][train-from-iter] (rustbpe + tiktoken) |
| 2.6 Sliding window | Targets = inputs shifted by one | [`dataloader.py`][dl-shift] |
| 2.7 Token embeddings | ID → row of a learned matrix | [`wte`][wte] in `gpt.py` |
| 2.8 Positions | Tell the model where each token is | Rotary embeddings ([`apply_rotary_emb`][rope]) |

All the outputs below come from my own smoke-test tokenizer (2,048 vocab, trained in [step 2](02-tokenizer.md)) and my own data shard.

## 2.2 Splitting text into pieces

**Book:** builds a tokenizer with `re.split` on whitespace and punctuation, then drops the whitespace. It also deliberately keeps capitalization, since case tells the model about proper nouns and sentence structure.

**nanochat:** also starts with a regex, but its job is different. [`SPLIT_PATTERN`][split-pattern] cuts text into chunks, and BPE merges are never allowed to cross a chunk boundary. That keeps words, numbers and punctuation from fusing into odd tokens like `dog.` or `ing!`. Whitespace isn't thrown away: a leading space stays attached to the word after it.

```python
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
```

On my machine:

```text
"Hello, do you like tea? I'm 12345 years old!!\n\nNew para."
→ ['Hello', ',', ' do', ' you', ' like', ' tea', '?', ' I', "'m", ' ',
   '12', '34', '5', ' years', ' old', '!!\n\n', 'New', ' para', '.']
```

Things to notice:

- **Contractions split off** (`"'m"`).
- **Numbers are cut into groups of at most 2 digits** (`12345` → `12`, `34`, `5`). GPT-4 uses groups of 3. Karpathy's comment at [`tokenizer.py:23-25`][split-pattern] says 2 worked best at a 32K vocab: small vocabularies shouldn't "waste" tokens on numbers.
- **Case is preserved**, as the book recommends: `the`, ` the` and `The` end up as three different tokens (IDs 1185, 262 and 469 in my tokenizer).

## 2.3 Turning pieces into IDs

**Book:** the vocabulary is every unique word in the story, sorted, about 1,100 entries, each mapped to an integer. A word that wasn't in the story can't be encoded.

**nanochat:** the vocabulary isn't a word list. It's the 256 possible byte values plus a set of learned merges. With my tokenizer:

| IDs | What they are |
|---|---|
| 0–255 | Single raw bytes. The ID **is** the byte value: `'H'` = 72, `'A'` = 65, `' '` = 32 |
| 256–2038 | Merges learned from the data (`' the'` = 262, `' you'` = 317, `'ier'` = 1139) |
| 2039–2047 | The 9 special tokens |

The special tokens are placed after the learned tokens ([`tokenizer.py:46`][vocab-no-special] and [`:53-54`][special-offset]). The same is true in the book's GPT-2 example, where `<|endoftext|>` is the very last ID (50256).

## 2.4 Special tokens

**Book:** adds `<|unk|>` for words outside the vocabulary and `<|endoftext|>` between unrelated documents, then mentions the common alternatives `[BOS]`, `[EOS]` and `[PAD]`. Two points carry over directly to nanochat:

1. GPT-style tokenizers don't need `<|unk|>`, because BPE can always fall back to smaller pieces (next section).
2. The token used for padding doesn't matter, because padded positions are masked out of the loss anyway.

**nanochat** defines 9 special tokens ([`SPECIAL_TOKENS`][special-tokens]). Only one is used in pretraining:

```python
"<|bos|>",  # every document begins with the Beginning of Sequence (BOS) token that delimits documents
```

The other eight (`<|user_start|>`, `<|assistant_end|>`, `<|python_start|>`, ...) are only for chat formatting during SFT.

`<|bos|>` does the same job as the book's `<|endoftext|>`: it marks the boundary between unrelated documents. The difference is position. The book inserts it **between** documents; nanochat **prepends** it to every document ([`dataloader.py:107`][dl-prepend]):

```python
token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
```

Karpathy notes this naming history directly in the code ([`tokenizer.py:74-77`][endoftext-comment]): GPT-2's `<|endoftext|>` is "almost always PREPENDED to the beginning of the document," so nanochat just names it for what it does.

**Padding:** pretraining uses none. Every slot in a row holds real tokens (see 2.6). SFT does pad, and it does exactly what the book describes. It fills leftover space with `<|bos|>` ([`chat_sft.py:250`][sft-pad]) and sets those targets to `-1` so the loss ignores them ([`:296`][sft-mask]). That masking is also where the [SFT NaN bug](known-issues.md) comes from: when every target is masked, the average loss is 0/0.

## 2.5 Byte pair encoding

**Book:** uses OpenAI's `tiktoken` with the ready-made GPT-2 vocabulary (50,257 tokens). It doesn't train a tokenizer; it describes BPE as starting from single characters and repeatedly merging frequent pairs into subwords, then words. Its exercise encodes the made-up word `"Akwirw ier"` to show that BPE breaks unknown words into pieces instead of failing.

**nanochat** trains its own BPE vocabulary on the data you downloaded. [`scripts/tok_train.py`][tok-train] does it in four steps:

1. **Stream text** ([`text_iterator`, L28-43][tok-iter]): read train documents, crop each to `--doc-cap` characters, stop after `--max-chars` total.
2. **Learn merges** ([L49][tok-train-call] → [`RustBPETokenizer.train_from_iterator`][train-from-iter]):
   ```python
   vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)   # 2048 - 9 = 2039
   tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
   ```
   Training runs in **rustbpe** (Karpathy's Rust BPE trainer). The learned merges are then loaded into a **tiktoken** `Encoding` for fast encoding, so nanochat ends up on the same library the book uses.
3. **Round-trip check** ([L62-69][tok-roundtrip]): encode and decode a test string containing contractions, numbers, symbols, Chinese and an emoji, and assert that it comes back unchanged.
4. **Save `token_bytes.pt`** ([L76-90][tok-bytes]): the byte length of every token, with 0 for special tokens. This is what lets [bits per byte](04-base-eval.md) be compared across tokenizers.

The one big difference from the book's description: nanochat's BPE starts from **bytes**, not characters. Any string is valid UTF-8 bytes, so nothing can ever be unknown.

For a full walkthrough of how BPE training, encoding and decoding work, with a worked toy example and the real merge trees from my tokenizer, see [Tokenizer → How BPE works](02-tokenizer.md#how-bpe-works).

**The book's examples, run on my 2,048-token tokenizer:**

```text
'Akwirw ier'
  mine  (7): 'A' 'k' 'w' 'ir' 'w' ' ' 'ier'
  GPT-2 (6): 'Ak' 'w' 'ir' 'w' ' ' 'ier'

'Hello, do you like tea?'
  mine  (10): 'H' 'ell' 'o' ',' ' do' ' you' ' like' ' te' 'a' '?'
  GPT-2  (7): 'Hello' ',' ' do' ' you' ' like' ' tea' '?'

'In the sunlit terraces of someunknownPlace.'
  mine  (18): 'In' ' the' ' sun' 'l' 'it' ' ter' 'ra' 'ces' ' of' ' some'
              'un' 'k' 'now' 'n' 'P' 'l' 'ace' '.'

'🌍'
  mine   (4): b'\xf0' b'\x9f' b'\x8c' b'\x8d'   ← raw UTF-8 bytes, IDs 240 159 140 141
```

Both tokenizers break the made-up word into similar pieces. Mine needs more tokens for ordinary English because 2,048 entries can't hold whole words like `Hello` or ` tea`. That's the compression cost of the tiny vocabulary from [step 2](02-tokenizer.md). The emoji has no token of its own, so it falls back to its four raw bytes. Those byte-only tokens are also where the `�` in the [step 4 samples](04-base-eval.md#samples) comes from: a single byte from the middle of a character can't be displayed on its own.

## 2.6 Inputs and targets

**Book:** tokenizes the whole story into one long list of IDs and slides a window over it. Each input is `max_length` tokens and its target is the same window shifted one position right, so every position predicts the token that follows it. A `stride` setting controls how far the window moves between examples. Setting it equal to the window length avoids overlap between examples, which the book notes reduces the risk of overfitting.

**nanochat** uses the same shift-by-one trick, but builds rows differently ([`dataloader.py`][dl-doc]):

```python
row_capacity = T + 1                       # one extra token so the shift still gives T targets
...
cpu_inputs.copy_(row_buffer[:, :-1])       # tokens 0 … T-1
cpu_targets.copy_(row_buffer[:, 1:])       # tokens 1 … T   (inputs shifted by one)
```

Rather than sliding over one long stream, it **packs whole documents into rows** ([best-fit, L132-151][dl-bestfit]):

1. Every row starts with `<|bos|>`.
2. Fill the row with the **largest whole document that still fits**, and repeat.
3. When nothing fits, **crop** the shortest document in the buffer to fill the gap exactly.

There's no padding and no overlap between rows, like the book's stride = window. The cost, noted in the docstring, is that about 35% of tokens are cropped away at T=2048. In return, no row starts mid-document, so every token can see the start of its own document.

**My first two rows** (`B=2`, `T=12`, from my train shard):

```text
row 0: <|bos|> B ird ␣J ew el ry <|bos|> O ther ␣O pt ions
row 1: <|bos|> M ath ␣works he ets ␣order ␣of ␣oper ations \n\n F un
```

Row 0 shows the packing: a whole 7-token document ("Bird Jewelry") fit, then nothing else fit in the remaining 6 slots, so the next document ("Other Options…") was cropped to fill them. Row 1 is one document cropped to the row length.

The book's context → target view, applied to row 0:

```text
'<|bos|>'           ----> 'B'
'<|bos|>B'          ----> 'ird'
'<|bos|>Bird'       ----> ' J'
'<|bos|>Bird J'     ----> 'ew'
'<|bos|>Bird Jew'   ----> 'el'
'<|bos|>Bird Jewel' ----> 'ry'
```

One row of 12 tokens gives 12 training examples at once. The model predicts at every position in parallel, and a causal mask (book chapter 3) stops each position from seeing the tokens after it.

## 2.7 Token embeddings

**Book:** `nn.Embedding(vocab_size, dim)` is just a lookup table. Token ID *i* selects row *i* of a randomly initialized matrix, and training adjusts the rows. It's equivalent to multiplying a one-hot vector by a matrix, only faster.

**nanochat:** the same layer, called [`wte`][wte] ("word token embedding"):

```python
"wte": nn.Embedding(padded_vocab_size, config.n_embd),
```

In the smoke test that's a 2048 × 64 table. Together with the output layer, it's most of the smoke model's parameters, which is part of [why the smoke test uses such a small vocabulary](02-tokenizer.md#why-2048).

## 2.8 Positions

**Book:** an embedding lookup gives a token the same vector wherever it appears, and attention has no built-in sense of order. So something has to encode position. GPT-2 adds a **learned absolute** position embedding to each token embedding. The book also mentions **relative** schemes, which encode how far apart two tokens are and tend to handle unseen sequence lengths better.

**nanochat** takes the relative route. The top of `gpt.py` says ["rotary embeddings (and no positional embeddings)"][rope-doc]: there's no position table at all. Instead, [`apply_rotary_emb`][rope] rotates the query and key vectors inside attention by an angle that depends on position ([`gpt.py:101`][rope-call]). This is called RoPE. Because two rotations are compared, the attention score ends up depending on the **distance** between tokens, not where each one sits. Chapter 3 of the book covers attention, which is where this will make more sense.

## Takeaway

The book's chapter 2 pipeline (split → IDs → special tokens → BPE → shift-by-one pairs → embeddings + positions) is the same one nanochat runs. nanochat's main differences are byte-level BPE trained on your own data, a `<|bos|>` token *before* each document, packing whole documents instead of sliding a window, and rotary positions instead of a learned position table.

Pretraining only ever teaches next-token prediction on text like this. Nothing in it is a conversation, which is why the base model just continues text and needs SFT later to learn user/assistant turns.

---

*Book references: Sebastian Raschka, [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) (Manning), Chapter 2, "Working with text data." The book's own code is at [rasbt/LLMs-from-scratch/ch02](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02). Code links point to nanochat at commit `92d63d4`.*

[dataset-url]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataset.py#L23
[dataset-split]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataset.py#L67-L81
[split-pattern]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L23-L26
[special-tokens]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L9-L21
[train-from-iter]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L41-L61
[vocab-no-special]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L46
[special-offset]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L53-L54
[endoftext-comment]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L74-L77
[tok-train]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/tok_train.py
[tok-iter]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/tok_train.py#L28-L43
[tok-train-call]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/tok_train.py#L49
[tok-roundtrip]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/tok_train.py#L62-L69
[tok-bytes]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/tok_train.py#L76-L90
[dl-doc]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataloader.py#L1-L17
[dl-prepend]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataloader.py#L107
[dl-bestfit]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataloader.py#L132-L151
[dl-shift]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataloader.py#L153-L155
[sft-pad]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_sft.py#L250
[sft-mask]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_sft.py#L296
[wte]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L174
[rope-doc]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L4
[rope]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L57
[rope-call]: https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L101
