# 2. Tokenizer

```bash
python -m scripts.tok_train --max-chars=2000000 --doc-cap=2000 --vocab-size=2048
python -m scripts.tok_eval
```

## How BPE works

> For how the tokenizer fits into the whole text → tensors pipeline, with links into `tok_train.py` and `tokenizer.py` and *Build a Large Language Model (From Scratch)* ch. 2 alongside, see [Training data → How this text becomes training examples](01-training-data.md#how-this-text-becomes-training-examples). The book only sketches BPE (it calls a full treatment out of scope), so this section fills that in.

### The problem it solves

A model needs text as a sequence of IDs from a fixed vocabulary. There are two obvious ways to choose that vocabulary, and both have a problem:

| Approach | Vocabulary | Problem |
|---|---|---|
| **Characters or bytes** | Tiny (256 bytes) | Every word takes many tokens, so sequences get long and the model spends its capacity on spelling |
| **Whole words** (book §2.3) | Huge, and still never complete | `run`, `runs`, `running` are unrelated entries, and any word not in the list becomes `<\|unk\|>` |

**Byte pair encoding (BPE)** sits between the two. Common words become a single token, rare words are assembled from pieces, and nothing is ever unknown because the 256 single bytes are always in the vocabulary as a fallback. The vocabulary size is the dial between those extremes.

### Training: merge the most common pair, repeat

1. **Pre-split** the text into chunks with [`SPLIT_PATTERN`](https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L23-L26) (words with their leading space, digit groups, punctuation runs). Merges never cross a chunk boundary.
2. **Start from bytes.** Every chunk becomes its UTF-8 bytes, IDs 0–255.
3. **Count** every adjacent pair of IDs across all chunks.
4. **Merge** the most frequent pair into a new token with the next free ID, and replace that pair everywhere.
5. **Repeat** steps 3–4 until the vocabulary is full. My smoke tokenizer: 2,048 − 9 special tokens = 2,039, so 256 bytes + **1,783 merges** ([`tokenizer.py:46`](https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L46)).

The list of merges, in the order they were learned, **is** the tokenizer.

#### A worked example

A toy corpus, run through a small Python version of the algorithm (code below, same regex as nanochat). `␣` marks a space.

```text
corpus: "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
chunks: low ×1   ␣low ×4   ␣lower ×2   ␣newest ×6   ␣widest ×3
```

Each row shows the merge, then every chunk after it:

```text
merge 1:    e + s    -> es    id 256  (seen 9x)
           l o w  |  ␣ l o w  |  ␣ l o w e r  |  ␣ n e w es t  |  ␣ w i d es t
merge 2:   es + t    -> est   id 257  (seen 9x)
           l o w  |  ␣ l o w  |  ␣ l o w e r  |  ␣ n e w est  |  ␣ w i d est
merge 3:    l + o    -> lo    id 258  (seen 7x)
           lo w  |  ␣ lo w  |  ␣ lo w e r  |  ␣ n e w est  |  ␣ w i d est
merge 4:   lo + w    -> low   id 259  (seen 7x)
           low  |  ␣ low  |  ␣ low e r  |  ␣ n e w est  |  ␣ w i d est
merge 5:    ␣ + low  -> ␣low  id 260  (seen 6x)
           low  |  ␣low  |  ␣low e r  |  ␣ n e w est  |  ␣ w i d est
merge 6:    ␣ + n    -> ␣n    id 261  (seen 6x)
           low  |  ␣low  |  ␣low e r  |  ␣n e w est  |  ␣ w i d est
merge 7:   ␣n + e    -> ␣ne   id 262  (seen 6x)
           low  |  ␣low  |  ␣low e r  |  ␣ne w est  |  ␣ w i d est
merge 8:  ␣ne + w    -> ␣new  id 263  (seen 6x)
           low  |  ␣low  |  ␣low e r  |  ␣new est  |  ␣ w i d est
```

What to notice:

- **Counts are weighted by frequency.** `e`+`s` appears 9 times: 6 in `␣newest` and 3 in `␣widest`.
- **Merges build on earlier merges.** `es` becomes `est`, and `lo` becomes `low` and then `␣low`. That's how tokens grow from bytes into whole words.
- **The space is part of the token.** `low` (start of the text, no space) and `␣low` end up as different tokens. This is why ` the` and `the` have different IDs in nanochat.
- **Frequent strings win and rare ones stay in pieces.** `␣newest` (6×) is down to two tokens after 8 merges. `␣lower` (2×) still has `e r` unmerged, and `␣widest` still has `w i d`.
- **Merges stay inside chunks.** No matter how often `low` is followed by `␣low`, they're separate chunks and never merge into `low low`.
- **Ties** (merges 3–4: `l`+`o` and `o`+`w` both appear 7 times) go to whichever pair was counted first. With real data, an exact tie for the top spot is rare.

### Encoding new text: replay the merges in order

To tokenize a string the tokenizer has never seen, start from its bytes and keep applying the **earliest-learned** merge that fits, until no adjacent pair is in the merge list:

```text
" lowest"  (never in the corpus)          " slow"
  start:        ␣ l o w e s t               start:       ␣ s l o w
  merge e+s:    ␣ l o w es t                merge l+o:   ␣ s lo w
  merge es+t:   ␣ l o w est                 merge lo+w:  ␣ s low
  merge l+o:    ␣ lo w est                  → [32, 115, 259]  (3 tokens)
  merge lo+w:   ␣ low est
  merge ␣+low:  ␣low est
  → [260, 257]  (2 tokens)
```

`␣lowest` never appeared in the corpus, but its parts did, so it comes out as 2 tokens. `s` never merged with anything, so it stays a lone byte (ID 115 = ASCII `s`) next to `low`. This is the book's point from §2.5: BPE doesn't need `<|unk|>`, because the worst case is single bytes.

The order matters: a merge's ID is its priority. nanochat hands the learned merges to tiktoken as `mergeable_ranks`, which the code annotates as "token bytes -> merge priority rank" ([`tokenizer.py:58`](https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L55-L60)). A token's rank and its ID are the same number.

### Decoding

Look up each ID's bytes, join them, and decode the result as UTF-8. This is lossless: `tok_train.py` checks that a string containing contractions, digits, symbols, Chinese and an emoji comes back exactly ([L62-69](https://github.com/shreyas-bharadwaj/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/tok_train.py#L62-L69)). A single token on its own may be only part of a multi-byte character, though. That's why the samples in [step 4](04-base-eval.md#samples) show `�`.

<details>
<summary>The toy BPE code (~50 lines)</summary>

```python
import regex                      # pip install regex (supports \p{L}); nanochat's venv has it
from collections import Counter

SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

def merge(ids, pair, new_id):
    """Replace every adjacent occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

def train(text, num_merges):
    chunk_counts = Counter(regex.findall(SPLIT_PATTERN, text))      # 1. pre-split into chunks
    chunks = {c: list(c.encode("utf-8")) for c in chunk_counts}     # 2. each chunk starts as raw bytes
    vocab = {i: bytes([i]) for i in range(256)}                     #    IDs 0-255 = the 256 byte values
    merges = {}
    for step in range(num_merges):
        pairs = Counter()                                           # 3. count adjacent pairs
        for c, ids in chunks.items():
            for pair in zip(ids, ids[1:]):
                pairs[pair] += chunk_counts[c]
        pair, count = pairs.most_common(1)[0]                       # 4. most frequent pair wins
        new_id = 256 + step
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        chunks = {c: merge(ids, pair, new_id) for c, ids in chunks.items()}
        print(f"merge {step + 1}: {vocab[pair[0]]!r} + {vocab[pair[1]]!r} -> {vocab[new_id]!r} (id {new_id}, seen {count}x)")
    return merges, vocab

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        # the adjacent pair that was learned EARLIEST (lowest id) goes first
        pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break                                                   # nothing left to merge
        ids = merge(ids, pair, merges[pair])
    return ids

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

corpus = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
merges, vocab = train(corpus, 8)
for word in [" lowest", " slow"]:
    ids = encode(word, merges)
    print(repr(word), "->", ids, [vocab[i] for i in ids], "->", repr(decode(ids, vocab)))
```

Output:

```text
merge 1: b'e' + b's' -> b'es' (id 256, seen 9x)
...
merge 8: b' ne' + b'w' -> b' new' (id 263, seen 6x)
' lowest' -> [260, 257] [b' low', b'est'] -> ' lowest'
' slow' -> [32, 115, 259] [b' ', b's', b'low'] -> ' slow'
```

Real implementations do the same thing faster: they count each distinct chunk once and update pair counts incrementally instead of recounting everything after every merge. nanochat trains with **rustbpe** (Rust) and encodes with **tiktoken**.
</details>

### What my tokenizer actually learned

My smoke tokenizer: trained on 2M characters of ClimbMix, IDs 256–2038 are merges.

**The first 24 merges** are the most frequent pairs in English web text. Most are a space plus a letter, or a common letter pair:

```text
␣t  ␣a  in  he  re  on  ␣the  ␣s  er  at  ␣c  ␣o  es  ␣w  en  it  nd  ing  is  ␣p  ␣f  ␣b  or  al
```

` the` is already the **7th** merge (ID 262): `␣t` + `he`.

**The last 12 merges** are rarer word pieces, each seen just often enough to beat everything else left:

```text
Ch  ␣sustain  ese  ites  anced  ␣once  ␣stay  ␣prop  amin  ␣already  illed  ops
```

**The longest tokens** are whole common words, with their leading space:

```text
␣understanding (1915)  ␣environment (1163)  ␣information (1195)  ␣temperature (1233)
␣significant (1540)  ␣development (1641)  ␣experience (1457)  ␣University (1703)
```

**How a token was built.** Each token above 255 was made from exactly two earlier tokens. Following that back gives a tree. Here are the real trees from my tokenizer, with IDs:

```text
␣the (262)                ␣information (1195)
├─ ␣t (256)               ├─ ␣inform (1035)
│  ├─ ␣ (32)              │  ├─ ␣in (288)
│  └─ t (116)             │  │  ├─ ␣ (32)
└─ he (259)               │  │  └─ in (258)
   ├─ h (104)             │  │     ├─ i (105)
   └─ e (101)             │  │     └─ n (110)
                          │  └─ form (634)
␣people (719)             │     ├─ f (102)
├─ ␣pe (601)              │     └─ orm (537)
│  ├─ ␣p (275)            │        ├─ or (278)
│  │  ├─ ␣ (32)           │        │  ├─ o (111)
│  │  └─ p (112)          │        │  └─ r (114)
│  └─ e (101)             │        └─ m (109)
└─ ople (691)             └─ ation (329)
   ├─ op (381)               ├─ at (265)
   │  ├─ o (111)             │  ├─ a (97)
   │  └─ p (112)             │  └─ t (116)
   └─ le (292)               └─ ion (291)
      ├─ l (108)                ├─ i (105)
      └─ e (101)                └─ on (261)
                                   ├─ o (111)
                                   └─ n (110)
```

` information` took 11 merges to build. Pieces like `ation`, `ion` and `␣in` along the way are useful tokens in many other words too.

<details>
<summary>How I recovered these trees</summary>

tiktoken stores only each token's bytes and rank, not its two parents. Running BPE on the token's own bytes using only merges ranked *below* it stops exactly one merge short, leaving the two parents. This is the same trick Karpathy's [minbpe](https://github.com/karpathy/minbpe) uses to recover GPT-4's merges.

```python
from nanochat.tokenizer import get_tokenizer
ranks = get_tokenizer().enc._mergeable_ranks   # bytes -> rank (= token id)

def parents(token):
    parts = [bytes([b]) for b in token]
    while True:   # standard BPE, but only allow merges learned before `token`
        best = min(((i, ranks.get(parts[i] + parts[i+1])) for i in range(len(parts) - 1)),
                   key=lambda t: t[1] if t[1] is not None and t[1] < ranks[token] else float("inf"))
        if best[1] is None or best[1] >= ranks[token]:
            return parts                          # two parts left: the parents
        i = best[0]; parts = parts[:i] + [parts[i] + parts[i+1]] + parts[i+2:]

def tree(token, depth=0):
    print("  " * depth, token, ranks[token])
    if ranks[token] >= 256:
        for p in parents(token): tree(p, depth + 1)

tree(b" information")
```
</details>

### A tokenizer is more than a lookup table

My first mental model was: build a vocabulary, and the tokenizer is just a table that maps each token to its ID. That's half right.

**Building it, step by step:**

1. Split the corpus into **chunks** with `SPLIT_PATTERN`. These aren't tokens yet. A chunk is a word with its leading space, a group of digits, or a run of punctuation.
2. Turn each chunk into its bytes (IDs 0–255).
3. Repeatedly merge the most frequent adjacent pair into a new token (IDs 256, 257, …) until the vocabulary is full. Merges never cross from one chunk into the next.

**Why a lookup table isn't enough:** a table answers "what's the ID of this token?" But when you encode new text, you don't have tokens yet, only a string. The hard part is deciding **where to cut it**, and a table of token → ID can't decide that.

So the saved tokenizer (`tokenizer.pkl`) has three parts:

| Part | Used for |
|---|---|
| The split pattern | Cutting new text into chunks the same way as in training |
| The **ordered** list of merges (`mergeable_ranks`: token bytes → rank, where rank = ID) | Deciding how to cut each chunk into tokens |
| The special tokens | `<\|bos\|>` and the chat markers |

- **Encoding** replays training on the new text: split into chunks, turn each chunk into bytes, then keep applying the earliest-learned merge that fits until none do. The tokens left at the end give the IDs.
- **Decoding** really is a lookup. Each ID maps to its bytes; concatenate them and decode as UTF-8.

**Proof that the order matters.** If the tokenizer were only a vocabulary, the obvious way to encode would be to grab the longest known token at each position. On my tokenizer, that gives a different answer from BPE:

```text
' moments'
  BPE (replay merges in order):  ␣m · om · ents
  longest-match lookup:          ␣mo · ments
```

Both splits use valid tokens from the same vocabulary, but only the first is what the tokenizer actually outputs. Reproducing it takes the merges *and their order*, not just the list of tokens. For the same reason, a model's token IDs only make sense with the exact tokenizer it was trained with.

<details>
<summary>Code for the comparison</summary>

```python
from nanochat.tokenizer import get_tokenizer
enc = get_tokenizer().enc
ranks = enc._mergeable_ranks

def longest_match(b):
    """Naive 'vocabulary lookup' encoder: take the longest known token at each position."""
    out, i = [], 0
    while i < len(b):
        for j in range(len(b), i, -1):
            if b[i:j] in ranks:
                out.append(b[i:j]); i = j; break
    return out

word = " moments"
print("BPE:          ", [enc.decode_single_token_bytes(t) for t in enc.encode_ordinary(word)])
print("longest match:", longest_match(word.encode()))
```
</details>

**One-line summary:** a tokenizer is a split pattern plus an ordered list of merges. Encoding replays the merges on new text, and decoding is a lookup from IDs to bytes.

### Vocabulary size is the dial

More merges mean more whole-word tokens, so the same text takes fewer tokens. The cost is bigger embedding and output tables in the model. From [Training data → §2.5](01-training-data.md#25-byte-pair-encoding):

| Text | Mine (2,048) | GPT-2 (50,257) |
|---|---|---|
| `Hello, do you like tea?` | 10 tokens: `H` `ell` `o` `,` `␣do` `␣you` `␣like` `␣te` `a` `?` | 7 tokens: `Hello` `,` `␣do` `␣you` `␣like` `␣tea` `?` |

With only 1,783 merges, `Hello` and `␣tea` never got their own tokens. nanochat's default of 32,768 lands between the two. [Why 2,048 for the smoke test](#why-2048) is covered below.

### Outputs

In `$NANOCHAT_BASE_DIR/tokenizer/`:

- `tokenizer.pkl`: the pickled tiktoken `Encoding`, meaning the split pattern, the merges (as `mergeable_ranks`) and the special tokens.
- `token_bytes.pt`: how many bytes each token stands for. The bits-per-byte metric needs this later (see [Base eval](04-base-eval.md)).

The tokenizer also defines the chat special tokens (`<|bos|>`, `<|user_start|>`, `<|assistant_end|>`, ...). Change the tokenizer and everything downstream has to be retrained.

### Further reading

- [Side quest: tokenizers beyond text](tokenizers-beyond-text.md): what the tokenizer's job looks like for tabular data and driving models, plus a step-by-step BPE trace of `balloons`.

- Karpathy, ["Let's build the GPT Tokenizer"](https://www.youtube.com/watch?v=zduSFxRajkE) (video) and [minbpe](https://github.com/karpathy/minbpe), a from-scratch BPE in about 200 lines.
- Sennrich, Haddow & Birch (2016), ["Neural Machine Translation of Rare Words with Subword Units"](https://arxiv.org/abs/1508.07909), the paper that brought BPE to NLP.
- Raschka, *Build a Large Language Model (From Scratch)*, §2.5 (uses tiktoken's GPT-2 BPE directly).

## The flags

| Flag | Smoke test | Default | Meaning |
|---|---|---|---|
| `--max-chars` | 2M | 2B | Total characters read from the shards (2M is under 1% of one shard) |
| `--doc-cap` | 2,000 | 10,000 | Each document is cut off at this many characters so long pages don't dominate |
| `--vocab-size` | 2,048 | 32,768 | Number of tokens in the final vocabulary |

## Why 2,048?

The tutorial doesn't say. These are the reasons I worked out:

1. **Tokenizer training is faster.** 2,048 − 256 ≈ 1,800 merges, against about 32,500 for the default.
2. **It's a power of two.** `gpt.py` pads the vocab up to a multiple of 64 anyway, so 2048 needs no padding. This is minor.
3. **It keeps a tiny model from being all lookup tables.** This is the big one. Three weight tables have one row per vocabulary token: the input embedding (`wte`), the output layer (`lm_head`), and the per-layer `value_embeds`. The smoke model is only 64 wide with 2 layers, and the transformer layers themselves are about 98K parameters.

   | Vocab | Vocab tables | Transformer layers | Total | Share in vocab tables |
   |---|---|---|---|---|
   | 2,048 | ~393K | ~98K | **~491K** | ~80% |
   | 32,768 | ~6.3M | ~98K | ~6.4M | ~98% |

   The ~491K total matches the tutorial's "smoke (depth=2) 491K params", which is a good sanity check on the breakdown.

**The cost:** each token covers fewer bytes, so the same text becomes more tokens and a 128-token context holds less text. That's fine for a test that only checks whether the pipeline runs. The scaling runs go back to 32,768, where the model is wide enough (depth=6 → width 384) that the vocab tables are a smaller share.
