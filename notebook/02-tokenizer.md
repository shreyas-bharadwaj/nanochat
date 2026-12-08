# 2. Tokenizer

```bash
python -m scripts.tok_train --max-chars=2000000 --doc-cap=2000 --vocab-size=2048
python -m scripts.tok_eval
```

## What BPE training does

> For how the tokenizer fits into the whole text → tensors pipeline, with links into `tok_train.py` and `tokenizer.py` and *Build a Large Language Model (From Scratch)* ch. 2 alongside, see [Training data → How this text becomes training examples](01-training-data.md#how-this-text-becomes-training-examples).

Byte-pair encoding starts with the 256 possible byte values as the vocabulary. It then repeatedly finds the most common adjacent pair of tokens in the training text and merges that pair into a new token, until the vocabulary reaches the target size. Common chunks like `the`, ` and` and `ing` end up as single tokens.

Outputs, in `$NANOCHAT_BASE_DIR/tokenizer/`:

- `tokenizer.pkl`: the merges and special tokens.
- `token_bytes.pt`: how many bytes each token stands for. The bits-per-byte metric needs this later (see [Base eval](04-base-eval.md)).

The tokenizer also defines the chat special tokens (`<|bos|>`, `<|user_start|>`, `<|assistant_end|>`, ...). Change the tokenizer and everything downstream has to be retrained.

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
