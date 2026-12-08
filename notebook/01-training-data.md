# 1. Training data

```bash
python -m nanochat.dataset -n 1
```

## What it is

**ClimbMix-400B**: a filtered, re-mixed web text corpus of about 400 billion tokens, published by NVIDIA. Karpathy re-shuffled it and hosts it on Hugging Face as [`karpathy/climbmix-400b-shuffle`](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) (URL set in `nanochat/dataset.py`). nanochat switched to it from FineWeb-Edu in March 2026.

It's plain web pages: articles, forum posts, job listings, how-to pages. No labels, no chat format, no metadata.

## What landed on disk

`-n 1` asked for one shard but I got two:

| File | Role | Documents | Size |
|---|---|---|---|
| `shard_00000.parquet` | train | 86,016 | 92 MB |
| `shard_06542.parquet` | val | 84,992 | 92 MB |

The last shard (`06542`) is always downloaded too, because it's the fixed validation split. Any `-n N` gives you N train shards plus that one.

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

## Takeaway

Pretraining only teaches the model to predict the next token of text like this. Nothing here is a conversation, which is why the base model just continues text and needs SFT later to learn user/assistant turns.
