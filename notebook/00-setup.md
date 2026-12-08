# 0. Setup

```bash
uv venv
uv sync --extra cpu
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/tmp/nanochat-tutorial-smoke
mkdir -p "$NANOCHAT_BASE_DIR"
```

## Where things go

Code stays in the repo. Everything the pipeline produces (data shards, tokenizer, checkpoints, reports) goes into `NANOCHAT_BASE_DIR`, which defaults to `~/.cache/nanochat`. Pointing it at a temp folder keeps the smoke test separate from the real runs later.

```text
NANOCHAT_BASE_DIR/
├── base_data_climbmix/    # downloaded parquet shards
├── tokenizer/             # tokenizer.pkl + token_bytes.pt
├── base_checkpoints/      # pretrained models
├── chatsft_checkpoints/   # chat models
├── eval_bundle/           # benchmark assets
└── report/                # markdown sections
```

**Gotcha:** the variable has to be set in every new terminal. If it isn't, scripts quietly read and write `~/.cache/nanochat` instead, and later steps can't find what earlier steps made. Check with `echo $NANOCHAT_BASE_DIR`.

## My clone vs. the tutorial

The tutorial was tested at commit [`f068604`](https://github.com/karpathy/nanochat/commit/f068604). My clone was 92 commits ahead (`92d63d4`). So far every command and flag in the tutorial still works as written, but when something doesn't match, that gap is the first thing to check.

Running `uv sync` also changed `uv.lock`. That's harmless, and I haven't committed it.
