# 3. Base training (smoke test)

```bash
python -m scripts.base_train \
  --depth=2 --aspect-ratio=32 --head-dim=32 --window-pattern=L \
  --max-seq-len=128 --device-batch-size=1 --total-batch-size=128 \
  --eval-every=-1 --core-metric-every=-1 --sample-every=-1 --save-every=-1 \
  --num-iterations=2 --run=dummy --model-tag=smoke --device-type=cpu
```

Output: `$NANOCHAT_BASE_DIR/base_checkpoints/smoke/` containing `model_000002.pt`, `optim_000002_rank0.pt` and `meta_000002.json`.

## What the flags do

**Model shape**

| Flag | Effect |
|---|---|
| `--depth=2` | 2 transformer layers. This is the main size setting; the next two are derived from it. |
| `--aspect-ratio=32` | Hidden width = depth × 32 = **64** (default ratio is 64) |
| `--head-dim=32` | 64 / 32 = **2 attention heads** |
| `--window-pattern=L` | Every layer attends over the full context. The default `SSSL` gives some layers a sliding window of half the context, a speed trick that only matters for long sequences. |
| `--max-seq-len=128` | 128-token context (default 2048) |

The model this builds is the one from the loader log: `{'sequence_len': 128, 'vocab_size': 2048, 'n_layer': 2, 'n_head': 2, 'n_kv_head': 2, 'n_embd': 64}`, about 491K parameters.

**Batch size**

- `--device-batch-size=1`: one sequence per forward pass, so 128 tokens.
- `--total-batch-size=128`: tokens per optimizer step. It equals the line above, so there's no gradient accumulation: one forward/backward, one update.

**Length and logging**

- `--num-iterations=2`: two optimizer steps.
- `--eval-every`, `--core-metric-every`, `--sample-every` all `-1`: no mid-run evals. Step 4 does those separately.
- `--save-every=-1`: save only at the end.
- `--run=dummy`: no wandb logging.
- `--model-tag=smoke`: the checkpoint folder name. Later steps load it with `--model-tag smoke`.

## The model barely trains, and that's expected

The learning-rate schedule (`get_lr_multiplier` in `scripts/base_train.py`) has a 40-step linear warmup by default:

```python
if it < warmup_iters:
    return (it + 1) / warmup_iters
```

With only 2 steps, step 0 runs at **1/40** of the target learning rate and step 1 at **2/40**. The weights hardly move from random initialization. The [eval](04-base-eval.md) confirms it: the model scores exactly what uniform random guessing would.

That's fine, because this run is only checking the plumbing: data loading, forward/backward, optimizer step, checkpoint save.
