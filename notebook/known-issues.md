# Known issues

## SFT goes NaN with `--max-seq-len=512`

First reported in the [walkthrough's troubleshooting section](https://github.com/karpathy/nanochat/discussions/677). **Still present in this fork** as of `92d63d4`.

**Where:** the bestfit packer in `scripts/chat_sft.py`, `sft_data_generator_bos_bestfit`.

**How it happens:**

1. Each packed row holds `max_seq_len + 1` tokens, so 513 at `--max-seq-len=512`.
2. `refill_buffer()` calls `tokenizer.render_conversation(conversation)` with its default `max_tokens=2048`, so conversations are only cut off at 2,048 tokens.
3. Any conversation longer than 513 tokens can never fit in a row. The tutorial measured that 55.6% of `identity_conversations.jsonl` is longer than that.
4. Those conversations pile up in the 100-slot buffer. Once it's full of them, nothing fits, every row is pure padding, and every target is `-1`.
5. `F.cross_entropy(..., ignore_index=-1, reduction='mean')` over all-ignored targets is 0/0, which gives NaN, and training stays NaN from then on.

**Fixes** (not applied yet):

1. Truncate in `refill_buffer()`: `tokenizer.render_conversation(conversation, max_tokens=row_capacity)`.
2. Skip all-padding batches before the forward pass: `if (y == -1).all(): continue`.

The smoke test (`--max-seq-len 128`, 1 step) won't hit this. The depth=4 and depth=6 scaling runs will.

## `load_model` needs a `torch.device`

Calling `nanochat.checkpoint_manager.load_model("base", "cpu", ...)` with a string fails with `AttributeError: 'str' object has no attribute 'type'`. Pass `torch.device("cpu")`. The bundled scripts already do this; it only matters when calling the function from your own code.
