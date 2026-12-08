# 4. Base eval (smoke test)

```bash
python -m scripts.base_eval \
  --eval bpb,sample --model-tag smoke \
  --device-batch-size 1 --split-tokens 512 --device-type cpu
```

```text
train bpb: 3.405963
val bpb:   3.730223
```

The val number matches the tutorial's 3.73 exactly.

## What BPB measures

Bits per byte: how many bits the model needs, on average, to encode each byte of held-out text. Lower is better. From `nanochat/loss_eval.py`:

```python
bpb = total_nats / (math.log(2) * total_bytes)
```

Add up the cross-entropy loss (in nats) over every predicted token, convert to bits by dividing by ln 2, then divide by the number of bytes those tokens represent (looked up in `token_bytes.pt`). Special tokens count as 0 bytes, so they're left out.

Dividing by **bytes** instead of tokens is what makes it fair across tokenizers. A 2,048-vocab model and a 32,768-vocab model chop the same text into different numbers of tokens, but the byte count is the same.

## 3.73 means uniform random guessing

I recomputed the eval and split out the parts:

| Split | Bytes/token | Loss/token | Model BPB | Uniform-guess BPB |
|---|---|---|---|---|
| train | 3.23 | 7.624 nats | 3.406 | 3.406 |
| val | 2.95 | 7.625 nats | 3.730 | 3.730 |

A uniform guess over 2,048 tokens has a loss of ln(2048) = **7.625** nats per token, and the model's loss is 7.625. In bits that's log₂(2048) = 11 bits per token, and 11 / 2.95 bytes per token = 3.73.

So 3.73 isn't something the model learned. It's 11 bits per token divided by this tokenizer's compression. That fits with [Step 3](03-base-train.md): two steps at 1/40 and 2/40 of the learning rate.

<details>
<summary>Script I used to check this</summary>

```python
import math, torch
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.checkpoint_manager import load_model

dev = torch.device("cpu")  # load_model needs a torch.device, not a string
tok = get_tokenizer(); tb = get_token_bytes(device=dev)
model, _, _ = load_model("base", dev, phase="eval", model_tag="smoke")
for split in ["train", "val"]:
    L = tokenizing_distributed_data_loader_bos_bestfit(tok, 1, 128, split, device=dev)
    nats = nbytes = ntok = 0
    with torch.no_grad():
        for _ in range(4):
            x, y = next(L)
            loss = model(x, y, loss_reduction="none").view(-1); y = y.view(-1)
            b = tb[y]; m = b > 0
            nats += loss[m].sum().item(); nbytes += b.sum().item(); ntok += m.sum().item()
    print(split, "bytes/token", nbytes / ntok, "loss/token", nats / ntok,
          "bpb", nats / math.log(2) / nbytes, "uniform bpb", math.log2(2048) / (nbytes / ntok))
```
</details>

### Why train BPB is lower than val

The model isn't better on train: both splits are at the uniform-guess level. The tokenizer packs more bytes into each token on train text (3.23) than on val (2.95), because it was trained on the start of the train shard and fits that text best. At the same per-token loss, more bytes per token means lower BPB.

Also, `--split-tokens 512` means each number comes from about 510 tokens (4 sequences of 128). That's enough to show the code runs, not enough to trust the number. The default is about 21M.

**Reference points from the tutorial:** BPB 1.77 at depth=4 after 1,000 steps, and 1.17 at depth=6 after 5,000 steps. Watching BPB fall below the uniform-guess line is how you see a model learning.

## Samples

### Conditioned: greedy, 16 tokens

Seven fixed prompts, continued with `temperature=0` (always pick the single most likely token):

```text
The capital of France is**** Re� groundice conn neverthough� houseectionullable atrawon
The chemical symbol of gold is**** Re� groundice conn neverthough� houseectionullable atrawon
The opposite of hot is**** Re� groundice conn neverthough� houseectionullable atrawon
My favorite color is**** Re� groundice conn neverthough� houseectionullable atrawon
If 5*x + 3 = 13, then x is**** Re� groundice conn neverthough� houseectionullable atrawon
If yesterday was Friday, then tomorrow will be D bel hardi meth really sugg prov areas ...
The planets of the solar system are: howids think question diffrow ad theseist cap ...
```

**Every prompt ending in "is" produces the same continuation.** The model effectively only looks at the last token. Nothing earlier in the prompt changes the output. A trained model uses the whole context.

### Unconditioned: temperature 1.0, 128 tokens

Starting from just `<|bos|>`:

```text
�land lay is st wouldlu bium cons po cr� compon people� only� ForLCh University grow sp�
yearround on plantirc considerced howur cook� grouplet�ogower though ... <|output_start|>genlents
```

- **Token soup:** real pieces of English from the vocabulary, in random order.
- **`�`:** tokens that are a single byte from the middle of a multi-byte UTF-8 character. Decoded alone, that byte isn't a valid character.
- **Special tokens** like `<|user_start|>` and `<|output_start|>`: they're in the vocabulary and nothing has taught the model to avoid them yet.

## Takeaway

Step 4 shows that the checkpoint loads, the inference engine generates, and the BPB code runs. The numbers start meaning something in the scaling runs.
