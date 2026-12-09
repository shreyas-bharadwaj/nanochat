# nanochat notebook

My notes from working through [nanochat](https://github.com/karpathy/nanochat) for the first time, stage by stage, on a laptop (macOS, CPU first). I'm following the community walkthrough ["supa beginna nanochat"](https://github.com/karpathy/nanochat/discussions/677) and writing down what each step actually does, what the numbers mean, and anything that surprised me.

```text
text shards -> tokenizer -> base model -> chat model -> web ui
```

The rest of this repo is an unmodified fork of nanochat. Everything I wrote lives in this folder.

## Pages

| # | Stage | What I learned |
|---|---|---|
| 0 | [Setup](00-setup.md) | Where runtime files go; my clone vs. the tutorial's commit |
| 1 | [Training data](01-training-data.md) | ClimbMix-400B is plain web text; why the dataset choice cut nanochat's training time 27%, and the levers for optimizing pretraining data; how text becomes (input, target) tensors, mapped section by section to *Build a Large Language Model (From Scratch)* ch. 2 |
| 2 | [Tokenizer](02-tokenizer.md) | How BPE works, with a worked toy example and the real merges my tokenizer learned; why a tokenizer is a split pattern + *ordered* merges, not just a lookup table; why a 2,048 vocab for the smoke test |
| 3 | [Base training (smoke)](03-base-train.md) | What every flag does; two steps at 1/40 of the learning rate barely move the weights |
| 4 | [Base eval (smoke)](04-base-eval.md) | A BPB of 3.73 is exactly what uniform random guessing scores |
| – | [Side quest: tokenizers beyond text](tokenizers-beyond-text.md) | What plays the tokenizer's role in tabular and driving foundation models; a step-by-step BPE trace of `balloons` |
| – | [Known issues](known-issues.md) | The SFT NaN bug is still present in this version of the code |

## Progress

- [x] Step 0: environment
- [x] Step 1: download data
- [x] Step 2: train tokenizer
- [x] Step 3: tiny base model (2 steps)
- [x] Step 4: evaluate base model
- [ ] Step 5: identity conversations for SFT
- [ ] Step 6: one-step SFT
- [ ] Step 7: chat CLI
- [ ] Step 8: web server
- [ ] Scaling: depth=4 on CPU
- [ ] Scaling: depth=6 on MPS
