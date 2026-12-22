# Mistral 5 Nano on one RTX PRO 6000 96 GB: what this fork changes

This branch builds on [slow4cyl/basalt](https://github.com/slow4cyl/basalt), branch `perf/mistral5-inference` (`a4079e54c`), itself a fork of [Basalt](https://github.com/jesdga95/basalt). It makes Mistral 5 Nano faster when the whole model fits on one 96 GB card, for one user and for many at once.

## Summary for humans

| Change | Who benefits | Speed | Output | On by default? |
|---|---|---|---|---|
| Tensor cores for large batches | About 32 users or more | **+17% at 32 users, +22% at 48 and 64** | Slightly different: about 0.3% higher perplexity | No: `BASALT_BATCH_TENSOR=1` |
| Attention search for all users in one go | Many users with chats over 2,048 tokens | **+21%** with 64 users at about 4,100 tokens | Identical | Yes |
| Room for more drafts in a batch (256 tokens a step, was 128) | 64 users with structured output | +4% | Identical | Yes |
| Attention cache writes for all users in one go | Many users | +2-3% | Identical | Yes |
| Filtered output head | One user | **+7-8%** on chat and prose, none on structured output | Identical in our tests | Yes, with one slot and 8 GiB of VRAM to spare |
| No CPU hand-off when all experts are on the card | One user | +2% | Identical in our tests | Yes |
| 4-bit DeltaProduct inputs | One user | **+19% chat, +15% prose, +9% structured** | Different: about 0.9% higher perplexity | No: `BASALT_GDP4=1` |

**In short**
- **Many users:** set `BASALT_BATCH_TENSOR=1`. 64 users go from 2,261 to 2,824 tok/s in total (+25%).
- **Three cards, 192 users:** about 8,000 tok/s on normal text and 10,000 on structured output, in pool mode.
- **One user:** the defaults already help. Add `BASALT_GDP4=1` if speed matters more than the last bit of accuracy.
- **Accuracy first:** leave both switches off.

## Results

One RTX PRO 6000 Blackwell Server Edition (600 W, ECC on), the [MXFP4 pack with MTP](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt), FP8 KV cache and `--spec 4`.

### Many users, short chats

Total tok/s over all users. Sampled at temperature 0.6, top-p 0.95, top-k 20, with prompts under 100 tokens.

| Users | Before the batch changes | This branch, `BASALT_BATCH_TENSOR=1` | Per user | Gain |
|---:|---:|---:|---:|---:|
| 1 | 399 | 423 | 423 | within noise |
| 4 | 779 | 795 | 199 | +2% |
| 8 | not measured | 1,126 | 141 | |
| 16 | 1,509 | 1,567 | 98 | +4% |
| 32 | 1,864 | 2,195 | 69 | **+18%** |
| 48 | 2,068 | 2,583 | 54 | **+25%** |
| 64 | 2,261 | **2,824** | 44 | **+25%** |

The one-user rows already include the filtered head and the hand-off change, and neither batch change applies to them.

These figures were measured before the limit of 256 tokens a step. With it, 64 users got 2,779 tok/s on the same test, 1.5% less, which may be variation between runs. Structured output with 64 users went from 3,320 to 3,462 tok/s.

### Many users, longer chats

64 users with about 4,100 tokens of context each:

| Build | Total tok/s |
|---|---:|
| Before the tensor cores and the grouped search | 1,992 |
| With the tensor cores | 2,332 |
| With both | **2,821** (+42%) |

### Three cards in pool mode, 192 users

One engine per card with 64 users each (`"gpu-mode": "pool"`, `"pool-spread": true`) and `BASALT_BATCH_TENSOR=1`. Each test ran for 60 seconds after a 20-second warm-up. The prompts are the benchmark's own three, varied so that no two of the 192 users start with the same one. Same sampling as above, answers of at most 1,500 tokens, new requests arriving throughout.

| Test | Total tok/s | Per card | Per user | Drafts accepted |
|---|---:|---:|---:|---:|
| Prose | **8,211** | 2,737 | 42.8 | 69% |
| Conversation | **7,976** | 2,659 | 41.5 | 74% |
| Structured (JSON) | **10,069** | 3,356 | 52.4 | 92% |

The totals are calculated from the timing of every finished answer, which may read about 1% high. There were no errors in 1,832 answers.

![Basalt's dashboard during the structured test: 11,493.5 tok/s over the last 2 seconds, 192 of 192 slots busy](docs/assets/rtx-pro-6000-pool.png)

*The dashboard during the structured test. It shows the last 2 seconds, so this is a peak; the 60-second average was 10,069 tok/s.*

### One user

`basalt-bench`, fixed seed, tok/s:

| Build | Chat | Structured | Prose |
|---|---:|---:|---:|
| `perf/mistral5-inference`, unmodified | 362 | 1,979 | 372 |
| + no CPU hand-off | 371 | 2,010 | 379 |
| + filtered head | 397 | 2,008 | 408 |
| + 4-bit DeltaProduct inputs | **474** | **2,191** | **471** |

### Quality

A short check on 21 conversations (26,133 scored tokens) against reference outputs of the original model:

| Arithmetic | KL divergence | Same top choice | Perplexity ratio |
|---|---:|---:|---:|
| 8-bit, decode kernels (default) | 0.0053 ± 0.0004 | 97.31% | 1.0044 |
| Tensor cores | 0.0080 ± 0.0006 | 96.69% | 1.0075 |
| 4-bit DeltaProduct inputs | 0.0109 ± 0.0010 | 96.27% | 1.0138 |

The full check on 417 conversations has not finished yet. Until it has, treat both switches as experimental.

## What changed

### Tensor cores for large batches (`BASALT_BATCH_TENSOR=1`)

A batch window used the kernels built for a few rows. From 40 rows on, the large shared MXFP8 products (DeltaProduct input, attention projection, shared experts, dense MLPs, output head) now run on the FP8 tensor cores, as prompts already did. The latent BF16 products follow from 32 rows.

Kernel times at 64 rows:

| Product | Before | Tensor cores |
|---|---:|---:|
| Output head | 1,473 µs | 630 µs |
| DeltaProduct input | 96 µs | 51 µs |
| BF16 latent projections | 23-27 µs | 9-11 µs |

- Small matrices stay on the old kernels, because they got slower.
- The routed experts stay too. Even at 96 rows they are limited by memory speed.
- Activations are rounded differently, so a user's exact text can depend on how many others are active.
- `BASALT_BATCH_TENSOR=2` applies the same arithmetic to every window, only to measure its quality.

### One launch for all users in sparse attention

- **Index search:** scoring the index keys and picking the top 2,048 ran once per user and layer. Neighbouring users now share a launch, as many as the score buffer holds. In a profile at about 4,100 tokens, the old way took about 20% of GPU time.
- **Cache writes:** keys, values and index keys are written in one launch per layer, through a table with one cache address per row. CPU launch time per step fell from 7-11 ms to 1.3 ms at 64 users.

Greedy output of 64 users was identical before and after each of these changes; for the search, with chats of about 1,500 to 6,000 tokens.

### Batches of up to 256 tokens

A batch step held at most 128 tokens, so with 64 users there was room for only one draft each. It now holds 256, enough for a full draft window (4 tokens) per user. Greedy output of 64 users was identical with both limits.

### Filtered output head (`BASALT_VHEAD=0` turns it off)

With one slot, a 2-bit copy of the output head finds the likely tokens, and only the rows near the top are then scored exactly. Requests that need every score still get the exact head.

### No CPU hand-off (`BASALT_FULL_CARD=0` turns it off)

When every expert is on the card, the kernels that pass work to the CPU are skipped.

### 4-bit DeltaProduct inputs (`BASALT_GDP4=1`)

The input projections of the 32 DeltaProduct layers are converted from MXFP8 to NVFP4 at startup, so one user's step reads less memory. It needs `--max-running 1`. Prompts keep the 8-bit weights, and no extra model file is needed.

### For measuring

- `BASALT_BATCH_PROF=1` prints where the host's time goes, every 200 batch windows.
- `mistral5_kernels_parity --batch-bench` times the old and tensor-core kernels at 8 to 96 rows (build with `-DBUILD_TESTING=ON`).

## What did not help

- **D8, an external draft model:** slower than the built-in drafter on chat and prose.
- **Tensor cores for the routed experts:** 3-40% slower at every size tested.
- **An INT8 KV cache:** +0.4% on chat and +3% on structured output for one user. We kept FP8.

## Limits

- Tested on Mistral 5 Nano and one card type only.
- The batch changes were tested with up to 64 users per card and about 6,000 tokens of context.
- The changed kernels have no unit tests of their own yet; they were checked by comparing whole outputs.
- The switches are environment variables, which Basalt's contribution rules do not allow. They would have to change before going upstream.

## Running it

Build as described in [docs/building.md](docs/building.md).

```bash
# many users
BASALT_BATCH_TENSOR=1 basalt --model Mistral-5-Nano-Preview-MXFP4.basalt --serve --kv fp8 --max-context 32768 --max-running 64 --spec 4

# one user, fastest
BASALT_GDP4=1 basalt --model Mistral-5-Nano-Preview-MXFP4.basalt --serve --kv fp8 --max-context 65536 --max-running 1 --spec 4
```
