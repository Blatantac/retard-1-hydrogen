# Retard 1 hydrogen

A 0.2B-parameter, 1024-token-context causal language model trained from scratch on a
"brainrot" / internet-slop corpus on a single **AMD Radeon RX 9070 XT (16 GB)** using
**native Windows ROCm PyTorch wheels**.

## Specs

| Property | Value |
| --- | --- |
| Parameters | **196,637,696 (196.6M)** — 179.9M non-embedding |
| Context length | **1024 tokens** |
| Tokenizer | byte-level BPE, 16,384 tokens, `<\|endoftext\|>` = id 0 |
| Architecture | Llama-style decoder: 14 layers, d_model 1024, 16 heads (head dim 64), SwiGLU d_ff 2816, RMSNorm, RoPE (theta 10000), tied embeddings, no biases |
| Precision | bf16 autocast, fp32 master weights, AdamW |
| Training speed | ~34–35k tokens/s (~0.94 s per 32,768-token step), 7.6 GB peak VRAM |

## Data

Raw sources (Hugging Face datasets) and how they are used:

| Dataset | Content | Used as |
| --- | --- | --- |
| `shvn22k/brainrot-dataset` | 6.2k standard-English → brainrot translations | curated brainrot, repeated 10x |
| `Andy-ML-And-AI/gen-alpha-brainrot` | 600 Gen Alpha brainrot chat dialogues | curated brainrot, 10x |
| `grenishrai/brainrot-conversation` | 2k multi-turn brainrot conversations | curated brainrot, 10x |
| `svshrithik12/brainrot` | 1.3k instruction/response pairs | curated brainrot, 10x |
| `GoofyLM/Brainrot-xK-large` | 10.9k-row synthetic brainrot chat | curated brainrot, 10x |
| `GoofyLM/Brainrot-xK` | 3.8k-row synthetic brainrot chat | curated brainrot, 10x |
| `projolx/genz_brainrot_dataset` | 3.2k sentence → Gen Z rewrites | curated brainrot, 10x |
| `MLBtrio/genz-slang-dataset` | 1.8k slang entries | curated brainrot, 10x |
| `georgiyozhegov/urbandictionary` | 153k Urban Dictionary entries (CC-BY-SA-4.0) | definitions with examples |
| `simonko912/chan-shitpost-2.5` | 1.7M imageboard/forum/IRC shitposts (Apache-2.0) | thread-grouped docs |
| `simonko912/chan-shitpost-3` | 753k messages, 17k threads (Apache-2.0) | thread-grouped docs, mojibake fixed |

- The curated Gen Alpha "brainrot" datasets are tiny on their own (~4.6 MB total), so they
  are **oversampled 10x** to make up ~8% of the final token stream. Without that they
  would be <1% and drowned out by 4chan/Urban Dictionary text.
- Final tokenized corpus: **145,555,729 train tokens + 793,015 validation tokens**
  (415,706 documents, ~532 MB of text).
- `DataDump1/copypasta_reddit` (~4 GB Reddit copypasta) was skipped because it is gated
  behind a Hugging Face login. `kuzheren/50-hours-of-brainrot` is 31 GB of video and was
  not usable for text training.
- The corpus is unfiltered internet content (4chan, Urban Dictionary, etc.) scraped from
  public datasets; expect edgy/offensive text and check each dataset's license before
  redistributing the trained model.

## Project layout

```
configs/model.json       model architecture + training hyperparameters
src/model.py             GPT implementation (RMSNorm, RoPE, SDPA, SwiGLU)
src/prepare_data.py      raw datasets -> data/corpus.txt -> train.bin / val.bin
src/train_tokenizer.py   byte-level BPE tokenizer -> data/tokenizer.json
src/train.py             training loop (bf16, cosine LR, eval, sampling, checkpoint/resume)
src/generate.py          sample text from a checkpoint
data/                    generated corpus, tokenizer, token bins (gitignored)
checkpoints/             checkpoints + train_log.jsonl + console.log (gitignored)
```

## Environment setup (Windows + RX 9070 XT)

Official PyTorch ROCm wheels are Linux-only, and WSL2 is unavailable on this machine, so
this uses AMD's native Windows ROCm nightly index (gfx1201 is marked tested on Windows in
TheRock's `SUPPORTED_GPUS.md`):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]"
.venv\Scripts\python.exe -m pip install numpy "tokenizers==0.23.3" pyarrow
```

Installed: `torch 2.15.0+rocm10.4.0a20261228`, `rocm-sdk 10.4.0a20261228`. Note
`tokenizers` is pinned to 0.23.3 because 1.0 removed the classic `trainers` BPE API.

## Reproducing the pipeline

Run from the project root with the venv Python:

```powershell
# 1. Build data/corpus.txt from data/raw/ (downloads are listed above; small ones via HF resolve URLs)
.venv\Scripts\python.exe src\prepare_data.py --stage corpus
# 2. Train the 16,384-token BPE tokenizer
.venv\Scripts\python.exe src\train_tokenizer.py --corpus data\corpus.txt --out data\tokenizer.json --vocab-size 16384
# 3. Tokenize to uint16 bins: data/train.bin (145.6M tokens), data/val.bin (0.79M tokens)
.venv\Scripts\python.exe src\prepare_data.py --stage tokenize
# 4. Train (resumes from checkpoints/retard-1-hydrogen/latest.pt automatically)
.venv\Scripts\python.exe src\train.py --config configs\model.json --out-dir checkpoints\retard-1-hydrogen
# 5. Generate
.venv\Scripts\python.exe src\generate.py --ckpt checkpoints\retard-1-hydrogen\best.pt --prompt "bro " --max-new-tokens 150
```

Training hyperparameters (`configs/model.json`): 3 epochs = 13,326 steps × 32,768 tokens
(micro-batch 4 × grad-accum 8 × 1024 ctx), AdamW lr 6e-4 → 6e-5 cosine, 300-step warmup,
weight decay 0.1, grad clip 1.0, bf16. Expected wall time ≈ 3.5 h on the RX 9070 XT.

Useful flags: `--max-steps N`, `--resume none|auto|<path>`, `--dtype bf16|fp16`,
`--micro-batch-size`, `--grad-accum`, `--learning-rate`, `--eval-interval`,
`--save-interval`, `--no-samples`.

## Harness (Windows & Apple Silicon)

An interactive cross-platform harness lives in a separate repository:
**https://github.com/Blatantac/retard-1-hydrogen-harness**

- `chat` REPL, one-shot `generate`, `meter`, `info`, and `fetch` commands
- live **token-context meter** (bar, tokens used / 1,024, %, free, reply budget, trims)
- KV-cached streaming generation with a byte-level incremental UTF-8 decoder
- runs on Windows (ROCm / CUDA / CPU) and Apple Silicon Macs including M4 (MPS)
- auto-downloads `best.pt` from the [v1.0 release](https://github.com/Blatantac/retard-1-hydrogen/releases/tag/v1.0)
  (786.6 MB, SHA-256 `8b5fb65b…d9a4`) and bundles the tokenizer

## Training progress

**Completed** all 13,326 steps (3 epochs, 436,633,600 tokens seen) in ~4 h total,
including one pause/resume. Final val loss **2.6542 (ppl 14.2)**; best val loss
**2.6493 (ppl 14.1)** at step 13,000, saved as `best.pt`. Val loss was still creeping
down at the end, so the model was data-limited rather than heavily overfit.

| Step | Tokens seen | Train loss | Val loss | Notes |
| --- | --- | --- | --- | --- |
| 0 | 0 | 9.92 | – | init (≈ ln 16384) |
| 250 | 8.19M | 5.13 | 5.05 (ppl 157) | first `best.pt`; imageboard `>>quote` syntax emerging |
| 500 | 16.4M | 4.64 | 4.54 (ppl 94) | attempt 1 crashed here on the cp932 print bug |
| 1,000 | 32.8M | 4.03 | 3.91 (ppl 50) | first `latest.pt` |
| 2,000 | 65.5M | 3.46 | 3.31 (ppl 27) | |
| 4,000 | 131.1M | 3.04 | 3.01 (ppl 20) | |
| 6,000 | 196.6M | 2.94 | 2.83 (ppl 17) | `latest.pt` resume point |
| 6,500 | 213.0M | 2.87 | 2.81 (ppl 17) | paused at step 6,730, resumed from step 6,001 |
| 9,000 | 294.9M | – | 2.71 (ppl 15) | end of epoch 2 |
| 13,000 | 426.0M | – | 2.65 (ppl 14.1) | `best.pt` |
| 13,326 | 436.6M | ~2.57 | 2.65 (ppl 14.2) | end of epoch 3 (`final.pt`, `latest.pt`) |

Checkpoints in `checkpoints/retard-1-hydrogen/`: `best.pt` (step 13,000, weights only,
0.79 GB, for inference), `latest.pt` / `final.pt` (step 13,326, full resume state,
2.36 GB). Logs: `console.log`, `train_log.jsonl`.

Generation stops at `<|endoftext|>` by default (`--no-eos-stop` disables this). Without
EOS stopping the model drifts across document boundaries and smears formats together.

### Sample outputs (`best.pt`, temperature 0.7–0.9)

```
standard english: This homework is very hard
brainrot: this homework is a 747 pizza
```

```
user: bro i failed my math test
assistant: ur grade didn't do that lol you prob just got that fanum tax on your lunch money
```

```
skibidi  mewing gyatt, sigma jimin
user: baby?
assistant: ohio heirloom way, skibidi bread crumb
```

The brainrot voice comes through when prompted in the `user:` / `assistant:` or
`standard english:` / `brainrot:` formats from the curated data. Open-ended prompts
default to imageboard / Urban Dictionary style because ~90% of training tokens come from
those two sources, and outputs can be vulgar because the corpus is unfiltered.

### Next steps to improve quality

- Rebuild the corpus toward Gen Alpha brainrot: downweight or drop 4chan / Urban
  Dictionary and add more real/synthetic brainrot dialogue, then retrain.
- Or fine-tune a pretrained 0.2–0.4B model (e.g. SmolLM2-360M) on the curated brainrot
  data, which will be much more fluent at this data scale.

### Run history notes

Attempt 1 (kept as `console_attempt1.log` / `train_log_attempt1.jsonl`) stopped at step
500 because printing a sample containing a `\ufffd` replacement char raised
`UnicodeEncodeError: 'cp932' codec can't encode character`. Fixed by reconfiguring
stdout/stderr to UTF-8 with `errors="replace"` at the top of `src/train.py` and
`src/generate.py`; the run was restarted from step 0. It was later paused at step
6,730 and resumed from `latest.pt` (step 6,000), replaying steps 6,001–6,730 (~11 min).

## Open questions / what I need from you

1. **From-scratch 200M vs fine-tune.** There are only ~5 MB of genuine "brainrot" text
   on Hugging Face (the rest is 4chan/Urban Dictionary slop). A from-scratch 200M model
   is compute-starved at 145M tokens (Chinchilla-optimal would be ~4B tokens). If you
   want a *fluent* brainrot chatbot quickly, fine-tuning an existing 0.2–0.4B model
   (e.g. SmolLM2-135M/360M or the existing `GoofyLM/BrainrotLM2-Assistant-362M`) on the
   curated data would work far better. The current from-scratch run follows your
   0.2B / 1k-context spec literally.
2. **More brainrot data.** If you have Discord/WhatsApp/Telegram exports, saved TikTok
   captions, your own folder of brainrot text, or an LLM API key to synthesize more
   dialogues, dropping them in `data/raw/` and extending `prepare_data.py` would improve
   the model much more than extra training time on the current corpus.
3. **Run length / compute.** Default is 3 epochs (~3.5 h) on this GPU. We can stop at
   `best.pt`, extend to more epochs (will start overfitting), or rent a cloud GPU for a
   bigger corpus.
4. **Content filter.** The current corpus includes raw 4chan/Urban Dictionary text.
   Say if you want a cleaned/curated-only variant (only the ~5 MB brainrot datasets).
