"""Train Retard 1 hydrogen on the tokenized brainrot corpus."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model.json")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="checkpoints/retard-1-hydrogen")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume", default="auto", help="'auto', 'none', or path to checkpoint")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-interval", type=int, default=1000)
    ap.add_argument("--sample-tokens", type=int, default=64)
    ap.add_argument("--no-samples", action="store_true")
    return ap.parse_args()


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_lr(opt, lr: float):
    for g in opt.param_groups:
        g["lr"] = lr


def get_lr(step: int, lr: float, min_lr: float, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (lr - min_lr)


def get_batch(data: np.ndarray, batch_size: int, seq_len: int, device: torch.device):
    n = len(data) - seq_len - 1
    ix = np.random.randint(0, n, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def estimate_val_loss(model, val_data, batch_size, seq_len, device, eval_batches, autocast_ctx, generator):
    model.eval()
    rng_state = np.random.get_state()
    np.random.seed(1234)
    losses = []
    for _ in range(eval_batches):
        x, y = get_batch(val_data, batch_size, seq_len, device)
        with autocast_ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    np.random.set_state(rng_state)
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def generate_samples(model, tokenizer, prompts, device, autocast_ctx, max_new_tokens, eos_id):
    model.eval()
    out = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with autocast_ctx:
            y = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.9, top_k=50, top_p=0.95, eos_token_id=eos_id)
        text = tokenizer.decode(y[0].tolist())
        out.append(text)
    model.train()
    return out


def save_checkpoint(path: Path, model, opt, scaler, step, best_val, cfg: GPTConfig, train_cfg: dict,
                    tokens_seen: int, include_optimizer: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_cfg": cfg.to_dict(),
        "model": model.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val": best_val,
        "train_cfg": train_cfg,
    }
    if include_optimizer:
        ckpt["optimizer"] = opt.state_dict()
        ckpt["scaler"] = scaler.state_dict() if scaler is not None else None
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    full_cfg = load_config(args.config)
    mcfg = GPTConfig.from_dict(full_cfg["model"])
    tcfg = dict(full_cfg.get("train", {}))
    for k, v in {
        "max_steps": args.max_steps,
        "micro_batch_size": args.micro_batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
    }.items():
        if v is not None:
            tcfg[k] = v

    max_steps = tcfg["max_steps"]
    micro_bs = tcfg["micro_batch_size"]
    grad_accum = tcfg["grad_accum"]
    lr_max = tcfg["learning_rate"]
    min_lr = tcfg["min_lr"]
    warmup = tcfg["warmup_steps"]
    weight_decay = tcfg["weight_decay"]
    seq_len = mcfg.max_seq_len
    tokens_per_step = micro_bs * grad_accum * seq_len

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dtype = args.dtype
    if dtype == "auto":
        if device.type == "cuda":
            dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            dtype = "fp32"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    if device.type == "cuda" and amp_dtype is not None:
        autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        autocast_ctx = torch.autocast(device_type="cpu", enabled=False)
        if dtype in ("bf16", "fp16"):
            dtype = "fp32"
    use_scaler = device.type == "cuda" and dtype == "fp16"

    data_dir = Path(args.data_dir)
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    tokenizer = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    if tokenizer.get_vocab_size() != mcfg.vocab_size:
        raise SystemExit(f"tokenizer vocab {tokenizer.get_vocab_size()} != model vocab {mcfg.vocab_size}")

    model = GPT(mcfg).to(device)
    n_params = model.num_params()
    print(f"device={device} dtype={dtype} params={n_params:,} ({n_params/1e6:.1f}M) "
          f"train_tokens={len(train_data):,} val_tokens={len(val_data):,} "
          f"tokens_per_step={tokens_per_step:,} max_steps={max_steps}", flush=True)
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)} | bf16_supported={torch.cuda.is_bf16_supported()}", flush=True)

    decay_params = [p for p in model.parameters() if p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr_max,
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None
    if scaler is None:
        scaler = torch.cuda.amp.GradScaler(enabled=False) if device.type == "cuda" else _DummyScaler()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    start_step = 0
    best_val = float("inf")
    tokens_seen = 0
    resume_path = None
    if args.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
    elif args.resume != "none":
        resume_path = Path(args.resume)
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler") is not None:
            try:
                scaler.load_state_dict(ckpt["scaler"])
            except Exception:
                pass
        start_step = ckpt["step"] + 1
        tokens_seen = ckpt.get("tokens_seen", start_step * tokens_per_step)
        best_val = ckpt.get("best_val", float("inf"))
        mcfg = GPTConfig.from_dict(ckpt["model_cfg"])
        print(f"resumed from {resume_path} at step {start_step}", flush=True)

    prompts = tcfg.get("sample_prompts", ["bro ", "skibidi ", "yo chat "])
    eos_id = mcfg.eos_token_id
    t_start = time.time()
    t_log = time.time()
    loss_acc = 0.0
    log_entries = 0

    for step in range(start_step, max_steps):
        lr = get_lr(step, lr_max, min_lr, warmup, max_steps)
        set_lr(opt, lr)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_data, micro_bs, seq_len, device)
            with autocast_ctx:
                _, loss = model(x, y)
            loss = loss / grad_accum
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        if use_scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        loss_acc += loss_sum
        log_entries += 1
        tokens_seen += tokens_per_step
        step += 1

        if step % args.log_interval == 0 or step == start_step + 1:
            now = time.time()
            dt = now - t_log
            tok_s = tokens_per_step * log_entries / max(dt, 1e-6)
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            msg = (f"step {step}/{max_steps} | loss {loss_acc/log_entries:.4f} | lr {lr:.2e} | "
                   f"{tok_s:,.0f} tok/s | {dt/log_entries:.2f}s/step | mem {mem:.1f}GB | "
                   f"elapsed {(now-t_start)/60:.1f}m")
            print(msg, flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": step, "loss": loss_acc / log_entries, "lr": lr,
                    "tokens_per_sec": tok_s, "mem_gb": mem, "tokens_seen": tokens_seen,
                    "elapsed_min": (now - t_start) / 60,
                }) + "\n")
            loss_acc = 0.0
            log_entries = 0
            t_log = now

        if step % args.eval_interval == 0 or step == max_steps:
            val_loss = estimate_val_loss(model, val_data, micro_bs, seq_len, device,
                                         args.eval_batches, autocast_ctx, None)
            print(f"  eval step {step}: val_loss {val_loss:.4f} (ppl {math.exp(min(val_loss, 20)):.1f})", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "val_loss": val_loss, "tokens_seen": tokens_seen}) + "\n")
            if not args.no_samples:
                samples = generate_samples(model, tokenizer, prompts, device, autocast_ctx,
                                           args.sample_tokens, eos_id)
                for prompt, text in zip(prompts, samples):
                    print(f"  sample {prompt!r} -> {text[:300]!r}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(out_dir / "best.pt", model, opt, scaler if use_scaler else None,
                                step, best_val, mcfg, tcfg, tokens_seen, include_optimizer=False)

        if step % args.save_interval == 0:
            save_checkpoint(out_dir / "latest.pt", model, opt, scaler if use_scaler else None,
                            step, best_val, mcfg, tcfg, tokens_seen)

    save_checkpoint(out_dir / "final.pt", model, opt, scaler if use_scaler else None,
                    max_steps, best_val, mcfg, tcfg, tokens_seen)
    print(f"done. tokens_seen={tokens_seen:,} best_val={best_val:.4f} out={out_dir}", flush=True)


class _DummyScaler:
    def scale(self, x):
        return x

    def unscale_(self, opt):
        pass

    def step(self, opt):
        opt.step()

    def update(self):
        pass

    def state_dict(self):
        return None

    def load_state_dict(self, sd):
        pass


if __name__ == "__main__":
    main()
