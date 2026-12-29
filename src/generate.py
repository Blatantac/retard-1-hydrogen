"""Generate text from a Retard 1 hydrogen checkpoint."""

from __future__ import annotations

import argparse
import sys

import torch
from tokenizers import Tokenizer

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from model import GPT, GPTConfig


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = GPTConfig.from_dict(ckpt["model_cfg"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg, ckpt.get("step"), ckpt.get("tokens_seen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/retard-1-hydrogen/best.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--prompt", default="bro ")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-eos-stop", action="store_true", help="do not stop generation at <|endoftext|>")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    model, cfg, step, tokens_seen = load_model(args.ckpt, device)
    tok = Tokenizer.from_file(args.tokenizer)
    ids = tok.encode(args.prompt).ids
    if not ids:
        ids = [cfg.eos_token_id]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = None if args.no_eos_stop else cfg.eos_token_id
    y = model.generate(
        x,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_token_id=eos_id,
    )
    print(f"[ckpt step={step} tokens_seen={tokens_seen:,} params={model.num_params():,}]")
    text = tok.decode(y[0].tolist())
    if eos_id is not None:
        text = text.split("<|endoftext|>")[0]
    print(text)


if __name__ == "__main__":
    main()
