"""Train a byte-level BPE tokenizer on the brainrot corpus."""

import argparse
import json

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--out", default="data/tokenizer.json")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--special-token", default="<|endoftext|>")
    args = ap.parse_args()

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=[args.special_token],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train([args.corpus], trainer)
    tok.save(args.out)

    eos_id = tok.token_to_id(args.special_token)
    info = {"vocab_size": tok.get_vocab_size(), "eos_token": args.special_token, "eos_token_id": eos_id}
    print(json.dumps(info))
    with open(args.out.replace(".json", "_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
