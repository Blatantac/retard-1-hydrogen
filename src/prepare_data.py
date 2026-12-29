"""Build the brainrot corpus and tokenize it.

Stages:
  corpus   -> data/corpus.txt (+ data/corpus_stats.json)
  tokenize -> data/train.bin, data/val.bin (uint16 token ids)

Run with the project venv:  .venv/Scripts/python.exe src/prepare_data.py --stage corpus
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

SEP = "\n<|endoftext|>\n"


def _clean(text) -> str:
    if text is None:
        return ""
    return str(text).replace("\r\n", "\n").replace("\x00", "").strip()


class CorpusWriter:
    def __init__(self, path: Path, max_chars: int = 100000):
        self.f = open(path, "w", encoding="utf-8", newline="\n")
        self.docs = 0
        self.chars = 0
        self.per_source: dict[str, dict] = {}
        self.max_chars = max_chars

    def add(self, source: str, doc: str):
        doc = doc.strip()
        if not doc:
            return
        if len(doc) > self.max_chars:
            doc = doc[: self.max_chars]
        if self.docs:
            self.f.write(SEP)
        self.f.write(doc)
        self.docs += 1
        self.chars += len(doc)
        st = self.per_source.setdefault(source, {"docs": 0, "chars": 0})
        st["docs"] += 1
        st["chars"] += len(doc)

    def close(self):
        self.f.close()


def _messages_to_doc(messages, roles: set[str] | None = None) -> str:
    lines = []
    for m in messages:
        role = _clean(m.get("role", "user")) or "user"
        content = _clean(m.get("content", ""))
        if roles is not None and role not in roles:
            continue
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _read_jsonl(path: Path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def add_small_datasets(w: CorpusWriter, raw: Path):
    b = raw / "brainrot"

    p = b / "shvn_train.jsonl"
    for split in ["shvn_train.jsonl", "shvn_val.jsonl"]:
        for obj in _read_jsonl(b / split):
            s, t = _clean(obj.get("source")), _clean(obj.get("target"))
            if s and t:
                w.add("shvn_brainrot", f"standard english: {s}\nbrainrot: {t}")

    for obj in _read_jsonl(b / "genalpha_andy.jsonl"):
        doc = _messages_to_doc(obj.get("messages", []))
        if doc:
            w.add("genalpha_andy", doc)

    for obj in _read_jsonl(b / "grenishrai_conv.jsonl"):
        doc = _messages_to_doc(obj.get("messages", []))
        if doc:
            w.add("grenishrai_conv", doc)

    for obj in _read_jsonl(b / "svshrithik.jsonl"):
        i, r = _clean(obj.get("instruction")), _clean(obj.get("response"))
        if i and r:
            w.add("svshrithik", f"user: {i}\nassistant: {r}")

    for fn in ["goofy_xk_large.csv", "goofy_xk.csv"]:
        path = b / fn
        if not path.exists():
            continue
        convs: dict[str, list[str]] = {}
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                cid = _clean(row.get("conversation_id"))
                role = _clean(row.get("role")) or "user"
                content = _clean(row.get("content"))
                if content:
                    convs.setdefault(cid, []).append(f"{role}: {content}")
        for cid, lines in convs.items():
            w.add(fn.removesuffix(".csv"), "\n".join(lines))

    path = b / "projolx_genz.csv"
    if path.exists():
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                n, g = _clean(row.get("normal")), _clean(row.get("gen_z"))
                if n and g:
                    w.add("projolx_genz", f"standard english: {n}\nbrainrot: {g}")

    path = b / "genz_slang.csv"
    if path.exists():
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                parts = []
                for label, key in [("slang", "Slang"), ("meaning", "Description"), ("example", "Example"), ("context", "Context")]:
                    v = _clean(row.get(key))
                    if v:
                        parts.append(f"{label}: {v}")
                if parts:
                    w.add("genz_slang", "\n".join(parts))


def add_urban_dictionary(w: CorpusWriter, raw: Path):
    path = raw / "ud" / "urban_dict.jsonl"
    if not path.exists():
        return
    for obj in _read_jsonl(path):
        word = _clean(obj.get("word"))
        definition = _clean(obj.get("definition"))
        example = _clean(obj.get("example"))
        if not word or not definition:
            continue
        doc = f"slang: {word}\ndefinition: {definition}"
        if example:
            doc += f"\nexample: {example}"
        w.add("urban_dictionary", doc)


def add_chan25(w: CorpusWriter, raw: Path):
    path = raw / "shitpost" / "chan25.parquet"
    if not path.exists():
        return
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("pyarrow not installed; skipping chan25.parquet", file=sys.stderr)
        return
    table = pq.read_table(path, columns=["site", "thread_id", "position_in_thread", "username", "text"])
    cols = {name: table.column(name).to_pylist() for name in table.column_names}
    threads: dict[tuple, list[tuple]] = {}
    for i in range(table.num_rows):
        text = _clean(cols["text"][i])
        if len(text) < 2:
            continue
        key = (cols["site"][i], cols["thread_id"][i])
        threads.setdefault(key, []).append((cols["position_in_thread"][i] or 0, cols["username"][i] or "Anonymous", text))
    for key, posts in threads.items():
        posts.sort(key=lambda p: p[0])
        lines = [f"{u}: {t}" for _, u, t in posts]
        w.add("chan25", "\n".join(lines))
    del table, cols, threads


def add_chan3(w: CorpusWriter, raw: Path):
    path = raw / "shitpost" / "chan3.jsonl"
    if not path.exists():
        return
    with open(path, "rb") as f:
        for raw_line in f:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                fixed = raw_line.decode("utf-8").encode("latin-1", errors="replace").decode("utf-8", errors="replace")
                obj = json.loads(fixed)
            except Exception:
                continue
            lines = []
            for m in obj.get("messages", []):
                role = _clean(m.get("role")) or "anon"
                content = _clean(m.get("content")).replace("<|start|>", "").replace("<|end|>", "").strip()
                if content:
                    lines.append(f"{role}: {content}")
            if lines:
                w.add("chan3", "\n".join(lines))


def stage_corpus(args):
    raw = Path(args.raw_dir)
    out = Path(args.data_dir) / "corpus.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    w = CorpusWriter(out)
    for _ in range(args.small_repeat):
        add_small_datasets(w, raw)
    add_urban_dictionary(w, raw)
    if not args.skip_chan25:
        add_chan25(w, raw)
    if not args.skip_chan3:
        add_chan3(w, raw)
    w.close()
    stats = {"docs": w.docs, "chars": w.chars, "per_source": w.per_source}
    with open(Path(args.data_dir) / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "per_source"}, indent=2))
    for src, st in sorted(w.per_source.items(), key=lambda kv: -kv[1]["chars"]):
        print(f"  {src:20s} docs={st['docs']:>9,} chars={st['chars']:>13,}")


def stage_tokenize(args):
    from tokenizers import Tokenizer
    import numpy as np

    data_dir = Path(args.data_dir)
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = tok.get_vocab_size()
    corpus = (data_dir / "corpus.txt").read_text(encoding="utf-8")
    docs = [d.strip() for d in corpus.split("<|endoftext|>") if d.strip()]
    del corpus
    rng = random.Random(args.seed)
    rng.shuffle(docs)
    n_val_docs = max(100, int(len(docs) * args.val_frac))
    val_docs, train_docs = docs[:n_val_docs], docs[n_val_docs:]

    def encode_split(split, path):
        total = 0
        buf = bytearray()
        with open(path, "wb") as f:
            for i in range(0, len(split), args.batch_docs):
                encs = tok.encode_batch(split[i : i + args.batch_docs])
                for enc in encs:
                    buf += np.asarray(enc.ids + [eos_id], dtype=np.uint16).tobytes()
                    total += len(enc.ids) + 1
                if len(buf) >= 32_000_000:
                    f.write(buf)
                    buf.clear()
            if buf:
                f.write(buf)
        return total

    val_tokens = encode_split(val_docs, data_dir / "val.bin")
    train_tokens = encode_split(train_docs, data_dir / "train.bin")
    print(f"docs: total={len(docs):,} train={len(train_docs):,} val={len(val_docs):,}")
    print(f"wrote train.bin ({train_tokens:,} tokens) and val.bin ({val_tokens:,} tokens)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["corpus", "tokenize"], required=True)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--small-repeat", type=int, default=10,
                    help="repeat the small curated brainrot datasets this many times to oversample them")
    ap.add_argument("--skip-chan25", action="store_true")
    ap.add_argument("--skip-chan3", action="store_true")
    ap.add_argument("--batch-docs", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.005)
    ap.add_argument("--min-val-tokens", type=int, default=100_000)
    ap.add_argument("--max-val-tokens", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    if args.stage == "corpus":
        stage_corpus(args)
    else:
        stage_tokenize(args)


if __name__ == "__main__":
    main()
