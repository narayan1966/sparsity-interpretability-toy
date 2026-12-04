"""Download TinyStories, train a byte-level BPE tokenizer and write token files.

    python prep_data.py --out data/tinystories

Output in --out: train.bin, val.bin (uint16 token ids), tokenizer.json, meta.json.
To use your own text instead, pass --train-file and --val-file (documents separated
by the marker given in --sep).

Needs:  pip install tokenizers numpy
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "val": "TinyStoriesV2-GPT4-valid.txt"}


def download(name, dst):
    if dst.exists() and dst.stat().st_size > 0:
        print(f"have {dst}")
        return
    print(f"downloading {name} ...")
    urllib.request.urlretrieve(BASE + name, dst)


def read_docs(path, sep):
    """Yield documents one at a time (the files are large, so read in chunks)."""
    buf = ""
    with open(path, encoding="utf-8", errors="ignore") as f:
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(sep)
            buf = parts.pop()
            for p in parts:
                p = p.strip()
                if p:
                    yield p
    if buf.strip():
        yield buf.strip()


def train_tokenizer(path, sep, vocab, eot, max_docs):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[eot], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())

    def it():
        for i, d in enumerate(read_docs(path, sep)):
            if i >= max_docs:
                return
            yield d

    tok.train_from_iterator(it(), trainer)
    return tok


def encode_file(tok, path, sep, out, eot_id, batch=4096):
    n = 0
    with open(out, "wb") as f:
        docs = []

        def flush():
            nonlocal n
            if not docs:
                return
            ids = []
            for e in tok.encode_batch(docs):
                ids.extend(e.ids)
                ids.append(eot_id)
            a = np.asarray(ids, dtype=np.uint16)
            f.write(a.tobytes())
            n += len(a)
            docs.clear()

        for d in read_docs(path, sep):
            docs.append(d)
            if len(docs) >= batch:
                flush()
        flush()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tinystories")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--sep", default="<|endoftext|>")
    ap.add_argument("--train-file", help="local text file instead of downloading TinyStories")
    ap.add_argument("--val-file")
    ap.add_argument("--tok-docs", type=int, default=200000, help="documents used to train the tokenizer")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.train_file:
        train_txt, val_txt = Path(a.train_file), Path(a.val_file or a.train_file)
    else:
        train_txt, val_txt = out / FILES["train"], out / FILES["val"]
        for k, p in ((k, out / v) for k, v in FILES.items()):
            download(FILES[k], p)
    assert a.vocab <= 65535, "token ids are stored as uint16"
    tok = train_tokenizer(train_txt, a.sep, a.vocab, a.sep, a.tok_docs)
    eot_id = tok.token_to_id(a.sep)
    tok.save(str(out / "tokenizer.json"))
    meta = {"vocab_size": tok.get_vocab_size(), "eot_id": eot_id}
    for split, path in (("train", train_txt), ("val", val_txt)):
        meta[f"{split}_tokens"] = encode_file(tok, path, a.sep, out / f"{split}.bin", eot_id)
        print(f"{split}: {meta[f'{split}_tokens']:,} tokens")
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
