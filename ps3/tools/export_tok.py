#!/usr/bin/env python3
"""
Export tokenizer.json -> tok.bin for the ppc64 engine.

Byte-level BPE: vocab/merge strings in tokenizer.json are GPT2 byte-unicode
mapped; we invert the map so tokens are stored as raw bytes.

Format:
  header: magic 'TKM1' u32 | n_vocab u32 | n_merges u32 | n_special u32
  vocab:  n_vocab x {u16 len, bytes[len]}
  merges: n_merges x {u32 rank, u16 lenA, bytesA, u16 lenB, bytesB}
  special: n_special x {u32 id, u16 len, bytes}
"""
import json, struct, sys

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}

def tok_to_bytes(s: str) -> bytes:
    out = bytearray()
    for ch in s:
        if ch in U2B:
            out.append(U2B[ch])
        else:
            out += ch.encode("utf-8")
    return bytes(out)

def main(src, dst):
    t = json.load(open(src))
    vocab = t["model"]["vocab"]          # token_str -> id
    merges = t["model"]["merges"]        # list of "A B" (or [A,B])
    added = t.get("added_tokens", [])

    # invert vocab: id -> bytes
    id2bytes = [None] * len(vocab)
    for s, i in vocab.items():
        id2bytes[i] = tok_to_bytes(s)

    specials = []
    for a in added:
        b = tok_to_bytes(a["content"])
        # skip degenerate specials (e.g. id0 = single space) that would
        # match everywhere during greedy encode
        if len(b) >= 3 and b.startswith(b"<"):
            specials.append((a["id"], b))

    out = bytearray()
    out += b"TKM1"
    out += struct.pack("<III", len(vocab), len(merges), len(specials))
    for i in range(len(vocab)):
        b = id2bytes[i]
        out += struct.pack("<H", len(b)) + b
    for rank, m in enumerate(merges):
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m
        ba, bb = tok_to_bytes(a), tok_to_bytes(b)
        out += struct.pack("<IHH", rank, len(ba), len(bb)) + ba + bb
    for i, b in specials:
        out += struct.pack("<IH", i, len(b)) + b

    open(dst, "wb").write(out)
    print(f"wrote {dst}: {len(out)/1e6:.2f} MB, vocab={len(vocab)} merges={len(merges)} special={len(specials)}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
