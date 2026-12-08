import pickle, sys
from transformers import AutoTokenizer
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))
tok = AutoTokenizer.from_pretrained(sys.argv[1])
b2u = bytes_to_unicode(); u2b = {v: k for k, v in b2u.items()}
def piece(t):
    s = tok.convert_ids_to_tokens(t)
    try: return bytes(u2b[c] for c in s)
    except KeyError: return s.encode()
def incomplete(b):            # llama-server validate_utf8 on a single-token text
    n = len(b)
    for i in range(1, min(4, n) + 1):
        c = b[n - i]
        if (c & 0xE0) == 0xC0 and i < 2: return True
        if (c & 0xF0) == 0xE0 and i < 3: return True
        if (c & 0xF8) == 0xF0 and i < 4: return True
    return False
rec = pickle.load(open(sys.argv[2], "rb"))
for task in ("hellaswag", "mmlu"):
    pairs = [(c, k) for t, c, k in rec if t == task]
    hits = [(i, j, k[j], piece(k[j])) for i, (c, k) in enumerate(pairs) for j in range(len(k)) if incomplete(piece(k[j]))]
    print(task, "pairs", len(pairs), "incomplete-token positions", len(hits), "pairs affected", len({h[0] for h in hits}))
    for h in hits[:10]: print("  pair", h[0], "item", h[0] // 4, "pos", h[1], "id", h[2], h[3], repr(tok.decode(pairs[h[0]][1])[:80]))
