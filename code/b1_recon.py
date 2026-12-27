"""B1: reconstruction of training-free (k-means) NCM tokenizers vs. the official trained one (TinyStories).

Token accuracy after the first k levels (k = 1..n), build time, dead codes, decoder check.
Variants: official | km_d384 | km_d768 | km_d384_last8192 (several seeds for the k-means ones).
Blind barrier: most frequent token everywhere.

  python b1_recon.py <out.json> [n_val] [seeds]
"""
import json, sys
from collections import Counter
from common import *
import numpy as np
from kmeans_tok import build, check_decoder, save

OUT = sys.argv[1]
N_VAL = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
SEEDS = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]
tr = np.load(f"{WORK}/train_tokens.npy", mmap_mode="r")
va = np.load(f"{WORK}/val_tokens.npy")[:N_VAL]
LEVELS = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]


@torch.no_grad()
def per_level_acc(vqm, B=64):
    hits = torch.zeros(len(LEVELS), dtype=torch.float64); n = 0
    used = [set() for _ in LEVELS]; starts = np.cumsum([0] + LEVELS)
    for i in range(0, len(va), B):
        x = torch.as_tensor(va[i:i + B].astype(np.int64), device=dev)
        z = vqm._encode_pre_quant(x)
        idx, zh = vqm.vq.z_to_idx(z, return_zhats=True)
        for k, zk in enumerate(zh):
            hits[k] += float((vqm.decoder(zk).argmax(-1) == x).sum())
        for k in range(len(LEVELS)):
            used[k].update(idx[:, starts[k]:starts[k + 1]].unique().tolist())
        n += x.numel()
    return [round(float(h / n), 5) for h in hits], [len(u) for u in used]


res = {"levels": LEVELS, "n_val": len(va), "variants": {}}
top = Counter(va.reshape(-1).tolist()).most_common(1)[0]
res["barrier_most_frequent_token"] = round(top[1] / va.size, 5)
print("barrier", res["barrier_most_frequent_token"], flush=True)

if not os.environ.get("SKIP_OFFICIAL"):      # B4 (German): the official tokenizer does not apply
    tk, _ = load_official_tokenizer()
    acc, used = per_level_acc(tk.vqvae)
    res["variants"]["official"] = dict(acc=acc, codes_used=used, codebooks=list(tk.vqvae.vqvae_vocab_size))
    print("official", acc, flush=True)
    del tk; torch.cuda.empty_cache()

VARIANTS = [v for v in (("km_d384", 384, 4096), ("km_d768", 768, 4096), ("km_d384_last8192", 384, 8192))
            if v[0] in os.environ.get("B1_VARIANTS", "km_d384,km_d768,km_d384_last8192").split(",")]
for name, D, last in VARIANTS:
    runs = []
    for s in SEEDS:
        cbs = [4096] * (len(LEVELS) - 1) + [last]
        vqm, cfg, info = build(tr, 8192, LEVELS, cbs, D=D, seed=s)
        info["decoder_check"] = check_decoder(vqm, va)
        acc, used = per_level_acc(vqm)
        runs.append(dict(info=info, acc=acc, codes_used=used))
        print(name, s, info["build_seconds"], info["decoder_check"], acc, flush=True)
        if s == SEEDS[0]:
            save(vqm, cfg, info, f"{WORK}/../kmtok/{name}")
        del vqm; torch.cuda.empty_cache()
    res["variants"][name] = runs
json.dump(res, open(OUT, "w"), indent=1)
print("DONE", OUT)
