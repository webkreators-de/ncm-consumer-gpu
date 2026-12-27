"""A2 step 1: draw 128-token windows from the TinyStories BPE stream and pre-compute the NCM codes once.

Both arms (NCM and AR) later train on exactly the same windows. Pre-computing the codes is the same thing the
NCM authors ship as tokenized datasets; encoding is a one-off data-prep cost (timed and reported separately).
Usage: python a2_prepare.py <n_train_windows> <n_val_windows>
"""
import time, json, sys
from common import *
import numpy as np

N_TRAIN, N_VAL = int(sys.argv[1]), int(sys.argv[2])
W = 128
os.makedirs(WORK, exist_ok=True)
rng = np.random.default_rng(1234)


def windows(path, n, stride=W):
    a = np.memmap(path, dtype=np.uint16, mode="r")
    n_max = (len(a) - W) // stride + 1
    pick = np.sort(rng.choice(n_max, size=min(n, n_max), replace=False))   # random; non-overlapping if stride == W
    return np.stack([a[i * stride:i * stride + W] for i in pick]).astype(np.uint16)


t0 = time.time()
if os.environ.get("PRE_DRAWN") and os.path.exists(f"{WORK}/train_tokens.npy"):   # reuse windows drawn earlier
    tr, va = np.load(f"{WORK}/train_tokens.npy"), np.load(f"{WORK}/val_tokens.npy")
else:
    # TRAIN_STRIDE < 128: overlapping training windows (small corpora, B4); validation stays non-overlapping
    tr = windows(f"{DATA}/train_bpe_8192.bin", N_TRAIN, int(os.environ.get("TRAIN_STRIDE", W)))
    va = windows(f"{DATA}/valid_bpe_8192.bin", N_VAL)
    np.save(f"{WORK}/train_tokens.npy", tr); np.save(f"{WORK}/val_tokens.npy", va)
print("windows", tr.shape, va.shape, round(time.time() - t0, 1), "s", flush=True)
if os.environ.get("NO_ENCODE"):
    sys.exit(0)

tk, cfg = load_official_tokenizer()
levels = list(tk.vqvae.vq.levels)
n_codes = sum(levels)


@torch.no_grad()
def encode(x, bs=256):
    out = np.empty((len(x), n_codes), dtype=np.uint16)
    for i in range(0, len(x), bs):
        b = torch.from_numpy(x[i:i + bs].astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[i:i + bs] = tk.vqvae.encode(b).cpu().numpy()
        if i % (bs * 400) == 0:
            print("encode", i, len(x), gpu_state(), flush=True)
    return out


t1 = time.time()
ctr = encode(tr); cva = encode(va)
t_enc = time.time() - t1
np.save(f"{WORK}/train_codes.npy", ctr); np.save(f"{WORK}/val_codes.npy", cva)

# reconstruction check (frozen tokenizer quality on val windows)
with torch.no_grad():
    x = torch.from_numpy(va[:2048].astype(np.int64)).to(dev)
    zh = tk.vqvae.vq.idx_to_z_q(torch.from_numpy(cva[:2048].astype(np.int64)).to(dev))
    rec = float((tk.vqvae.decoder(zh).argmax(-1) == x).float().mean())
# level-0 unigram (the official sampler draws level 0 from a unigram; we estimate ours from the train codes)
l0 = np.bincount(ctr[:, 0], minlength=tk.vqvae.vq.embeddings[0].weight.shape[0]).astype(np.float64)
np.save(f"{WORK}/level0_unigram.npy", l0 / l0.sum())
meta = dict(n_train=len(tr), n_val=len(va), window=W, levels=levels, n_codes=n_codes,
            encode_seconds=round(t_enc, 1), val_reconstruction_token_acc=rec, gpu=gpu_state())
json.dump(meta, open(f"{WORK}/prepare_meta.json", "w"), indent=1)
print("DONE", meta)
