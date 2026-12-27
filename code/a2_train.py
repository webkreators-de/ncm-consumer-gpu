"""A2 step 2: train one arm (NCM generator or AR transformer) for a fixed wall-clock budget on the same windows.

  python a2_train.py ncm|ar <lr> <minutes> <seed> <tag> [checkpoints_in_minutes, comma separated]

- Same data (pre-drawn 128-token windows), same batch (64), same optimizer (AdamW, wd 0.01, grad clip 1.0),
  same warmup (300 steps) + time-based cosine decay to 10 % at <minutes>, bf16 autocast, same body shape (6 x 384).
- NCM: official frozen TinyStories tokenizer, codes pre-computed; our own training loop (upstream ships none),
  code corruption as in the released LM1B config (per-sample rate ~ U(0,1), level 0 never corrupted).
- AR: GPT-2 (6 x 384, vocab 8192), input = [EOS] + window, loss on all 128 window tokens.
- Only training steps count toward the budget; sampling/validation time is excluded.
- At each checkpoint: own validation loss + 128 unconditional samples (T=1, no top-k/top-p), saved as token ids.
"""
import time, json, math, random, sys
from common import *
import numpy as np
import torch.nn.functional as F

arm, lr, minutes, seed, tag = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cks = [float(c) for c in sys.argv[6].split(",")] if len(sys.argv) > 6 else [minutes]
B, MICRO = 64, int(os.environ.get("MICRO", "64"))
WARM, N_SAMPLES = 300, 128
torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
OUTD = f"{WORK}/runs/{tag}"
os.makedirs(OUTD, exist_ok=True)

tr_tok = np.load(f"{WORK}/train_tokens.npy", mmap_mode="r")
va_tok = np.load(f"{WORK}/val_tokens.npy")[:2048]
tk, cfg = load_official_tokenizer()
EOS = tk.pre_tokenizer.eos_token_id
N = len(tr_tok)

if arm == "ncm":
    from models.next_concept import NextConceptTransformer
    tr_codes = np.load(f"{WORK}/train_codes.npy", mmap_mode="r")
    va_codes = np.load(f"{WORK}/val_codes.npy")[:2048]
    vq = tk.vqvae.vq
    LEVELS = list(vq.levels)
    starts = np.cumsum([0] + LEVELS)
    CB = [e.weight.shape[0] for e in vq.embeddings]
    net = NextConceptTransformer(vqvae_local=tk.vqvae, config=small_ncm_config(cfg, codebooks=tk.vqvae.vqvae_vocab_size)).to(dev)
    L0_P = torch.from_numpy(np.load(f"{WORK}/level0_unigram.npy")).float().to(dev)

    def batch_loss(ix, codes):
        idx = torch.from_numpy(codes[np.sort(ix)].astype(np.int64)).to(dev)
        Bn = idx.shape[0]
        with torch.no_grad():
            idc = idx.clone()
            rate = torch.rand(Bn, 1, device=dev)                       # per-sample corruption rate ~ U(0,1)
            for k in range(1, len(LEVELS) - 1):                         # conditioning levels 1..n-2; level 0 kept
                s, e = starts[k], starts[k + 1]
                m = torch.rand(Bn, e - s, device=dev) < rate
                idc[:, s:e] = torch.where(m, torch.randint(0, CB[k], (Bn, e - s), device=dev), idc[:, s:e])
            pre = torch.full((Bn, 1), EOS, device=dev)
            xin = torch.cat([tk.vqvae.encoder.wte(pre), vq.idx_to_ncm_input(idc)], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(xin)
        tgt = idx[:, LEVELS[0]:]
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt.reshape(-1))

    @torch.no_grad()
    def sample(n):
        out = []
        for i in range(0, n, 32):
            b = min(32, n - i)
            l0 = torch.multinomial(L0_P, b * LEVELS[0], replacement=True).view(b, LEVELS[0])
            g = net.generate(l0, torch.full((b, 1), EOS, device=dev), temperature=1.0, top_k=0, top_p=1.0)
            _, zl = vq.idx_to_zhats(g, return_zlevels=True)
            out += tk.vqvae.decoder(zl[-1]).argmax(-1).tolist()
        return out
else:
    from transformers import GPT2Config, GPT2LMHeadModel
    net = GPT2LMHeadModel(GPT2Config(vocab_size=8192, n_positions=129, n_embd=384, n_layer=6, n_head=6,
                                     bos_token_id=EOS, eos_token_id=EOS, pad_token_id=EOS)).to(dev)

    def batch_loss(ix, toks):
        x = torch.from_numpy(toks[np.sort(ix)].astype(np.int64)).to(dev)
        x = torch.cat([torch.full((x.shape[0], 1), EOS, device=dev), x], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = net(input_ids=x[:, :-1]).logits
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))

    @torch.no_grad()
    def sample(n):
        out = []
        for i in range(0, n, 32):
            b = min(32, n - i)
            inp = torch.full((b, 1), EOS, device=dev)
            g = net.generate(inp, attention_mask=torch.ones_like(inp), max_new_tokens=128, min_new_tokens=128,
                             do_sample=True, temperature=1.0, top_k=0, top_p=1.0, pad_token_id=EOS)
            out += g[:, 1:].tolist()
        return out

data_tr = tr_codes if arm == "ncm" else tr_tok
data_va = va_codes if arm == "ncm" else va_tok
params = [p for p in net.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
LOG = dict(arm=arm, lr=lr, minutes=minutes, seed=seed, batch=B, micro=MICRO,
           params_trainable_M=sum(p.numel() for p in params) / 1e6,
           params_trainable_non_embedding_M=sum(p.numel() for n_, p in net.named_parameters()
                                               if p.requires_grad and "wte" not in n_ and "wpe" not in n_
                                               and "lm_head" not in n_) / 1e6,
           gpu_start=gpu_state(), checkpoints=[])
print(LOG, flush=True)


@torch.no_grad()
def val_loss():
    net.eval(); tot = 0.0
    for i in range(0, len(data_va), 64):
        tot += float(batch_loss(np.arange(i, min(i + 64, len(data_va))), data_va)) * min(64, len(data_va) - i)
    net.train()
    return tot / len(data_va)


train_s, step, ck_i, gpu_log = 0.0, 0, 0, []
net.train()
while train_s < minutes * 60:
    t0 = time.perf_counter()
    frac = train_s / (minutes * 60)
    cur = lr * min(1.0, (step + 1) / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups:
        g["lr"] = cur
    ix = np.random.randint(0, N, B)
    opt.zero_grad(set_to_none=True)
    for j in range(0, B, MICRO):
        loss = batch_loss(ix[j:j + MICRO], data_tr) * (min(MICRO, B - j) / B)
        loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); step += 1
    torch.cuda.synchronize()
    train_s += time.perf_counter() - t0
    if step % 200 == 0:
        gpu_log.append((round(train_s / 60, 2), gpu_state()))
        print(f"step {step} min {train_s/60:.2f} loss {float(loss)*B/MICRO if MICRO<B else float(loss):.4f} lr {cur:.2e} gpu {gpu_log[-1][1]}", flush=True)
    while ck_i < len(cks) and train_s >= cks[ck_i] * 60 - 1e-6:
        net.eval()
        torch.manual_seed(1000 + seed)
        t_s = time.perf_counter()
        smp = sample(N_SAMPLES)
        ck = dict(minute=cks[ck_i], step=step, val_loss=val_loss(), sample_seconds=round(time.perf_counter() - t_s, 1))
        json.dump(smp, open(f"{OUTD}/samples_{int(cks[ck_i])}.json", "w"))
        LOG["checkpoints"].append(ck); print("CHECKPOINT", ck, flush=True)
        net.train(); ck_i += 1
LOG.update(steps=step, train_seconds=round(train_s, 1), gpu_log=gpu_log, gpu_end=gpu_state())
json.dump(LOG, open(f"{OUTD}/log.json", "w"), indent=1)
torch.save(net.state_dict(), f"{OUTD}/model.pt")
print("DONE", tag, step, "steps")
